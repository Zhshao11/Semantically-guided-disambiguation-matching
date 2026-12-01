"""Fixed U/P/PR x single/early/late validation ONLY. No optimizer or backward.

Each timed call independently encodes inputs and generates A; multi paths
independently reproduce the same seeded coarse pool, verified against canonical
arrays after timing. Single never generates/uses hypotheses. GT is offline only.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from sdgm.coarse import StructuralRetriever,apply_affine,sample_support
from sdgm.continuation_diagnostics import FrozenDiagnosticView,state_digest
from sdgm.deferred_locator_adaptation import AdaptableSharedLocator
from sdgm.deferred_locator_training import stage_targets
from sdgm.deferred_pipeline import prepare_matching,make_pool,run_prepared,synchronize
from sdgm.io import save_json
from sdgm.local_refinement import LocalEvidenceRefiner
from sdgm.locator_validation_metrics import validate_split_isolation,registration_rmse
from sdgm.geometry import transform_points
from sdgm.multicandidate_geometry import probe_points
from sdgm.os_family_data import OSFamilyDataset,verify_freeze
from sdgm.raw_lineage import sha256_file
from scripts.train_deferred_locator import configure_execution

BANK_KEYS=['source_xy','source_valid','candidate_xy_coarse','candidate_score','candidate_valid','candidate_id','coverage_cells']
POOL_KEYS=['hypothesis_affine_coarse','hypothesis_valid','hypothesis_id']


def no_optimization(*a,**k):raise RuntimeError('Evaluation forbids optimizer creation,backward,updates')


def bank_identity(bank):return state_digest({k:getattr(bank,k) for k in BANK_KEYS})
def pool_identity(pool):return state_digest({k:getattr(pool,k) for k in POOL_KEYS})


def preflight(cfg,out):
    if cfg['schema']!='shared_locator_nine_validation_v1' or not cfg['evaluation_authorized'] or cfg['training_authorized']:
        raise ValueError('Validation-only authorization required')
    root=Path(cfg['family_root']);train_path=root/'native256_train.jsonl';val_path=root/'native256_val.jsonl'
    for path,key in [(train_path,'train_manifest_sha256'),(val_path,'validation_manifest_sha256'),(Path(cfg['validation_plans']),'validation_plans_sha256')]:
        if sha256_file(path)!=cfg[key]:raise ValueError('Frozen input changed: '+str(path))
    verify_freeze(root)
    train=[json.loads(l) for l in train_path.read_text().splitlines()]
    val=[json.loads(l) for l in val_path.read_text().splitlines()]
    isolation=validate_split_isolation(train,val)
    if len(train)!=cfg['expected_train_pairs'] or len(val)!=cfg['expected_validation_pairs'] or isolation['validation_families']!=cfg['expected_validation_families']:
        raise ValueError('Split sizes changed')
    formal=json.loads(Path(cfg['formal_config']).read_text());pipeline=json.loads(Path(cfg['pipeline_config']).read_text())
    configure_execution(formal,formal['execution']['device']);device=torch.device(formal['execution']['device'])
    manifest=pipeline['weights_and_freeze_manifest']
    for path,sha in [(manifest['structure_checkpoint'],manifest['structure_sha256']),
                     (manifest['legacy_refiner_checkpoint'],manifest['legacy_refiner_sha256'])]:
        if sha256_file(path)!=sha:raise ValueError('Frozen base weights changed')
    foundation=json.loads(Path(pipeline['final_estimator_config'].split(':')[0]).read_text())
    numerics=json.loads(Path(pipeline['hypothesis_numerics_from'].split(':')[0]).read_text())['hypotheses']
    parent=json.loads(Path(cfg['parent_data_config']).read_text())
    model=StructuralRetriever(parent['temperature'],image_hw=(256,256)).to(device)
    model.load_state_dict(torch.load(manifest['structure_checkpoint'],map_location='cpu',weights_only=False)['model']);model.requires_grad_(False).eval()
    legacy=LocalEvidenceRefiner(foundation['refiner']).to(device)
    legacy.load_state_dict(torch.load(manifest['legacy_refiner_checkpoint'],map_location='cpu',weights_only=False)['head']);legacy.requires_grad_(False).eval()
    saved={}
    for name,sha in cfg['checkpoint_files_sha256'].items():
        path=Path(cfg['checkpoint_root'])/name
        if sha256_file(path)!=sha:raise ValueError('Fixed locator checkpoint changed: '+name)
        saved[name]=torch.load(path,map_location='cpu',weights_only=False)
    initial=saved['initial_locators.pt'];final=saved['last.pt']
    if final['progress']['optimizer_updates']!=5000 or initial['optimizer_updates']!=0 or not initial['optimizer_states_empty']:
        raise ValueError('Requires exact zero-update and fixed5000 checkpoints')
    if final['config']!=formal or initial['config']!=formal:raise ValueError('Training checkpoint/config identity mismatch')
    if state_digest(initial['locators']['projection256_only'])!=state_digest(initial['locators']['projection256_and_residual']):
        raise ValueError('Initial A/B values differ')
    locators={};weights={}
    for name,record in cfg['states'].items():
        module=AdaptableSharedLocator(legacy,pipeline,record['key']).to(device)
        module.load_state_dict(saved[record['file']]['locators'][record['key']],strict=True)
        module.requires_grad_(False).eval()
        actual=state_digest(module.state_dict())
        if actual!=record['weight_sha256']:raise ValueError('Actual locator weight identity mismatch '+name)
        module.status='EVALUATION_FIXED_'+name+';weight='+actual+';quality diagnostic only'
        if module.config['locator_adaptation']['quality_policy']!=cfg['quality_policy']:raise ValueError('Quality policy differs')
        locators[name]=module;weights[name]=dict(**record,actual_state_sha256=actual,all_parameters_frozen=True)
    if len({state_digest(m.projection128.state_dict()) for m in locators.values()})!=1 or len({state_digest(m.quality.state_dict()) for m in locators.values()})!=1:
        raise ValueError('128 or quality frozen weights differ between states')
    plans=[json.loads(l) for l in Path(cfg['validation_plans']).read_text().splitlines()]
    if [r['sample_id'] for r in val]!=[p['sample_id'] for p in plans] or any(p['split']!='val' for p in plans):raise ValueError('Fixed validation plan ordering mismatch')
    # Only validation image reader is constructed. Train manifest is metadata.
    data=OSFamilyDataset(root,'val',parent,training=False)
    view=FrozenDiagnosticView(data,range(len(data)),plans)
    receipt=dict(isolation=isolation,weights=weights,validation_plans_sha256=sha256_file(cfg['validation_plans']),
        encoder_state_sha256=state_digest(model.state_dict()),legacy_state_sha256=state_digest(legacy.state_dict()),
        common_pipeline=pipeline,hypothesis_numerics=numerics,geometry_backend=foundation['geometry'],
        sampler_context=pipeline['sampling_context'],execution=formal['execution'],
        locator_config_differences='adaptation mode label only; all inference structure/windows/quality policy identical',
        single_pool_contract='same canonical A bank; single consumes zero hypotheses,early/late reproduce identical common pool',
        no_optimizer=True,no_backward=True,OS_final_test=False,UBCv2=False)
    save_json(out/'preflight.json',receipt)
    return model,legacy,locators,view,pipeline,numerics,foundation,device


@torch.no_grad()
def complete_call(model,locator,batch,numerics,foundation,mode):
    synchronize(batch['optical'].device);tick=time.perf_counter()
    prepared=prepare_matching(model,locator,batch['optical'],batch['sar'],batch['source_support'],batch['target_support'],batch['id'],locator.config)
    result=run_prepared(prepared,locator,mode,locator.config,numerics,foundation['geometry'],sampling_context=locator.config['sampling_context'])
    synchronize(batch['optical'].device);elapsed=time.perf_counter()-tick
    return prepared,result,dict(complete_seconds=elapsed,**result['timings'],
        encoding_seconds=prepared.metadata['encoding_seconds'],preparation_seconds=prepared.metadata['preparation_total_seconds'])


def numpy(value):return value.detach().cpu().numpy()


@torch.no_grad()
def pack_route(prepared,result,batch,cfg,timing):
    bank=prepared.bank;device=bank.source_xy.device
    gt=apply_affine(batch['matrix'],bank.source_xy[0])
    gt_valid=bank.source_valid & sample_support(batch['target_support'],gt,bank.target_image_hw)
    labels={stage:stage_targets(result['stage'+stage],prepared.stage_features[stage]['sar'],gt,gt_valid)
            for stage in ['128','256']}
    arrays=dict(active0=numpy(result['stage128']['diagnostics']['input_valid'][0]),
        xy128=numpy(result['stage128']['refined_xy'][0]),valid128=numpy(result['stage128']['refined_valid'][0]),
        xy256=numpy(result['stage256']['refined_xy'][0]),valid256=numpy(result['refined_valid'][0]),
        reachable128=numpy(labels['128']['reachable'][0]),reachable256=numpy(labels['256']['reachable'][0]),
        local_quality=numpy(result['stage256']['diagnostics']['quality_probability'][0]),
        fit_eligible=numpy(result['fit_eligible'][0]),robust_inlier_mask=numpy(result['robust_inlier_mask'][0]),
        selected_candidate_id=numpy(result['selected_candidate_id'][0]),
        selected_hypothesis_id=numpy(result['selected_hypothesis_id'][0]),
        final_affine=numpy(result['final_affine'][0]),final_valid=numpy(result['final_valid'][0]),
        robust_inlier_available=numpy(result['robust_inlier_available'][0]))
    if not torch.equal(result['stage256']['local_score'],result['refined_valid'].float()):raise ValueError('Quality leaked into ranking/weights')
    for branch in result['branch_results'][0]:
        if branch['confidence_rejected_count']!=0:raise ValueError('Quality gate rejected candidates')
    n=bank.source_xy.shape[1]
    arrays.update(branch_selected_id=np.full((4,n),-1,dtype=np.int64),branch_fit_eligible=np.zeros((4,n),bool),
        branch_robust_inliers=np.zeros((4,n),bool),branch_inlier_available=np.zeros(4,bool),
        branch_final_valid=np.zeros(4,bool),branch_hypothesis_id=np.full(4,-1,dtype=np.int64))
    branch_reasons=[]
    for branch in result['branch_results'][0]:
        h=max(branch['hypothesis_slot'],0)
        arrays['branch_selected_id'][h]=branch['selected_candidate_ids'];arrays['branch_fit_eligible'][h]=branch['fit_eligible']
        arrays['branch_hypothesis_id'][h]=branch['hypothesis_id'];arrays['branch_final_valid'][h]=branch['backend']['valid']
        if branch['robust_inlier_available']:
            arrays['branch_robust_inliers'][h]=branch['robust_inlier_mask'];arrays['branch_inlier_available'][h]=True
        branch_reasons.append(dict(slot=branch['hypothesis_slot'],hypothesis_id=branch['hypothesis_id'],
            valid=branch['backend']['valid'],reason=branch['failure_reason'],fit_count=branch['fit_correspondence_count'],
            inlier_count=branch['robust_inlier_count'],selected_count=branch['selected_count']))
    # Identical original17x17 GT-probe metric; validation source mask is all-valid.
    probes=probe_points(n=17)
    gt_numpy=numpy(batch['matrix'][0]);truth=transform_points(gt_numpy,probes)
    keep=sample_support(batch['source_support'],torch.tensor(probes,dtype=torch.float32,device=device),bank.source_image_hw) & sample_support(batch['target_support'],torch.tensor(truth,dtype=torch.float32,device=device),bank.target_image_hw)
    rmse=registration_rmse(numpy(result['final_affine'][0]),bool(result['final_valid'][0]),gt_numpy,probes,numpy(keep[0]))
    if not result['final_valid'][0]:outcome=result['failure_stage'][0]
    elif rmse is None:outcome='no_valid_evaluation_probes'
    elif rmse>cfg['success_rmse_px']:outcome='valid_transform_rmse_above3'
    else:outcome='success'
    row=dict(sample_id=batch['id'][0],family_id=batch['family_id'][0],success_le3px=bool(rmse is not None and rmse<=cfg['success_rmse_px']),
        rmse_px=rmse,final_valid=bool(result['final_valid'][0]),failure_stage=outcome,failure_reason=result['failure_reason'][0],
        gt_probe_count=int(keep.sum()),gt_source_count=int(gt_valid.sum()),
        coarse_candidate_count=int(bank.effective_valid.sum()),active_candidate_count=int(arrays['active0'].sum()),
        valid128_count=int(result['stage128']['refined_valid'].sum()),valid256_count=int(result['refined_valid'].sum()),
        reachable128_count=int(labels['128']['reachable'].sum()),reachable256_count=int(labels['256']['reachable'].sum()),
        reachable128_sources=int(labels['128']['reachable'].any(-1).sum()),reachable256_sources=int(labels['256']['reachable'].any(-1).sum()),
        fit_eligible_count=int(result['fit_eligible'].sum()),robust_inlier_available=bool(result['robust_inlier_available'][0]),
        robust_inlier_count=int(result['robust_inlier_mask'].sum()) if result['robust_inlier_available'][0] else None,
        all_branch_fit_correspondences=sum(b['fit_correspondence_count'] for b in result['branch_results'][0]),
        backend_calls=result['backend_calls'],refinement_candidates128=result['refinement_candidates128'],refinement_candidates256=result['refinement_candidates256'],
        timings=timing,branches=branch_reasons,quality_decisions=False)
    return arrays,row,numpy(gt[0]),numpy(gt_valid[0])


@torch.no_grad()
def evaluate(config_path,phase='run',limit=None):
    torch.optim.Optimizer.__init__=no_optimization
    cfg=json.loads(Path(config_path).read_text())
    out=Path(cfg['output']+('_pilot' if phase=='pilot' else '_preflight' if phase=='preflight' else ''))
    if out.exists():raise FileExistsError('New evaluation directory required')
    if phase=='run' and limit is not None:raise ValueError('Full evaluation cannot silently truncate validation')
    out.mkdir(parents=True);(out/'pair_states').mkdir();save_json(out/'locked_protocol.json',cfg)
    model,legacy,locators,view,pipeline,numerics,foundation,device=preflight(cfg,out)
    modules={'encoder':model,'legacy':legacy,**locators};before={k:state_digest(m.state_dict()) for k,m in modules.items()}
    save_json(out/'frozen_before.json',before)
    if phase=='preflight':
        save_json(out/'completion.json',dict(preflight_passed=True,model_evaluated=False,optimizer_created=False));return
    methods=[state+'-'+path for state in cfg['states'] for path in cfg['modes']]
    save_json(out/'method_order.json',methods)
    source_files=[config_path,cfg['formal_config'],cfg['pipeline_config'],cfg['parent_data_config'],cfg['validation_plans'],
        str(Path(cfg['family_root'])/'native256_train.jsonl'),str(Path(cfg['family_root'])/'native256_val.jsonl'),
        'scripts/evaluate_shared_locator_nine.py','sdgm/locator_validation_metrics.py','sdgm/deferred_pipeline.py',
        'sdgm/deferred_locator_adaptation.py','sdgm/deferred_geometry.py','sdgm/deferred_locator_training.py',
        'sdgm/deferred_refinement.py','sdgm/coarse.py','sdgm/local_refinement.py','sdgm/multicandidate_geometry.py',
        'sdgm/os_family_data.py','sdgm/continuation_diagnostics.py']
    source_files += [str(Path(cfg['checkpoint_root'])/name) for name in cfg['checkpoint_files_sha256']]
    sources={p:sha256_file(p) for p in source_files};save_json(out/'sources_before.json',sources)
    loader=DataLoader(view,batch_size=1,shuffle=False,num_workers=0)
    for index,batch in enumerate(loader):
        if index>=cfg['timing']['warmup_pairs']:break
        batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
        for method in methods:
            state,path=method.split('-');p,r,t=complete_call(model,locators[state],batch,numerics,foundation,cfg['modes'][path]);del p,r
    attempts=0;identity_records=[];pair_files=[];start=time.perf_counter()
    with (out/'per_pair.jsonl').open('w') as log:
        for index,batch in enumerate(loader):
            if phase=='pilot' and index>=(limit or 2):break
            batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
            canonical=prepare_matching(model,locators['U'],batch['optical'],batch['sar'],batch['source_support'],batch['target_support'],batch['id'],locators['U'].config)
            cbank=canonical.bank;cpool=make_pool(canonical,pipeline,numerics,pipeline['sampling_context'])
            bid=bank_identity(cbank);pid=pool_identity(cpool)
            saved={k:numpy(getattr(cbank,k)[0]) for k in BANK_KEYS};saved.update({k:numpy(getattr(cpool,k)[0]) for k in POOL_KEYS})
            saved['gt_matrix']=numpy(batch['matrix'][0]);saved['sample_id']=np.asarray(batch['id'][0]);saved['family_id']=np.asarray(batch['family_id'][0])
            del canonical
            storage={};sample_rows=[]
            order=methods[index%len(methods):]+methods[:index%len(methods)]
            for method in order:
                state,path=method.split('-');torch.cuda.reset_peak_memory_stats(device)
                baseline=torch.cuda.memory_allocated(device)/2**20
                prepared,result,timing=complete_call(model,locators[state],batch,numerics,foundation,cfg['modes'][path])
                peak=torch.cuda.max_memory_allocated(device)/2**20
                if bank_identity(prepared.bank)!=bid:raise RuntimeError('Candidate bank mismatch in '+method)
                if path!='single' and pool_identity(result['hypothesis_bank'])!=pid:raise RuntimeError('Initial pool mismatch in '+method)
                arrays,row,gt,gt_valid=pack_route(prepared,result,batch,cfg,timing)
                row.update(pair_index=index,method=method,locator_state=state,path=path,candidate_bank_sha256=bid,canonical_pool_sha256=pid,
                    consumes_hypothesis_pool=path!='single',cuda_baseline_mib=baseline,cuda_peak_mib=peak)
                sample_rows.append(row);storage[method]=arrays;saved['gt_xy']=gt;saved['gt_valid']=gt_valid
                attempts+=1;del prepared,result,arrays
            for key in storage[methods[0]]:saved[key]=np.stack([storage[m][key] for m in methods])
            # The pre-refinement active sets must agree across all locator states
            # for each path; otherwise local comparisons would change queries.
            for path in cfg['modes']:
                indices=[methods.index(s+'-'+path) for s in cfg['states']]
                if any(not np.array_equal(saved['active0'][indices[0]],saved['active0'][j]) for j in indices[1:]):raise RuntimeError('Initial candidate activation differs by locator')
            file=out/'pair_states'/f'{index:04d}.npz';np.savez_compressed(file,**saved)
            pair_files.append(dict(pair_index=index,path=str(file.relative_to(out)),sha256=sha256_file(file),sample_id=batch['id'][0]))
            identity_records.append(dict(pair_index=index,sample_id=batch['id'][0],candidate_bank_sha256=bid,pool_sha256=pid,all_nine_match=True))
            for row in sorted(sample_rows,key=lambda r:methods.index(r['method'])):log.write(json.dumps(row,allow_nan=False)+'\n')
            if (index+1)%25==0 or phase=='pilot':
                log.flush();save_json(out/'progress.json',dict(pairs_completed=index+1,attempts=attempts,total_pairs=len(view)))
                print(json.dumps(dict(phase=phase,pairs_completed=index+1,attempts=attempts,total_pairs=len(view))),flush=True)
            del storage,saved,cbank,cpool
    after={k:state_digest(m.state_dict()) for k,m in modules.items()}
    if before!=after or any(m.training for m in modules.values()) or any(p.grad is not None for m in modules.values() for p in m.parameters()):raise RuntimeError('Frozen evaluation parameters/statistics/gradients changed')
    if sources!={p:sha256_file(p) for p in sources}:raise RuntimeError('Evaluation sources changed during run')
    save_json(out/'frozen_after.json',after);save_json(out/'sources_after.json',sources)
    save_json(out/'candidate_pool_identity.json',identity_records);save_json(out/'pair_state_files.json',pair_files)
    save_json(out/'completion.json',dict(completed=True,phase=phase,pairs=len(pair_files),attempts=attempts,
        expected_nine=len(methods),all_nine_candidate_pool_equal=True,early_late_pool_equal=True,
        single_does_not_consume_hypotheses=True,all_parameters_buffers_unchanged=True,
        optimizer_created=False,optimizer_updates=0,training=False,OS_final_test=False,UBCv2=False,
        elapsed_evaluation_seconds=time.perf_counter()-start,
        timing_scope='evaluation wall incl untimed diagnostic/reference-pool work and writes;per-route full inference in per_pair.jsonl'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/shared_locator_nine_validation.json')
    p.add_argument('--phase',choices=['preflight','pilot','run'],default='preflight');p.add_argument('--limit',type=int)
    a=p.parse_args();evaluate(a.config,a.phase,a.limit)
