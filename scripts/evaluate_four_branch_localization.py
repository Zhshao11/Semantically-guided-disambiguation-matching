"""Frozen original64/128 per-branch localization; coarse replay precedes evaluation."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from sdgm.affine_hypothesis_pool import stable_seed
from sdgm.coarse import StructuralRetriever,sample_support
from sdgm.context_descriptors import ContextDescriptorHead,orthogonal_projection
from sdgm.deferred_contracts import FeatureGeometry
from sdgm.four_branch_entry import FrozenFourBranchMatching
from sdgm.four_branch_formal_data import FullSplit,read_splits
from sdgm.four_branch_geometry import control_grid,project
from sdgm.four_branch_localization import localize_four
from sdgm.four_branch_smoke_audit import object_digest
from sdgm.local_refinement import LocalEvidenceRefiner,frozen_pyramid
from sdgm.relation_foundation import frozen_relation_inputs
from sdgm.structure_region_routing import StructuralRegionRouter
from scripts.check_four_branch_zero_update import sha,state_sha


def read(path):return json.loads(Path(path).read_text())
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def append(path,value):
    with Path(path).open('a') as f:f.write(json.dumps(value,allow_nan=False)+'\n')


class Runtime:
    def __init__(self,config):
        self.cfg=config;formal=read(config['formal_config']);self.formal=formal
        self.parent=read(formal['parent_data_config']);self.generator_config=read(formal['generator_config'])
        self.foundation=read(formal['foundation_config']);self.opened=set();self.denied=[];self.calls={}
        splits,self.split_receipt=read_splits(formal['family_root'],formal['data'])
        allowed={str(Path(r[s+'_path']).resolve()) for r in splits['val'] for s in ['optical','sar']}
        family_root=Path(formal['family_root']).resolve()
        def audit(event,args):
            if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
            path=Path(os.fsdecode(args[0])).resolve();name=path.name
            forbidden=name in ['native256_test.jsonl','sample_manifest.jsonl','sample_assignments.csv','family_splits.csv','families.jsonl']
            if family_root in path.parents and name not in ['freeze_receipt.json','native256_train.jsonl','native256_val.jsonl']:forbidden=True
            if path.suffix.lower() in ['.png','.jpg','.jpeg','.tif','.tiff']:
                if str(path) not in allowed:forbidden=True
                self.opened.add(str(path))
            if forbidden:self.denied.append(str(path));raise RuntimeError('Forbidden data read '+str(path))
        sys.addaudithook(audit)
        self.data=FullSplit(splits['val'],self.parent,'val',False)
        assert len(self.data)==config['expected_pairs'] and len({r['family_id'] for r in self.data.records})==config['expected_families']
        e=formal['execution'];os.environ['CUBLAS_WORKSPACE_CONFIG']=e['CUBLAS_WORKSPACE_CONFIG']
        torch.set_num_threads(e['cpu_threads']);torch.set_float32_matmul_precision(e['float32_matmul_precision'])
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=e['cudnn_benchmark'];torch.backends.cudnn.deterministic=e['cudnn_deterministic']
        torch.use_deterministic_algorithms(e['deterministic_algorithms'])
        self.device=torch.device(e['device']);torch.cuda.set_device(self.device)
        assert str(torch.cuda.get_device_properties(self.device).uuid).removeprefix('GPU-')==e['gpu_uuid'].removeprefix('GPU-')
        random.seed(formal['initialization_seed']);np.random.seed(formal['initialization_seed']);torch.manual_seed(formal['initialization_seed'])
        keys=['structure','context','legacy_refiner','region']
        self.sources={formal['checkpoints'][key]['path']:formal['checkpoints'][key]['sha256'] for key in keys}
        teacher=self.generator_config['semantics']['teacher'];self.sources[teacher['weights_path']]=teacher['weights_sha256']
        self.sources[config['endpoint']['path']]=config['endpoint']['sha256']
        self.sources.update(self.split_receipt['manifest_sha256']);self.sources[config['archive']]=sha(config['archive']);self.assert_sources()
        checkpoints=formal['checkpoints']
        model=StructuralRetriever(self.parent['temperature'],image_hw=(256,256))
        model.load_state_dict(torch.load(checkpoints['structure']['path'],map_location='cpu',weights_only=False)['model'],strict=True)
        context=ContextDescriptorHead();context.load_state_dict(torch.load(checkpoints['context']['path'],map_location='cpu',weights_only=False)['head'],strict=True)
        saved_locator=torch.load(checkpoints['legacy_refiner']['path'],map_location='cpu',weights_only=False)
        assert saved_locator['steps']==2000 and saved_locator['config']==self.foundation
        legacy=LocalEvidenceRefiner(self.foundation['refiner']);legacy.load_state_dict(saved_locator['head'],strict=True)
        region=read(formal['region_config']);router=StructuralRegionRouter(**region['module'])
        router.load_state_dict(torch.load(checkpoints['region']['path'],map_location='cpu',weights_only=False)['router'],strict=True)
        context_cfg=read(self.foundation['context_config'])
        self.wrapper=FrozenFourBranchMatching(model,context,legacy,orthogonal_projection(context_cfg['projection_seed']),self.foundation,self.generator_config,region_router=router).to(self.device)
        saved=torch.load(config['endpoint']['path'],map_location='cpu',weights_only=False)
        assert saved['progress']['actual_updates']==5000 and saved['config']==formal
        self.wrapper.generator.load_state_dict(saved['model']['generator'],strict=True)
        self.wrapper.semantics.sar_adapter.load_state_dict(saved['model']['sar_adapter'],strict=True)
        self.wrapper.requires_grad_(False).eval()
        self.before=self.hashes();self.projection_before=object_digest(self.wrapper.projection)
        for name,module in [('structure',model),('context',context),('region_generator',router),('teacher',self.wrapper.semantics.teacher)]:
            assert state_sha(module)==saved['frozen_state_hashes'][name],name
        self.archive={r['sample_id']:r for r in [json.loads(x) for x in Path(config['archive']).read_text().splitlines()]}
        assert list(self.archive)==[r['sample_id'] for r in self.data.records]
        self.wrapper.semantics.teacher.register_forward_hook(lambda *a:self.count('teacher'))
        legacy.register_forward_hook(lambda *a:self.count('legacy_locator'))
        # Prohibit any alternative generator/selector baseline and all optimizers.
        import sdgm.deferred_geometry as old_pool
        import sdgm.matching_foundation as old_pipeline
        def forbidden(*a,**kw):raise RuntimeError('Other generators / complete pipeline / final selector forbidden')
        old_pool.uniform_hypothesis_pool=forbidden;old_pipeline.run_matching=forbidden;old_pipeline.diverse_hypotheses=forbidden
        self.assert_frozen()

    def count(self,name):self.calls[name]=self.calls.get(name,0)+1
    def hashes(self):return dict(wrapper=state_sha(self.wrapper),legacy_locator=state_sha(self.wrapper.refiner),generator=state_sha(self.wrapper.generator),sar_adapter=state_sha(self.wrapper.semantics.sar_adapter))
    def assert_sources(self):
        for path,digest in self.sources.items():assert sha(path)==digest,path
    def assert_frozen(self):
        assert all(not m.training for m in self.wrapper.modules())
        assert all(not p.requires_grad and p.grad is None for p in self.wrapper.parameters())
        assert self.hashes()==self.before and object_digest(self.wrapper.projection)==self.projection_before
    def batch(self,indices):
        b=default_collate([self.data[i] for i in indices])
        return {k:v.to(self.device) if isinstance(v,torch.Tensor) else v for k,v in b.items()}

    @torch.inference_mode()
    def infer(self,optical,sar,source_support,target_support,sample_ids):
        """GT-free inference only. Same fixed A/R candidate schedule as training."""
        w=self.wrapper;p=frozen_pyramid(w.model,optical,sar)
        a,_=frozen_relation_inputs(w.model,w.context,p,w.projection,source_support,target_support,'A',sample_ids,{},w.region_router)
        r,_=frozen_relation_inputs(w.model,w.context,p,w.projection,source_support,target_support,'R',sample_ids,{},w.region_router)
        policy=self.formal['candidate_policy']
        choices=torch.tensor([stable_seed(policy['choice_seed'],sid,dict(namespace='generator_choice',**policy['context']))/2**64<policy['A_probability'] for sid in sample_ids],device=self.device)
        x={key:value for key,value in a.items() if key not in ['sample_ids','sampling_context']}
        for key in ['candidate_xy','candidate_logits','candidate_features','candidate_valid']:
            x[key]=torch.where(choices.reshape(len(choices),*([1]*(a[key].ndim-1))),a[key],r[key])
        fp=object_digest({key:x[key] for key in ['source_xy','candidate_xy','candidate_logits','source_valid','candidate_valid']})
        fields=w.semantics(optical,p['sar8'],source_support,target_support,FeatureGeometry((256,256),(32,32),(8.,8.),(3.5,3.5)))
        result=w.generator(**x,semantic_fields=fields)
        return result,x,p,dict(candidate_fingerprint=fp,candidate_methods=['A' if v else 'R' for v in choices.tolist()])


def evaluation_domain(batch,inputs,config):
    controls=control_grid((256,256),inputs['source_xy'],config['comparison']['control_grid'])
    truth=project(batch['matrix'][:,:2][:,None],controls)[:,0]
    valid=sample_support(batch['source_support'],controls,(256,256))&sample_support(batch['target_support'],truth,(256,256))
    td=project(batch['matrix'][:,:2].double()[:,None],controls.double())[:,0]
    valid=valid&torch.isfinite(td).all(-1)&(td>=0).all(-1)&(td<=255).all(-1)&torch.isfinite(controls).all(-1)&(controls>=0).all(-1)&(controls<=255).all(-1)
    return controls,valid


def errors(matrix,valid,controls,mask,gt):
    pred=project(matrix.double(),controls.double());truth=project(gt[:,:2].double()[:,None],controls.double())
    distance=(pred-truth).norm(dim=-1);records=[]
    for i in range(len(matrix)):
        records.append([float(distance[i,h,mask[i]].square().mean().sqrt()) if valid[i,h] and mask[i].any() and torch.isfinite(matrix[i,h]).all() else None for h in range(4)])
    return records


def coarse_records(runtime,batch,result,inputs,controls,valid,meta):
    config=runtime.cfg;es=errors(result['affine_hard'],result['hard_valid'],controls,valid,batch['matrix']);records=[]
    for i,sid in enumerate(batch['id']):
        domain=object_digest(dict(controls=controls[i],valid=valid[i],gt=batch['matrix'][i],source_support=batch['source_support'][i],target_support=batch['target_support'][i]))
        archive=runtime.archive[sid]
        assert archive['family_id']==batch['family_id'][i] and archive['candidate_method']==meta['candidate_methods'][i]
        assert archive['candidate_fingerprint']==meta['candidate_fingerprint'] and archive['domain_fingerprint']==domain
        assert archive['valid_controls']==int(valid[i].sum())
        old=[b['hard_gt']['rmse_px'] if b['hard_gt'] else None for b in archive['branches']]
        hv=result['hard_valid'][i].tolist();oldv=[b['hard_valid'] for b in archive['branches']];assert hv==oldv
        for first,second in zip(old,es[i]):
            if first is None or second is None:assert first==second
            else:assert np.isclose(first,second,atol=config['comparison']['coarse_rmse_atol'],rtol=config['comparison']['coarse_rmse_rtol']),(sid,first,second)
        success=[v and e is not None and e<=3 for v,e in zip(hv,es[i])]
        assert success==[v and e is not None and e<=3 for v,e in zip(oldv,old)]
        records.append(dict(sample_id=sid,source_group_id=batch['family_id'][i],coarse_transform=result['affine_hard'][i].cpu().tolist(),coarse_valid=hv,
            coarse_error=es[i],coarse_success=success,candidate_fingerprint=meta['candidate_fingerprint'],domain_fingerprint=domain,
            historical_error=old,historical_matrix_check_available=False,historical_validity_and_error_and_inputs_matched=True))
    return records


@torch.inference_mode()
def run_coarse(runtime,output):
    root=output/'coarse_replay';root.mkdir();dest=root/'pairs.jsonl';maximum=0.
    for begin in range(0,len(runtime.data),runtime.cfg['batch_size']):
        batch=runtime.batch(range(begin,min(begin+runtime.cfg['batch_size'],len(runtime.data))))
        result,inputs,pyramid,meta=runtime.infer(batch['optical'],batch['sar'],batch['source_support'],batch['target_support'],batch['id'])
        controls,valid=evaluation_domain(batch,inputs,runtime.cfg)
        records=coarse_records(runtime,batch,result,inputs,controls,valid,meta)
        for row in records:
            row['matrix_reference']='new read-only replay of fixed endpoint, not historical stored matrix'
            maximum=max(maximum,max(abs(a-b) for a,b in zip(row['coarse_error'],row['historical_error']) if a is not None))
            append(dest,row)
        runtime.assert_frozen()
        if begin%100==0:print(json.dumps(dict(phase='coarse_replay',pairs_done=begin+len(records),pairs=len(runtime.data))),flush=True)
    rs=[json.loads(x) for x in dest.read_text().splitlines()]
    counts=[sum(r['coarse_success'][h] for r in rs) for h in range(4)];union=sum(any(r['coarse_success']) for r in rs)
    assert counts==runtime.cfg['expected_coarse_success'] and union==runtime.cfg['expected_coarse_union_success']
    runtime.assert_sources();runtime.assert_frozen()
    write(root/'receipt.json',dict(status='passed_available_archive_fields',pairs=len(rs),coarse_success=counts,coarse_union=union,
        max_archived_rmse_absolute_difference=maximum,archived_matrix_comparison=False,matrix_reference_generated_readonly=True,
        all_pair_ids_groups_slot_validity_success_and_fingerprints_matched=True,parameters_unchanged=True,sources_unchanged=True,
        calls=runtime.calls,opened_images=sorted(runtime.opened),denied=runtime.denied,optimizer_constructed=False,updates=0))



@torch.inference_mode()
def execute_branches(runtime,batch,reference):
    torch.cuda.synchronize(runtime.device);torch.cuda.reset_peak_memory_stats(runtime.device);start=time.perf_counter()
    result,inputs,pyramid,meta=runtime.infer(batch['optical'],batch['sar'],batch['source_support'],batch['target_support'],batch['id'])
    torch.cuda.synchronize(runtime.device);check_start=time.perf_counter()
    controls,control_valid=evaluation_domain(batch,inputs,runtime.cfg)
    coarse_records(runtime,batch,result,inputs,controls,control_valid,meta)
    locked=[];locked_valid=[]
    for i,sid in enumerate(batch['id']):
        ref=reference[sid]
        np.testing.assert_allclose(result['affine_hard'][i].cpu().numpy(),ref['coarse_transform'],
            atol=runtime.cfg['comparison']['matrix_replay_atol'],rtol=runtime.cfg['comparison']['matrix_replay_rtol'])
        assert result['hard_valid'][i].tolist()==ref['coarse_valid']
        archive=runtime.archive[sid]
        assert result['selected_valid'][i].sum(-1).tolist()==[b['accepted_sources'] for b in archive['branches']]
        locked.append(ref['coarse_transform']);locked_valid.append(ref['coarse_valid'])
    # Both before metrics and actual local query centers consume THIS exact reference.
    result['affine_hard']=torch.tensor(locked,device=runtime.device,dtype=result['affine_hard'].dtype)
    result['hard_valid']=torch.tensor(locked_valid,device=runtime.device,dtype=torch.bool)
    torch.cuda.synchronize(runtime.device);reference_check_seconds=time.perf_counter()-check_start
    maps=runtime.wrapper.refiner.project(pyramid)
    localized=[]
    for i in range(len(batch['id'])):
        localized.append(localize_four(runtime.wrapper.refiner,{key:value[i:i+1] for key,value in maps.items()},
            inputs['source_xy'][i:i+1],inputs['candidate_xy'][i:i+1],result['affine_hard'][i],result['hard_valid'][i],
            result['selected_candidate'][i],result['selected_valid'][i],inputs['source_valid'][i:i+1],
            batch['source_support'][i:i+1],batch['target_support'][i:i+1],runtime.foundation))
    torch.cuda.synchronize(runtime.device);gross=time.perf_counter()-start
    diagnostic=sum(status['conditional_refit_seconds'] for local in localized for status in local['statuses'])
    timing=dict(batch_size=len(batch['id']),full_batch_primary_seconds=gross-diagnostic-reference_check_seconds,
        four_branch_primary_seconds_per_pair_amortized=(gross-diagnostic-reference_check_seconds)/len(batch['id']),
        reference_check_seconds=reference_check_seconds,
        conditional_refit_seconds=diagnostic,total_including_diagnostic_seconds=gross,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(runtime.device),
        sharing='encoder/candidates/semantics once per batch; projected old local maps once; per-image four branch states serial',
        gt_and_metric_and_io_outside_timing=True)
    return result,inputs,meta,localized,timing


@torch.inference_mode()
def run_evaluation(runtime,output):
    reference_path=Path(runtime.cfg['locked_coarse_reference']['path']);assert sha(reference_path)==runtime.cfg['locked_coarse_reference']['sha256']
    receipt=read(output/'coarse_replay/receipt.json')
    assert receipt['status']=='passed_available_archive_fields' and receipt['coarse_success']==runtime.cfg['expected_coarse_success']
    reference={r['sample_id']:r for r in [json.loads(x) for x in reference_path.read_text().splitlines()]}
    root=output/'evaluation';root.mkdir();(root/'arrays').mkdir()
    # Locked two-pair warmup of this same generator and same four branches.
    before_calls=dict(runtime.calls)
    warm=runtime.batch(range(2));execute_branches(runtime,warm,reference)
    warmup_calls={k:runtime.calls.get(k,0)-before_calls.get(k,0) for k in runtime.calls}
    main_backend=diagnostic_backend=0
    for begin in range(0,len(runtime.data),runtime.cfg['batch_size']):
        batch=runtime.batch(range(begin,min(begin+runtime.cfg['batch_size'],len(runtime.data))))
        result,inputs,meta,localized,timing=execute_branches(runtime,batch,reference)
        controls,valid=evaluation_domain(batch,inputs,runtime.cfg)
        coarse=coarse_records(runtime,batch,result,inputs,controls,valid,meta)
        for i,row in enumerate(coarse):
            ref=reference[row['sample_id']]
            assert row['coarse_valid']==ref['coarse_valid'] and row['candidate_fingerprint']==ref['candidate_fingerprint'] and row['domain_fingerprint']==ref['domain_fingerprint']
            np.testing.assert_allclose(row['coarse_transform'],ref['coarse_transform'],atol=runtime.cfg['comparison']['matrix_replay_atol'],rtol=runtime.cfg['comparison']['matrix_replay_rtol'])
            local=localized[i];a=local['arrays'];statuses=local['statuses']
            matrix=torch.as_tensor(a['final_transform'],device=runtime.device)[None]
            finalvalid=torch.as_tensor(a['final_valid'],device=runtime.device)[None]
            es=errors(matrix,finalvalid,controls[i:i+1],valid[i:i+1],batch['matrix'][i:i+1])[0]
            bm=torch.as_tensor(a['refit_before_transform'],device=runtime.device)[None]
            bv=torch.as_tensor(a['refit_before_valid'],device=runtime.device)[None]
            before_errors=errors(bm,bv,controls[i:i+1],valid[i:i+1],batch['matrix'][i:i+1])[0]
            success=[bool(v) and e is not None and e<=3 for v,e in zip(a['final_valid'],es)]
            main_backend+=sum(s['backend_called'] for s in statuses);diagnostic_backend+=sum(s['refit_before_backend_called'] for s in statuses)
            a.update(control_xy=controls[i].cpu().numpy(),control_valid=valid[i].cpu().numpy(),gt_transform=batch['matrix'][i].cpu().numpy(),
                original_candidate_xy=inputs['candidate_xy'][i].cpu().numpy(),original_candidate_valid=inputs['candidate_valid'][i].cpu().numpy(),
                generator_selected_weight=result['selected_weight'][i].cpu().numpy(),source_valid=inputs['source_valid'][i].cpu().numpy())
            filename='arrays/%04d.npz'%(begin+i);np.savez_compressed(root/filename,**a)
            row.update(final_transform=a['final_transform'].tolist(),final_valid=a['final_valid'].tolist(),final_error=es,final_success=success,
                localization_status=[s['localization_status'] for s in statuses],fit_status=[s['fit_status'] for s in statuses],
                failure_reason=[s['failure_reason'] if s['failure_reason'] else None if ok else 'valid_transform_error_above3' for s,ok in zip(statuses,success)],
                evaluation_status=['success' if ok else 'invalid_or_missing_control' if e is None else 'valid_transform_error_above3' for ok,e in zip(success,es)],
                stages=statuses,diagnostic_arrays=filename,arrays_sha256=sha(root/filename),
                conditional_refit_error=before_errors,conditional_refit_valid=a['refit_before_valid'].tolist(),
                conditional_refit_interpretation=local['refit_before_interpretation'],timing=timing,
                coarse_matrices_match_this_run_readonly_reference=True,historical_coarse_matrix_available=False,
                coarse_reference_source=runtime.cfg['locked_coarse_reference'])
            append(root/'pairs.jsonl',row)
        runtime.assert_frozen()
        if begin%100==0:print(json.dumps(dict(phase='frozen_localization',pairs_done=begin+len(coarse),pairs=len(runtime.data))),flush=True)
    runtime.assert_frozen();runtime.assert_sources()
    assert sha(reference_path)==runtime.cfg['locked_coarse_reference']['sha256']
    write(root/'completion.json',dict(status='complete_and_stopped',pairs=len(runtime.data),frozen_before=runtime.before,frozen_after=runtime.hashes(),
        projection_unchanged=object_digest(runtime.wrapper.projection)==runtime.projection_before,sources_unchanged=True,
        updates=0,optimizer_created=False,backward_calls=0,warmup_pairs=2,warmup_module_calls=warmup_calls,
        primary_backend_calls=main_backend,conditional_refit_backend_calls=diagnostic_backend,
        calls_including_coarse_phase_only_if_same_process=runtime.calls,opened_images=sorted(runtime.opened),denied=runtime.denied,
        historical_matrix_gap_accepted=runtime.cfg['accept_replay_matrix_reference'],coarse_reference_file_sha256=sha(reference_path),
        no_branch_selection_or_fusion=True,sealed_reads=0,other_generator_baselines=0))
    print(json.dumps(dict(status='complete_and_stopped',pairs=len(runtime.data),updates=0)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default='configs/four_branch_localization_20261203.json');parser.add_argument('--phase',choices=['coarse','evaluate'],required=True)
    parser.add_argument('--source-manifest',default='execution_source.json');args=parser.parse_args()
    source=read(args.source_manifest)
    for path,digest in source['files'].items():assert sha(path)==digest,path
    cfg=read(args.config)
    if args.phase=='evaluate' and not cfg['accept_replay_matrix_reference']:raise RuntimeError('Historical matrices missing; user decision required before formal localization evaluation')
    def forbidden(*a,**kw):raise RuntimeError('No optimizer may be created in this evaluation')
    torch.optim.Optimizer.__init__=forbidden
    out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
    runtime=None
    try:
        runtime=Runtime(cfg)
        write(out/(args.phase+'_locked_config.json'),cfg);write(out/(args.phase+'_execution_source.json'),source)
        write(out/(args.phase+'_initial_receipt.json'),dict(sources=runtime.sources,frozen_hashes=runtime.before,
            execution=runtime.formal['execution'],locator=cfg['locator'],actual_locator_steps=2000,all_weights_strict_loaded=True))
        if args.phase=='coarse':run_coarse(runtime,out)
        else:run_evaluation(runtime,out)
    except BaseException as error:
        write(out/(args.phase+'_failure.json'),dict(error=repr(error),action='stopped; no silent continuation',updates=0))
        raise


if __name__=='__main__':main()
