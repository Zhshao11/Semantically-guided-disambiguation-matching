"""One train8 K4/H1 smoke:100 main updates, separately counted probes, stop."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import default_collate

from scripts.check_four_branch_zero_update import TrainSubset,state_sha
from scripts.smoke_four_branch_100 import gradient_groups,model_state,restore_rng
from scripts.train_cardinality_4x1 import Runtime as PreparedRuntime
from scripts.evaluate_four_branch_localization import evaluation_domain
from sdgm.cardinality_control import generator_from_single_zero,load_single_zero,prepared_reference,refine_and_fit_single,sha256
from sdgm.cardinality_zero_update import (TrainOnlyAccess,single_projection_diagnostics,strict_state_load,validate_check,verify_sources)
from sdgm.coarse import StructuralRetriever,sample_support
from sdgm.context_descriptors import ContextDescriptorHead,orthogonal_projection
from sdgm.deferred_locator_adaptation import AdaptableSharedLocator
from sdgm.four_branch_entry import FrozenFourBranchMatching
from sdgm.four_branch_loss_diagnostics import query_gradient_sources
from sdgm.four_branch_semantics import optical_teacher_input
from sdgm.four_branch_smoke_audit import object_digest
from sdgm.local_refinement import LocalEvidenceRefiner
from sdgm.structure_region_routing import StructuralRegionRouter


def read(path):return json.loads(Path(path).read_text())
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def append(path,value):
    with Path(path).open('a') as file:file.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n')


class CheckRuntime(PreparedRuntime):
    """Reuse actual prepared inputs/run_batch; no training constructor invoked."""
    def inputs(self,batch,pyramid):
        self.observed_pyramid=pyramid
        return super().inputs(batch,pyramid)


from scripts.smoke_four_branch_100 import (trainables,optimizer_for,rng_state,load_model,parameter_changes,module_groups,save_pack)
from sdgm.four_branch_smoke_audit import SmokeProgress,audited_step,has_supervision,compare_states
from sdgm.cardinality_smoke_audit import validate_smoke,assert_update_clock


def setup(cfg,output,source_manifest,access,calls):
    manifest=read(source_manifest);verify_sources(manifest['files']);write(output/'execution_source.json',manifest)
    training_cfg=read(cfg['training_config']);gcfg=read(training_cfg['generator_config'])
    assert not training_cfg['training_authorized'] and not training_cfg['development_evaluation_authorized']
    assert gcfg['module']['candidate_count']==4 and gcfg['module']['hypothesis_count']==1
    assert gcfg['loss']['selection_epsilon']==.1
    source_files={v['path']:v['sha256'] for v in training_cfg['checkpoints'].values()}
    teacher=gcfg['semantics']['teacher'];source_files[teacher['weights_path']]=teacher['weights_sha256']
    source_files[training_cfg['ablation']['zero_initialization_path']]=training_cfg['ablation']['zero_initialization_sha256']
    source_files[training_cfg['ablation']['prepared_initialization_path']]=cfg['prepared_initialization_sha256']
    verified=verify_sources(source_files)  # BEFORE loading any module or image.
    write(output/'source_identity.json',dict(sha256=verified,all_required_weights_present=True,strict_load_pending=True))
    execution=training_cfg['execution'];os.environ['CUBLAS_WORKSPACE_CONFIG']=execution['CUBLAS_WORKSPACE_CONFIG']
    torch.set_num_threads(execution['cpu_threads']);torch.set_float32_matmul_precision(execution['float32_matmul_precision'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=execution['cudnn_benchmark'];torch.backends.cudnn.deterministic=execution['cudnn_deterministic']
    torch.use_deterministic_algorithms(execution['deterministic_algorithms'])
    device=torch.device(execution['device']);torch.cuda.set_device(device)
    assert str(torch.cuda.get_device_properties(device).uuid).removeprefix('GPU-')==execution['gpu_uuid'].removeprefix('GPU-')
    zero=load_single_zero(training_cfg['ablation']['zero_initialization_path'],training_cfg['ablation']['zero_initialization_sha256'])
    initial=prepared_reference(training_cfg,zero)
    parent=read(training_cfg['parent_data_config']);foundation=read(training_cfg['foundation_config'])
    pipeline=read(training_cfg['pipeline_config']);context_cfg=read(foundation['context_config']);region_cfg=read(training_cfg['region_config'])
    cp=training_cfg['checkpoints'];references={}
    structure=StructuralRetriever(parent['temperature'],image_hw=(256,256))
    references['structure']=torch.load(cp['structure']['path'],map_location='cpu',weights_only=False)['model'];strict_state_load(structure,references['structure'])
    context=ContextDescriptorHead();references['context']=torch.load(cp['context']['path'],map_location='cpu',weights_only=False)['head'];strict_state_load(context,references['context'])
    saved_legacy=torch.load(cp['legacy_refiner']['path'],map_location='cpu',weights_only=False)
    assert saved_legacy['steps']==2000 and saved_legacy['config']==foundation
    legacy=LocalEvidenceRefiner(foundation['refiner']);references['mature_legacy_eval']=saved_legacy['head'];strict_state_load(legacy,references['mature_legacy_eval'])
    unused_locator=AdaptableSharedLocator(legacy,pipeline,training_cfg['locator_mode'])
    references['locator128_256']=torch.load(cp['locator128_256']['path'],map_location='cpu',weights_only=False)['locators'][training_cfg['locator_mode']]
    strict_state_load(unused_locator,references['locator128_256'])
    router=StructuralRegionRouter(**region_cfg['module']);region_saved=torch.load(cp['region']['path'],map_location='cpu',weights_only=False)
    assert region_saved['step']==5000;references['region_generator']=region_saved['router'];strict_state_load(router,references['region_generator'])
    # Constructor uses the old wrapper contract, replaced BEFORE any forward.
    wrapper=FrozenFourBranchMatching(structure,context,unused_locator,orthogonal_projection(context_cfg['projection_seed']),
        foundation,read('configs/four_branch_affine.json'),region_router=router)
    wrapper.generator=generator_from_single_zero(gcfg,initial)
    strict_state_load(wrapper.semantics.sar_adapter,initial['model']['sar_adapter'])
    references['teacher']={'backbone.'+name:value for name,value in torch.load(teacher['weights_path'],map_location='cpu',weights_only=True).items()}
    strict_state_load(wrapper.semantics.teacher,references['teacher'])
    wrapper=wrapper.to(device);legacy=legacy.to(device).requires_grad_(False).eval();wrapper.train()
    frozen=dict(structure=structure,context=context,locator128_256=unused_locator,region_generator=router,
                teacher=wrapper.semantics.teacher,mature_legacy_eval=legacy)
    before={name:state_sha(module) for name,module in frozen.items()}
    assert before==initial['frozen_state_hashes']==zero['frozen_state_hashes']
    tensor_audit=[]
    for name,module in frozen.items():
        parameters=dict(module.named_parameters())
        assert set(module.state_dict())==set(references[name])
        for key,value in module.state_dict().items():
            reference=references[name][key]
            assert value.dtype==reference.dtype and torch.equal(value.cpu(),reference.cpu()),name+'.'+key
            tensor_audit.append(dict(module=name,name=key,kind='parameter' if key in parameters else 'buffer',shape=list(value.shape),
                numel=value.numel(),reference_sha256=object_digest(reference),loaded_sha256=object_digest(value),exact=True))
    write(output/'frozen_tensor_load_audit.json',dict(all_exact=True,tensors=tensor_audit,state_sha256=before))
    trainable_before=object_digest(model_state(wrapper));assert trainable_before==object_digest(initial['model'])
    projection_before=object_digest(wrapper.projection)
    def assert_frozen():
        for name,module in frozen.items():
            assert all(not child.training for child in module.modules()),name
            assert all(not p.requires_grad and p.grad is None for p in module.parameters()),name
            assert state_sha(module)==before[name],name
        assert object_digest(wrapper.projection)==projection_before
    assert_frozen()
    def no256(*a,**k):calls['stage256_calls']+=1;raise RuntimeError('256 stage forbidden')
    for name in ['project','refine_stage','finish','forward']:setattr(unused_locator,name,no256)
    wrapper.semantics.teacher.register_forward_hook(lambda *a:calls.__setitem__('teacher_forward',calls['teacher_forward']+1))
    legacy.register_forward_hook(lambda *a:calls.__setitem__('legacy_locator_chunk_forward',calls['legacy_locator_chunk_forward']+1))
    # Observe the unchanged A/R candidate function, never edit its returns.
    import scripts.train_cardinality_1x1 as single
    actual_candidates=single.frozen_relation_inputs;candidate_observations={}
    def observe(*a,**kw):
        value,bank=actual_candidates(*a,**kw);candidate_observations[a[6]]=(value,bank);return value,bank
    single.frozen_relation_inputs=observe
    runtime=object.__new__(CheckRuntime)
    runtime.wrapper=wrapper;runtime.device=device;runtime.cfg=training_cfg;runtime.generator_cfg=gcfg
    runtime.parent=parent;runtime.foundation=foundation;runtime.legacy_eval=legacy
    restore_rng(initial['rng'],device)
    # Select only the same8 train records; never invoke FullSplit/read_splits.
    family_root=Path(cfg['family_root']);freeze=read(family_root/'freeze_receipt.json')
    train_manifest=family_root/'native256_train.jsonl';assert sha256(train_manifest)==training_cfg['data']['train_manifest_sha256']==freeze['frozen_files'][train_manifest.name]
    reference=read(cfg['reference_eight']);assert sha256(cfg['reference_eight'])==cfg['reference_eight_sha256']
    access.allowed_images={str(Path(r[side+'_path']).resolve()) for r in reference['records'] for side in ['optical','sar']}
    data=TrainSubset(family_root,parent,cfg['sample_policy'])
    plans=[data.transform_record(i) for i in range(len(data))]
    assert dict(original_indices=data.original_indices,records=data.records,plans=plans)==reference
    assert len(data)==8
    write(output/'samples_and_transforms.json',reference);write(output/'locked_config.json',cfg)
    batches=[]
    for begin in range(0,8,2):
        cpu=default_collate([data[i] for i in [begin,begin+1]])
        batches.append({k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in cpu.items()})
    return dict(wrapper=wrapper,runtime=runtime,data=data,batches=batches,initial=initial,device=device,
                sources=source_files,source_manifest=manifest,frozen=frozen,frozen_before=before,assert_frozen=assert_frozen,
                candidate_observations=candidate_observations,reference=reference,training_cfg=training_cfg)


def forward(state,index,unsupervised=False):
    rt=state['runtime'];rt.batches=[state['batches'][index]]
    if not unsupervised:
        result=rt.run_batch()
    else:
        # Only the separate artificial probe changes loss supervision masks.
        import scripts.train_cardinality_1x1 as single
        original=single.cardinality_loss
        def masked(out,x,gt,supervised,controls,valid,config,*,semantic_fields=None,**kw):
            return original(out,x,gt,torch.zeros_like(supervised),controls,torch.zeros_like(valid),config,
                            semantic_fields=semantic_fields,trusted_correspondence=torch.zeros_like(supervised))
        single.cardinality_loss=masked
        try:result=rt.run_batch()
        finally:single.cardinality_loss=original
    meta=result[-1]
    assert meta['candidate_fingerprint']==meta['full_candidate_fingerprint']
    assert meta['candidate_fingerprint']==state['candidate_hashes'][index]
    return result


@torch.inference_mode()
def monitor(state,update,output,calls):
    wrapper=state['wrapper'];runtime=state['runtime'];wrapper.eval()
    directory=output/('monitor_%03d'%update);directory.mkdir();(directory/'arrays').mkdir()
    rows=[];controls_digest=[]
    for index,batch in enumerate(state['batches']):
        result,x,pyramid,meta=runtime.infer(batch)
        assert meta['candidate_fingerprint']==state['candidate_hashes'][index]
        controls,valid=evaluation_domain(batch,x,dict(comparison=dict(control_grid=[17,17])))
        controls_digest.append(object_digest(dict(controls=controls,valid=valid,gt=batch['matrix'],source=x['source_xy'])))
        maps=runtime.legacy_eval.project(pyramid);calls['legacy_projection_batches']+=1
        for i,sid in enumerate(batch['id']):
            local=refine_and_fit_single(runtime.legacy_eval,{k:v[i:i+1] for k,v in maps.items()},x['source_xy'][i:i+1],
                result['affine_hard'][i,0],bool(result['hard_valid'][i,0]),result['selected_valid'][i,0],x['source_valid'][i:i+1],
                batch['source_support'][i:i+1],batch['target_support'][i:i+1],runtime.foundation)
            if local['final'] is not None:calls['legacy_backend_calls']+=1
            diag=single_projection_diagnostics(result,i,batch['matrix'],controls,valid)
            final=local['final'];fv=bool(final and final['valid']);mask=valid[i]
            matrix=np.asarray(final['matrix'])[:2] if fv else np.zeros((2,3))
            c=controls[i].double();truth=c@batch['matrix'][i,:2,:2].double().T+batch['matrix'][i,:2,2].double()
            prediction=c@torch.as_tensor(matrix[:,:2],device=c.device,dtype=c.dtype).T+torch.as_tensor(matrix[:,2],device=c.device,dtype=c.dtype)
            error=float((prediction[mask]-truth[mask]).square().sum(-1).mean().sqrt()) if fv and mask.any() else None
            sv=x['source_valid'][i];accepted=result['selected_valid'][i,0];local_result=local['localized']
            fit=local['selected']['accepted'] if local['selected'] is not None else np.zeros(len(sv),bool)
            prob=result['final_prob'][i,0]
            row=dict(sample_id=sid,source_group_id=batch['family_id'][i],update=update,batch=index,
                candidate_method=meta['candidate_methods'][i],candidate_fingerprint=meta['candidate_fingerprint'],
                coarse_valid=bool(result['hard_valid'][i,0]),soft_valid=bool(result['soft_valid'][i,0]),final_valid=fv,
                coarse_success=bool(result['hard_valid'][i,0]) and diag['hard_GT_RMSE_px'] is not None and diag['hard_GT_RMSE_px']<=3.,
                final_GT_RMSE_px=error,final_success=fv and error is not None and error<=3.,
                reject_fraction=float((sv&~accepted).sum()/sv.sum().clamp_min(1)),accepted_coarse_sources=int(accepted.sum()),
                localization_completed=local_result is not None,localization_valid_sources=int(local_result['valid'].sum()) if local_result else 0,
                fit_inputs=int(fit.sum()),backend_inliers=int(local['inliers'].sum()) if local['inliers'] is not None else 0,
                failure_reason=local['failure_reason'],fit_status=final['reason'] if final else 'not_run',
                mean_max_candidate_probability=float(prob[sv,:4].amax(-1).mean()),mean_null_probability=float(prob[sv,4].mean()),
                soft_support=result['diagnostics']['soft_fit'][i][0],hard_support=result['diagnostics']['hard_fit'][i][0],**diag)
            arrays=dict(source_xy=x['source_xy'][i].cpu().numpy(),candidate_xy=x['candidate_xy'][i].cpu().numpy(),
                candidate_valid=x['candidate_valid'][i].cpu().numpy(),source_valid=sv.cpu().numpy(),
                probability=prob.cpu().numpy(),selected_valid=accepted.cpu().numpy(),selected_candidate=result['selected_candidate'][i,0].cpu().numpy(),
                coarse_transform=result['affine_hard'][i,0].cpu().numpy(),soft_transform=result['affine_soft'][i,0].cpu().numpy(),
                final_transform=matrix,gt_transform=batch['matrix'][i].cpu().numpy(),control_xy=controls[i].cpu().numpy(),control_valid=mask.cpu().numpy(),
                fit_accepted=fit,backend_inliers=local['inliers'] if local['inliers'] is not None else np.zeros(len(sv),bool))
            if local_result:arrays.update({'local_'+k:v for k,v in local_result.items()})
            row['arrays']='arrays/%04d.npz'%len(rows);np.savez_compressed(directory/row['arrays'],**arrays)
            row['arrays_sha256']=sha256(directory/row['arrays']);rows.append(row);append(directory/'pairs.jsonl',row)
    state['assert_frozen']()
    if update==0:state['monitor_domain_hashes']=controls_digest
    else:assert controls_digest==state['monitor_domain_hashes']
    write(directory/'receipt.json',dict(update=update,evaluation_mode=True,inference_mode=True,pairs=8,
        fixed_public_domain_hashes=controls_digest,coarse_valid=sum(r['coarse_valid'] for r in rows),
        final_valid=sum(r['final_valid'] for r in rows),coarse_success=sum(r['coarse_success'] for r in rows),
        final_success=sum(r['final_success'] for r in rows),success_definition='GT projection RMSE<=3 original pixels; denominator8; invalid fails'))
    wrapper.train();wrapper.zero_grad(set_to_none=True)
    return rows


def checkpoint(state,optimizer,scheduler,progress,counts,cfg):
    return copy.deepcopy(dict(model=model_state(state['wrapper']),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
        rng=rng_state(state['device']),progress=progress.state_dict(),counts=counts,config=cfg,generator_config=state['runtime'].generator_cfg,
        sources=state['sources'],frozen_state_hashes=state['frozen_before'],amp=False,scaler=None,gradient_accumulation=1,
        data_schedule=dict(samples=state['reference'],epoch=1,next_batch_index=progress.loops%4,
                           candidate_hashes=state['candidate_hashes'],candidate_policy=state['training_cfg']['candidate_policy']),
        monitor_domain_hashes=state['monitor_domain_hashes']))


def restore(state,optimizer,scheduler,packed,cfg):
    assert packed['config']==cfg and packed['sources']==state['sources']
    assert packed['generator_config']==state['runtime'].generator_cfg and packed['frozen_state_hashes']==state['frozen_before']
    schedule=packed['data_schedule']
    assert schedule['samples']==state['reference'] and schedule['epoch']==1
    assert schedule['candidate_hashes']==state['candidate_hashes'] and schedule['candidate_policy']==state['training_cfg']['candidate_policy']
    assert schedule['next_batch_index']==packed['progress']['loops']%4
    assert packed['monitor_domain_hashes']==state['monitor_domain_hashes']
    assert packed['amp'] is False and packed['scaler'] is None and packed['gradient_accumulation']==1
    load_model(state['wrapper'],packed['model']);optimizer.load_state_dict(packed['optimizer']);scheduler.load_state_dict(packed['scheduler'])
    restore_rng(packed['rng'],state['device']);state['wrapper'].zero_grad(set_to_none=True)
    assert object_digest(model_state(state['wrapper']))==object_digest(packed['model'])
    assert object_digest(optimizer.state_dict())==object_digest(packed['optimizer'])
    assert object_digest(scheduler.state_dict())==object_digest(packed['scheduler'])
    assert object_digest(rng_state(state['device']))==object_digest(packed['rng'])
    return SmokeProgress(**packed['progress'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/cardinality_4x1_smoke100_20261204.json')
    parser.add_argument('--source-manifest',required=True);args=parser.parse_args()
    cfg=read(args.config);prepared=read(cfg['training_config']);single=read(prepared['ablation']['reference_single_config'])
    optcfg=validate_smoke(cfg,prepared,single)
    output=Path(cfg['output'])
    if output.exists():raise FileExistsError('Refuse implicit rerun/overwrite; inspect existing updates before recovery')
    output.mkdir(parents=True)
    calls=dict(teacher_forward=0,legacy_locator_chunk_forward=0,legacy_projection_batches=0,legacy_backend_calls=0,stage256_calls=0)
    counts=dict(main_step_hooks=0,replay_step_hooks=0,replay_loops=0,replay_actual_updates=0,replay_skips=0,
                manual_probe_loops=0,manual_probe_updates=0,manual_probe_skips=0,amp_overflow_skips=0,other_failures=0)
    progress=SmokeProgress();state=None;optimizer=None;scheduler=None;phase=['setup'];access=TrainOnlyAccess(cfg['family_root'])
    def guard(event,arguments):
        if event=='open' and isinstance(arguments[0],(str,bytes,os.PathLike)):access.check(os.fsdecode(arguments[0]))
    sys.addaudithook(guard);started=time.perf_counter()
    try:
        state=setup(cfg,output,args.source_manifest,access,calls);wrapper=state['wrapper'];device=state['device']
        # Consume archived hashes, not a new candidate selection or schedule.
        previous=Path('artifacts/cardinality_4x1_real_zero_20261204/run')
        state['candidate_hashes']=[json.loads(line)['input_candidate_fingerprint'] for line in (previous/'batches.jsonl').read_text().splitlines()]
        assert len(state['candidate_hashes'])==4
        assert object_digest(model_state(wrapper))==object_digest(state['initial']['model'])
        state['initial']=copy.deepcopy(model_state(wrapper))
        optimizer=optimizer_for(wrapper,optcfg);scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.)
        def hook(*a):
            assert phase[0] in ['main','replay'];key=phase[0]+'_step_hooks';counts[key]+=1
        optimizer.register_step_post_hook(hook)
        assert not optimizer.state
        expected=[p for p in wrapper.parameters() if p.requires_grad]
        assert {id(p) for p in expected}=={id(p) for g in optimizer.param_groups for p in g['params']}
        names={id(p):n for n,p in wrapper.named_parameters()}
        write(output/'optimizer_manifest.json',dict(optimizer=optcfg,amp=False,gradient_accumulation=1,
            groups=[dict(parameters=[names[id(p)] for p in g['params']],**{k:v for k,v in g.items() if k!='params'}) for g in optimizer.param_groups],
            initial_optimizer_state_empty=True,initial_model_digest=object_digest(model_state(wrapper)),
            initial_parameter_source=prepared['ablation']['prepared_initialization_path'],initial_sha256=cfg['prepared_initialization_sha256']))
        # Monitor preserves initial training RNG and cannot cause an update.
        initial_rng=rng_state(device);monitor(state,0,output,calls);restore_rng(initial_rng,device)
        save_pack(output/'initial.pt',checkpoint(state,optimizer,scheduler,progress,counts,cfg))
        continuous_rows=[]
        while progress.actual_updates<100 and progress.loops<cfg['smoke']['max_main_loops']:
            phase[0]='main';wrapper.train();optimizer.zero_grad(set_to_none=True);index=progress.loops%4
            result,x,loss,detail,controls,valid,meta=forward(state,index)
            gradients={}
            def check():
                state['assert_frozen']();gradients.update(gradient_groups(wrapper))
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in trainables(wrapper))
            step=audited_step(loss,detail,trainables(wrapper),optimizer,state['runtime'].generator_cfg['loss'],progress,optcfg['gradient_clip'],check)
            if not step['skipped']:scheduler.step()
            assert_update_clock(optimizer,scheduler,progress,counts['main_step_hooks'])
            assert all(torch.isfinite(p).all() for p in trainables(wrapper));state['assert_frozen']()
            row=dict(**step,batch_index=index,**meta,loss=float(loss.detach()),
                components={k:float(detail[k].detach()) for k in ['distillation','auxiliary','initial_selection','final_selection','geometry']},
                gradient_groups=gradients,supervised_queries=detail['supervised_queries'],distillation_samples=detail['distillation_log']['samples'],
                geometry_assignments=int(detail['branch_assignment'].sum()),all_soft_invalid=int(detail['all_soft_invalid'].sum()),
                lr=optimizer.param_groups[0]['lr'],scheduler_last_epoch=scheduler.last_epoch,step_hooks=counts['main_step_hooks'],
                coarse_valid=result['hard_valid'][:,0].tolist(),soft_valid=result['soft_valid'][:,0].tolist(),
                reject_fraction=float((~result['selected_valid']&x['source_valid'][:,None]).sum()/x['source_valid'].sum().clamp_min(1)))
            append(output/'main.jsonl',row)
            if not step['skipped'] and progress.actual_updates in [51,52]:continuous_rows.append(row)
            wrapper.zero_grad(set_to_none=True)
            if not step['skipped'] and progress.actual_updates in cfg['smoke']['checkpoint_updates']:
                save_pack(output/('main_%03d.pt'%progress.actual_updates),checkpoint(state,optimizer,scheduler,progress,counts,cfg))
            if not step['skipped'] and progress.actual_updates==50:
                phase[0]='probe';counts['manual_probe_loops']+=1
                before_model=object_digest(model_state(wrapper));before_opt=object_digest(optimizer.state_dict());before_sched=object_digest(scheduler.state_dict())
                before_rng=rng_state(device);before_counts=progress.state_dict();hooks=counts['main_step_hooks']
                pr,px,pl,pd,pc,pv,pm=forward(state,progress.loops%4,unsupervised=True)
                assert not has_supervision(pd,state['runtime'].generator_cfg['loss']) and float(pl.detach())==0.
                assert all(float(pd[k].detach())==0 for k in ['distillation','auxiliary','initial_selection','final_selection','geometry'])
                probe_progress=SmokeProgress()
                probe=audited_step(pl,pd,trainables(wrapper),optimizer,state['runtime'].generator_cfg['loss'],probe_progress,optcfg['gradient_clip'])
                counts['manual_probe_skips']+=int(probe['skipped'])
                assert probe['skipped'] and counts['main_step_hooks']==hooks and progress.state_dict()==before_counts
                assert before_model==object_digest(model_state(wrapper)) and before_opt==object_digest(optimizer.state_dict())
                assert before_sched==object_digest(scheduler.state_dict())
                write(output/'unsupervised_probe.json',dict(passed=True,separate_probe_progress=probe_progress.state_dict(),
                    main_progress_unchanged=before_counts,model_before=before_model,model_after=object_digest(model_state(wrapper)),
                    optimizer_before=before_opt,optimizer_after=object_digest(optimizer.state_dict()),
                    scheduler_unchanged=True,optimizer_has_warmed_momentum=bool(optimizer.state),weight_decay=optcfg['weight_decay'],
                    optimizer_step_hook_delta=0,loss=float(pl.detach()),all_components_zero=True))
                restore_rng(before_rng,device);wrapper.zero_grad(set_to_none=True);state['assert_frozen']()
                del pr,px,pl,pd,pc,pv
            if progress.loops%10==0 or step['skipped']:
                print(json.dumps(dict(phase='main',**progress.state_dict(),loss=row['loss'],query_grad=gradients.get('queries',{}).get('norm'))),flush=True)
            del result,x,loss,detail,controls,valid
        save_pack(output/('endpoint_100.pt' if progress.actual_updates==100 else 'incomplete.pt'),checkpoint(state,optimizer,scheduler,progress,counts,cfg))
        if progress.actual_updates!=100:
            write(output/'incomplete.json',dict(status='budget_incomplete_and_stopped',progress=progress.state_dict(),counts=counts));return
        main_snapshot=checkpoint(state,optimizer,scheduler,progress,counts,cfg)
        monitor_rng=rng_state(device);monitor(state,100,output,calls);restore_rng(monitor_rng,device)
        changes=parameter_changes(wrapper,state['initial']);write(output/'parameter_changes.json',changes)
        group_changes={}
        for name,module in module_groups(wrapper).items():
            prefix='sar_adapter.' if name=='sar_adapter' else 'generator.'+name
            values=[v['l2'] for k,v in changes['parameters'].items() if k==prefix or k.startswith(prefix+'.')]
            group_changes[name]=sum(v*v for v in values)**.5
        assert changes['queries_row_delta_l2'][0]>0
        main_rows=[json.loads(line) for line in (output/'main.jsonl').read_text().splitlines()]
        for name,delta in group_changes.items():
            assert any(r['gradient_groups'].get(name,{}).get('norm',0)>0 for r in main_rows),name
            assert delta>0,name
        write(output/'module_parameter_changes.json',group_changes)
        # Restore the actual serialized50-step state; replay only updates51/52.
        saved=torch.load(output/'main_050.pt',map_location=device,weights_only=False)
        phase[0]='replay';replay_progress=restore(state,optimizer,scheduler,saved,cfg);replay_rows=[]
        for _ in range(cfg['smoke']['restore_replay_updates']):
            optimizer.zero_grad(set_to_none=True);index=replay_progress.loops%4
            rr,rx,rl,rd,rc,rv,rm=forward(state,index)
            rs=audited_step(rl,rd,trainables(wrapper),optimizer,state['runtime'].generator_cfg['loss'],replay_progress,optcfg['gradient_clip'],state['assert_frozen'])
            if not rs['skipped']:scheduler.step()
            counts['replay_loops']+=1;counts['replay_actual_updates']+=int(not rs['skipped']);counts['replay_skips']+=int(rs['skipped'])
            assert_update_clock(optimizer,scheduler,replay_progress,50+counts['replay_step_hooks'])
            row=dict(**rs,batch_index=index,**rm,loss=float(rl.detach()));append(output/'replay.jsonl',row);replay_rows.append(row)
            state['assert_frozen']();del rr,rx,rl,rd,rc,rv
        replay_checkpoint=checkpoint(state,optimizer,scheduler,replay_progress,counts,cfg)
        save_pack(output/'replay_052.pt',replay_checkpoint)
        continuous=torch.load(output/'main_052.pt',map_location=device,weights_only=False);tol=cfg['smoke']['replay_comparison']
        comparisons={k:compare_states(continuous[k],replay_checkpoint[k],tol['atol'],tol['rtol']) for k in ['model','optimizer','scheduler']}
        assert continuous['progress']==replay_checkpoint['progress'] and continuous['data_schedule']==replay_checkpoint['data_schedule']
        assert object_digest(continuous['rng'])==object_digest(replay_checkpoint['rng'])
        for a,b in zip(continuous_rows,replay_rows):
            for key in ['batch_index','sample_ids','candidate_methods','candidate_fingerprint']:assert a[key]==b[key]
            np.testing.assert_allclose(a['loss'],b['loss'],atol=tol['loss_atol'],rtol=tol['loss_rtol'])
        assert len(continuous_rows)==len(replay_rows)==2
        write(output/'restore_comparison.json',dict(passed=True,checkpoint='main_050.pt',continuous='main_052.pt',replay='replay_052.pt',
            same_subsequent_batches=True,rng_equal=True,comparisons=comparisons,tolerance=tol,bitwise_claim=False,
            main_actual_updates=100,replay_actual_updates=counts['replay_actual_updates'],note='CUDA reductions are not guaranteed bitwise deterministic'))
        restored_main=restore(state,optimizer,scheduler,main_snapshot,cfg);assert restored_main.state_dict()==progress.state_dict()
        assert_update_clock(optimizer,scheduler,progress,counts['main_step_hooks']);phase[0]='complete'
        wrapper.zero_grad(set_to_none=True);state['assert_frozen']()
        assert all(p.grad is None for p in wrapper.parameters())
        assert counts['main_step_hooks']==100 and counts['replay_step_hooks']==counts['replay_actual_updates']==2
        assert counts['manual_probe_updates']==0 and counts['manual_probe_skips']==1 and calls['stage256_calls']==0
        assert not access.denied and len(access.opened_images)==16
        verify_sources(state['sources']);verify_sources(state['source_manifest']['files'])
        save_pack(output/'final_main.pt',checkpoint(state,optimizer,scheduler,progress,counts,cfg))
        torch.cuda.synchronize(device)
        write(output/'completion.json',dict(status='complete_and_stopped_for_review',execution_commit=state['source_manifest']['execution_commit'],
            main_progress=progress.state_dict(),counts=counts,total_real_optimizer_updates=100+counts['replay_actual_updates'],
            frozen_before=state['frozen_before'],frozen_after={k:state_sha(v) for k,v in state['frozen'].items()},
            frozen_eval_no_grad=True,all_gradients_cleared=True,original_projection_unchanged=True,
            source_files_unchanged=True,calls=calls,opened_training_images=sorted(access.opened_images),denied_reads=access.denied,
            development_or_sealed_images_read=0,query_parameter_delta_l2=changes['queries_row_delta_l2'],
            seconds=time.perf_counter()-started,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
            main_endpoint_restored_after_separate_replay=True,formal_training_started=False,
            formal_initialization_requirement='fresh locked zero state, optimizer and formal schedule; never resume this smoke'))
        print(json.dumps(read(output/'completion.json')),flush=True)
    except BaseException as exc:
        counts['other_failures']+=1
        if state is not None and optimizer is not None and scheduler is not None and 'monitor_domain_hashes' in state:
            save_pack(output/'failure_state.pt',checkpoint(state,optimizer,scheduler,progress,counts,cfg))
        write(output/'failure.json',dict(status='failed_and_stopped',error=repr(exc),phase=phase[0],progress=progress.state_dict(),
            counts=counts,calls=calls,opened_training_images=sorted(access.opened_images),denied_reads=access.denied,
            no_implicit_restart=True))
        raise


if __name__=='__main__':main()
