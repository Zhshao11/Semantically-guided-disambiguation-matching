"""Independent single-candidate/single-hypothesis5000-update joint ablation."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.train_four_branch_formal import FormalRuntime,verified_save,coverage_report
from scripts.smoke_four_branch_100 import model_state,optimizer_for,trainables,restore_rng,rng_state,write_json,append_json,gradient_groups,parameter_changes
from scripts.check_four_branch_zero_update import sha
from scripts.evaluate_four_branch_localization import evaluation_domain
from sdgm.affine_hypothesis_pool import stable_seed
from sdgm.cardinality_ablation import CardinalityAffine,top_one_inputs
from sdgm.cardinality_ablation_loss import cardinality_loss
from sdgm.cardinality_control import refine_and_fit_single
from sdgm.coarse import supervision_geometry,sample_support
from sdgm.deferred_contracts import FeatureGeometry
from sdgm.four_branch_evaluation import branch_gradient_norms
from sdgm.four_branch_formal_data import FullSplit,FullSampler
from sdgm.four_branch_geometry import control_grid,project
from sdgm.four_branch_localization import refine_one_branch,filter_and_fit
from sdgm.four_branch_smoke_audit import SmokeProgress,audited_step,object_digest
from sdgm.local_refinement import LocalEvidenceRefiner,frozen_pyramid
from sdgm.relation_foundation import frozen_relation_inputs


class Runtime(FormalRuntime):
    def __init__(self,cfg):
        parent=json.loads(Path(cfg['ablation']['parent_formal_config']).read_text())
        super().__init__(parent)
        self.foundation=json.loads(Path(cfg['foundation_config']).read_text())
        self.cfg=cfg;self.generator_cfg=json.loads(Path(cfg['generator_config']).read_text())
        zero_path=cfg['ablation']['zero_initialization_path'];assert sha(zero_path)==cfg['ablation']['zero_initialization_sha256']
        zero=self.initial_reference(cfg,parent)
        state=copy.deepcopy(zero['model']['generator'])
        state['queries']=state['queries'][:1].clone();state['fixed_preferences']=state['fixed_preferences'][:1].clone()
        self.wrapper.generator=CardinalityAffine(self.generator_cfg).to(self.device)
        self.wrapper.generator.load_state_dict(state,strict=True)
        self.wrapper.semantics.sar_adapter.load_state_dict(zero['model']['sar_adapter'],strict=True)
        self.legacy_eval=LocalEvidenceRefiner(json.loads(Path(cfg['foundation_config']).read_text())['refiner']).to(self.device)
        self.legacy_eval.load_state_dict(torch.load(cfg['checkpoints']['legacy_refiner']['path'],map_location='cpu',weights_only=False)['head'],strict=True)
        self.legacy_eval.requires_grad_(False).eval();self.frozen_before=self.frozen_hashes(self.wrapper)
        self.sources[zero_path]=cfg['ablation']['zero_initialization_sha256']
        self.wrapper.train();self.initial=copy.deepcopy(model_state(self.wrapper))
        for part in self.initial:
            for name,value in self.initial[part].items():
                target=zero['model'][part][name]
                if part=='generator' and name in ['queries','fixed_preferences']:target=target[:1]
                assert torch.equal(value.cpu(),target.cpu()),(part,name)
        restore_rng(zero['rng'],self.device);self.assert_frozen(self.wrapper,hashes=True)

    def initial_reference(self,cfg,parent):
        zero=torch.load(cfg['ablation']['zero_initialization_path'],map_location='cpu',weights_only=False)
        assert zero['progress']['actual_updates']==0 and not zero['optimizer']['state']
        assert zero['config']==parent
        return zero

    def candidate_view(self,full):
        return top_one_inputs(full)

    def frozen(self,wrapper):
        result=super().frozen(wrapper)
        if hasattr(self,'legacy_eval'):result['mature_legacy_eval']=self.legacy_eval
        return result

    def inputs(self,batch,pyramid):
        w=self.wrapper
        a,_=frozen_relation_inputs(w.model,w.context,pyramid,w.projection,batch['source_support'],batch['target_support'],'A',batch['id'],{},w.region_router)
        r,_=frozen_relation_inputs(w.model,w.context,pyramid,w.projection,batch['source_support'],batch['target_support'],'R',batch['id'],{},w.region_router)
        p=self.cfg['candidate_policy']
        choose=torch.tensor([stable_seed(p['choice_seed'],sid,dict(namespace='generator_choice',**p['context']))/2**64<p['A_probability'] for sid in batch['id']],device=self.device)
        full={k:v for k,v in a.items() if k not in ['sample_ids','sampling_context']}
        for key in ['candidate_xy','candidate_logits','candidate_features','candidate_valid']:
            full[key]=torch.where(choose.reshape(len(choose),*([1]*(a[key].ndim-1))),a[key],r[key])
        keys=['source_xy','candidate_xy','candidate_logits','source_valid','candidate_valid']
        full_fp=object_digest({k:full[k] for k in keys});one,ids=self.candidate_view(full)
        meta=dict(sample_ids=batch['id'],candidate_methods=['A' if v else 'R' for v in choose.tolist()],full_candidate_fingerprint=full_fp,
            candidate_fingerprint=object_digest({k:one[k] for k in keys}),original_top1_indices=None if ids is None else ids.tolist())
        return one,meta

    def run_batch(self):
        b=self.batches[0];w=self.wrapper
        with torch.no_grad():
            pyramid=frozen_pyramid(w.model,b['optical'],b['sar']);x,meta=self.inputs(b,pyramid)
            supervised=supervision_geometry(b['matrix'],w.model.source_pixel_xy,w.model.target_pixel_xy,self.parent['positive_radius_px'],image_hw=(256,256),source_support=b['source_support'],target_support=b['target_support'])['supervised']
            controls=control_grid((256,256),x['source_xy'],self.generator_cfg['module']['control_grid'])
            truth=project(b['matrix'][:,:2][:,None],controls)[:,0]
            valid=sample_support(b['source_support'],controls,(256,256)) & sample_support(b['target_support'],truth,(256,256))
        fields=w.semantics(b['optical'],pyramid['sar8'],b['source_support'],b['target_support'],FeatureGeometry((256,256),(32,32),(8.,8.),(3.5,3.5)))
        result=w.generator(**x,semantic_fields=fields)
        loss,detail=cardinality_loss(result,x,b['matrix'],supervised,controls,valid,self.generator_cfg['loss'],semantic_fields=fields)
        return result,x,loss,detail,controls,valid,meta

    @torch.inference_mode()
    def infer(self,batch):
        w=self.wrapper;p=frozen_pyramid(w.model,batch['optical'],batch['sar']);x,meta=self.inputs(batch,p)
        fields=w.semantics(batch['optical'],p['sar8'],batch['source_support'],batch['target_support'],FeatureGeometry((256,256),(32,32),(8.,8.),(3.5,3.5)))
        return w.generator(**x,semantic_fields=fields),x,p,meta


def single_errors(matrices,valid,controls,mask,gt):
    predicted=project(matrices.double(),controls.double());truth=project(gt[:,:2].double()[:,None],controls.double())
    distances=(predicted-truth).norm(dim=-1)
    return [float(distances[i,0,mask[i]].square().mean().sqrt()) if bool(valid[i,0]) and bool(mask[i].any()) and torch.isfinite(matrices[i,0]).all() else None for i in range(len(matrices))]


@torch.inference_mode()
def evaluate(runtime,out,split,update,fine=False):
    runtime.phase=('development_' if split=='val' else 'monitor_')+str(update)
    data=runtime.validation if split=='val' else FullSplit([runtime.train.records[i] for i in runtime.monitor_ids],runtime.parent,'train',True)
    if split!='val':data.set_epoch(runtime.cfg['monitor']['epoch'])
    name='development' if split=='val' else 'train_monitor';directory=out/'evaluation';directory.mkdir(exist_ok=True)
    path=directory/(name+'_%04d.jsonl'%update);assert not path.exists()
    if fine:(directory/'arrays').mkdir(exist_ok=True)
    runtime.wrapper.eval()
    archive=None
    if split=='val':archive={r['sample_id']:r for r in [json.loads(x) for x in Path('artifacts/four_branch_formal_20261203/run/evaluation/development_5000.jsonl').read_text().splitlines()]}
    for begin in range(0,len(data),2):
        runtime.batch(data,list(range(begin,min(begin+2,len(data)))));batch=runtime.batches[0]
        torch.cuda.synchronize(runtime.device);torch.cuda.reset_peak_memory_stats(runtime.device);start=time.perf_counter()
        result,x,pyramid,meta=runtime.infer(batch)
        torch.cuda.synchronize(runtime.device);coarse_seconds=time.perf_counter()-start
        project_start=time.perf_counter()
        maps=runtime.legacy_eval.project(pyramid) if fine else None
        torch.cuda.synchronize(runtime.device);projection_seconds=time.perf_counter()-project_start if fine else 0.
        records=[]
        for i,sid in enumerate(batch['id']):
            coarse=result['affine_hard'][i,0].cpu().numpy();cv=bool(result['hard_valid'][i,0]);localized=None;final=None;selected=None;inliers=None;fine_seconds=0.
            if fine and cv:
                start_fine=time.perf_counter()
                refined=refine_and_fit_single(runtime.legacy_eval,{k:v[i:i+1] for k,v in maps.items()},
                    x['source_xy'][i:i+1],result['affine_hard'][i,0],cv,result['selected_valid'][i,0],
                    x['source_valid'][i:i+1],batch['source_support'][i:i+1],batch['target_support'][i:i+1],runtime.foundation)
                localized,selected,final,inliers=[refined[k] for k in ['localized','selected','final','inliers']]
                torch.cuda.synchronize(runtime.device);fine_seconds=time.perf_counter()-start_fine
            records.append(dict(sample_id=sid,source_group_id=batch['family_id'][i],update=update,coarse_transform=coarse.tolist(),coarse_valid=cv,
                single_candidate=x['candidate_xy'].shape[2]==1,single_hypothesis=True,candidate_method=meta['candidate_methods'][i],full_candidate_fingerprint=meta['full_candidate_fingerprint'],candidate_fingerprint=meta['candidate_fingerprint'],original_top1_indices=None if meta['original_top1_indices'] is None else meta['original_top1_indices'][i],
                reject_fraction=float((~result['selected_valid'][i,0]&x['source_valid'][i]).sum()/x['source_valid'][i].sum().clamp_min(1)),
                selected_sources=int(result['selected_valid'][i,0].sum()),soft_valid=bool(result['soft_valid'][i,0]),
                final_transform=np.asarray(final['matrix'])[:2].tolist() if final and final['valid'] else np.zeros((2,3)).tolist(),
                final_valid=bool(final and final['valid']),localization_completed=localized is not None,
                fit_status=final['reason'] if final else 'coarse_invalid_or_not_requested',backend_diagnostics=final,
                timing=dict(coarse_batch_seconds=coarse_seconds,local_projection_batch_seconds=projection_seconds,batch_size=len(batch['id']),local_and_fit_seconds=fine_seconds,full_inference_seconds_per_pair_amortized=(coarse_seconds+projection_seconds)/len(batch['id'])+fine_seconds)))
            if fine:
                arrays=dict(source_xy=x['source_xy'][i].cpu().numpy(),candidate_xy=x['candidate_xy'][i].cpu().numpy(),candidate_valid=x['candidate_valid'][i].cpu().numpy(),selected_valid=result['selected_valid'][i,0].cpu().numpy(),coarse_transform=coarse)
                if x['candidate_xy'].shape[2]==4:
                    arrays.update(source_ids=np.asarray(meta['source_ids'][i]),candidate_ids=np.asarray(meta['candidate_ids'][i]),
                                  selected_candidate=result['selected_candidate'][i,0].cpu().numpy())
                if localized:
                    arrays.update({'local_'+k:v for k,v in localized.items()});arrays['fit_accepted']=selected['accepted'];arrays['backend_inliers']=inliers
                filename='arrays/'+name+'_%04d.npz'%(begin+i);np.savez_compressed(directory/filename,**arrays)
                records[-1]['diagnostic_arrays']=filename;records[-1]['arrays_sha256']=sha(directory/filename)
        # GT and controls are used only here, after all inference/selection/fits.
        controls,mask=evaluation_domain(batch,x,dict(comparison=dict(control_grid=[17,17])))
        es=single_errors(result['affine_hard'],result['hard_valid'],controls,mask,batch['matrix'])
        soft=single_errors(result['affine_soft'],result['soft_valid'],controls,mask,batch['matrix'])
        fm=torch.tensor([r['final_transform'] for r in records],device=runtime.device,dtype=torch.float64)[:,None]
        fv=torch.tensor([r['final_valid'] for r in records],device=runtime.device)[:,None]
        fes=single_errors(fm,fv,controls,mask,batch['matrix']) if fine else [None]*len(records)
        for i,row in enumerate(records):
            domain=object_digest(dict(controls=controls[i],valid=mask[i],gt=batch['matrix'][i],source_support=batch['source_support'][i],target_support=batch['target_support'][i]))
            if archive:
                assert row['full_candidate_fingerprint']==archive[row['sample_id']]['candidate_fingerprint']
                assert domain==archive[row['sample_id']]['domain_fingerprint']
            row.update(coarse_error=es[i],coarse_success=row['coarse_valid'] and es[i] is not None and es[i]<=3.,soft_error=soft[i],
                final_error=fes[i],final_success=row['final_valid'] and fes[i] is not None and fes[i]<=3.,domain_fingerprint=domain,
                valid_controls=int(mask[i].sum()),peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(runtime.device))
            append_json(path,row)
        runtime.assert_frozen(runtime.wrapper,hashes=True)
        if begin%100==0:print(json.dumps(dict(phase=runtime.phase,pairs_done=begin+len(records),pairs=len(data))),flush=True)
    runtime.wrapper.train();return dict(path=str(path),pairs=len(data),sha256=sha(path),fine=fine)


def pack(runtime,optimizer,scheduler,progress,sampler,counts,coverage,eval_state):
    return copy.deepcopy(dict(model=model_state(runtime.wrapper),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),rng=rng_state(runtime.device),progress=progress.state_dict(),sampler=sampler.state_dict(),counts=counts,coverage=coverage,evaluation_state=eval_state,config=runtime.cfg,generator_config=runtime.generator_cfg,sources=runtime.sources,frozen_state_hashes=runtime.frozen_before,amp=False,scaler=None,gradient_accumulation=1))


def run_training(cfg,source,*,runtime_type=Runtime):
    if not cfg.get('training_authorized',False):
        raise PermissionError('Training is not authorized in this configuration; preparation only')
    if 'development_evaluation_authorized' in cfg and not cfg['development_evaluation_authorized']:
        raise PermissionError('This runner includes zero/endpoint development evaluation; that authorization is also required')
    for path,value in source['files'].items():assert sha(path)==value,path
    assert cfg['training']['target_actual_updates']==5000 and cfg['training']['max_loops']==7500
    out=Path(cfg['output']);assert not out.exists();out.mkdir(parents=True)
    runtime=None;optimizer=None;progress=SmokeProgress();counts=dict(main_step_hooks=0,amp_overflow_skips=0,other_failures=0,replay_updates=0,probe_updates=0)
    start=time.perf_counter()
    try:
        runtime=runtime_type(cfg);sampler=FullSampler(len(runtime.train),2,cfg['training']['sampler_seed'])
        optimizer=optimizer_for(runtime.wrapper,cfg['training']['optimizer']);scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:1.)
        optimizer.register_step_post_hook(lambda *a:counts.__setitem__('main_step_hooks',counts['main_step_hooks']+1))
        coverage=dict(samples=[0]*len(runtime.train),families={r['family_id']:0 for r in runtime.train.records});eval_state={}
        write_json(out/'execution_source.json',source);write_json(out/'locked_config.json',cfg);write_json(out/'split_isolation.json',runtime.split_receipt)
        write_json(out/'initialization_receipt.json',dict(zero_reference=cfg['ablation'],trainable=[dict(name=n,shape=list(p.shape),numel=p.numel()) for n,p in runtime.wrapper.named_parameters() if p.requires_grad],all_shared_initial_values_equal_formal_zero=True,optimizer_empty=not optimizer.state,initial_digest=object_digest(model_state(runtime.wrapper)),frozen_hashes=runtime.frozen_before))
        verified_save(out/'initial.pt',pack(runtime,optimizer,scheduler,progress,sampler,counts,coverage,eval_state))
        for split in ['train','val']:eval_state[split+'_0']=evaluate(runtime,out,split,0)
        while progress.actual_updates<5000 and progress.loops<7500:
            runtime.phase='train';runtime.wrapper.train();optimizer.zero_grad(set_to_none=True)
            epoch,ids=sampler.next();runtime.train.set_epoch(epoch);runtime.batch(runtime.train,ids)
            result,x,loss,detail,controls,valid,meta=runtime.run_batch()
            query=branch_gradient_norms(loss,result,runtime.wrapper.generator)
            def check():
                runtime.assert_frozen(runtime.wrapper)
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in trainables(runtime.wrapper))
            step=audited_step(loss,detail,trainables(runtime.wrapper),optimizer,runtime.generator_cfg['loss'],progress,1.,check)
            if not step['skipped']:scheduler.step()
            assert progress.actual_updates==counts['main_step_hooks']==scheduler.last_epoch
            assert all(torch.isfinite(p).all() for p in trainables(runtime.wrapper))
            for i in ids:coverage['samples'][i]+=1;coverage['families'][runtime.train.records[i]['family_id']]+=1
            identity_meta={key:meta[key] for key in ['source_ids','candidate_ids'] if key in meta}
            append_json(out/'schedule.jsonl',dict(loops=progress.loops,actual_updates=progress.actual_updates,epoch=epoch,indices=ids,sample_ids=meta['sample_ids'],candidate_methods=meta['candidate_methods'],candidate_fingerprint=meta['candidate_fingerprint'],full_candidate_fingerprint=meta['full_candidate_fingerprint'],original_top1_indices=meta['original_top1_indices'],**identity_meta))
            append_json(out/'training.jsonl',dict(**step,loss=float(loss.detach()),components={k:float(detail[k].detach()) for k in ['distillation','auxiliary','initial_selection','final_selection','geometry']},query_gradients=query,gradient_groups=gradient_groups(runtime.wrapper),supervised_queries=detail['supervised_queries'],distillation_samples=detail['distillation_log']['samples'],geometry_assignments=int(detail['branch_assignment'].sum()),all_soft_invalid=int(detail['all_soft_invalid'].sum()),reject_fraction=float((~result['selected_valid']&x['source_valid'][:,None]).float().sum()/x['source_valid'].sum().clamp_min(1)),lr=optimizer.param_groups[0]['lr'],scheduler_last_epoch=scheduler.last_epoch,step_hooks=counts['main_step_hooks']))
            runtime.assert_frozen(runtime.wrapper,hashes=progress.actual_updates%100==0)
            if progress.loops%100==0 or progress.actual_updates==5000:verified_save(out/'last.pt',pack(runtime,optimizer,scheduler,progress,sampler,counts,coverage,eval_state))
            if not step['skipped'] and progress.actual_updates%500==0:verified_save(out/('update_%04d.pt'%progress.actual_updates),pack(runtime,optimizer,scheduler,progress,sampler,counts,coverage,eval_state))
            if not step['skipped'] and progress.actual_updates in [1000,2500]:eval_state['train_'+str(progress.actual_updates)]=evaluate(runtime,out,'train',progress.actual_updates)
            if progress.loops%100==0:print(json.dumps(dict(phase='train',**progress.state_dict(),loss=float(loss.detach()),epoch=epoch)),flush=True)
        write_json(out/'data_coverage.json',coverage_report(runtime,coverage));runtime.assert_frozen(runtime.wrapper,hashes=True)
        verified_save(out/'endpoint_5000.pt' if progress.actual_updates==5000 else out/'incomplete.pt',pack(runtime,optimizer,scheduler,progress,sampler,counts,coverage,eval_state))
        if progress.actual_updates!=5000:
            write_json(out/'incomplete.json',dict(status='budget_incomplete',progress=progress.state_dict()));return
        for split in ['train','val']:eval_state[split+'_5000']=evaluate(runtime,out,split,5000,True)
        changes=parameter_changes(runtime.wrapper,runtime.initial);assert changes['queries_row_delta_l2'][0]>0
        write_json(out/'parameter_changes.json',changes);runtime.assert_frozen(runtime.wrapper,hashes=True);runtime.assert_sources()
        for path,value in source['files'].items():assert sha(path)==value,path
        verified_save(out/'last.pt',pack(runtime,optimizer,scheduler,progress,sampler,counts,coverage,eval_state))
        write_json(out/'completion.json',dict(status='complete_and_stopped',progress=progress.state_dict(),counts=counts,scheduler=scheduler.state_dict(),frozen_before=runtime.frozen_before,frozen_after=runtime.frozen_hashes(runtime.wrapper),sources_unchanged=True,evaluation=eval_state,opened_data_paths=sorted(runtime.opened),denied=runtime.denied,sealed_reads=0,query_delta_l2=changes['queries_row_delta_l2'],seconds=time.perf_counter()-start,joint_ablation=cfg['ablation']['joint_ablation_only'],independent_training=True,no_trained_state_reused=True))
        print(json.dumps(dict(status='complete_and_stopped',**progress.state_dict())),flush=True)
    except BaseException as e:
        counts['other_failures']+=1
        if runtime is not None and optimizer is not None:
            try:verified_save(out/'failure_state.pt',pack(runtime,optimizer,scheduler,progress,sampler,counts,coverage,eval_state))
            except BaseException:pass
        write_json(out/'failure.json',dict(error=repr(e),progress=progress.state_dict(),counts=counts,action='stop, no silent continuation'))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='configs/cardinality_1x1_20261203.json');p.add_argument('--source-manifest',default='execution_source.json');args=p.parse_args()
    run_training(json.loads(Path(args.config).read_text()),json.loads(Path(args.source_manifest).read_text()))


if __name__=='__main__':main()
