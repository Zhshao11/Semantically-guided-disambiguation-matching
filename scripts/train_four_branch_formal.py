"""Fresh single-seed5000-update run; uniform-pool baseline; no refinement."""
import argparse
import copy
import math
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from scripts.smoke_four_branch_100 import (Runtime,model_state,load_model,optimizer_for,rng_state,restore_rng,
    write_json,append_json,trainables,gradient_groups,parameter_changes,save_pack)
from scripts.check_four_branch_zero_update import sha,state_sha
from sdgm.coarse import StructuralRetriever
from sdgm.context_descriptors import ContextDescriptorHead,orthogonal_projection
from sdgm.deferred_contracts import CandidateBank
from sdgm.deferred_geometry import coverage_domain,uniform_hypothesis_pool
from sdgm.deferred_locator_adaptation import AdaptableSharedLocator
from sdgm.four_branch_entry import FrozenFourBranchMatching
from sdgm.four_branch_evaluation import branch_gradient_norms,branch_agreement,four_branch_diagnostics
from sdgm.four_branch_formal_data import FullSplit,FullSampler,read_splits
from sdgm.four_branch_geometry import project
from sdgm.four_branch_loss_diagnostics import common_domain_diagnostics
from sdgm.four_branch_smoke_audit import SmokeProgress,audited_step,object_digest
from sdgm.local_refinement import LocalEvidenceRefiner
from sdgm.structure_region_routing import StructuralRegionRouter


class FormalRuntime(Runtime):
    def __init__(self,cfg):
        self.cfg=cfg;self.phase='setup';self.calls={};self.opened=set();self.denied=[];self.candidate_hashes={}
        self.splits,self.split_receipt=read_splits(cfg['family_root'],cfg['data'])
        allowed={split:{str(Path(row[side+'_path']).resolve()) for row in rows for side in ['optical','sar']}
                 for split,rows in self.splits.items()}
        family_root=Path(cfg['family_root']).resolve()
        self.opened.update([str((family_root/name).resolve()) for name in ['freeze_receipt.json','native256_train.jsonl','native256_val.jsonl']])
        def audit(event,args):
            if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
            path=Path(os.fsdecode(args[0])).resolve();text=str(path)
            forbidden=path.name in ['native256_test.jsonl','sample_manifest.jsonl','sample_assignments.csv','family_splits.csv','families.jsonl']
            if family_root in path.parents and path.name not in ['freeze_receipt.json','native256_train.jsonl','native256_val.jsonl']:forbidden=True
            image=path.suffix.lower() in ['.png','.jpg','.jpeg','.tif','.tiff']
            if image and text not in allowed['train'] and not (self.phase in ['development_0','development_5000'] and text in allowed['val']):forbidden=True
            if forbidden:self.denied.append(text);raise RuntimeError('Forbidden data access '+text)
            if image or family_root in path.parents:self.opened.add(text)
        sys.addaudithook(audit)
        self.parent=json.loads(Path(cfg['parent_data_config']).read_text())
        self.train=FullSplit(self.splits['train'],self.parent,'train',True)
        self.validation=FullSplit(self.splits['val'],self.parent,'val',False)
        execution=cfg['execution'];os.environ['CUBLAS_WORKSPACE_CONFIG']=execution['CUBLAS_WORKSPACE_CONFIG']
        torch.set_num_threads(execution['cpu_threads']);torch.set_float32_matmul_precision(execution['float32_matmul_precision'])
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=execution['cudnn_benchmark'];torch.backends.cudnn.deterministic=execution['cudnn_deterministic']
        torch.use_deterministic_algorithms(execution['deterministic_algorithms'])
        self.device=torch.device(execution['device']);torch.cuda.set_device(self.device)
        assert str(torch.cuda.get_device_properties(self.device).uuid).removeprefix('GPU-')==execution['gpu_uuid'].removeprefix('GPU-')
        random.seed(cfg['initialization_seed']);np.random.seed(cfg['initialization_seed']);torch.manual_seed(cfg['initialization_seed'])
        self.generator_cfg=json.loads(Path(cfg['generator_config']).read_text())
        assert self.generator_cfg['loss']['selection_epsilon']==.1
        foundation=json.loads(Path(cfg['foundation_config']).read_text())
        region=json.loads(Path(cfg['region_config']).read_text());pipeline=json.loads(Path(cfg['pipeline_config']).read_text())
        context_cfg=json.loads(Path(foundation['context_config']).read_text())
        self.sources={entry['path']:entry['sha256'] for entry in cfg['checkpoints'].values()}
        self.sources.update(self.split_receipt['manifest_sha256'])
        teacher=self.generator_cfg['semantics']['teacher'];self.sources[teacher['weights_path']]=teacher['weights_sha256']
        self.assert_sources()
        model=StructuralRetriever(self.parent['temperature'],image_hw=(256,256))
        model.load_state_dict(torch.load(cfg['checkpoints']['structure']['path'],map_location='cpu',weights_only=False)['model'])
        context=ContextDescriptorHead();context.load_state_dict(torch.load(cfg['checkpoints']['context']['path'],map_location='cpu',weights_only=False)['head'])
        legacy=LocalEvidenceRefiner(foundation['refiner']);legacy.load_state_dict(torch.load(cfg['checkpoints']['legacy_refiner']['path'],map_location='cpu',weights_only=False)['head'])
        locator=AdaptableSharedLocator(legacy,pipeline,cfg['locator_mode'])
        locator.load_state_dict(torch.load(cfg['checkpoints']['locator128_256']['path'],map_location='cpu',weights_only=False)['locators'][cfg['locator_mode']])
        router=StructuralRegionRouter(**region['module']);router.load_state_dict(torch.load(cfg['checkpoints']['region']['path'],map_location='cpu',weights_only=False)['router'])
        self.wrapper=FrozenFourBranchMatching(model,context,locator,orthogonal_projection(context_cfg['projection_seed']),foundation,self.generator_cfg,region_router=router).to(self.device)
        self.wrapper.train();self.frozen_before=self.frozen_hashes(self.wrapper)
        self.batches=[];self.elapsed={};self.timestamps={}
        def count_teacher(*args):self.count('teacher_forward')
        self.wrapper.semantics.teacher.register_forward_hook(count_teacher)
        def pre(name):
            def hook(*args):
                if self.phase.startswith(('development_','monitor_')):
                    torch.cuda.synchronize(self.device);self.timestamps[name]=time.perf_counter()
            return hook
        def post(name):
            def hook(*args):
                if self.phase.startswith(('development_','monitor_')):
                    torch.cuda.synchronize(self.device);self.elapsed[name]=time.perf_counter()-self.timestamps[name]
            return hook
        for name,module in [('semantic_provider',self.wrapper.semantics),('generator',self.wrapper.generator)]:
            module.register_forward_pre_hook(pre(name));module.register_forward_hook(post(name))
        def forbidden(*args,**kw):self.count('forbidden_refinement_or_selection');raise RuntimeError('Forbidden refinement/selection')
        import sdgm.four_branch_entry as entry
        import sdgm.matching_foundation as old
        for name in ['project','refine_stage','finish']:setattr(locator,name,forbidden)
        for owner,name in [(entry,'run_matching'),(old,'robust_affine'),(old,'diverse_hypotheses'),(old,'choose_after_refinement')]:setattr(owner,name,forbidden)
        self.baseline_cfg=pipeline
        self.numerics=json.loads(Path(cfg['evaluation']['baseline']['numerics_config']).read_text())['hypotheses']
        assert pipeline['proposal_attempts']==256 and pipeline['H_max']==4
        self.monitor_ids=self.select_monitor()
        reference=json.loads(Path(cfg['monitor']['reference_samples']).read_text())
        assert self.monitor_ids==reference['original_indices']
        assert [self.train.records[i] for i in self.monitor_ids]==reference['records']
        # Same reviewed fresh initializer, never a trained smoke state.
        zero_receipt=json.loads(Path(cfg['monitor']['reference_samples']).with_name('receipt.json').read_text())
        initial_modules={**self.frozen(self.wrapper),'new_generator':self.wrapper.generator,'new_sar_adapter':self.wrapper.semantics.sar_adapter}
        assert {name:state_sha(module) for name,module in initial_modules.items()}==zero_receipt['state_sha256_before']
        self.assert_frozen(self.wrapper,hashes=True)

    def select_monitor(self):
        groups={}
        for index,row in enumerate(self.train.records):groups.setdefault(row['family_id'],[]).append(index)
        rng=np.random.default_rng(self.cfg['monitor']['selection_seed'])
        families=rng.choice(sorted(groups),self.cfg['monitor']['families'],replace=False)
        return [int(rng.choice(groups[family])) for family in families]

    def batch(self,dataset,indices):
        batch=default_collate([dataset[i] for i in indices])
        self.batches=[{key:value.to(self.device) if isinstance(value,torch.Tensor) else value for key,value in batch.items()}]
        self.candidate_hashes={}

    def run_batch(self):return self.forward(0,self.wrapper)

    @torch.no_grad()
    def baseline(self,inputs,meta):
        bank=baseline_bank(inputs,self.batches[0]['source_support'],self.baseline_cfg,meta['sample_ids'])
        torch.cuda.synchronize(self.device);start=time.perf_counter()
        pool=uniform_hypothesis_pool(bank,self.baseline_cfg,self.numerics,self.cfg['evaluation']['baseline']['context'])
        torch.cuda.synchronize(self.device)
        info=[dict(attempts=d['attempts'],retained=d['retained'],seed=d['seed'],rejected=d['rejected'],ranked_support=d['ranked_support']) for d in pool.diagnostics]
        return pool.hypothesis_affine_coarse,pool.hypothesis_valid,info,time.perf_counter()-start


def baseline_bank(inputs,source_support,config,sample_ids):
    xy=inputs['candidate_xy'];valid=inputs['candidate_valid'] & inputs['source_valid'][...,None]
    index=((xy[...,1]-3.5)/8).round().long()*32+((xy[...,0]-3.5)/8).round().long()
    index=torch.where(valid,index,-torch.ones_like(index))
    return CandidateBank(inputs['source_xy'],inputs['source_valid'],xy,inputs['candidate_logits'],valid,index,
        (256,256),(256,256),coverage_domain(source_support,config['coverage_grid']),tuple(sample_ids)).validate()


def affine_errors(matrix,valid,controls,mask,gt):
    prediction=project(matrix.double(),controls.double());truth=project(gt[:,:2].double()[:,None],controls.double())
    distances=(prediction-truth).norm(dim=-1)
    records=[]
    for i in range(len(valid)):
        errors=[]
        for h in range(4):
            finite=bool(torch.isfinite(matrix[i,h]).all())
            errors.append(float(distances[i,h,mask[i]].square().mean().sqrt()) if bool(valid[i,h]) and finite and mask[i].any() else None)
        records.append(errors)
    return records


def finite_json(value,path='',nonfinite=None):
    """Preserve explicit nonfinite paths while making strict JSON writable."""
    if nonfinite is None:nonfinite=[]
    if isinstance(value,float) and not math.isfinite(value):
        nonfinite.append(path);return None
    if isinstance(value,dict):return {k:finite_json(v,path+'.'+k,nonfinite) for k,v in value.items()}
    if isinstance(value,list):return [finite_json(v,path+'[%d]'%i,nonfinite) for i,v in enumerate(value)]
    return value


def verified_save(path,state):
    save_pack(path,state)
    loaded=torch.load(path,map_location='cpu',weights_only=False)
    expected=object_digest(state);actual=object_digest(loaded)
    assert expected==actual,'Checkpoint serialization mismatch'
    append_json(path.parent/'checkpoint_audit.jsonl',dict(file=path.name,progress=state['progress'],
        full_state_digest=actual,file_sha256=sha(path),serialization_exact=True,
        optimizer_state_digest=object_digest(loaded['optimizer']),scheduler=loaded['scheduler'],
        sampler_state_digest=object_digest(loaded['sampler']),rng_state_digest=object_digest(loaded['rng']),
        continuation_replay_updates=0,cuda_bitwise_continuation_claim=False))


def formal_pack(runtime,optimizer,scheduler,progress,sampler,counts,coverage,eval_state,initial_digest,stream_hash):
    return copy.deepcopy(dict(model=model_state(runtime.wrapper),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
        scaler=None,amp=False,gradient_accumulation=1,rng=rng_state(runtime.device),progress=progress.state_dict(),sampler=sampler.state_dict(),
        counts=counts,coverage=coverage,evaluation_state=eval_state,initial_digest=initial_digest,stream_digest=stream_hash,
        config=runtime.cfg,generator_config=runtime.generator_cfg,sources=runtime.sources,frozen_state_hashes=runtime.frozen_before))


def coverage_report(runtime,coverage):
    rows=runtime.train.records;counts=coverage['samples'];families=coverage['families']
    return dict(presentations=int(sum(counts)),distinct_samples=int(sum(x>0 for x in counts)),total_samples=len(rows),
        distinct_families=sum(x>0 for x in families.values()),total_families=len(families),
        sample_counts={r['sample_id']:int(value) for r,value in zip(rows,counts)},family_counts=families,
        unvisited_samples=[r['sample_id'] for r,value in zip(rows,counts) if not value],
        unvisited_families=[name for name,value in families.items() if not value])


def evaluate(runtime,output,split,update,with_baseline,gradient_monitor):
    runtime.phase=('development_' if split=='val' else 'monitor_')+str(update)
    dataset=runtime.validation if split=='val' else FullSplit([runtime.train.records[i] for i in runtime.monitor_ids],runtime.parent,'train',True)
    if split!='val':dataset.set_epoch(runtime.cfg['monitor']['epoch'])
    runtime.wrapper.generator.eval();runtime.wrapper.semantics.eval()
    dest=output/'evaluation';dest.mkdir(exist_ok=True)
    name=('development' if split=='val' else 'train_monitor')
    path=dest/(name+'_%04d.jsonl'%update)
    if path.exists():raise FileExistsError('Evaluation results already exist: '+str(path))
    cached={}
    if update and with_baseline:
        cached={r['sample_id']:r for r in [json.loads(line) for line in (dest/(name+'_0000.jsonl')).read_text().splitlines()]}
    for begin in range(0,len(dataset),runtime.cfg['evaluation']['batch_size']):
        ids=list(range(begin,min(begin+runtime.cfg['evaluation']['batch_size'],len(dataset))))
        runtime.wrapper.zero_grad(set_to_none=True);runtime.batch(dataset,ids)
        torch.cuda.reset_peak_memory_stats(runtime.device)
        torch.cuda.synchronize(runtime.device);tick=time.perf_counter()
        with torch.set_grad_enabled(gradient_monitor):
            result,inputs,loss,detail,controls,valid,meta=runtime.run_batch()
            truth=project(runtime.batches[0]['matrix'][:,:2].double()[:,None],controls.double())[:,0]
            valid=valid & torch.isfinite(truth).all(-1) & (truth>=0).all(-1) & (truth<=255).all(-1)
            valid=valid & torch.isfinite(controls).all(-1) & (controls>=0).all(-1) & (controls<=255).all(-1)
            torch.cuda.synchronize(runtime.device);wall=time.perf_counter()-tick
            qgrad=branch_gradient_norms(loss,result,runtime.wrapper.generator) if gradient_monitor else None
            common=common_domain_diagnostics(result,inputs,runtime.batches[0]['matrix'],controls,valid,detail)
            pairwise=branch_agreement(result,controls,valid)
        original_errors=None;original_info=None;original_time=None;baseline_valid=None;baseline_finite=None
        if with_baseline and update==0:
            m,v,original_info,original_time=runtime.baseline(inputs,meta)
            original_errors=affine_errors(m,v,controls,valid,runtime.batches[0]['matrix'])
            baseline_valid=v.tolist();baseline_finite=torch.isfinite(m).all((-1,-2)).tolist()
        for i,sid in enumerate(meta['sample_ids']):
            domain_fingerprint=object_digest(dict(controls=controls[i],valid=valid[i],gt=runtime.batches[0]['matrix'][i],
                source_support=runtime.batches[0]['source_support'][i],target_support=runtime.batches[0]['target_support'][i]))
            if with_baseline and update:
                assert cached[sid]['candidate_fingerprint']==meta['candidate_fingerprint']
                assert cached[sid]['domain_fingerprint']==domain_fingerprint
            branches=common['rows'][i]['branches']
            for h,branch in enumerate(branches):
                branch['hard_affine_finite']=bool(torch.isfinite(result['affine_hard'][i,h]).all())
                branch['soft_affine_finite']=bool(torch.isfinite(result['affine_soft'][i,h]).all())
                sv=result['diagnostics']['source_valid'][i]
                branch['accepted_sources']=int((result['selected_valid'][i,h]&sv).sum())
                branch['source_count']=int(sv.sum())
                branch['reject_fraction']=float(((~result['selected_valid'][i,h])&sv).sum()/sv.sum().clamp_min(1))
                if not branch['hard_affine_finite']:branch['hard_gt']=None
                if not branch['soft_affine_finite']:branch['soft_gt']=None
                if not (branch['hard_affine_finite'] and branch['soft_affine_finite']):branch['soft_hard']=None
            record=dict(sample_id=sid,family_id=runtime.batches[0]['family_id'][i],candidate_method=meta['candidate_methods'][i],
                update=update,candidate_fingerprint=meta['candidate_fingerprint'],domain_fingerprint=domain_fingerprint,valid_controls=int(valid[i].sum()),
                branches=branches,winner=int(detail['winner'][i]),selection_branch_weights=detail['selection_branch_weights'][i].tolist(),
                pairwise=[{k:(value[i] if isinstance(value,list) and k!='branches' else value) for k,value in item.items()} for item in pairwise],
                query_gradients=qgrad,loss_batch=float(loss.detach()),losses_batch={key:float(detail[key].detach()) for key in ['distillation','auxiliary','initial_selection','final_selection','geometry']},
                timing=dict(batch_size=len(ids),first_batch_warmup=begin==0,semantic_provider_seconds=runtime.elapsed['semantic_provider'],
                    generator_seconds=runtime.elapsed['generator'],shared_prepare_and_loss_metric_overhead_seconds=max(0.,wall-sum(runtime.elapsed.values())),
                    new_hypothesis_seconds=runtime.elapsed['semantic_provider']+runtime.elapsed['generator'],
                    baseline_seconds=original_time,baseline_cached_at_endpoint=bool(update and with_baseline)),
                peak_total_cuda_allocated_bytes=torch.cuda.max_memory_allocated(runtime.device))
            if with_baseline:
                record['baseline_hard_rmse_px']=original_errors[i] if update==0 else cached[sid]['baseline_hard_rmse_px']
                record['baseline_info']=original_info[i] if update==0 else cached[sid]['baseline_info']
                record['baseline_valid']=baseline_valid[i] if update==0 else cached[sid]['baseline_valid']
                record['baseline_finite']=baseline_finite[i] if update==0 else cached[sid]['baseline_finite']
            nonfinite=[];record=finite_json(record,nonfinite=nonfinite);record['nonfinite_diagnostic_fields']=nonfinite
            append_json(path,record)
        if begin%100==0:print(json.dumps(dict(phase=runtime.phase,pairs_done=begin+len(ids),pairs=len(dataset))),flush=True)
        del result,inputs,loss,detail,controls,valid
    runtime.assert_frozen(runtime.wrapper,hashes=True);runtime.wrapper.train()
    return dict(path=str(path),pairs=len(dataset),sha256=sha(path))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default='configs/four_branch_formal_20261203.json')
    parser.add_argument('--resume',action='store_true');parser.add_argument('--source-manifest',default='execution_source.json');args=parser.parse_args()
    source_manifest=json.loads(Path(args.source_manifest).read_text())
    for path,digest in source_manifest['files'].items():assert sha(path)==digest,path
    cfg=json.loads(Path(args.config).read_text());t=cfg['training']
    if not cfg['training_authorized'] or t['target_actual_updates']!=5000 or t['max_loops']!=7500:raise ValueError('Only locked5000/7500 formal run')
    output=Path(cfg['output'])
    if output.exists() and not args.resume:raise FileExistsError('Fresh formal output required')
    output.mkdir(parents=True,exist_ok=args.resume)
    progress=SmokeProgress();counts=dict(main_step_hooks=0,amp_overflow_skips=0,other_failures=0,resume_events=0,probe_updates=0)
    runtime=None;optimizer=None;started=time.perf_counter();stream_hash='0'*64
    try:
        runtime=FormalRuntime(cfg);sampler=FullSampler(len(runtime.train),t['batch_size'],t['sampler_seed'])
        coverage=dict(samples=[0]*len(runtime.train),families={r['family_id']:0 for r in runtime.train.records})
        optimizer=optimizer_for(runtime.wrapper,t['optimizer'])
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=lambda actual_update:1.)
        eval_state={};initial_digest=object_digest(model_state(runtime.wrapper))
        initial=None
        if args.resume:
            saved=torch.load(output/'last.pt',map_location=runtime.device,weights_only=False)
            assert saved['config']==cfg and saved['sources']==runtime.sources
            assert saved['generator_config']==runtime.generator_cfg and saved['frozen_state_hashes']==runtime.frozen_before
            load_model(runtime.wrapper,saved['model']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
            progress=SmokeProgress(**saved['progress']);sampler.load_state_dict(saved['sampler']);counts=saved['counts'];counts['resume_events']+=1
            coverage=saved['coverage'];eval_state=saved['evaluation_state'];initial_digest=saved['initial_digest'];stream_hash=saved['stream_digest']
            restore_rng(saved['rng'],runtime.device)
            # Refuse a log tail beyond the saved state; preserve all evidence.
            for name in ['training.jsonl','schedule.jsonl']:
                path=output/name;lines=path.read_text().splitlines() if path.exists() else []
                tail=[line for line in lines if json.loads(line)['loops']>progress.loops]
                if tail:raise RuntimeError('Log tail after checkpoint: manual consistency audit required; no implicit lost-update replay')
            initial=torch.load(output/'initial.pt',map_location='cpu',weights_only=False)['model']
            append_json(output/'resume.jsonl',dict(progress=progress.state_dict(),model_digest=object_digest(model_state(runtime.wrapper)),
                optimizer_digest=object_digest(optimizer.state_dict()),scheduler=scheduler.state_dict(),sampler_digest=object_digest(sampler.state_dict()),
                exact_restored=True,cuda_bitwise_continuation_claim=False))
        else:
            assert not optimizer.state
            initial=copy.deepcopy({part:{name:value.detach().cpu().clone() for name,value in state.items()} for part,state in model_state(runtime.wrapper).items()})
            write_json(output/'execution_source.json',source_manifest)
            write_json(output/'locked_config.json',cfg);write_json(output/'split_isolation.json',runtime.split_receipt)
            write_json(output/'locked_manifests.json',runtime.splits)
            monitor_records=[runtime.train.records[i] for i in runtime.monitor_ids]
            write_json(output/'monitor_selection.json',dict(indices=runtime.monitor_ids,records=monitor_records,epoch=cfg['monitor']['epoch']))
            names=[(name,p) for name,p in runtime.wrapper.named_parameters() if p.requires_grad]
            assert {id(p) for p in optimizer.param_groups[0]['params']}=={id(p) for _,p in names}
            write_json(output/'initialization_receipt.json',dict(initial_digest=initial_digest,seed=cfg['initialization_seed'],
                smoke_checkpoint_loaded=False,source_files=runtime.sources,frozen_state_hashes=runtime.frozen_before,
                frozen_eval={name:not module.training for name,module in runtime.frozen(runtime.wrapper).items()},
                trainable=[dict(name=name,numel=p.numel(),shape=list(p.shape),source='fresh nn.Module initialization') for name,p in names],
                trainable_numel=sum(p.numel() for _,p in names),trainable_tensor_count=len(names),
                optimizer_groups=[dict(names=[name for name,_ in names],**{k:v for k,v in optimizer.param_groups[0].items() if k!='params'})],
                scheduler=scheduler.state_dict(),scaler=None,amp=False,gradient_accumulation=1,
                software=dict(torch=torch.__version__,cuda=torch.version.cuda,python=sys.version),execution=cfg['execution']))
            verified_save(output/'initial.pt',formal_pack(runtime,optimizer,scheduler,progress,sampler,counts,coverage,eval_state,initial_digest,stream_hash))
        optimizer.register_step_post_hook(lambda *a:counts.__setitem__('main_step_hooks',counts['main_step_hooks']+1))
        for split in ['train','val']:
            key=split+'_0'
            if key not in eval_state and progress.actual_updates==0:
                eval_state[key]=evaluate(runtime,output,split,0,True,split=='train')
                verified_save(output/'last.pt',formal_pack(runtime,optimizer,scheduler,progress,sampler,counts,coverage,eval_state,initial_digest,stream_hash))
        while progress.actual_updates<5000 and progress.loops<7500:
            runtime.phase='train';runtime.wrapper.train();optimizer.zero_grad(set_to_none=True)
            epoch,ids=sampler.next();runtime.train.set_epoch(epoch);runtime.batch(runtime.train,ids)
            result,inputs,loss,detail,controls,valid,meta=runtime.run_batch()
            qgrad=branch_gradient_norms(loss,result,runtime.wrapper.generator)
            def check():
                runtime.assert_frozen(runtime.wrapper)
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in trainables(runtime.wrapper))
            step=audited_step(loss,detail,trainables(runtime.wrapper),optimizer,runtime.generator_cfg['loss'],progress,t['optimizer']['gradient_clip'],check)
            if not step['skipped']:
                scheduler.step()
                assert all(torch.isfinite(p).all() for p in trainables(runtime.wrapper))
            assert progress.actual_updates==counts['main_step_hooks']==scheduler.last_epoch
            for i in ids:coverage['samples'][i]+=1;coverage['families'][runtime.train.records[i]['family_id']]+=1
            plans=[runtime.train.transform_record(i)['transform_seed'] for i in ids]
            schedule=dict(loops=progress.loops,actual_updates=progress.actual_updates,epoch=epoch,indices=ids,sample_ids=meta['sample_ids'],
                families=runtime.batches[0]['family_id'],transform_seeds=plans,candidate_methods=meta['candidate_methods'],candidate_fingerprint=meta['candidate_fingerprint'])
            stream_hash=__import__('hashlib').sha256((stream_hash+json.dumps(schedule,sort_keys=True,separators=(',',':'))).encode()).hexdigest()
            schedule['stream_digest']=stream_hash;append_json(output/'schedule.jsonl',schedule)
            logs=four_branch_diagnostics(result,detail,qgrad)
            append_json(output/'training.jsonl',dict(**step,epoch=epoch,loss=float(loss.detach()),
                components={key:float(detail[key].detach()) for key in ['distillation','auxiliary','initial_selection','final_selection','geometry']},
                gradient_groups=gradient_groups(runtime.wrapper),query_gradients=qgrad,branches=logs['branches'],
                wins=detail['win_counts'].tolist(),winner=detail['winner'].tolist(),supervised_queries=detail['supervised_queries'],
                distillation_samples=detail['distillation_log']['samples'],geometry_assignments=int(detail['branch_assignment'].sum()),
                lr=optimizer.param_groups[0]['lr'],scheduler_last_epoch=scheduler.last_epoch,step_hooks=counts['main_step_hooks'],stream_digest=stream_hash))
            runtime.assert_frozen(runtime.wrapper,hashes=progress.actual_updates%t['frozen_hash_every_updates']==0)
            if progress.loops%t['last_checkpoint_every_loops']==0 or progress.actual_updates==5000:
                verified_save(output/'last.pt',formal_pack(runtime,optimizer,scheduler,progress,sampler,counts,coverage,eval_state,initial_digest,stream_hash))
            if not step['skipped'] and progress.actual_updates%t['checkpoint_every_updates']==0:
                verified_save(output/('update_%04d.pt'%progress.actual_updates),formal_pack(runtime,optimizer,scheduler,progress,sampler,counts,coverage,eval_state,initial_digest,stream_hash))
            if not step['skipped'] and progress.actual_updates in t['monitor_updates'] and progress.actual_updates!=5000:
                key='train_'+str(progress.actual_updates)
                if key not in eval_state:eval_state[key]=evaluate(runtime,output,'train',progress.actual_updates,False,True)
            if progress.loops%50==0:
                print(json.dumps(dict(phase='train',**progress.state_dict(),epoch=epoch,loss=float(loss.detach()),
                    wins=detail['win_counts'].tolist(),distinct_samples=sum(v>0 for v in coverage['samples']))),flush=True)
            del result,inputs,loss,detail,controls,valid
        runtime.assert_frozen(runtime.wrapper,hashes=True);runtime.assert_sources()
        write_json(output/'data_coverage.json',coverage_report(runtime,coverage))
        if progress.actual_updates!=5000:
            verified_save(output/'last.pt',formal_pack(runtime,optimizer,scheduler,progress,sampler,counts,coverage,eval_state,initial_digest,stream_hash))
            write_json(output/'incomplete.json',dict(status='budget_incomplete',progress=progress.state_dict(),counts=counts,reason='7500 loop cap'))
            return
        verified_save(output/'endpoint_5000.pt',formal_pack(runtime,optimizer,scheduler,progress,sampler,counts,coverage,eval_state,initial_digest,stream_hash))
        for split in ['train','val']:
            key=split+'_5000'
            if key not in eval_state:eval_state[key]=evaluate(runtime,output,split,5000,True,split=='train')
        changes=parameter_changes(runtime.wrapper,initial);write_json(output/'parameter_changes.json',changes)
        assert all(v>0 for v in changes['queries_row_delta_l2'])
        runtime.assert_frozen(runtime.wrapper,hashes=True);runtime.assert_sources()
        for path,digest in source_manifest['files'].items():assert sha(path)==digest,path
        assert not runtime.denied and all('forbidden' not in name for name in runtime.calls)
        verified_save(output/'last.pt',formal_pack(runtime,optimizer,scheduler,progress,sampler,counts,coverage,eval_state,initial_digest,stream_hash))
        write_json(output/'completion.json',dict(status='complete',progress=progress.state_dict(),counts=counts,
            scheduler=scheduler.state_dict(),frozen_before=runtime.frozen_before,frozen_after=runtime.frozen_hashes(runtime.wrapper),
            sources_unchanged=True,eval_state=eval_state,calls=runtime.calls,denied_data_reads=runtime.denied,
            opened_data_paths=sorted(runtime.opened),validation_only_zero_endpoint=True,sealed_reads=0,
            stream_digest=stream_hash,seconds_this_invocation=time.perf_counter()-started,
            extra_optimizer_updates=0,trained_seed_count=1,full_train_split=True,early_stopping_or_selection=False))
        print(json.dumps(dict(status='complete',**progress.state_dict(),endpoint_evaluations=True)),flush=True)
    except BaseException as error:
        counts['other_failures']+=1
        if runtime is not None and optimizer is not None:
            try:verified_save(output/'failure_state.pt',formal_pack(runtime,optimizer,scheduler,progress,sampler,counts,coverage,eval_state,initial_digest,stream_hash))
            except BaseException:pass
        write_json(output/'failure.json',dict(error=repr(error),progress=progress.state_dict(),counts=counts,action='stop; no silent correction or continuation'))
        raise


if __name__=='__main__':main()
