"""Authorized independent full/module scratch lifecycle under pinned OS8044 rules."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import time

import cv2
import numpy as np
import torch

from sdgm.k4h1_scratch import ScratchK4H1
from sdgm.os8044_reference.data import OSPairs,collate
from sdgm.os8044_reference.io import atomic_json,append_json,canonical_hash,digest
from sdgm.os8044_reference.metrics import summarize
from sdgm.os8044_reference.geomcore.evaluation import estimate_from_correspondences,fixed_synthetic_probes,evaluate_transform,_mask_at
from sdgm.os8044_reference.geomcore.geometry import valid_pixel_centers
from sdgm.four_branch_smoke_audit import object_digest


def read(p):return json.loads(Path(p).read_text())
def now():return time.time()


def initialize(cfg):
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_device(0)
    seed=cfg['seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def model_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items() if not k.startswith('semantics.teacher.')}


def load_state(model,state):
    expected={k for k in model.state_dict() if not k.startswith('semantics.teacher.')}
    if set(state)!=expected:raise ValueError('Project state missing/unexpected keys')
    result=model.load_state_dict(state,strict=False)
    if result.unexpected_keys or any(not k.startswith('semantics.teacher.') for k in result.missing_keys):raise ValueError('Model strict load failed')


def rng_state():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.random.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.random.set_rng_state(s['torch']);torch.cuda.set_rng_state_all(s['cuda'])


def safe_save(path,state):
    path=Path(path);tmp=path.with_suffix('.tmp');torch.save(state,tmp)
    saved=torch.load(tmp,map_location='cpu',weights_only=False)
    if object_digest(state)!=object_digest(saved):raise RuntimeError('Checkpoint roundtrip mismatch')
    os.replace(tmp,path)


def records(cfg):
    root=Path(cfg['references'])
    for p,expected in cfg['reference_hashes'].items():
        if digest(root/p)!=expected:raise ValueError('Reference SHA mismatch '+p)
    plan=read(root/'plan.json');groups=read(root/'groups.json')
    if cfg['track']=='full':return dict(train=plan['train'],val=plan['val'],test=plan['test']),groups,plan['train']
    subset=read(root/'subsets/subset_plan.json');instances=read(root/'subsets/evaluation_instances.json')['instances']
    active={}
    for role,name in [('module_train','train'),('module_val','val'),('module_test','test')]:
        rr=copy.deepcopy(subset['roles'][role])
        if name!='train':
            lookup={p['pair_id']:p for p in instances[role]}
            for p in rr:p.update(A_forward=lookup[p['pair_id']]['A_forward'],parameters=lookup[p['pair_id']]['parameters'])
        active[name]=rr
    assert [len(active[s]) for s in ['train','val','test']]==[1500,176,316]
    for a,b in [('train','val'),('train','test'),('val','test')]:
        for field in ['pair_id','optical_sha256','sar_sha256']:
            assert not {r[field] for r in active[a]}&{r[field] for r in active[b]}
        assert not {groups[r['pair_id']] for r in active[a]}&{groups[r['pair_id']] for r in active[b]}
    return active,groups,plan['train']


class ImageGuard:
    def __init__(self,cfg,active):
        self.root=Path(cfg['dataset_root']).resolve();self.phase='setup';self.opened={};self.denied=[]
        self.allowed={s:{str((self.root/r[f'{m}_path']).resolve()) for r in rr for m in ['optical','sar']} for s,rr in active.items()}
        import sys
        def guard(event,args):
            if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
            p=Path(os.fsdecode(args[0]))
            if p.suffix.lower() not in ['.png','.jpg','.jpeg','.tif','.tiff']:return
            p=str(p.resolve())
            if p not in self.allowed.get(self.phase,set()):
                self.denied.append(dict(phase=self.phase,path=p));raise RuntimeError('Image access outside active role: '+p)
            self.opened.setdefault(self.phase,set()).add(p)
        sys.addaudithook(guard)
    def summary(self):return dict(opened_unique_images={k:len(v) for k,v in self.opened.items()},denied=self.denied,phase=self.phase)


def make_data(cfg,active,role):return OSPairs(cfg['dataset_root'],active[role],cfg['data'],role,preload=role=='train')

def to_device(b):return {k:v.cuda(non_blocking=False) if isinstance(v,torch.Tensor) else v for k,v in b.items()}

def fit_prediction(source,target,score,sample,cfg):
    finite=np.isfinite(source).all(1)&np.isfinite(target).all(1)&np.isfinite(score)
    source,target,score=source[finite],target[finite],score[finite]
    if not len(source):return estimate_from_correspondences(source,target,score,cfg['evaluation'],seed=20261125,include_inlier_indices=True)
    keep=valid_pixel_centers(source,256,256)&valid_pixel_centers(target,256,256)
    keep&=_mask_at(source,sample['valid0'])&_mask_at(target,sample['valid1'])
    return estimate_from_correspondences(source[keep],target[keep],score[keep],cfg['evaluation'],seed=20261125,include_inlier_indices=True)


def tensors(sample):
    return (torch.from_numpy(sample['optical'].copy())[None,None].float().div_(255).cuda(),
            torch.from_numpy(sample['sar'].copy())[None,None].float().div_(255).cuda(),
            torch.from_numpy(sample['valid0'].copy())[None].cuda(),torch.from_numpy(sample['valid1'].copy())[None].cuda())


@torch.inference_mode()
def evaluate(model,data,groups,cfg,out,role,epoch):
    model.eval();out=Path(out)
    if out.exists():raise FileExistsError('Refuse duplicate evaluation '+str(out))
    data_records=[];coarse_records=[]
    before=object_digest(model_state(model));teacher=object_digest(model.semantics.teacher.state_dict())
    for i in range(len(data)):
        sample=data[i];im0,im1,v0,v1=tensors(sample)
        inference_success=True;reason=None;est=None;coarse=None
        try:
            prediction=model.predict_tensors(im0,im1,v0,v1,[sample['pair_id']])
            source,target,score,native=model.native_correspondences(prediction)
            est=fit_prediction(source,target,score,sample,cfg)
            if bool(prediction['coarse_valid'][0]):coarse=prediction['coarse'][0].cpu().numpy()
        except torch.cuda.OutOfMemoryError:raise
        except (FloatingPointError,ValueError,cv2.error) as exc:
            inference_success=False;reason=repr(exc);native={}
        probes,truth=fixed_synthetic_probes(sample['matrix'],grid=(16,16),optical_mask=sample['valid0'],sar_aug_mask=sample['valid1'])
        if not len(probes):raise ValueError('Common reference has zero valid evaluation probes; result incomplete')
        metric=evaluate_transform(est['matrix'] if est else None,probes,truth,thresholds=(3,5))
        row=dict(pair_id=sample['pair_id'],parent_group=groups[sample['pair_id']],module_role=role if cfg['track']=='module' else None,
            original_split=sample['pair_id'].split('/')[2],epoch=epoch,inference_success=inference_success,
            solved=metric['solved'],estimation_success=bool(est and est['success']),rmse_px=metric['rmse_px'],success=metric['success'],
            failure_stage=('inference_failure' if not inference_success else 'geometry_estimation_failure' if not est or not est['success'] else 'missing_or_invalid_evaluation_output' if not metric['solved'] else None),
            failure_reason=reason or (None if metric['solved'] else (est or {}).get('status')),
            evaluation_points=len(probes),matches=est['matches'] if est else None,inliers=est['inliers'] if est else None,
            predicted_matrix=est['matrix'] if est else None,reference_hash=canonical_hash(sample['matrix'].tolist()),
            config_hash=canonical_hash(cfg),code_hash=digest('execution_source.json'),checkpoint_hash=before,
            input_hash=hashlib.sha256(sample['optical'].tobytes()+sample['sar'].tobytes()+sample['valid0'].tobytes()+sample['valid1'].tobytes()).hexdigest(),
            checkpoint_hash_scope='project_model_state_digest; selected file SHA stored in freeze/selection',native=native)
        cm=evaluate_transform(coarse,probes,truth,thresholds=(3,5))
        crow=dict(pair_id=sample['pair_id'],parent_group=groups[sample['pair_id']],inference_success=inference_success,
            solved=cm['solved'],rmse_px=cm['rmse_px'],success=cm['success'])
        append_json(out,row);data_records.append(row);coarse_records.append(crow)
        if (i+1)%100==0 or i+1==len(data):
            print(json.dumps(dict(phase='evaluation',role=role,epoch=epoch,pairs=i+1,total=len(data))),flush=True)
    assert object_digest(model_state(model))==before and object_digest(model.semantics.teacher.state_dict())==teacher
    result=summarize(data_records,bootstrap=2000)
    result['evaluation_output_failures']=sum(r['failure_stage']=='missing_or_invalid_evaluation_output' for r in data_records)
    result['coarse']=summarize(coarse_records,bootstrap=2000)
    result['reference_definition']='native256 target pixels, fixed16x16 independent support probes, strict RMSE<3/<5; all pairs denominator'
    atomic_json(out.with_suffix('.summary.json'),result)
    return result


def checkpoint(model,optimizer,epoch,cursor,updates,best,identity,coverage):
    return dict(model=model_state(model),optimizer=optimizer.state_dict(),scheduler=dict(kind='constant'),
        rng=rng_state(),epoch=epoch,parent_permutation_cursor=cursor,actual_updates=updates,best=best,
        coverage=coverage,identity=identity,gradient_accumulation_position=0,teacher_excluded=True)


def train(cfg,out,resume=False,preflight=False):
    active,groups,parent_train=records(cfg)
    guard=ImageGuard(cfg,active);guard.phase='train'
    identity=dict(config_hash=canonical_hash(cfg),source_manifest_sha256=digest('execution_source.json'),
                  teacher_sha256=cfg['generator']['semantics']['teacher']['weights_sha256'])
    model=ScratchK4H1(cfg).cuda()
    teacher_before=object_digest(model.semantics.teacher.state_dict())
    parameter_groups={name:sum(p.numel() for p in module.parameters()) for name,module in [('structure',model.structure),('router',model.router),('locator',model.locator),('generator',model.generator),('sar_adapter',model.semantics.sar_adapter)]}
    if preflight:
        out.mkdir(parents=True,exist_ok=False)
        # Only eight explicit TRAIN records, no optimizer constructed.
        small=active['train'][:8];ds=OSPairs(cfg['dataset_root'],small,cfg['data'],'train',preload=True)
        before=object_digest(model_state(model));checks=[]
        for i in range(0,8,2):
            batch=to_device(collate([ds[(j,j)] for j in [i,i+1]]))
            loss,detail=model.loss(batch,0);loss.backward()
            grads={name:float(torch.sqrt(sum(p.grad.detach().double().square().sum() for p in module.parameters() if p.grad is not None)))
                   for name,module in [('structure',model.structure),('router',model.router),('locator',model.locator),('generator',model.generator),('sar_adapter',model.semantics.sar_adapter)]}
            assert all(np.isfinite(g) and g>0 for g in grads.values())
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            model.zero_grad(set_to_none=True)
            assert object_digest(model_state(model))==before
            checks.append(dict(loss=float(loss.detach()),gradients=grads,detail=detail))
        assert object_digest(model.semantics.teacher.state_dict())==teacher_before
        atomic_json(out/'receipt.json',dict(passed=True,optimizer_objects=0,updates=0,parameters_unchanged=True,
            checks=checks,parameter_groups=parameter_groups,access=guard.summary(),identity=identity))
        return
    if resume:
        saved=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        assert saved['identity']==identity
        load_state(model,saved['model'])
    else:
        out.mkdir(parents=True,exist_ok=False)
        atomic_json(out/'locked_config.json',cfg)
        atomic_json(out/'initialization.json',dict(identity=identity,project_random_init=True,
            project_modules=parameter_groups,initial_project_digest=object_digest(model_state(model)),
            pretrained_components=['public_frozen_DINOv2_vits14_only'],teacher_digest=teacher_before,
            inactive_not_instantiated=['context_B','legacy128_256'],teacher_training=False))
        safe_save(out/'initial.pt',dict(model=model_state(model),identity=identity,rng=rng_state(),actual_updates=0))
    # All active project modules train; teacher has no optimizer group.
    params=[dict(params=list(model.structure.parameters()),lr=.0003),
            dict(params=list(model.router.parameters())+list(model.locator.parameters())+list(model.generator.parameters())+list(model.semantics.sar_adapter.parameters()),lr=.001)]
    optimizer=torch.optim.AdamW(params,weight_decay=.0001,betas=(.9,.999),eps=1e-8,foreach=False,fused=False)
    start_epoch=0;cursor=0;updates=0;best=dict(SR5=-1.,epoch=None);coverage={r['pair_id']:0 for r in active['train']}
    if resume:
        optimizer.load_state_dict(saved['optimizer']);start_epoch=saved['epoch'];cursor=saved['parent_permutation_cursor'];updates=saved['actual_updates'];best=saved['best'];coverage=saved['coverage'];restore_rng(saved['rng']);del saved
    data=make_data(cfg,active,'train')
    by_id={r['pair_id']:i for i,r in enumerate(active['train'])}
    source_ids=[r['pair_id'] for r in parent_train]
    since=time.perf_counter()
    for epoch in range(start_epoch,cfg['epochs']):
        model.train();guard.phase='train'
        permutation=torch.randperm(8044,generator=torch.Generator().manual_seed(cfg['seed']+epoch)).tolist()
        schedule=[(by_id[source_ids[ix]],epoch*8044+pos,pos+1) for pos,ix in enumerate(permutation) if source_ids[ix] in by_id and (epoch!=start_epoch or pos>=cursor)]
        for offset in range(0,len(schedule),4):
            window=schedule[offset:offset+4]
            optimizer.zero_grad(set_to_none=True);logs=[]
            for begin in range(0,len(window),2):
                chunk=window[begin:begin+2]
                batch=to_device(collate([data[(index,token)] for index,token,_ in chunk]))
                loss,detail=model.loss(batch,updates)
                (loss*len(chunk)/len(window)).backward()
                logs.append(dict(pair_ids=batch['pair_names'],tokens=[p[1] for p in chunk],detail=detail))
            gradients={}
            for name,module in [('structure',model.structure),('router',model.router),('locator',model.locator),('generator',model.generator),('sar_adapter',model.semantics.sar_adapter)]:
                values=[p.grad for p in module.parameters() if p.grad is not None]
                if not values or not all(torch.isfinite(g).all() for g in values):raise FloatingPointError('Nonfinite/missing group gradient '+name)
                gradients[name]=float(torch.sqrt(sum(g.double().square().sum() for g in values)))
            norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
            optimizer.step();optimizer.zero_grad(set_to_none=True);updates+=1;cursor=window[-1][2]
            for index,_,_ in window:coverage[active['train'][index]['pair_id']]+=1
            append_json(out/'training.jsonl',dict(epoch=epoch,update=updates,parent_cursor=cursor,gradient_norm=float(norm),gradients=gradients,batches=logs,elapsed_seconds=time.perf_counter()-since))
            if updates%50==0:
                progress=dict(phase='training',track=cfg['track'],epoch=epoch+1,epochs=cfg['epochs'],updates=updates,target_updates=cfg['epochs']*len(active['train'])//4,
                    parent_cursor=cursor,epoch_pairs_seen=sum(1 for p in schedule[:offset+len(window)]),total_epoch_pairs=len(active['train']),seconds=time.perf_counter()-since)
                atomic_json(out/'progress.json',progress);print(json.dumps(progress),flush=True)
            if updates%200==0:safe_save(out/'last.pt',checkpoint(model,optimizer,epoch,cursor,updates,best,identity,coverage))
        assert object_digest(model.semantics.teacher.state_dict())==teacher_before
        guard.phase='val';validation=make_data(cfg,active,'val')
        result=evaluate(model,validation,groups,cfg,out/f'validation_epoch{epoch+1:02d}.jsonl','val',epoch+1)
        del validation
        improved=result['SR5']>best['SR5']
        if improved:best=dict(SR5=result['SR5'],epoch=epoch+1)
        state=checkpoint(model,optimizer,epoch+1,0,updates,best,identity,coverage)
        safe_save(out/f'epoch{epoch+1:02d}.pt',state);safe_save(out/'last.pt',state)
        if improved:safe_save(out/'best.pt',state)
        atomic_json(out/'best_selection.json',dict(**best,metric='SR@5px_strict',tie_rule='keep_earlier',checkpoint_sha256=digest(out/'best.pt')))
        atomic_json(out/'access.json',guard.summary())
        cursor=0
        print(json.dumps(dict(phase='epoch_complete',track=cfg['track'],epoch=epoch+1,updates=updates,validation=result,best=best)),flush=True)
    expected=cfg['epochs']*len(active['train'])//4
    assert updates==expected and all(n==cfg['epochs'] for n in coverage.values())
    atomic_json(out/'training_finished.json',dict(status='complete',epochs=cfg['epochs'],updates=updates,best=best,
        best_checkpoint_sha256=digest(out/'best.pt'),teacher_unchanged=True,coverage_min=min(coverage.values()),coverage_max=max(coverage.values()),
        distinct_train_pairs=len(coverage),access=guard.summary(),identity=identity))


def other_processes():
    physical=os.environ['CUDA_VISIBLE_DEVICES']
    text=subprocess.check_output(['nvidia-smi','-i',physical,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    return [int(v.strip()) for v in text.splitlines() if v.strip().isdigit() and int(v.strip())!=os.getpid()]


@torch.inference_mode()
def finalize(cfg,out,phase):
    assert (out/'training_finished.json').exists()
    active,groups,_=records(cfg);guard=ImageGuard(cfg,active)
    saved=torch.load(out/'best.pt',map_location='cpu',weights_only=False)
    assert saved['identity']['config_hash']==canonical_hash(cfg)
    model=ScratchK4H1(cfg).cuda();load_state(model,saved['model']);del saved;model.eval()
    result_dir=out/'final';result_dir.mkdir(exist_ok=True)
    if phase=='test':
        guard.phase='test';data=make_data(cfg,active,'test')
        freeze=dict(checkpoint_sha256=digest(out/'best.pt'),code_source_sha256=digest('execution_source.json'),
                    config_sha256=canonical_hash(cfg),test_pairs=len(data),training_complete=True,selection=read(out/'best_selection.json'))
        if (result_dir/'test_freeze.json').exists():raise FileExistsError('Test already admitted; no automatic repeat')
        atomic_json(result_dir/'test_freeze.json',freeze)
        result=evaluate(model,data,groups,cfg,result_dir/'test_records.jsonl','test',freeze['selection']['epoch'])
        if cfg['track']=='module':
            result['AUC_RMSE_at_10']=None;result['AUC_status']='not_requested_in_module_protocol'
        atomic_json(result_dir/'test_summary.json',result);atomic_json(result_dir/'test_access.json',guard.summary())
        print(json.dumps(result),flush=True)
        return
    spec=cfg['resources']
    if not spec['enabled']:
        atomic_json(result_dir/'timing_summary.json',dict(status='not_measured_as_configured'));return
    if other_processes():raise RuntimeError('Timing requires exclusive GPU')
    guard.phase='val'
    by={r['pair_id']:r for r in active['val']};chosen=[by[sid] for sid in spec['pair_ids']]
    ds=OSPairs(cfg['dataset_root'],chosen,cfg['data'],'val',preload=True)
    samples=[ds[i] for i in range(len(ds))]
    measured=[]
    def e2e(sample):
        inputs=tensors(sample)
        pred=model.predict_tensors(*inputs,[sample['pair_id']])
        corr=model.native_correspondences(pred)
        estimate=fit_prediction(*corr[:3],sample,cfg)
        return inputs,pred,estimate
    for round_id in range(spec['rounds']):
        if other_processes():raise RuntimeError('GPU exclusivity changed; incomplete timing')
        for sample in samples:
            for _ in range(spec['warmup_per_pair_per_round']):
                warm=e2e(sample);del warm
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            for repeat in range(spec['repeats_per_pair_per_round']):
                torch.cuda.synchronize();start=time.perf_counter()
                inputs,pred,est=e2e(sample)
                torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
                del pred,est
                event1,event2=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                event1.record();pred=model.predict_tensors(*inputs,[sample['pair_id']]);event2.record();event2.synchronize()
                row=dict(pair_id=sample['pair_id'],round=round_id,repeat=repeat,E2E_ms=elapsed,network_forward_ms=event1.elapsed_time(event2),
                    peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
                measured.append(row);append_json(result_dir/'timing_records.jsonl',row)
                del pred,inputs
            if other_processes():raise RuntimeError('GPU exclusivity changed; incomplete timing')
    summary=dict(measurements=len(measured),input_pairs=len(samples),exclusive_GPU=True,physical_GPU=os.environ['CUDA_VISIBLE_DEVICES'],
        GPU_uuid=str(torch.cuda.get_device_properties(0).uuid),CPU_exclusive=False,precision='FP32 noAMP noTF32; float64 affine',
        max_peak_allocated_MiB=max(r['peak_allocated_MiB'] for r in measured),max_peak_reserved_MiB=max(r['peak_reserved_MiB'] for r in measured),
        process_peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        network_timer_limitation='native prefit geometry includes CPU scalar synchronization/float64 solve; CUDA event is mixed native forward elapsed scope, not pure GPU operator sum')
    for key in ['E2E_ms','network_forward_ms']:
        values=[r[key] for r in measured];summary[key]=dict(median=float(np.median(values)),P90=float(np.quantile(values,.9)),mean=float(np.mean(values)))
    atomic_json(result_dir/'timing_summary.json',summary)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True)
    p.add_argument('--phase',choices=['preflight','train','test','timing'],required=True);p.add_argument('--resume',action='store_true')
    a=p.parse_args();cfg=read(a.config)
    if a.phase=='preflight':
        def forbidden_optimizer(*args,**kwargs):raise RuntimeError('Optimizer forbidden during preflight')
        torch.optim.Optimizer.__init__=forbidden_optimizer
    if not cfg.get('training_authorized') or not cfg.get('evaluation_authorized'):raise PermissionError('Explicit run authorization missing')
    for path,expected in read('execution_source.json')['files'].items():
        if digest(path)!=expected:raise ValueError('Execution source mismatch '+path)
    initialize(cfg);out=Path(cfg['output'])
    if a.phase=='preflight':train(cfg,out.with_name(out.name+'_preflight'),preflight=True)
    elif a.phase=='train':train(cfg,out,resume=a.resume)
    else:finalize(cfg,out,a.phase)


if __name__=='__main__':main()
