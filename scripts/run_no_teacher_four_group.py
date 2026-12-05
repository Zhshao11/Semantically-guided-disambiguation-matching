"""Bounded two-epoch, no-teacher B0--B3 lifecycle. No test or timing action.

Uses frozen v3 role capabilities, ParentStream, original losses, common solver,
SelectionState and original scratch numerical settings. Fresh process/action.
"""
import argparse
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time
import traceback

import cv2
import numpy as np
import torch

from sdgm.no_teacher_mechanism_scratch import NoTeacherMechanismScratch
from sdgm.module_protocol import ProtocolBundle, Permissions, ParentStream, canonical, digest
from sdgm.module_data_adapter import AuthorizedPairs
from sdgm.module_lifecycle import SelectionState, AccumulationLedger, REQUIRED_RESUME
from sdgm.module_evaluation import estimate_common, evaluate_pair, summarize
from sdgm.module_method_adapter import extract_for_common_fit
from sdgm.cardinality_control import native_grid_identity
from sdgm.candidate_mechanism_checkpoints import mechanism_checkpoints
from sdgm.candidate_mechanism_diagnostics import checkpoint_correctness,review_coverage_nodes
from sdgm.eight_metric_reporting import matching_from_checkpoint, summarize_matching, registration_columns, parameter_inventory
from sdgm.four_branch_smoke_audit import object_digest
from scripts.run_k4h1_scratch import initialize, rng_state, restore_rng, safe_save


def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def append(p,x):
    with Path(p).open('a') as f:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')


def batch(samples,metas,device):
    return dict(image0=torch.from_numpy(np.stack([x['optical_unit'] for x in samples]))[:,None].to(device),
        image1=torch.from_numpy(np.stack([x['sar_aug_unit'] for x in samples]))[:,None].to(device),
        valid0=torch.from_numpy(np.stack([x['valid0'] for x in samples])).to(device),
        valid1=torch.from_numpy(np.stack([x['valid1'] for x in samples])).to(device),
        A=torch.tensor(np.stack([m['A_forward'] for m in metas]),device=device,dtype=torch.float32),
        pair_names=[m['pair_id'] for m in metas])


def sample_many(data,action,entries,device):
    items=[data.sample(action,e['pair_id'],presentation=e if action=='training' else None) for e in entries]
    return batch([x[0] for x in items],[x[1] for x in items],device),items


def snapshots(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def grads(model):
    result={}
    for name,module in model.groups().items():
        values=[p.grad for p in module.parameters() if p.grad is not None]
        if not all(torch.isfinite(g).all() for g in values):raise FloatingPointError('Nonfinite gradient '+name)
        result[name]=dict(tensors=len(values),L2=float(sum(g.detach().double().square().sum() for g in values).sqrt()) if values else 0.)
    if hasattr(model.generator,'correction'):
        result['correction']={n:None if p.grad is None else float(p.grad.norm()) for n,p in model.generator.correction.named_parameters()}
    return result


def input_summary(item):
    raw,active,out=item['raw'],item['active'],item['output']
    d=dict(raw_candidate_valid=int(raw['candidate_valid'].sum()),candidate_slots=raw['candidate_valid'].numel(),
        active_candidate_valid=int(active['candidate_valid'].sum()),hard_affines_valid=int(out['hard_valid'].sum()),
        source_queries=raw['source_valid'].numel(),selected_sources=int(out['selected_valid'].sum()),
        reject_sources=int((~out['selected_valid']).sum()),
        raw_candidate_hash=object_digest({k:raw[k] for k in ['source_xy','candidate_xy','candidate_valid']}),
        review_valid_queries=0 if item['local'] is None else item['local']['actual_candidate_queries'])
    return d


def make_model(c):
    model=NoTeacherMechanismScratch(c)
    if any(not p.requires_grad for p in model.parameters()):raise ValueError('Unexpected random frozen learned component')
    return model


def checkpoint(model,opt,scheduler,stream,ledger,selection,identity,coverage,windows,epoch_losses):
    state=rng_state()
    result=dict(model=snapshots(model),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=None,
        rng_python=state['python'],rng_numpy=state['numpy'],rng_torch_cpu=state['torch'],rng_torch_cuda=state['cuda'],
        rng_new_module=dict(initialization='fork_rng; no stochastic method-forward draws'),
        parent_stream=stream.state_dict(),filtered_presentations=stream.presentations,
        accumulation_position=ledger.accumulation_position,
        accumulated_gradients={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.grad is not None},
        supervised_microbatches_in_window=ledger.supervised_microbatches,actual_updates=ledger.actual_updates,
        natural_skipped_windows=ledger.natural_skipped_windows,microbatches_seen=ledger.microbatches_seen,
        selection=selection.state_dict(),modes={n:m.training for n,m in model.named_modules()},
        frozen_state_hashes={},identity=identity,ledger=vars(ledger).copy(),coverage=coverage,
        windows=windows,epoch_losses=epoch_losses,teacher_present=False)
    assert REQUIRED_RESUME<=set(result)
    return result


def restore(state,model,opt,scheduler,stream,ledger,selection,identity):
    if state['identity']!=identity or state['teacher_present']:raise ValueError('Resume is not the identical current no-teacher run')
    model.load_state_dict(state['model'],strict=True);opt.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
    stream.load_state_dict(state['parent_stream'])
    for k,v in state['ledger'].items():setattr(ledger,k,v)
    for k,v in state['selection'].items():setattr(selection,k,v)
    for n,m in model.named_modules():m.training=state['modes'][n]
    for n,p in model.named_parameters():p.grad=None if n not in state['accumulated_gradients'] else state['accumulated_gradients'][n].to(p.device)
    restore_rng(dict(python=state['rng_python'],numpy=state['rng_numpy'],torch=state['rng_torch_cpu'],cuda=state['rng_torch_cuda']))


@torch.inference_mode()
def validate(model,data,bundle,c,out,epoch):
    model.eval();before=object_digest(model.state_dict());rows=[];matching=[];counts={};query_count=0
    prefix=out/f'val_epoch{epoch:02d}'
    if prefix.with_suffix('.jsonl').exists():raise FileExistsError('Validation already observed; no automatic repeat')
    with gzip.open(str(prefix)+'_traces.jsonl.gz','wt') as trace_file:
        for k,r in enumerate(bundle.roles['module_val']):
            b,items=sample_many(data,'module_val',[dict(pair_id=r['pair_id'])],'cuda')
            item=model.predict_item(b);ids=native_grid_identity(item['raw'])
            meta=dict(sample_ids=b['pair_names'],source_ids=ids['source_ids'].tolist(),candidate_ids=ids['candidate_ids'].tolist())
            details={}
            packet=extract_for_common_fit(c['method_id'],item['output'],item['raw'],item['active'],item['local'],0,
                meta['source_ids'][0],meta['candidate_ids'][0],model.locator,item['maps'],item['source_support'],item['target_support'],c['foundation'],checkpoint_details=details)
            sample,m=items[0];estimate=estimate_common(packet,sample['valid0'],sample['valid1'])
            row=evaluate_pair(r['pair_id'],bundle.groups[r['pair_id']],estimate,m['A_forward'],sample['valid0'],sample['valid1'])
            trace=mechanism_checkpoints(c['method_id'],item['output'],item['raw'],item['active'],item['local'],meta,
                packet=packet,postselection=details,common_estimate=estimate,enabled=True)
            diagnostic=checkpoint_correctness(trace,m['A_forward'],registration_result=row)
            match=matching_from_checkpoint(trace,m['A_forward'])
            for name,n in diagnostic['counts'].items():counts[name]=counts.get(name,0)+n
            trace_file.write(json.dumps(dict(trace=trace,offline_diagnostic=diagnostic,matching=match),ensure_ascii=False,allow_nan=False)+'\n')
            row.update(checkpoint_model_digest=before,config_digest=canonical(c),inference_stage=packet.stage,
                matches=estimate['filtered_matches'],inliers=estimate['inliers'],failure_detail=estimate['status'])
            append(prefix.with_suffix('.jsonl'),row);rows.append(row);matching.append(match)
            query_count+=0 if item['local'] is None else item['local']['actual_candidate_queries']
            if (k+1)%44==0:print(json.dumps(dict(method=c['method_id'],phase='validation',epoch=epoch,pairs=k+1)),flush=True)
    expected={r['pair_id']:bundle.groups[r['pair_id']] for r in bundle.roles['module_val']}
    result=summarize(rows,expected,expected_groups=44)
    result.update(registration_columns(rows,expected));result['matching']=summarize_matching(matching,expected)
    result['mechanism_counts']=counts;result['review_valid_queries']=query_count
    result['Params']=parameter_inventory(model)['total'];result['FLOPs']='not_measured';result['Speed']='not_measured'
    result['candidate_pool_comparison']='own system pre-review bank; not a forced fixed-pool comparison'
    if before!=object_digest(model.state_dict()):raise RuntimeError('Validation changed parameters/buffers')
    write(str(prefix)+'.summary.json',result)
    return result


def prepare(root,bundle):
    root.mkdir(parents=True,exist_ok=False)
    baseline=None;audit=[]
    for tag in ['B0','B1','B2','B3']:
        c=read(f'artifacts/no_teacher_four_group_20261205/{tag}.json')
        initialize(c);m=make_model(c)
        common={k:v.clone() for k,v in m.common_state().items()}
        if baseline is None:baseline=common
        else:
            if set(common)!=set(baseline) or any(not torch.equal(v,baseline[k]) for k,v in common.items()):raise ValueError('Common zero tensors differ')
            if any(v.data_ptr()==baseline[k].data_ptr() for k,v in common.items()):raise ValueError('Shared parameter storage')
        p=root/tag;p.mkdir()
        write(p/'locked_config.json',c)
        safe_save(p/'initial.pt',dict(model=snapshots(m),rng=rng_state(),method=tag,source='fresh CPU random initialization only',common_digest=object_digest(common)))
        write(p/'parameters.json',parameter_inventory(m))
        audit.append(dict(method=tag,common_digest=object_digest(common),full_digest=object_digest(m.state_dict()),
            initial_sha256=digest(p/'initial.pt'),all_project_parameters_trainable=True,teacher=False,external_or_old_weights=False,
            parameter_groups={name:sum(p.numel() for p in g.parameters()) for name,g in m.groups().items()}))
    write(root/'initialization_audit.json',dict(common_tensors_equal=True,storage_independence='direct synthetic simultaneous-model check plus independent runtime processes',methods=audit))
    write(root/'data_binding.json',dict(counts=bundle.counts,files=bundle.hashes,engineering_ids=[r['pair_id'] for r in bundle.engineering]))


def engineer(model,data,bundle,c,out,root):
    initial=torch.load(out/'initial.pt',map_location='cpu',weights_only=False)
    if object_digest(model.state_dict())!=object_digest(initial['model']):raise ValueError('Random zero initialization differs')
    model.load_state_dict(initial['model']);restore_rng(initial['rng']);modes={n:m.training for n,m in model.named_modules()}
    before=object_digest(model.state_dict());checks=[]
    for i in range(0,8,2):
        entries=[dict(pair_id=r['pair_id']) for r in bundle.engineering[i:i+2]]
        b,_=sample_many(data,'engineering_zero',entries,'cuda')
        total,log,item=model.loss(b,0);total.backward();g=grads(model)
        for name in model.groups():
            if g[name]['L2']<=0:raise RuntimeError('Required zero-check gradient missing '+name)
        if hasattr(model.generator,'correction') and not any(v is not None and v>0 for v in g['correction'].values()):raise RuntimeError('Exclusive correction gradient missing')
        checks.append(dict(loss=float(total.detach()),gradients=g,supervision=log,candidates=input_summary(item)))
        model.zero_grad(set_to_none=True)
    model.load_state_dict(initial['model']);restore_rng(initial['rng'])
    for n,m in model.named_modules():m.training=modes[n]
    model.zero_grad(set_to_none=True)
    if object_digest(model.state_dict())!=before or object_digest(rng_state())!=object_digest(initial['rng']):raise RuntimeError('Engineering state/RNG restoration failed')
    write(out/'engineering_zero.json',dict(passed=True,checks=checks,optimizer_constructed=False,actual_updates=0,
        zero_parameters_buffers_gradients_RNG_restored=True,used_pair_ids=[r['pair_id'] for r in bundle.engineering]))


def train(model,data,bundle,c,out,identity,resume):
    root=out.parent
    if not all((root/t/'engineering_zero.json').exists() and read(root/t/'engineering_zero.json')['passed'] for t in ['B0','B1','B2','B3']):raise PermissionError('All four zero checks must pass')
    init=torch.load(out/'initial.pt',map_location='cpu',weights_only=False)
    if not resume and object_digest(model.state_dict())!=object_digest(init['model']):raise ValueError('Fresh initial model differs')
    opt=torch.optim.AdamW([dict(params=list(model.structure.parameters()),lr=.0003),
        dict(params=list(model.router.parameters())+list(model.locator.parameters())+list(model.generator.parameters()),lr=.001)],
        weight_decay=.0001,betas=(.9,.999),eps=1e-8,foreach=False,fused=False)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    stream=ParentStream(bundle.parent_plan['train'],{r['pair_id'] for r in bundle.roles['module_train']})
    ledger=AccumulationLedger();selection=SelectionState();coverage={r['pair_id']:0 for r in bundle.roles['module_train']}
    windows=0;epoch_losses={};since=time.perf_counter()
    if resume:
        saved=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        restore(saved,model,opt,scheduler,stream,ledger,selection,identity)
        coverage=saved['coverage'];windows=saved['windows'];epoch_losses=saved['epoch_losses']
    else:
        if (out/'training.jsonl').exists():raise FileExistsError('Existing run; explicit same-run resume only')
        model.load_state_dict(init['model']);restore_rng(init['rng']);model.zero_grad(set_to_none=True)
    try:
        while stream.epoch<2:
            model.train();epoch=stream.epoch
            while stream.position<8044:
                entries=stream.next_microbatch(4)
                if not entries:continue
                opt.zero_grad(set_to_none=True);logs=[];window_supervised=False;updates_before=ledger.actual_updates
                for j in range(0,len(entries),2):
                    chunk=entries[j:j+2];b,_=sample_many(data,'training',chunk,'cuda')
                    total,detail,item=model.loss(b,ledger.actual_updates)
                    eligible=detail['has_supervision']
                    if eligible:(total*len(chunk)/len(entries)).backward()
                    window_supervised|=eligible
                    ledger.observe(len(chunk),eligible)
                    for e in chunk:coverage[e['pair_id']]+=1
                    log=dict(presentations=chunk,loss=float(total.detach()),supervision=detail,candidates=input_summary(item))
                    logs.append(log)
                    aggregate=epoch_losses.setdefault(str(epoch+1),dict(samples=0,loss_sum=0.,terms={}))
                    aggregate['samples']+=len(chunk);aggregate['loss_sum']+=float(total.detach())*len(chunk)
                    for k,v in detail['terms'].items():aggregate['terms'][k]=aggregate['terms'].get(k,0.)+v*len(chunk)
                if ledger.accumulation_position:ledger.flush()
                ledger.actual_updates=updates_before  # Count only after optimizer.step actually completes.
                g=grads(model)
                if window_supervised:
                    for name in model.groups():
                        if g[name]['tensors']==0:raise RuntimeError('Required component has no gradient '+name)
                    norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
                    opt.step();scheduler.step();ledger.actual_updates+=1
                else:norm=None
                opt.zero_grad(set_to_none=True);windows+=1
                append(out/'training.jsonl',dict(epoch=epoch+1,window=windows,presentations=stream.presentations,
                    actual_updates=ledger.actual_updates,natural_skips=ledger.natural_skipped_windows,
                    microbatches=ledger.microbatches_seen,gradient_norm_before_clip=norm,gradients=g,logs=logs,
                    elapsed_seconds=time.perf_counter()-since,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20))
                if windows%50==0:
                    write(out/'progress.json',dict(epoch=epoch+1,windows=windows,presentations=stream.presentations,actual_updates=ledger.actual_updates,
                        natural_skips=ledger.natural_skipped_windows,elapsed_seconds=time.perf_counter()-since))
                    print(json.dumps(dict(method=c['method_id'],phase='training',epoch=epoch+1,presentations=stream.presentations,updates=ledger.actual_updates)),flush=True)
                if window_supervised and ledger.actual_updates%200==0:
                    safe_save(out/'last.pt',checkpoint(model,opt,scheduler,stream,ledger,selection,identity,coverage,windows,epoch_losses))
            rng=rng_state();result=validate(model,data,bundle,c,out,epoch+1);restore_rng(rng)
            stream.finish_epoch()
            # Selection stores model-state digest; external receipt stores actual file SHA.
            selection.observe_epoch(epoch+1,object_digest(model.state_dict()),result['SR5'],pairs=176,complete=result['complete'])
            state=checkpoint(model,opt,scheduler,stream,ledger,selection,identity,coverage,windows,epoch_losses)
            ep=out/f'epoch{epoch+1:02d}.pt';safe_save(ep,state)
            write(out/'selection.json',dict(selection.state_dict(),checkpoint_digest_scope='model_state_digest',selected_file=f"epoch{selection.best['epoch']:02d}.pt",selected_file_sha256=digest(out/f"epoch{selection.best['epoch']:02d}.pt")))
            if selection.best['epoch']==epoch+1:shutil.copy2(ep,out/'best.pt')
            safe_save(out/'last.pt',checkpoint(model,opt,scheduler,stream,ledger,selection,identity,coverage,windows,epoch_losses))
            print(json.dumps(dict(method=c['method_id'],phase='epoch_complete',epoch=epoch+1,SR5=result['SR5'],best_epoch=selection.best['epoch'])),flush=True)
        if stream.presentations!=3000 or ledger.presentations!=3000 or set(coverage.values())!={2}:raise RuntimeError('Presentation budget/coverage differs')
        shutil.copy2(out/'last.pt',out/'endpoint.pt')
        changed={}
        for name,group in model.groups().items():
            prefix=name+'.';old={k[len(prefix):]:v for k,v in init['model'].items() if k.startswith(prefix)}
            changed[name]=sum(not torch.equal(v.detach().cpu(),old[k]) for k,v in group.state_dict().items())
            if not changed[name]:raise RuntimeError('Required component never changed '+name)
        write(out/'completion.json',dict(status='complete',epochs=2,presentations=stream.presentations,
            ledger=vars(ledger),windows=windows,coverage_min=min(coverage.values()),coverage_max=max(coverage.values()),
            best=selection.best,endpoint_sha256=digest(out/'endpoint.pt'),best_sha256=digest(out/'best.pt'),
            changed_state_tensors=changed,epoch_losses=epoch_losses,training_seconds=time.perf_counter()-since,
            peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
            teacher=False,module_test_run=False,formal_speed_measurement=False,AMP_overflows=0,
            resume='CPU checkpoint roundtrip and complete saved state; no extra optimizer updates, no GPU bitwise-resume claim'))
    except BaseException as exc:
        write(out/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),stream=stream.state_dict(),ledger=vars(ledger),windows=windows))
        safe_save(out/'failure_state.pt',checkpoint(model,opt,scheduler,stream,ledger,selection,identity,coverage,windows,epoch_losses))
        raise


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--action',choices=['prepare','engineering','train'],required=True)
    p.add_argument('--method',choices=['B0','B1','B2','B3']);p.add_argument('--resume',action='store_true');a=p.parse_args()
    package=read('execution_manifest.json')
    for path,sha in package['files'].items():
        if digest(path)!=sha:raise ValueError('Execution source changed '+path)
    bundle=ProtocolBundle('artifacts/candidate_module_v3_20261204/frozen');root=Path(a.root)
    if a.action=='prepare':prepare(root,bundle);return
    c=read(f'artifacts/no_teacher_four_group_20261205/{a.method}.json');out=root/a.method
    if not c['configuration_locked'] or not c['permissions']['training'] or c['permissions']['module_test']:raise PermissionError('Invalid run authorization')
    initialize(c);device_uuid=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    if device_uuid!=package['GPU_uuid']:raise RuntimeError('GPU UUID mismatch')
    if a.action=='engineering':torch.optim.Optimizer.__init__=lambda *a,**k:(_ for _ in ()).throw(PermissionError('Engineering optimizer forbidden'))
    # No weight file loading except the freshly generated initial/current run state.
    original_load=torch.load
    def guarded_load(file,*args,**kwargs):
        if not Path(file).resolve().is_relative_to(root.resolve()):raise PermissionError('Old/external checkpoint load forbidden')
        return original_load(file,*args,**kwargs)
    torch.load=guarded_load
    data=AuthorizedPairs(bundle,c['dataset_root'],Permissions(training=True,engineering_zero=True,module_val=True,module_test=False))
    original_read=data.sample;access={};initial_files={}
    def audited(action,pair_id,**kw):
        sample,meta=original_read(action,pair_id,**kw)
        access.setdefault(action,set()).add(pair_id);return sample,meta
    data.sample=audited
    # Audit opens so non-adapter code cannot reach any other image or cache.
    allowed={str(p.resolve()) for role in ['module_train','module_val'] for r in bundle.roles[role] for p in [Path(c['dataset_root'])/r['optical_path'],Path(c['dataset_root'])/r['sar_path']]}
    import sys
    def io_guard(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0]))
            if path.suffix.lower() in ['.png','.jpg','.jpeg','.tif','.tiff'] and str(path.resolve()) not in allowed:raise PermissionError('Image outside frozen train/val')
            if any(s in str(path).lower() for s in ['dinov2','semantic_teacher_v1']) and path.suffix.lower() in ['.pt','.pth','.npy','.npz']:raise PermissionError('Teacher/cache forbidden')
    sys.addaudithook(io_guard)
    model=make_model(c).cuda()
    identity=dict(code_manifest_sha256=digest('execution_manifest.json'),config_hash=canonical(c),method=a.method,
        initial_sha256=digest(out/'initial.pt'),GPU_uuid=device_uuid,teacher=False,data_package_hash=canonical(bundle.hashes))
    try:
        if a.action=='engineering':engineer(model,data,bundle,c,out,root)
        else:train(model,data,bundle,c,out,identity,a.resume)
    finally:
        write(out/f'{a.action}_access.json',dict(unique_pairs={k:len(v) for k,v in access.items()},pair_ids={k:sorted(v) for k,v in access.items()},
            module_test=False,official_val_test=False,unused_train=False,GPU_uuid=device_uuid,
            torch=torch.__version__,numpy=np.__version__,opencv=cv2.__version__))


if __name__=='__main__':main()
