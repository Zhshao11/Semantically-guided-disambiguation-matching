"""Authorized full-state continuation of the SAME no-teacher run, epochs3/4.

Fresh output package; immutable source endpoint/history. No test/timing action.
Original model/loss/validation functions are imported unchanged.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
import cv2

from scripts.run_no_teacher_four_group import (
    read,write,append,sample_many,snapshots,grads,input_summary,make_model,
    checkpoint,restore,validate,
)
from scripts.run_k4h1_scratch import initialize,rng_state,restore_rng,safe_save
from sdgm.four_branch_smoke_audit import object_digest
from sdgm.module_protocol import ProtocolBundle,Permissions,ParentStream,canonical,digest
from sdgm.module_data_adapter import AuthorizedPairs
from sdgm.module_lifecycle import AccumulationLedger,REQUIRED_RESUME
from sdgm.continued_module_lifecycle import FourEpochSelection,extend_parent_stream
from sdgm.continued_mechanism_rates import mechanism_rates


def optimizer_and_scheduler(model,c):
    t=c['training_contract']
    opt=torch.optim.AdamW([dict(params=list(model.structure.parameters()),lr=t['lr_structure']),
        dict(params=list(model.router.parameters())+list(model.locator.parameters())+list(model.generator.parameters()),lr=t['lr_others'])],
        weight_decay=t['weight_decay'],betas=tuple(t['betas']),eps=t['eps'],foreach=False,fused=False)
    return opt,torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)


def restore_complete(state,model,opt,scheduler,stream,ledger,selection,identity):
    if REQUIRED_RESUME-set(state) or state['scaler'] is not None:
        raise ValueError('Missing full state or unexpected AMP scaler (original AMP disabled)')
    restore(state,model,opt,scheduler,stream,ledger,selection,identity)
    actual=dict(model=object_digest(model.state_dict()),optimizer=object_digest(opt.state_dict()),
        scheduler=object_digest(scheduler.state_dict()),rng=object_digest(rng_state()),
        gradients=object_digest({n:p.grad for n,p in model.named_parameters() if p.grad is not None}),
        modes={n:m.training for n,m in model.named_modules()})
    expected=dict(model=object_digest(state['model']),optimizer=object_digest(state['optimizer']),
        scheduler=object_digest(state['scheduler']),
        rng=object_digest(dict(python=state['rng_python'],numpy=state['rng_numpy'],torch=state['rng_torch_cpu'],cuda=state['rng_torch_cuda'])),
        gradients=object_digest(state['accumulated_gradients']),modes=state['modes'])
    if actual!=expected or vars(ledger)!=state['ledger'] or stream.state_dict()!=state['parent_stream']:
        raise RuntimeError('Full-state restoration mismatch')
    return dict(passed=True,restored_digests=actual,scaler=None,AMP=False,
        optimizer_steps=sorted({int(v['step'].item()) for v in opt.state_dict()['state'].values()}),
        scheduler_last_epoch=scheduler.last_epoch,learning_rates=[g['lr'] for g in opt.param_groups],
        parent_stream=stream.state_dict(),ledger=vars(ledger).copy(),GPU_bitwise_resume_claim=False)


def run(c,contract,out,source,bundle,identity,model,data,resume):
    original_paths=['endpoint.pt','epoch01.pt','epoch02.pt','best.pt','selection.json','locked_config.json',
        'val_epoch01.jsonl','val_epoch02.jsonl','val_epoch01.summary.json','val_epoch02.summary.json',
        'val_epoch01_traces.jsonl.gz','val_epoch02_traces.jsonl.gz']
    baseline_hashes={n:digest(source/n) for n in original_paths}
    if baseline_hashes!=contract['source_files']:raise ValueError('Source run changed')
    if not resume:
        out.mkdir(parents=True,exist_ok=False)
        for n in original_paths:
            # Parent endpoint is immutable provenance, not the new endpoint.
            shutil.copy2(source/n,out/('parent_endpoint.pt' if n=='endpoint.pt' else n))
        write(out/'continuation_config.json',contract)
    elif not (out/'last.pt').exists():raise ValueError('Explicit resume requires same-stage last.pt')
    opt,scheduler=optimizer_and_scheduler(model,c)
    members={r['pair_id'] for r in bundle.roles['module_train']}
    stream=ParentStream(bundle.parent_plan['train'],members,epochs=4 if resume else 2)
    ledger=AccumulationLedger();selection=FourEpochSelection()
    state=torch.load(out/('last.pt' if resume else 'parent_endpoint.pt'),map_location='cpu',weights_only=False)
    if not resume:
        if state['identity']!=contract['parent_identity'] or state['parent_stream']['epoch']!=2:
            raise ValueError('Wrong full epoch2 endpoint')
        audit=restore_complete(state,model,opt,scheduler,stream,ledger,selection,contract['parent_identity'])
        stream,migration=extend_parent_stream(bundle.parent_plan['train'],members,state['parent_stream'])
        audit['explicit_horizon_migration']=migration
        write(out/'restore_audit.json',audit)
        # The first two validation observations stay verbatim; no re-evaluation.
        assert selection.completed_epochs==2 and selection.frozen is None and not selection.test_consumed
    else:
        audit=restore_complete(state,model,opt,scheduler,stream,ledger,selection,identity)
        write(out/f"resume_audit_{ledger.actual_updates}.json",audit)
    inherited=contract['inherited_counters'];coverage=state['coverage'];windows=state['windows'];epoch_losses=state['epoch_losses']
    start_group={name:{k:v.detach().cpu().clone() for k,v in group.state_dict().items()} for name,group in model.groups().items()}
    for ep in [1,2]:
        dest=out/f'val_epoch{ep:02d}.mechanism_rates.json'
        if not dest.exists():write(dest,mechanism_rates(out/f'val_epoch{ep:02d}_traces.jsonl.gz'))
    # Bookkeeping above is RNG-free; formal RNG is exactly the restored endpoint.
    since=time.perf_counter()
    try:
        while stream.epoch<4:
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
                    window_supervised|=eligible;ledger.observe(len(chunk),eligible)
                    for e in chunk:coverage[e['pair_id']]+=1
                    logs.append(dict(presentations=chunk,loss=float(total.detach()),supervision=detail,candidates=input_summary(item)))
                    aggregate=epoch_losses.setdefault(str(epoch+1),dict(samples=0,loss_sum=0.,terms={}))
                    aggregate['samples']+=len(chunk);aggregate['loss_sum']+=float(total.detach())*len(chunk)
                    for k,v in detail['terms'].items():aggregate['terms'][k]=aggregate['terms'].get(k,0.)+v*len(chunk)
                if ledger.accumulation_position:ledger.flush()
                ledger.actual_updates=updates_before
                g=grads(model)
                if window_supervised:
                    for name in model.groups():
                        if g[name]['tensors']==0:raise RuntimeError('Required component gradient missing '+name)
                    norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),c['training_contract']['clip'],error_if_nonfinite=True))
                    opt.step();scheduler.step();ledger.actual_updates+=1
                else:norm=None
                opt.zero_grad(set_to_none=True);windows+=1
                append(out/'continuation_training.jsonl',dict(epoch=epoch+1,window=windows,presentations=stream.presentations,
                    added_presentations=stream.presentations-inherited['presentations'],actual_updates=ledger.actual_updates,
                    added_updates=ledger.actual_updates-inherited['actual_updates'],natural_skips=ledger.natural_skipped_windows,
                    microbatches=ledger.microbatches_seen,gradient_norm_before_clip=norm,gradients=g,logs=logs,
                    lrs=[pg['lr'] for pg in opt.param_groups],scheduler_last_epoch=scheduler.last_epoch,
                    elapsed_seconds=time.perf_counter()-since,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20))
                if windows%50==0:
                    progress=dict(method=c['method_id'],phase='training',epoch=epoch+1,windows=windows,presentations=stream.presentations,
                        added_presentations=stream.presentations-inherited['presentations'],actual_updates=ledger.actual_updates,
                        natural_skips=ledger.natural_skipped_windows,elapsed_seconds=time.perf_counter()-since)
                    write(out/'progress.json',progress);print(json.dumps(progress),flush=True)
                if window_supervised and ledger.actual_updates%200==0:
                    safe_save(out/'last.pt',checkpoint(model,opt,scheduler,stream,ledger,selection,identity,coverage,windows,epoch_losses))
            rng=rng_state();result=validate(model,data,bundle,c,out,epoch+1);restore_rng(rng)
            write(out/f'val_epoch{epoch+1:02d}.mechanism_rates.json',mechanism_rates(out/f'val_epoch{epoch+1:02d}_traces.jsonl.gz'))
            stream.finish_epoch();selection.observe_epoch(epoch+1,object_digest(model.state_dict()),result['SR5'],pairs=176,complete=result['complete'])
            snap=checkpoint(model,opt,scheduler,stream,ledger,selection,identity,coverage,windows,epoch_losses)
            ep=out/f'epoch{epoch+1:02d}.pt';safe_save(ep,snap)
            write(out/'selection.json',dict(selection.state_dict(),checkpoint_digest_scope='model_state_digest',
                selected_file=f"epoch{selection.best['epoch']:02d}.pt",selected_file_sha256=digest(out/f"epoch{selection.best['epoch']:02d}.pt")))
            if selection.best['epoch']==epoch+1:shutil.copy2(ep,out/'best.pt')
            safe_save(out/'last.pt',checkpoint(model,opt,scheduler,stream,ledger,selection,identity,coverage,windows,epoch_losses))
            print(json.dumps(dict(method=c['method_id'],phase='epoch_complete',epoch=epoch+1,SR5=result['SR5'],best_epoch=selection.best['epoch'])),flush=True)
        if stream.presentations-inherited['presentations']!=3000 or set(coverage.values())!={4}:
            raise RuntimeError('Additional presentation budget/coverage differs')
        if selection.completed_epochs!=4 or [x['epoch'] for x in selection.observations]!=[1,2,3,4]:
            raise RuntimeError('Must select across four unchanged scheduled observations')
        shutil.copy2(out/'last.pt',out/'endpoint.pt')
        changed={name:sum(not torch.equal(v.detach().cpu(),start_group[name][k]) for k,v in group.state_dict().items()) for name,group in model.groups().items()}
        if not all(changed.values()):raise RuntimeError('A required active group did not change')
        write(out/'completion.json',dict(status='complete',epochs=4,added_epochs=2,presentations=stream.presentations,
            added_presentations=stream.presentations-inherited['presentations'],ledger=vars(ledger),windows=windows,
            inherited=inherited,added_actual_updates=ledger.actual_updates-inherited['actual_updates'],
            added_natural_skips=ledger.natural_skipped_windows-inherited['natural_skipped_windows'],
            coverage_min=min(coverage.values()),coverage_max=max(coverage.values()),best=selection.best,
            endpoint_sha256=digest(out/'endpoint.pt'),best_sha256=digest(out/'best.pt'),changed_since_parent=changed,
            epoch_losses=epoch_losses,continuation_seconds=time.perf_counter()-since,
            peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
            teacher=False,module_test_run=False,formal_speed_measurement=False,AMP_overflows=0,
            scheduler_last_epoch=scheduler.last_epoch,lrs=[g['lr'] for g in opt.param_groups]))
    except BaseException as exc:
        write(out/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),stream=stream.state_dict(),ledger=vars(ledger),windows=windows))
        safe_save(out/'failure_state.pt',checkpoint(model,opt,scheduler,stream,ledger,selection,identity,coverage,windows,epoch_losses))
        raise
    finally:
        after={n:digest(source/n) for n in original_paths}
        write(out/'parent_immutability.json',dict(before=baseline_hashes,after=after,unchanged=after==baseline_hashes))
        if after!=baseline_hashes:raise RuntimeError('Original run files changed')


def main():
    p=argparse.ArgumentParser();p.add_argument('--method',required=True,choices=['B0','B1','B2','B3']);p.add_argument('--root',required=True);p.add_argument('--resume',action='store_true');args=p.parse_args()
    package=read('execution_manifest.json')
    for path,expected in package['files'].items():
        if digest(path)!=expected:raise ValueError('Fixed execution source differs '+path)
    contract=read(f'artifacts/no_teacher_continuation_20261205/{args.method}.json');source=Path(contract['source_run'])
    c=read(source/'locked_config.json')
    if canonical(c)!=contract['parent_config_hash'] or not contract['training_authorized'] or contract['module_test_authorized']:
        raise PermissionError('Continuation authorization/config differs')
    bundle=ProtocolBundle('artifacts/candidate_module_v3_20261204/frozen')
    if canonical(bundle.hashes)!=contract['data_package_hash']:raise ValueError('Data package differs')
    initialize(c)
    uuid=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    if uuid!=package['GPU_uuid']:raise ValueError('Physical GPU differs')
    out=Path(args.root)/args.method
    identity=dict(parent_identity=contract['parent_identity'],parent_endpoint_sha256=contract['source_files']['endpoint.pt'],
        continuation_config_hash=canonical(contract),code_manifest_sha256=digest('execution_manifest.json'),method=args.method,
        GPU_uuid=uuid,teacher=False,data_package_hash=canonical(bundle.hashes))
    # Load only the same-run parent endpoint, copied epoch files or same-stage resume.
    original_load=torch.load
    def guarded_load(file,*a,**kw):
        if not Path(file).resolve().is_relative_to(out.resolve()):raise PermissionError('Unregistered weights forbidden')
        return original_load(file,*a,**kw)
    torch.load=guarded_load
    data=AuthorizedPairs(bundle,c['dataset_root'],Permissions(training=True,module_val=True,module_test=False))
    sample=data.sample;access={}
    def audited(action,pair_id,**kw):
        value=sample(action,pair_id,**kw);access.setdefault(action,set()).add(pair_id);return value
    data.sample=audited
    allowed={str((Path(c['dataset_root'])/r[side]).resolve()) for role in ['module_train','module_val'] for r in bundle.roles[role] for side in ['optical_path','sar_path']}
    def guard(event,values):
        if event=='open' and isinstance(values[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(values[0]))
            if path.suffix.lower() in ['.png','.jpg','.jpeg','.tif','.tiff'] and str(path.resolve()) not in allowed:raise PermissionError('Image outside fixed train/val')
            if any(s in str(path).lower() for s in ['dinov2','semantic_teacher_v1']) and path.suffix.lower() in ['.pt','.pth','.npy','.npz']:raise PermissionError('Teacher/cache forbidden')
    sys.addaudithook(guard);model=make_model(c).cuda()
    try:run(c,contract,out,source,bundle,identity,model,data,args.resume)
    finally:
        if out.exists():write(out/'continuation_access.json',dict(unique_pairs={k:len(v) for k,v in access.items()},
            pair_ids={k:sorted(v) for k,v in access.items()},module_test=False,official_val_test=False,unused_train=False,
            GPU_uuid=uuid,torch=torch.__version__,numpy=np.__version__,opencv=cv2.__version__))


if __name__=='__main__':main()
