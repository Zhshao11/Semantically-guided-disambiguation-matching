"""Authorized train-only real-update smoke. Formal5000 config stays disabled.

100 paired actual updates; replay the tail after a real50-update checkpoint;
an independent artificial skip probe;3 GPU resource updates. No new network,
no validation reader, no selection of examples by performance.
"""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def exact_equal(a,b,path='$'):
    """Byte equality, including floating sign bits; never uses tolerances."""
    import struct
    import numpy as np
    import torch
    if type(a) is not type(b):raise AssertionError(path+': type differs')
    if isinstance(a,torch.Tensor):
        if a.dtype!=b.dtype or a.shape!=b.shape or a.detach().cpu().contiguous().numpy().tobytes()!=b.detach().cpu().contiguous().numpy().tobytes():
            raise AssertionError(path+': tensor bits differ')
    elif isinstance(a,np.ndarray):
        if a.dtype!=b.dtype or a.shape!=b.shape or a.tobytes()!=b.tobytes():raise AssertionError(path+': numpy bits differ')
    elif isinstance(a,dict):
        if a.keys()!=b.keys():raise AssertionError(path+': keys differ')
        for key in a:exact_equal(a[key],b[key],path+'.'+str(key))
    elif isinstance(a,(tuple,list)):
        if len(a)!=len(b):raise AssertionError(path+': lengths differ')
        for i,(x,y) in enumerate(zip(a,b)):exact_equal(x,y,f'{path}[{i}]')
    elif isinstance(a,float):
        if struct.pack('>d',a)!=struct.pack('>d',b):raise AssertionError(path+': float bits differ')
    elif a!=b:raise AssertionError(path+': value differs')


def rng_state():
    import numpy as np
    import torch
    # Main proof is CPU; do not initialize contexts on unrelated GPUs.
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state())


def restore_rng(value):
    import numpy as np
    import torch
    random.setstate(value['python']);np.random.set_state(value['numpy']);torch.set_rng_state(value['torch'].cpu())


def initialize(legacy,pipeline,formal,length):
    import numpy as np
    import torch
    from sdgm.deferred_locator_adaptation import paired_locators
    from scripts.train_deferred_locator import Schedule
    t=formal['training'];random.seed(t['seed']);np.random.seed(t['seed']);torch.manual_seed(t['seed'])
    models=paired_locators(legacy,pipeline)
    opts={name:torch.optim.AdamW(model.trainable_parameters(),lr=t['learning_rate'],weight_decay=t['weight_decay'],
        betas=tuple(t['betas']),foreach=False,fused=False) for name,model in models.items()}
    schedule=Schedule(length,t['batch_size'],t['queries_per_pair'],t['sampler_seed'])
    return models,opts,schedule


def frozen_state(model,legacy,models):
    from sdgm.continuation_diagnostics import state_digest
    result=dict(encoder=state_digest(model.state_dict()),legacy=state_digest(legacy.state_dict()))
    for name,module in models.items():
        for block in ['projection128','quality']+(['residual'] if name=='projection256_only' else []):
            result[name+'.'+block]=state_digest(getattr(module,block).state_dict())
    return result


def audit_frozen(before,model,legacy,models):
    if frozen_state(model,legacy,models)!=before:raise RuntimeError('Frozen parameters/buffers changed')
    if model.training or legacy.training:raise RuntimeError('Frozen external module left eval mode')
    if any(p.grad is not None for module in [model,legacy] for p in module.parameters()):raise RuntimeError('Frozen external gradient')
    for module in models.values():
        if module.projection128.training or module.quality.training:raise RuntimeError('Frozen locator statistics mode changed')
        if any(p.grad is not None for p in module.parameters() if not p.requires_grad):raise RuntimeError('Gradient reached frozen locator')


def hook_counts(opts):
    calls={name:0 for name in opts};handles=[]
    for name,opt in opts.items():
        def record(optimizer,args,kwargs,name=name):calls[name]+=1
        handles.append(opt.register_step_post_hook(record))
    return calls,handles


def capture(models,opts,schedule,progress,chain):
    return copy.deepcopy(dict(locators={n:m.state_dict() for n,m in models.items()},
        optimizers={n:o.state_dict() for n,o in opts.items()},schedule=schedule.state_dict(),
        progress=progress.copy(),schedule_sha256=chain,rng=rng_state()))


def batch_inputs(data,schedule,model,original_indices):
    import torch
    from torch.utils.data import default_collate
    from sdgm.continuation_diagnostics import state_digest
    from sdgm.deferred_locator_protocol import frozen_inputs
    epoch,indices,query=schedule.next();data.set_epoch(epoch)
    batch=default_collate([data[i] for i in indices]);args,truth=frozen_inputs(model,batch,query)
    event=dict(epoch=epoch,indices=indices,original_train_indices=[original_indices[i] for i in indices],
        sample_ids=batch['id'],family_ids=batch['family_id'],query_indices=query.tolist(),
        transform_seeds=[data.transform_record(i)['transform_seed'] for i in indices],
        candidate_digest=state_digest(dict(xy=args['candidate_xy'],valid=args['candidate_valid'],ids=truth['candidate_id'])))
    return args,truth,event


def probe_skip(models,opts,args,truth,schedule,progress,formal):
    import torch
    from scripts.train_deferred_locator import paired_step
    before=capture(models,opts,schedule,progress,'0'*64)
    calls,handles=hook_counts(opts)
    probe_truth={**truth,'gt_valid':torch.zeros_like(truth['gt_valid'])}
    rows,skipped,norms=paired_step(models,opts,args,probe_truth,formal['loss'],formal['training']['gradient_clip'])
    after=capture(models,opts,schedule,progress,'0'*64)
    for handle in handles:handle.remove()
    exact_equal(before,after)
    if not skipped or any(calls.values()):raise RuntimeError('Artificial no256 probe called optimizer')
    return dict(artificial_probe=True,gt_supervision_only_cleared=True,optimizer_step_calls=calls,
        sampler_and_progress_and_optimizer_and_model_and_rng_bitwise_unchanged=True,
        counted_in_main_iterations=False,natural_skip=False,losses={k:r['loss'] for k,r in rows.items()})


def run_to_budget(directory,models,opts,schedule,data,model,legacy,original_indices,formal,cfg,*,resume=None,artificial=False):
    import torch
    from sdgm.continuation_diagnostics import state_digest
    from sdgm.locator_training_history import ZERO_CHAIN,schedule_chain,recover_training_history
    from scripts.train_deferred_locator import paired_step
    directory=Path(directory);directory.mkdir()
    progress=dict(iterations=0,optimizer_updates=0,skipped_updates=0);chain=ZERO_CHAIN
    before=frozen_state(model,legacy,models)
    initial={n:{k:p.detach().cpu().clone() for k,p in m.named_parameters()} for n,m in models.items()}
    if resume:
        saved=torch.load(resume['checkpoint'],map_location='cpu',weights_only=False)
        if saved['formal_config']!=formal or saved['smoke_config']!=cfg or saved['frozen_before']!=before:
            raise RuntimeError('Smoke resume context mismatch')
        for n,m in models.items():m.load_state_dict(saved['locators'][n]);opts[n].load_state_dict(saved['optimizers'][n])
        schedule.load_state_dict(saved['schedule']);progress=saved['progress'].copy();chain=saved['schedule_sha256'];restore_rng(saved['rng'])
        # The requested exact interrupted-tail case: verified committed history,
        # then2 real complete later rows, then an unterminated JSON fragment.
        full=Path(resume['full_log']).read_bytes().splitlines(keepends=True);n=progress['iterations']
        tail=full[:n+2]+[(f'{{"iterations": {n+3}, "optimizer_updates": ').encode()]
        (directory/'training.jsonl').write_bytes(b''.join(tail))
        receipt=recover_training_history(directory/'training.jsonl',progress,chain)
        write_json(directory/'resume_history_receipt.json',receipt)
        if receipt['discarded_complete_records']!=2 or not receipt['discarded_final_partial_json']:
            raise RuntimeError('Did not test the planned interrupted-tail case')
    calls,handles=hook_counts(opts);start_updates=progress['optimizer_updates'];mid_written=False
    last_args=last_truth=None;skip_receipt=None;tick=time.perf_counter()
    with (directory/'training.jsonl').open('a') as log:
        while progress['optimizer_updates']<cfg['optimizer_updates_per_mode']:
            if progress['iterations']>=cfg['max_iterations']:raise RuntimeError('SMOKE INCOMPLETE: iteration safety cap')
            args,truth,event=batch_inputs(data,schedule,model,original_indices)
            if artificial and skip_receipt is None:
                skip_receipt=probe_skip(models,opts,args,truth,schedule,progress,formal)
                write_json(directory/'artificial_skip_probe.json',skip_receipt)
            rows,skipped,norms=paired_step(models,opts,args,truth,formal['loss'],formal['training']['gradient_clip'])
            progress['iterations']+=1
            progress['skipped_updates' if skipped else 'optimizer_updates']+=1
            chain=schedule_chain(chain,event)
            row=dict(**progress,skipped_update=skipped,modes=rows,gradient_norms=norms,schedule=event,schedule_sha256=chain)
            log.write(json.dumps(row,allow_nan=False)+'\n');last_args=args;last_truth=truth
            audit_frozen(before,model,legacy,models)
            if progress['optimizer_updates']==cfg['checkpoint_at_optimizer_update'] and not mid_written and not resume:
                log.flush();state=capture(models,opts,schedule,progress,chain)
                torch.save(dict(**state,formal_config=formal,smoke_config=cfg,frozen_before=before),directory/'mid.pt')
                mid_written=True
            if progress['optimizer_updates']%10==0 and not skipped:
                log.flush();print(json.dumps(dict(run=directory.name,**progress,optimizer_calls=calls)),flush=True)
    elapsed=time.perf_counter()-tick
    for handle in handles:handle.remove()
    if any(c!=progress['optimizer_updates']-start_updates for c in calls.values()):raise RuntimeError('Real optimizer calls disagree with progress')
    final=capture(models,opts,schedule,progress,chain)
    torch.save(dict(**final,formal_config=formal,smoke_config=cfg,frozen_before=before),directory/'last.pt')
    outputs={}
    with torch.no_grad():
        for name,module in models.items():
            out=module(**last_args)
            outputs[name]={k:out[k].cpu().clone() for k in ['delta128','xy128','delta256','refined_xy','refined_valid','local_quality']}
    result=dict(progress=progress,optimizer_step_calls=calls,elapsed_seconds=elapsed,frozen_before=before,
        frozen_after=frozen_state(model,legacy,models),initial_parameter_sha256={n:state_digest(v) for n,v in initial.items()},
        final_parameter_sha256={n:state_digest(m.state_dict()) for n,m in models.items()},
        artificial_probe=skip_receipt is not None,natural_skips=progress['skipped_updates'],
        cpu_process_rss_highwater_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        resource_scope='entire CPU smoke process including cached train arrays, models, actual backward, AdamW state and checkpoints')
    write_json(directory/'completion.json',result)
    return final,outputs,initial,result


def summarize_updates(models,initial,log_path):
    import torch
    rows=[json.loads(line) for line in Path(log_path).read_text().splitlines()]
    report={}
    for name,module in models.items():
        parameters={};aggregate={}
        for key,parameter in module.named_parameters():
            old=initial[name][key];new=parameter.detach().cpu();diff=new.double()-old.double()
            grad=[row['modes'][name].get('parameter_gradients',{}).get(key,{}) for row in rows if not row['skipped_update']]
            norms=[g['norm'] for g in grad if g.get('norm') is not None]
            changed=old.contiguous().numpy().tobytes()!=new.contiguous().numpy().tobytes()
            parameters[key]=dict(trainable=parameter.requires_grad,changed=changed,delta_l2=float(diff.norm()),
                delta_max=float(diff.abs().max()),finite_gradient_records=len(norms),nonzero_gradient_records=sum(n>0 for n in norms),
                maximum_gradient_norm=max(norms) if norms else None)
        for prefix in ['projection256.optical','projection256.sar','residual','projection128','quality']:
            members={n:r for n,r in parameters.items() if n.startswith(prefix+'.')}
            aggregate[prefix]=dict(changed_parameters=sum(r['changed'] for r in members.values()),
                delta_l2=float(sum(r['delta_l2']**2 for r in members.values())**.5),
                gradient_positive_records=sum(r['nonzero_gradient_records'] for r in members.values()))
        for prefix in ['projection256.optical','projection256.sar']+(['residual'] if name=='projection256_and_residual' else []):
            if not aggregate[prefix]['delta_l2']>0 or not aggregate[prefix]['gradient_positive_records']>0:
                raise RuntimeError('No effective update in prescribed branch: '+name+'.'+prefix)
        for prefix in ['projection128','quality']+(['residual'] if name=='projection256_only' else []):
            if aggregate[prefix]['changed_parameters']:raise RuntimeError('Unexpected frozen change: '+name+'.'+prefix)
        applicable=[r for r in rows if r['modes'][name]['residual_applicable_candidates']>0 and not r['skipped_update']]
        report[name]=dict(parameters=parameters,groups=aggregate,applicable_residual_batches=len(applicable),
            controlled_applicable_training_batch=applicable[0]['schedule'] if applicable else None)
    return report


def gpu_probe(formal,cfg,pipeline,model,legacy,data,indices,first_row,root):
    import torch
    from torch.utils.data import default_collate
    from sdgm.continuation_diagnostics import state_digest
    from sdgm.deferred_locator_adaptation import paired_locators
    from sdgm.deferred_locator_protocol import frozen_inputs
    from sdgm.deferred_locator_training import supervised_loss
    from sdgm.deferred_pipeline import synchronize
    from scripts.train_deferred_locator import paired_step
    device=torch.device(cfg['gpu_probe_device']);torch.cuda.set_device(device)
    model=model.to(device);legacy=legacy.to(device)
    event=first_row['schedule'];data.set_epoch(event['epoch'])
    batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in default_collate([data[i] for i in event['indices']]).items()}
    args,truth=frozen_inputs(model,batch,torch.tensor(event['query_indices'],device=device))
    models={n:m.to(device) for n,m in paired_locators(legacy,pipeline).items()}
    before={n:state_digest(m.state_dict()) for n,m in models.items()}
    torch.use_deterministic_algorithms(True);det_error=None
    try:
        for m in models.values():
            out=m(**args);loss,detail=supervised_loss(out,truth['gt_xy'],truth['gt_valid'],formal['loss'])
            if detail['skip_update']:raise RuntimeError('GPU probe batch unexpectedly has no256 supervision')
            loss.backward()
    except RuntimeError as exc:
        if 'deterministic' not in str(exc).lower():raise
        det_error=str(exc)
    for m in models.values():m.zero_grad(set_to_none=True)
    if before!={n:state_digest(m.state_dict()) for n,m in models.items()}:raise RuntimeError('Deterministic capability probe changed parameters')
    # There is no optimizer in the capability probe, so a failed CUDA backward
    # cannot leave a half-applied optimization. Main equality proof is CPU.
    try:del out,loss,detail
    except UnboundLocalError:pass
    gc.collect();synchronize(device)
    if det_error and not cfg['gpu_resource_allow_nondeterministic_if_required']:
        raise RuntimeError('CUDA deterministic backward unsupported')
    torch.use_deterministic_algorithms(det_error is None)
    t=formal['training'];opts={n:torch.optim.AdamW(m.trainable_parameters(),lr=t['learning_rate'],weight_decay=t['weight_decay'],betas=tuple(t['betas']),foreach=False,fused=False) for n,m in models.items()}
    calls,handles=hook_counts(opts);frozen_before=frozen_state(model,legacy,models)
    torch.cuda.reset_peak_memory_stats(device);baseline=torch.cuda.memory_allocated(device)/2**20
    tick=time.perf_counter();rows=[]
    for iteration in range(cfg['gpu_resource_updates_per_mode']):
        row,skipped,norms=paired_step(models,opts,args,truth,formal['loss'],t['gradient_clip'])
        if skipped:raise RuntimeError('GPU real-update resource probe skipped')
        rows.append(row);audit_frozen(frozen_before,model,legacy,models)
    synchronize(device);elapsed=time.perf_counter()-tick
    for h in handles:h.remove()
    if any(c!=cfg['gpu_resource_updates_per_mode'] for c in calls.values()):raise RuntimeError('GPU call count mismatch')
    report=dict(device=str(device),gpu_name=torch.cuda.get_device_name(device),
        deterministic_backward_supported=det_error is None,deterministic_capability_error=det_error,
        deterministic_capability_optimizer_updates=0,resource_probe_deterministic=det_error is None,
        optimizer_updates_per_mode=calls,resource_probe_iterations=len(rows),
        cuda_baseline_allocated_mib=baseline,cuda_peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
        cuda_peak_increment_mib=torch.cuda.max_memory_allocated(device)/2**20-baseline,
        final_optimizer_tensor_mib={n:sum(v.numel()*v.element_size() for s in o.state.values() for v in s.values() if isinstance(v,torch.Tensor))/2**20 for n,o in opts.items()},
        complete_probe_seconds=elapsed,frozen_before=frozen_before,frozen_after=frozen_state(model,legacy,models),
        note='3 actual updates per mode on a fixed train batch;includes true backward and AdamW state. NOT registration throughput or GPU resume equality proof; these weights are discarded',rows=rows)
    write_json(root/'gpu_resource_probe.json',report)
    torch.use_deterministic_algorithms(True)
    return report


def run(config_path):
    import numpy as np
    import torch
    from sdgm.raw_lineage import sha256_file
    from scripts.train_deferred_locator import runtime,validate_config
    cfg=json.loads(Path(config_path).read_text());formal=json.loads(Path(cfg['formal_config']).read_text());validate_config(formal)
    if not cfg['smoke_authorized'] or formal['training_authorized'] or cfg['formal_training_authorized']:
        raise ValueError('Smoke-only authorization required; formal training must stay disabled')
    if cfg['optimizer_updates_per_mode']!=100 or cfg['main_device']!='cpu' or not cfg['deterministic_main']:
        raise ValueError('Fixed100 actual-update deterministic CPU smoke protocol')
    if not 1<=cfg['checkpoint_at_optimizer_update']<100 or cfg['gpu_resource_updates_per_mode']!=3:raise ValueError('Fixed checkpoint/resource budget')
    root=Path(cfg['output'])
    if root.exists():raise FileExistsError('Never overwrite an existing smoke')
    root.mkdir(parents=True);write_json(root/'locked_smoke_config.json',cfg);write_json(root/'locked_formal_config.json',formal)
    torch.set_num_threads(cfg['cpu_threads']);torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    pipeline,model,legacy,data,sources=runtime(formal,torch.device('cpu'))
    groups={}
    for i,row in enumerate(data.records):groups.setdefault(row['family_id'],[]).append(i)
    generator=np.random.default_rng(cfg['subset_seed'])
    chosen=sorted(int(generator.choice(groups[f])) for f in generator.choice(sorted(groups),cfg['train_pairs'],replace=False))
    if any(data.records[i]['split']!='train' for i in chosen):raise RuntimeError('Nontraining sample in smoke')
    data.records=[data.records[i] for i in chosen];data.arrays=data.arrays[chosen].copy()
    write_json(root/'train_subset.json',dict(selection_seed=cfg['subset_seed'],original_train_indices=chosen,
        records=data.records,selected_families=len({r['family_id'] for r in data.records}),selected_pairs=len(chosen),model_screening=False))
    sources[config_path]=sha256_file(config_path);sources[__file__]=sha256_file(__file__)
    write_json(root/'sources_before.json',sources)
    models,opts,schedule=initialize(legacy,pipeline,formal,len(data))
    continuous,outputs,initial,completion=run_to_budget(root/'continuous',models,opts,schedule,data,model,legacy,chosen,formal,cfg,artificial=True)
    update_report=summarize_updates(models,initial,root/'continuous/training.jsonl');write_json(root/'parameter_updates.json',update_report)
    first_row=json.loads((root/'continuous/training.jsonl').read_text().splitlines()[0])
    del models,opts,schedule;gc.collect()
    models,opts,schedule=initialize(legacy,pipeline,formal,len(data))
    repeated,repeated_outputs,_,replay_completion=run_to_budget(root/'resumed',models,opts,schedule,data,model,legacy,chosen,formal,cfg,
        resume=dict(checkpoint=root/'continuous/mid.pt',full_log=root/'continuous/training.jsonl'))
    try:
        exact_equal(continuous,repeated);exact_equal(outputs,repeated_outputs)
        raw_equal=(root/'continuous/training.jsonl').read_bytes()==(root/'resumed/training.jsonl').read_bytes()
        if not raw_equal:raise AssertionError('Loss/output/schedule/gradient logs differ bytewise')
    except AssertionError as exc:
        write_json(root/'continuation_equality.json',dict(bitwise_equal=False,first_mismatch=str(exc),tolerance_used=False));raise
    write_json(root/'continuation_equality.json',dict(bitwise_equal=True,model_optimizer_sampler_progress_rng_schedule_chain=True,
        all_logged_losses_outputs_gradients_and_schedule_bytewise_equal=True,final_outputs_bytewise_equal=True,
        device='cpu',deterministic_algorithms=True,cpu_threads=cfg['cpu_threads'],tolerance_used=False,
        main_updates_per_mode=100,replayed_tail_updates_per_mode=replay_completion['optimizer_step_calls'],
        replay_from_actual_update=50,interrupted_tail_complete_rows_removed=2,interrupted_tail_half_json_removed=True))
    np.savez_compressed(root/'final_candidate_outputs.npz',**{n+'_'+k:v.numpy() for n,d in outputs.items() for k,v in d.items()})
    del continuous,repeated,outputs,repeated_outputs,models,opts,schedule;gc.collect()
    gpu=gpu_probe(formal,cfg,pipeline,model,legacy,data,chosen,first_row,root)
    if sources!={p:sha256_file(p) for p in sources}:raise RuntimeError('Sources changed during smoke')
    write_json(root/'sources_after.json',sources)
    summary=dict(completed=True,main_optimizer_updates_per_mode=completion['progress']['optimizer_updates'],
        main_iterations=completion['progress']['iterations'],natural_skipped_updates=completion['natural_skips'],
        artificial_skip_probes=1,artificial_probe_optimizer_updates=0,
        resume_verification_extra_updates_per_mode=replay_completion['optimizer_step_calls'],
        gpu_resource_extra_updates_per_mode=gpu['optimizer_updates_per_mode'],
        deterministic_CPU_continuation_bitwise_equal=True,CUDA_deterministic_backward_supported=gpu['deterministic_backward_supported'],
        parameters_updated_as_prescribed=True,frozen_parameters_and_buffers_unchanged=True,
        formal_training_authorized=False,formal_budget_consumed=0,smoke_weights_for_formal_initialization=False,
        only_train_subset_used=True,validation_read=False,sealed_test=False,
        cpu_main_elapsed_seconds=completion['elapsed_seconds'],cpu_replay_elapsed_seconds=replay_completion['elapsed_seconds'])
    write_json(root/'completion.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/deferred_locator_smoke.json');args=p.parse_args();run(args.config)
