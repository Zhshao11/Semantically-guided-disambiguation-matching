"""Paired locator A/B training ENTRY ONLY. Default plan does not load data.

Current config forbids optimizer creation/updates. A future reviewed config with
training_authorized=true AND explicit --phase train is required to execute.
No validation/test reader or evaluator is available in this script.
"""
import argparse
import json
from pathlib import Path


def validate_config(cfg):
    import math
    from sdgm.deferred_locator_adaptation import MODES
    if cfg['schema']!='shared_locator_adaptation_v1' or tuple(cfg['adaptation_modes'])!=MODES:
        raise ValueError('Fixed paired A/B adaptation modes required')
    if cfg['quality_policy']!='diagnostic_only_neutral_fit_weight' or cfg['loss']['quality_loss'] is not False:
        raise ValueError('Quality is diagnostic only; no gate or quality loss')
    if cfg['data_policy']['split']!='train' or cfg['comparison']['evaluation_authorized'] is not False:
        raise ValueError('This entry is training-only, never validation or sealed tests')
    t=cfg['training'];budget=t['budget']
    if budget['unit']!='optimizer_updates' or type(budget['target']) is not int or type(budget['max_iterations']) is not int or not 1<=budget['target']<=budget['max_iterations']:
        raise ValueError('Specify actual updates and finite iteration safety limit')
    if not 1<=t['batch_size']<=4 or not 1<=t['queries_per_pair']<=144 or t['scheduler']!='constant':
        raise ValueError('Fixed batch/query/resource and constant-lr protocol required')
    for key in ['learning_rate','gradient_clip']:
        if not math.isfinite(t[key]) or t[key]<=0:raise ValueError('Invalid '+key)
    if t['weight_decay']<0 or len(t['betas'])!=2 or any(not 0<=b<1 for b in t['betas']):raise ValueError('Invalid optimizer parameters')
    for key in ['likelihood_weight','coordinate_weight','smooth_l1_beta_px']:
        if not math.isfinite(cfg['loss'][key]) or cfg['loss'][key]<=0:raise ValueError('Invalid loss '+key)
    if type(t['checkpoint_every_iterations']) is not int or t['checkpoint_every_iterations']<1:raise ValueError('Invalid checkpoint cadence')


def configure_execution(cfg,device_name):
    """Lock numeric/runtime and optimizer implementation before any training."""
    import os
    settings=cfg.get('execution')
    if settings is None:return None  # Historical review config stays disabled.
    if settings['device']!=device_name:raise ValueError('Device differs from locked protocol')
    if settings['dtype']!='float32' or settings['amp'] is not False:raise ValueError('This entry supports full float32 only')
    if type(settings['cpu_threads']) is not int or settings['cpu_threads']<1:raise ValueError('Invalid locked CPU threads')
    if settings['optimizer_foreach'] is not False or settings['optimizer_fused'] is not False:
        raise ValueError('Reviewed AdamW implementation is foreach=False,fused=False')
    if settings['gpu_backward_or_resume_bitwise_claim'] is not False:raise ValueError('No GPU bitwise-backward claim allowed')
    required_env=settings['CUBLAS_WORKSPACE_CONFIG']
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG',required_env)!=required_env:raise ValueError('CUBLAS workspace differs from locked config')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=required_env
    import torch
    torch.set_num_threads(settings['cpu_threads'])
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(settings['deterministic_algorithms'])
    torch.backends.cudnn.benchmark=settings['cudnn_benchmark']
    torch.backends.cudnn.deterministic=settings['cudnn_deterministic']
    torch.set_float32_matmul_precision(settings['float32_matmul_precision'])
    torch.backends.cuda.matmul.allow_tf32=settings['allow_tf32']
    torch.backends.cudnn.allow_tf32=settings['allow_tf32']
    device=torch.device(device_name)
    if device.type=='cuda':
        torch.cuda.set_device(device)
        actual_uuid=str(torch.cuda.get_device_properties(device).uuid)
        from uuid import UUID
        if UUID(actual_uuid.removeprefix('GPU-'))!=UUID(settings['gpu_uuid'].removeprefix('GPU-')):
            raise ValueError('Physical GPU UUID differs from locked device: '+actual_uuid)
    return settings


def training_guard(cfg):
    # MUST precede data runtime, directory creation and optimizer construction.
    if cfg.get('training_authorized') is not True:
        raise RuntimeError('Training not authorized: implementation review only; optimizer/update forbidden')
    validate_config(cfg)


def paired_step(models,optimizers,args,truth,loss_config,gradient_clip):
    """One jointly decided A/B update, shared by formal entry and smoke.

    No counters/sampler are advanced here. No-supervision probes therefore
    exercise the same skip branch, without calling either optimizer.step.
    """
    import torch
    from sdgm.continuation_diagnostics import state_digest
    from sdgm.deferred_locator_training import supervised_loss,candidate_diagnostics
    rows={};skips=[];pending=[]
    for name,module in models.items():
        module.train();optimizers[name].zero_grad(set_to_none=True)
        output=module(**args)
        loss,detail=supervised_loss(output,truth['gt_xy'],truth['gt_valid'],loss_config)
        diagnostic=candidate_diagnostics(output,args['candidate_xy'],args['candidate_valid'],truth['gt_xy'],truth['gt_valid'],detail,loss_config['positive_radius_px'])
        skips.append(detail['skip_update']);pending.append((name,module,loss))
        applicable=(detail['labels']['256']['reachable'] & output['stage128']['refined_valid'] & output['stage256']['refined_valid'])
        rows[name]=dict(loss=float(loss.detach()),loss_components=detail['loss_components'],
            residual_applicable_candidates=int(applicable.sum()),
            output_sha256=state_digest({key:output[key] for key in ['delta128','xy128','delta256','refined_xy','refined_valid','local_quality']}),
            **diagnostic['summary'])
    if len(set(skips))!=1:raise RuntimeError('Paired reachable supervision diverged; stop without updates')
    norms={}
    if not skips[0]:
        for name,module,loss in pending:
            loss.backward()
            trainable={n:p for n,p in module.named_parameters() if p.requires_grad}
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in trainable.values()):
                raise FloatingPointError('Nonfinite adapter gradient: '+name)
            if any(p.grad is None for p in module.projection256.parameters()):
                raise RuntimeError('Missing supervised projection gradient: '+name)
            if module.adaptation_mode=='projection256_and_residual' and rows[name]['residual_applicable_candidates']:
                if any(p.grad is None for p in module.residual.parameters()):
                    raise RuntimeError('Missing B residual gradient with applicable supervision')
            rows[name]['parameter_gradients']={n:dict(present=p.grad is not None,
                norm=float(p.grad.double().norm()) if p.grad is not None else None) for n,p in trainable.items()}
            norms[name]=float(torch.nn.utils.clip_grad_norm_(module.trainable_parameters(),gradient_clip,error_if_nonfinite=True))
        for optimizer in optimizers.values():optimizer.step()
    return rows,skips[0],norms


class Schedule:
    """Private, serializable paired data/query sampler. No global RNG consumption."""
    def __init__(self,length,batch_size,queries,seed):
        import torch
        if length<1:raise ValueError('Empty train data')
        self.length=length;self.batch_size=batch_size;self.queries=queries
        self.generator=torch.Generator().manual_seed(seed)
        self.order=[];self.position=0;self.epoch=0

    def next(self):
        import torch
        if self.position==len(self.order):
            self.epoch+=1;self.order=torch.randperm(self.length,generator=self.generator).tolist();self.position=0
        indices=self.order[self.position:self.position+self.batch_size];self.position+=len(indices)
        queries=torch.randperm(144,generator=self.generator)[:self.queries]
        return self.epoch,indices,queries

    def state_dict(self):
        return dict(length=self.length,batch_size=self.batch_size,queries=self.queries,
            order=self.order,position=self.position,epoch=self.epoch,generator=self.generator.get_state())

    def load_state_dict(self,saved):
        if any(saved[k]!=getattr(self,k) for k in ['length','batch_size','queries']):raise ValueError('Sampler contract changed')
        if sorted(saved['order'])!=list(range(self.length)) and saved['order']!=[]:raise ValueError('Invalid saved permutation')
        if not 0<=saved['position']<=len(saved['order']):raise ValueError('Invalid sampler cursor')
        self.order=saved['order'];self.position=saved['position'];self.epoch=saved['epoch'];self.generator.set_state(saved['generator'].cpu())


def _rng_state(device=None):
    import random
    import numpy as np
    import torch
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
        cuda=(dict(device=str(device),state=torch.cuda.get_rng_state(device)) if device is not None and device.type=='cuda'
              else torch.cuda.get_rng_state_all() if device is None and torch.cuda.is_available() else []))


def _restore_rng(s):
    import random
    import numpy as np
    import torch
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch'].cpu())
    if isinstance(s['cuda'],dict):torch.cuda.set_rng_state(s['cuda']['state'].cpu(),s['cuda']['device'])
    elif s['cuda']:torch.cuda.set_rng_state_all([v.cpu() for v in s['cuda']])


def runtime(cfg,device):
    """Only frozen structure, original local checkpoint and train-family data."""
    import torch
    from sdgm.coarse import StructuralRetriever
    from sdgm.local_refinement import LocalEvidenceRefiner
    from sdgm.os_family_data import OSFamilyDataset,verify_freeze
    from sdgm.raw_lineage import sha256_file
    pipeline=json.loads(Path(cfg['pipeline_config']).read_text())
    parent=json.loads(Path(cfg['parent_data_config']).read_text())
    foundation=json.loads(Path(pipeline['final_estimator_config'].split(':')[0]).read_text())
    verify_freeze(cfg['family_root'])
    manifest=pipeline['weights_and_freeze_manifest']
    paths=[manifest['structure_checkpoint'],manifest['legacy_refiner_checkpoint']]
    expected=[manifest['structure_sha256'],manifest['legacy_refiner_sha256']]
    for path,sha in zip(paths,expected):
        if sha256_file(path)!=sha:raise ValueError('Checkpoint content mismatch: '+path)
    if pipeline['training_enabled'] or pipeline['candidate_generator']!='A_structure_only':raise ValueError('Frozen A pipeline required')
    model=StructuralRetriever(parent['temperature'],image_hw=(256,256)).to(device)
    model.load_state_dict(torch.load(paths[0],map_location='cpu',weights_only=False)['model']);model.requires_grad_(False).eval()
    legacy=LocalEvidenceRefiner(foundation['refiner']).to(device)
    legacy.load_state_dict(torch.load(paths[1],map_location='cpu',weights_only=False)['head']);legacy.requires_grad_(False).eval()
    dataset=OSFamilyDataset(cfg['family_root'],'train',parent,training=True)
    # Bind linked configs, frozen lineage and implementation, not just names.
    sources=paths+[cfg['pipeline_config'],cfg['parent_data_config'],
        pipeline['final_estimator_config'].split(':')[0],str(Path(cfg['family_root'])/'freeze_receipt.json'),
        'sdgm/deferred_locator_adaptation.py','sdgm/deferred_locator_training.py',
        'sdgm/deferred_locator_protocol.py','scripts/train_deferred_locator.py','sdgm/deferred_refinement.py',
        'sdgm/coarse.py','sdgm/local_refinement.py','sdgm/os_family_data.py',
        'sdgm/raw_tiles.py','sdgm/geometry.py','sdgm/deferred_contracts.py',
        'sdgm/locator_training_history.py',str(Path(cfg['family_root'])/'native256_train.jsonl')]
    return pipeline,model,legacy,dataset,{p:sha256_file(p) for p in sources}


def train(cfg,device_name,resume=False):
    training_guard(cfg)
    execution=configure_execution(cfg,device_name)
    import hashlib
    import random
    import numpy as np
    import torch
    from torch.utils.data import default_collate
    from sdgm.continuation_diagnostics import state_digest
    from sdgm.deferred_identity import digest_json
    from sdgm.deferred_locator_adaptation import paired_locators
    from sdgm.deferred_locator_protocol import frozen_inputs
    from sdgm.deferred_locator_training import supervised_loss,candidate_diagnostics
    from sdgm.raw_lineage import sha256_file
    t=cfg['training'];root=Path(t['output'])
    if root.exists() and not resume:raise FileExistsError('Fresh output required; smoke weights never reused')
    if resume and not (root/'last.pt').exists():raise FileNotFoundError('Missing resume checkpoint')
    random.seed(t['seed']);np.random.seed(t['seed']);torch.manual_seed(t['seed'])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(t['seed'])
    torch.backends.cudnn.benchmark=False
    device=torch.device(device_name)
    if device.type=='cuda':torch.cuda.set_device(device)
    pipeline,model,legacy,data,sources=runtime(cfg,device)
    if cfg['data_policy'].get('use_full_train_split'):
        if len(data)!=cfg['data_policy']['expected_train_pairs'] or len({r['family_id'] for r in data.records})!=cfg['data_policy']['expected_train_families']:
            raise ValueError('Full train split count/family contract mismatch')
    models={k:m.to(device) for k,m in paired_locators(legacy,pipeline).items()}
    initial={k:state_digest(m.state_dict()) for k,m in models.items()}
    if len(set(initial.values()))!=1:raise RuntimeError('Paired initial weights differ')
    frozen_before=dict(encoder=state_digest(model.state_dict()),legacy=state_digest(legacy.state_dict()),
        per_mode={k:state_digest({n:v for n,v in m.state_dict().items() if not dict(m.named_parameters()).get(n,torch.empty(0)).requires_grad}) for k,m in models.items()})
    optimizer_flags=({k:execution['optimizer_'+k] for k in ['foreach','fused']} if execution else {})
    optimizers={k:torch.optim.AdamW(m.trainable_parameters(),lr=t['learning_rate'],weight_decay=t['weight_decay'],betas=tuple(t['betas']),**optimizer_flags) for k,m in models.items()}
    schedule=Schedule(len(data),t['batch_size'],t['queries_per_pair'],t['sampler_seed'])
    progress=dict(iterations=0,optimizer_updates=0,skipped_updates=0)
    schedule_sha='0'*64
    if resume:
        saved=torch.load(root/'last.pt',map_location='cpu',weights_only=False)
        if saved['config']!=cfg or saved['sources']!=sources or saved['frozen_before']!=frozen_before or saved['initial']!=initial:raise ValueError('Resume context/weights/config changed')
        for name,m in models.items():m.load_state_dict(saved['locators'][name]);optimizers[name].load_state_dict(saved['optimizers'][name])
        progress=saved['progress'];schedule_sha=saved['schedule_sha256'];schedule.load_state_dict(saved['schedule']);_restore_rng(saved['rng'])
        if (any(type(v) is not int or v<0 for v in progress.values()) or
            progress['iterations']!=progress['optimizer_updates']+progress['skipped_updates']):raise ValueError('Invalid update counters')
        from sdgm.locator_training_history import recover_training_history
        recovery=recover_training_history(root/'training.jsonl',progress,schedule_sha)
        (root/'resume_history_receipt.json').write_text(json.dumps(recovery,indent=2)+'\n')
    root.mkdir(parents=True,exist_ok=True)
    if not resume:
        if any(opt.state for opt in optimizers.values()):raise RuntimeError('Fresh optimizer unexpectedly has state')
        if cfg.get('initialization',{}).get('preserve_untrained_initial_locators'):
            torch.save(dict(locators={k:m.state_dict() for k,m in models.items()},initial=initial,config=cfg,
                optimizer_updates=0,optimizer_states_empty=True,sources=sources),root/'initial_locators.pt')
    import platform
    environment=dict(device=str(device),gpu_name=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        gpu_uuid=str(torch.cuda.get_device_properties(device).uuid) if device.type=='cuda' else None,
        torch=torch.__version__,cuda=torch.version.cuda,python=platform.python_version(),
        execution=execution,actual_cpu_threads=torch.get_num_threads(),dtype=str(torch.get_default_dtype()),
        amp_used=False,actual_deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        actual_matmul_precision=torch.get_float32_matmul_precision(),actual_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        actual_cudnn_tf32=torch.backends.cudnn.allow_tf32,actual_cudnn_deterministic=torch.backends.cudnn.deterministic,
        actual_optimizer_flags={k:{flag:opt.param_groups[0][flag] for flag in ['foreach','fused']} for k,opt in optimizers.items()},
        train_pairs=len(data),train_families=len({r['family_id'] for r in data.records}),
        fresh_initialization=not resume,initial=initial,run_config_sha256=digest_json(cfg),
        gpu_backward_or_resume_bitwise_claim=False)
    (root/('resume_environment.json' if resume else 'start_receipt.json')).write_text(json.dumps(environment,indent=2)+'\n')
    (root/'locked_protocol.json').write_text(json.dumps(cfg,indent=2)+'\n')
    (root/'parameter_contract.json').write_text(json.dumps({k:m.parameter_contract() for k,m in models.items()},indent=2)+'\n')

    def audit_frozen():
        if model.training or legacy.training or any(p.grad is not None for m in [model,legacy] for p in m.parameters()):raise RuntimeError('Frozen encoder/legacy contract violated')
        if frozen_before['encoder']!=state_digest(model.state_dict()) or frozen_before['legacy']!=state_digest(legacy.state_dict()):raise RuntimeError('Frozen external state changed')
        for name,m in models.items():
            parameters=dict(m.named_parameters())
            actual={n:v for n,v in m.state_dict().items() if not parameters.get(n,torch.empty(0)).requires_grad}
            if state_digest(actual)!=frozen_before['per_mode'][name]:raise RuntimeError('Frozen locator state changed')
            if any(p.grad is not None for p in m.parameters() if not p.requires_grad):raise RuntimeError('Gradient reached frozen locator')
        if sources!={p:sha256_file(p) for p in sources}:raise RuntimeError('Frozen sources changed')

    def checkpoint(log):
        audit_frozen();log.flush()
        if any(c!=progress['optimizer_updates']-start_updates for c in optimizer_calls.values()):raise RuntimeError('Optimizer call count disagrees with actual update budget')
        torch.save(dict(config=cfg,sources=sources,locators={k:m.state_dict() for k,m in models.items()},
            optimizers={k:o.state_dict() for k,o in optimizers.items()},initial=initial,
            frozen_before=frozen_before,schedule=schedule.state_dict(),rng=_rng_state(device),
            progress=progress.copy(),schedule_sha256=schedule_sha),root/'last.tmp.pt')
        (root/'last.tmp.pt').replace(root/'last.pt')

    import time
    if device.type=='cuda':torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
    train_start=time.perf_counter();start_updates=progress['optimizer_updates'];optimizer_calls={k:0 for k in optimizers};hooks=[]
    for name,opt in optimizers.items():
        def record_step(optimizer,args,kwargs,name=name):optimizer_calls[name]+=1
        hooks.append(opt.register_step_post_hook(record_step))
    (root/'frozen_before.json').write_text(json.dumps(frozen_before,indent=2)+'\n')
    (root/'sources_before.json').write_text(json.dumps(sources,indent=2)+'\n')
    with (root/'training.jsonl').open('a') as log:
        while progress['optimizer_updates']<t['budget']['target']:
            if progress['iterations']>=t['budget']['max_iterations']:
                checkpoint(log)
                (root/'completion.json').write_text(json.dumps(dict(completed=False,reason='max_iterations_before_update_budget',**progress))+'\n')
                raise RuntimeError('Safety cap reached; budget INCOMPLETE, no threshold/budget changes')
            epoch,indices,query=schedule.next();data.set_epoch(epoch)
            batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in default_collate([data[i] for i in indices]).items()}
            args,truth=frozen_inputs(model,batch,query.to(device))
            rows,skipped,norms=paired_step(models,optimizers,args,truth,cfg['loss'],t['gradient_clip'])
            if not skipped:progress['optimizer_updates']+=1
            else:progress['skipped_updates']+=1
            progress['iterations']+=1
            event=dict(epoch=epoch,indices=indices,sample_ids=batch['id'],family_ids=batch['family_id'],query_indices=query.tolist(),
                transform_seeds=[data.transform_record(i)['transform_seed'] for i in indices],
                candidate_digest=state_digest(dict(xy=args['candidate_xy'],valid=args['candidate_valid'],ids=truth['candidate_id'])))
            schedule_sha=hashlib.sha256((schedule_sha+digest_json(event)).encode()).hexdigest()
            row=dict(**progress,skipped_update=skipped,modes=rows,gradient_norms=norms,
                schedule=event,schedule_sha256=schedule_sha)
            log.write(json.dumps(row,allow_nan=False)+'\n')
            if progress['iterations']%t['checkpoint_every_iterations']==0 or progress['optimizer_updates']==t['budget']['target']:
                checkpoint(log);print(json.dumps(dict(**progress,schedule_sha256=schedule_sha)),flush=True)
    audit_frozen()
    if device.type=='cuda':torch.cuda.synchronize(device)
    for hook in hooks:hook.remove()
    (root/'frozen_after.json').write_text(json.dumps(frozen_before,indent=2)+'\n')
    (root/'sources_after.json').write_text(json.dumps({p:sha256_file(p) for p in sources},indent=2)+'\n')
    (root/'completion.json').write_text(json.dumps(dict(completed=True,**progress,paired_update_counts_equal=True,
        initial=initial,final={k:state_digest(m.state_dict()) for k,m in models.items()},frozen_unchanged=True,
        validation_read=False,sealed_test=False,quality_gate=False,schedule_sha256=schedule_sha,
        optimizer_step_calls_this_invocation=optimizer_calls,execution=execution,train_pairs=len(data),
        wall_seconds=time.perf_counter()-train_start,
        peak_cuda_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
        initial_locators_checkpoint_preserved=(root/'initial_locators.pt').exists(),
        gpu_backward_or_resume_bitwise_claim=False,evaluation_started=False),indent=2)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/deferred_locator_training.json')
    p.add_argument('--phase',choices=['plan','train'],default='plan');p.add_argument('--device',default='cuda:6');p.add_argument('--resume',action='store_true')
    args=p.parse_args();cfg=json.loads(Path(args.config).read_text());validate_config(cfg)
    if args.phase=='train':train(cfg,args.device,args.resume)
    else:print(json.dumps(dict(config=cfg,optimizer_created=False,optimizer_updates=0,weights_written=False,
        data_loaded=False,status='IMPLEMENTED_NOT_TRAINED; proposed settings pending code review'),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
