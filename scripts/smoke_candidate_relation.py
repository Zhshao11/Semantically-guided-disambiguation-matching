"""Training-only real-update gate; never dispatches full training or validation."""
import argparse
import copy
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from sdgm.candidate_relation_disambiguation import CandidateRelationDisambiguation
from sdgm.candidate_relation_loss import relation_loss
from sdgm.continuation_diagnostics import state_digest
from sdgm.io import save_json,save_jsonl
from sdgm.raw_lineage import sha256_file
from sdgm.relation_training_diagnostics import UpdateProgress,budget_reached,next_context,optimization_step
from sdgm.structure_region_routing import StructuralRegionRouter
from scripts.run_region_training import setup,PairedSampler,digests,assert_frozen,seed_all,rng_state,restore_rng,compare_state
from scripts.train_candidate_relation import load_config,shared_training_batch
from scripts.train_structure_smoke import prepare


def smoke(spec):
    if not spec['smoke_authorized'] or spec['full_training_authorized']:
        raise ValueError('This entry accepts training-split smoke authorization only')
    root=Path(spec['output'])
    if root.exists():raise FileExistsError('New smoke output required; never overwrite evidence')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    torch.use_deterministic_algorithms(spec['deterministic_algorithms'])
    torch.backends.cudnn.deterministic=spec['deterministic_algorithms']
    cfg=load_config(spec['base_config']);assert cfg['training_authorized'] is False
    cfg=copy.deepcopy(cfg);cfg['training_entry']['batch_size']=spec['batch_size']
    foundation,region,semantic,parent,device,model,context,projection,refiner,data,frozen,sources=setup(cfg)
    assert sha256_file(cfg['region_checkpoint'])==cfg['region_checkpoint_sha256']
    router=StructuralRegionRouter(**region['module']).to(device)
    saved=torch.load(cfg['region_checkpoint'],map_location='cpu',weights_only=False);assert saved['step']==5000
    router.load_state_dict(saved['router']);router.eval()
    frozen['region_router']=router;sources[cfg['region_checkpoint']]=cfg['region_checkpoint_sha256']
    before=digests(frozen)
    groups={}
    for i,row in enumerate(data.records):groups.setdefault(row['family_id'],[]).append(i)
    rng=np.random.default_rng(spec['selection_seed'])
    ids=sorted(int(rng.choice(groups[f])) for f in rng.choice(sorted(groups),spec['families'],replace=False))
    data.set_epoch(spec['fixed_augmentation_epoch'])
    seed_all(spec['module_seed']);module=CandidateRelationDisambiguation(cfg).to(device)
    initial=copy.deepcopy(module.state_dict())
    def optimizer(m):
        t=cfg['training_entry'];return torch.optim.AdamW(m.parameters(),lr=t['learning_rate'],weight_decay=t['weight_decay'],betas=tuple(t['betas']))
    opt=optimizer(module);progress=UpdateProgress();sampler=PairedSampler(len(ids),spec['batch_size'],spec['sampler_seed'])
    root.mkdir(parents=True);save_json(root/'locked_smoke_protocol.json',spec);save_json(root/'locked_module_config.json',cfg)
    save_jsonl(root/'train_samples.jsonl',[dict(dataset_index=i,**data.records[i]) for i in ids])
    save_jsonl(root/'fixed_transforms.jsonl',[data.transform_record(i) for i in ids])
    save_json(root/'frozen_sources.json',sources)
    rows=[];schedule=[];replay_rows=[];resume_check=None;forced_rejection=None

    def batch_pass(m,o,p,s,record,inject_skip=False):
        epoch,pos=s.next();indices=[ids[i] for i in pos]
        batch=prepare(default_collate([data[i] for i in indices]),device)
        ctx=next_context('training_smoke',epoch,p)
        inputs,geometry,controls,control_valid,choose=shared_training_batch(model,context,projection,router,batch,parent,cfg,ctx)
        supervised=geometry['supervised']
        if inject_skip:
            supervised=torch.zeros_like(supervised);control_valid=torch.zeros_like(control_valid)
        m.train();o.zero_grad(set_to_none=True)
        output=m(**inputs)
        loss,detail=relation_loss(output,inputs,batch['matrix'],supervised,controls,control_valid,cfg['loss'])
        row=optimization_step(m,o,output,detail,loss,p,cfg['training_entry']['gradient_clip'],cfg['module']['quality_probability_threshold'])
        row['deliberate_skip_counter_probe']=inject_skip
        row['all_quality_failed_but_updated']=bool(row['rejection']['all_quality_failed_samples']==row['batch_samples'] and not row['skip_update'])
        plan=dict(**p.state_dict(),sample_ids=batch['id'],dataset_indices=indices,sampling_context=ctx,
                  generators=['A' if v else 'R' for v in choose.tolist()],
                  fixed_augmentation_epoch=spec['fixed_augmentation_epoch'],transform_seeds=[data.transform_record(i)['transform_seed'] for i in indices])
        if record:rows.append(row);schedule.append(plan)
        return row,plan,(inputs,batch,supervised,controls,control_valid)

    def checkpoint(path,m,o,p,s,last_context):
        torch.save(dict(module=m.state_dict(),optimizer=o.state_dict(),step=p.iterations,**p.state_dict(),
                        sampler=s.state_dict(),rng=rng_state(),sampling_context=last_context,
                        config=cfg,smoke_protocol=spec,budget=spec['budget']),path)

    @torch.no_grad()
    def assess(m):
        m.eval();values=[]
        for start in range(0,len(ids),spec['batch_size']):
            indices=ids[start:start+spec['batch_size']]
            batch=prepare(default_collate([data[i] for i in indices]),device)
            ctx=dict(phase='fixed_training_smoke_monitor',version=1)
            inputs,g,control,valid,_=shared_training_batch(model,context,projection,router,batch,parent,cfg,ctx)
            output=m(**inputs);loss,d=relation_loss(output,inputs,batch['matrix'],g['supervised'],control,valid,cfg['loss'])
            values.append(dict(total=float(loss),**{k:float(d[k]) for k in ['initial','conditional','rank','quality']}))
        return {key:float(np.mean([v[key] for v in values])) for key in values[0]}

    first=assess(module);start=time.perf_counter();torch.cuda.reset_peak_memory_stats(device)
    while not budget_reached(progress,spec['budget']):
        if progress.iterations>=spec['budget']['max_iterations']:raise RuntimeError('Smoke iteration safety bound reached')
        inject=bool(spec['counter_probe']['enabled'] and progress.optimizer_updates==spec['counter_probe']['after_optimizer_updates'] and progress.skipped_updates==0)
        row,plan,payload=batch_pass(module,opt,progress,sampler,True,inject)
        if forced_rejection is None:
            # A backward-only probe on a COPY of the network with an always-low
            # quality head. The actual head, thresholds, optimizer and counters
            # are untouched. Uses the same real training batch and labels.
            probe=copy.deepcopy(module);probe.zero_grad(set_to_none=True)
            with torch.no_grad():probe.hypothesis_quality.weight.zero_();probe.hypothesis_quality.bias.fill_(-100)
            inputs,batch,supervised,control,valid=payload
            out=probe(**inputs);loss,d=relation_loss(out,inputs,batch['matrix'],supervised,control,valid,cfg['loss']);loss.backward()
            assert (out['selected_hypothesis']==-1).all() and not out['selected_valid'].any()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in probe.parameters())
            forced_rejection=dict(passed=True,training_sample_ids=batch['id'],valid_hypotheses=int(out['hypothesis_valid'].sum()),
                supervised_queries=d['supervised_queries'],loss=float(loss.detach()),initial_head_gradient_norm=float(probe.initial_candidate.weight.grad.norm()),
                condition_head_gradient_norm=float(probe.condition_candidate.weight.grad.norm()) if probe.condition_candidate.weight.grad is not None else None,
                all_pairs_rejected=True,finite_gradients=True,optimizer_steps=0,
                intervention='quality head forced low on temporary copy for backward-only gate test; main parameters and all thresholds unchanged')
            assert not d['skip_update'] and forced_rejection['initial_head_gradient_norm']>0
            del probe,out,loss,d
        if progress.optimizer_updates==spec['checkpoint_at_optimizer_updates'] and resume_check is None:
            checkpoint(root/'resume_checkpoint.pt',module,opt,progress,sampler,plan['sampling_context'])
            references=[];reference_plans=[]
            for _ in range(spec['resume_optimizer_updates']):
                a,b,payload=batch_pass(module,opt,progress,sampler,True);references.append(a);reference_plans.append(b)
                assert not a['skip_update']
            saved=torch.load(root/'resume_checkpoint.pt',map_location='cpu',weights_only=False)
            restored=CandidateRelationDisambiguation(cfg).to(device);restored_opt=optimizer(restored)
            restored.load_state_dict(saved['module']);restored_opt.load_state_dict(saved['optimizer'])
            restored_progress=UpdateProgress.from_checkpoint(saved)
            restored_sampler=PairedSampler(len(ids),spec['batch_size'],0);restored_sampler.load_state_dict(saved['sampler']);restore_rng(saved['rng'])
            restored_plans=[]
            for _ in range(spec['resume_optimizer_updates']):
                a,b,_=batch_pass(restored,restored_opt,restored_progress,restored_sampler,False);replay_rows.append(a);restored_plans.append(b)
            assert reference_plans==restored_plans and progress.state_dict()==restored_progress.state_dict()
            assert state_digest(sampler.state_dict())==state_digest(restored_sampler.state_dict())
            resume_check=dict(parameters=compare_state(module.state_dict(),restored.state_dict(),spec['resume_atol'],spec['resume_rtol']),
                optimizer=compare_state(opt.state_dict(),restored_opt.state_dict(),spec['resume_atol'],spec['resume_rtol']),
                diagnostics=compare_state(references,replay_rows,spec['resume_atol'],spec['resume_rtol']),
                checkpoint_counts={k:saved[k] for k in ['iterations','optimizer_updates','skipped_updates']},
                continued_counts=progress.state_dict(),reloaded_counts=restored_progress.state_dict(),
                same_samples_context_and_augmentation=True,sampler_state_exact=True,
                additional_optimizer_calls_for_independent_replay=spec['resume_optimizer_updates'])
            with torch.no_grad():
                out1=module(**payload[0]);out2=restored(**payload[0])
                keys=['initial_logits','conditional_logits','hypothesis_affine','hypothesis_valid','selected_hypothesis','selected_candidate','selected_valid']
                resume_check['outputs']=compare_state({k:out1[k] for k in keys},{k:out2[k] for k in keys},spec['resume_atol'],spec['resume_rtol'])
            save_json(root/'resume_check.json',resume_check);save_jsonl(root/'uninterrupted_continuation.jsonl',references);save_jsonl(root/'reloaded_continuation.jsonl',replay_rows)
            del restored,restored_opt,out1,out2
        if progress.optimizer_updates%10==0:
            assert_frozen(frozen,before,sources)
            save_json(root/'progress.json',dict(**progress.state_dict(),elapsed_seconds=time.perf_counter()-start,last=row))
            print(json.dumps(dict(stage='training_smoke',**progress.state_dict(),loss=row['loss'],no_hypothesis=row['no_hypothesis_samples'],all_quality_failed=row['rejection']['all_quality_failed_samples'])),flush=True)
    last=assess(module);assert resume_check is not None
    assert_frozen(frozen,before,sources)
    changes={name:float((p.detach().cpu()-initial[name].cpu()).abs().max()) for name,p in module.named_parameters()}
    groups={}
    for name in rows[0]['gradients']:
        applicable=[r['gradients'][name] for r in rows if not r['skip_update'] and r['gradients'][name]['corresponding_supervision_available']]
        groups[name]=dict(supervised_updates=len(applicable),finite=all(r['finite'] for r in applicable),
                          nonzero_supervised_updates=sum(r['norm']>0 for r in applicable),max_gradient_norm=max((r['norm'] for r in applicable),default=0.),
                          parameter_max_change=max(v for k,v in changes.items() if k.startswith(name+'.')))
        assert applicable and groups[name]['nonzero_supervised_updates']>0 and groups[name]['parameter_max_change']>0,name
    checkpoint(root/'smoke_last.pt',module,opt,progress,sampler,schedule[-1]['sampling_context'])
    save_jsonl(root/'training.jsonl',rows);save_jsonl(root/'schedule.jsonl',schedule)
    save_json(root/'forced_quality_rejection_backward.json',forced_rejection)
    save_json(root/'parameter_changes.json',changes)
    save_json(root/'completion.json',dict(passed=True,**progress.state_dict(),step=progress.iterations,budget=spec['budget'],budget_completed=True,
        primary_optimizer_updates=progress.optimizer_updates,additional_replay_optimizer_updates=spec['resume_optimizer_updates'],
        total_optimizer_step_calls_executed=progress.optimizer_updates+spec['resume_optimizer_updates'],
        deliberate_counter_probe_skips=sum(r['deliberate_skip_counter_probe'] for r in rows),natural_skips=sum(r['skip_update'] and not r['deliberate_skip_counter_probe'] for r in rows),
        actual_all_quality_failed_but_updated_batches=sum(r['all_quality_failed_but_updated'] for r in rows),
        before_fixed_training_monitor=first,after_fixed_training_monitor=last,
        groups=groups,resume=resume_check,forced_quality_rejection_backward=forced_rejection,
        frozen_before=before,frozen_after=digests(frozen),frozen_gradients_absent=True,frozen_source_sha256=sources,
        checkpoint_sha256=sha256_file(root/'smoke_last.pt'),schedule_sha256=sha256_file(root/'schedule.jsonl'),
        wall_seconds=time.perf_counter()-start,peak_cuda_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
        deterministic_algorithms=spec['deterministic_algorithms'],CUBLAS_WORKSPACE_CONFIG=os.environ['CUBLAS_WORKSPACE_CONFIG'],
        train_samples=len(ids),train_families=len({data.records[i]['family_id'] for i in ids}),
        full_training_started=False,validation_evaluated=False,OS_test_evaluated=False,UBC_evaluated=False,
        interpretation='training-only optimization and resume smoke; not module effectiveness or3px gate validation; complete training still requires a later decision'))
    print(json.dumps(dict(stage='smoke_passed',**progress.state_dict(),total_optimizer_step_calls_executed=progress.optimizer_updates+spec['resume_optimizer_updates'],before=first,after=last,resume=resume_check)),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/candidate_relation_smoke_20261130.json');a=p.parse_args()
    smoke(json.loads(Path(a.config).read_text()))


if __name__=='__main__':main()
