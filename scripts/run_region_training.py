"""Real-update smoke and paired structural-region training; no GT in inference.

Training calls the router directly, NOT no_grad-decorated run_matching.
Historical review config remains immutable; this run has explicit authorization.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from sdgm.coarse import sample_support
from sdgm.continuation_diagnostics import state_digest
from sdgm.io import save_json, save_jsonl
from sdgm.local_refinement import LocalEvidenceRefiner, frozen_pyramid
from sdgm.raw_lineage import sha256_file
from sdgm.region_routing_config import load_region_config, build_region_variants
from sdgm.structure_region_routing import retrieval_mass_loss
from scripts.run_matching_foundation import runtime
from scripts.train_structure_smoke import prepare, geometry_for


NAMES = ('region_learned', 'region_spatial')


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(s):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch'].cpu()); torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']])


class PairedSampler:
    """Explicit resumable epoch/permutation cursor; no hidden DataLoader state."""
    def __init__(self, length, batch_size, seed):
        self.length=length; self.batch_size=batch_size
        self.generator=torch.Generator().manual_seed(seed)
        self.epoch=0; self.order=[]; self.position=0

    def next(self):
        if self.position==len(self.order):
            self.epoch+=1; self.order=torch.randperm(self.length,generator=self.generator).tolist(); self.position=0
        ids=self.order[self.position:self.position+self.batch_size]; self.position+=len(ids)
        return self.epoch,ids

    def state_dict(self):
        return dict(length=self.length,batch_size=self.batch_size,epoch=self.epoch,order=self.order,position=self.position,generator=self.generator.get_state())

    def load_state_dict(self,s):
        assert self.length==s['length'] and self.batch_size==s['batch_size']
        self.epoch=s['epoch'];self.order=s['order'];self.position=s['position'];self.generator.set_state(s['generator'].cpu())


def optimizer(module,cfg):
    t=cfg['training']
    return torch.optim.AdamW(module.parameters(),lr=t['learning_rate'],weight_decay=t['weight_decay'],betas=tuple(t['betas']))


def setup(cfg):
    foundation=json.loads(Path(cfg['foundation_config']).read_text())
    region=load_region_config(cfg['region_config'])
    base,semantic,parent,device,model,context,projection,train=runtime(foundation)
    path=Path(foundation['output'])/'training/shared_refiner.pt'
    assert sha256_file(path)==region['frozen_shared_refiner_sha256']
    refiner=LocalEvidenceRefiner(foundation['refiner']).to(device)
    refiner.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['head'])
    refiner.requires_grad_(False).eval()
    # Context flags preserve the historical no_grad inference kernel. It is
    # never part of any optimizer and never called with grad enabled here.
    frozen=dict(structure=model,context=context,refiner=refiner)
    sources=[cfg['foundation_config'],cfg['region_config'],base['structural_checkpoint'],foundation['structure_context_checkpoint'],str(path),str(Path(semantic['family_root'])/'freeze_receipt.json')]
    sources={p:sha256_file(p) for p in sources}
    return foundation,region,semantic,parent,device,model,context,projection,refiner,train,frozen,sources


def digests(frozen):
    # state_dict covers learned parameters AND buffers/running statistics.
    return {name:state_digest(m.state_dict()) for name,m in frozen.items()}


def assert_frozen(frozen,before,sources):
    assert digests(frozen)==before, 'Frozen parameters or buffers changed'
    assert all(not m.training for m in frozen.values()), 'Frozen module left eval mode'
    assert all(p.grad is None for m in frozen.values() for p in m.parameters())
    assert sources=={p:sha256_file(p) for p in sources}, 'Frozen source file changed'


@torch.no_grad()
def inputs(model,batch,parent):
    p=frozen_pyramid(model,batch['optical'],batch['sar'])
    mo=sample_support(batch['source_support'],model.target_pixel_xy,model.image_hw).reshape(-1,*model.feature_hw)
    ms=sample_support(batch['target_support'],model.target_pixel_xy,model.image_hw).reshape_as(mo)
    query=sample_support(batch['source_support'],model.source_pixel_xy,model.image_hw)
    args=(p['optical8'],p['sar8'],model.source_pixel_xy[None].expand(len(mo),-1,-1),mo,ms,p['scores'])
    return args,query,geometry_for(model,batch,parent)


def forward(module,data):
    args,query,g=data
    # Intentionally grad-enabled: no call to evaluation-only run_matching.
    output=module(*args,source_query_valid=query)
    loss,status=retrieval_mass_loss(output,g['positive'],g['supervised'])
    return output,loss,status


def gradient_components(module):
    groups=dict(phi_optical=module.optical.phi,phi_sar=module.sar.phi,compatibility_optical=module.compatibility_o,compatibility_sar=module.compatibility_s)
    if module.learn_content:groups.update(assignment_optical=module.optical.assignment,assignment_sar=module.sar.assignment)
    groups={k:list(m.parameters()) for k,m in groups.items()};groups['strength']=[module.raw_strength]
    result={}
    for k,parameters in groups.items():
        grad=[p.grad for p in parameters]
        if any(g is None or not torch.isfinite(g).all() for g in grad):raise FloatingPointError('Missing/nonfinite gradient: '+k)
        result[k]=float(torch.sqrt(sum(g.detach().double().square().sum() for g in grad)))
    return result


def step(module,opt,data,cfg):
    module.train(); opt.zero_grad(set_to_none=True)
    out,loss,status=forward(module,data)
    if status['skip_update']:return dict(skipped=True,valid_queries=0)
    loss.backward();components=gradient_components(module)
    norm=torch.nn.utils.clip_grad_norm_(module.parameters(),cfg['training']['gradient_clip'],error_if_nonfinite=True)
    opt.step()
    row=dict(skipped=False,loss=float(loss.detach()),valid_queries=status['valid_queries'],empty_positive=status['empty_positive'],gradient_norm=float(norm),gradient_components=components,
        alpha=float(out['alpha'].detach()),bias_rms=float(out['routing_bias'].detach().square().mean().sqrt()),bias_max=float(out['routing_bias'].detach().abs().max()))
    for side in ['optical','sar']:
        r=out[side+'_regions']
        row[side]=dict(entropy=float(r['entropy_mean'].detach().mean()),empty_slots=int(r['empty_slots'].sum()),occupancy_min=float(r['occupancy'].detach().min()),occupancy_max=float(r['occupancy'].detach().max()))
    return row


def common_digest(modules):
    states=[m.state_dict() for m in modules.values()]
    common=sorted(set(states[0])&set(states[1]))
    for k in common:
        assert torch.equal(states[0][k],states[1][k]),'Common initial value differs: '+k
        assert states[0][k].data_ptr()!=states[1][k].data_ptr(),'Shared parameter storage: '+k
    return state_digest({k:states[0][k] for k in common})


def pack(modules,opts,step_count,sampler,cfg,initial):
    return dict(routers={k:m.state_dict() for k,m in modules.items()},optimizers={k:o.state_dict() for k,o in opts.items()},step=step_count,sampler=sampler.state_dict(),rng=rng_state(),config=cfg,initial=initial)


def compare_state(a,b,atol,rtol):
    maximum=0.
    def compare(x,y):
        nonlocal maximum
        if isinstance(x,torch.Tensor):
            if x.is_floating_point():
                x=x.cpu();y=y.cpu()
                torch.testing.assert_close(x,y,atol=atol,rtol=rtol)
                difference=(x-y).abs();difference=difference[torch.isfinite(difference)]
                if difference.numel():maximum=max(maximum,float(difference.max()))
            else:assert torch.equal(x.cpu(),y.cpu())
        elif isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x:compare(x[k],y[k])
        elif isinstance(x,(tuple,list)):
            assert len(x)==len(y)
            for p,q in zip(x,y):compare(p,q)
        else:assert x==y
    compare(a,b)
    return dict(bitwise=state_digest(a)==state_digest(b),max_absolute_difference=maximum,atol=atol,rtol=rtol)


def smoke(cfg):
    root=Path(cfg['output'])
    if root.exists():raise FileExistsError('Never overwrite run evidence')
    f,r,s,parent,device,model,context,projection,refiner,train,frozen,sources=setup(cfg)
    root.mkdir(parents=True);save_json(root/'locked_protocol.json',cfg);save_json(root/'locked_region_config.json',r);save_json(root/'locked_foundation_config.json',f)
    before=digests(frozen);save_json(root/'frozen_sources.json',sources)
    groups={}
    for i,row in enumerate(train.records):groups.setdefault(row['family_id'],[]).append(i)
    rng=np.random.default_rng(cfg['smoke']['selection_seed'])
    ids=sorted(int(rng.choice(groups[g])) for g in rng.choice(sorted(groups),cfg['smoke']['families'],replace=False))
    train.set_epoch(1);save_jsonl(root/'smoke_samples.jsonl',[dict(index=i,**train.records[i]) for i in ids]);save_jsonl(root/'smoke_transforms.jsonl',[train.transform_record(i) for i in ids])
    cache=[]
    for start in range(0,len(ids),cfg['smoke']['batch_size']):
        batch=prepare(default_collate([train[i] for i in ids[start:start+cfg['smoke']['batch_size']]]),device)
        cache.append(inputs(model,batch,parent))
    seed_all(cfg['smoke']['seed']);modules={k:m.to(device) for k,m in build_region_variants(r).items()};common=common_digest(modules)
    opts={k:optimizer(m,cfg) for k,m in modules.items()};initial={k:copy.deepcopy(m.state_dict()) for k,m in modules.items()}
    sampler=PairedSampler(len(cache),1,cfg['training']['sampler_seed'])
    @torch.no_grad()
    def assess():
        return {k:float(np.mean([float(forward(m,data)[1]) for data in cache])) for k,m in modules.items()}
    first=assess();logs=[]
    for i in range(1,cfg['smoke']['steps']+1):
        _,selected=sampler.next();data=cache[selected[0]]
        logs.append(dict(step=i,**{k:step(m,opts[k],data,cfg) for k,m in modules.items()}))
    last=assess();save_jsonl(root/'smoke_training.jsonl',logs)
    checkpoint=root/'smoke_checkpoint.pt';torch.save(pack(modules,opts,cfg['smoke']['steps'],sampler,cfg,common),checkpoint)
    updated={}
    for k,m in modules.items():
        updated[k]={n:float((p-initial[k][n]).abs().max()) for n,p in m.named_parameters()}
        assert all(v>0 for v in updated[k].values()), 'A trainable parameter did not update'
        assert last[k]<first[k], 'Smoke loss failed to respond'
        for row in logs:
            assert all(v>0 for v in row[k]['gradient_components'].values())
    # Uninterrupted continuation and a true disk reload use the same complete
    # optimizer/RNG/sampler state. Candidate IDs are independently checked.
    reference={}
    for j in range(cfg['smoke']['resume_steps']):
        _,selected=sampler.next();data=cache[selected[0]]
        for k,m in modules.items():step(m,opts[k],data,cfg)
    with torch.no_grad():
        for k,m in modules.items():
            out,_,_=forward(m,cache[0]);reference[k]={n:out[n].clone() for n in ['mixed_scores','candidate_indices','candidate_valid']}
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    restored={k:m.to(device) for k,m in build_region_variants(r).items()};restored_opts={k:optimizer(m,cfg) for k,m in restored.items()}
    for k in restored:restored[k].load_state_dict(saved['routers'][k]);restored_opts[k].load_state_dict(saved['optimizers'][k])
    replay=PairedSampler(len(cache),1,0);replay.load_state_dict(saved['sampler']);restore_rng(saved['rng'])
    for j in range(cfg['smoke']['resume_steps']):
        _,selected=replay.next();data=cache[selected[0]]
        for k,m in restored.items():step(m,restored_opts[k],data,cfg)
    checks={}
    for k in restored:
        checks[k]=dict(parameters=compare_state(modules[k].state_dict(),restored[k].state_dict(),cfg['smoke']['resume_atol'],cfg['smoke']['resume_rtol']),
            optimizer=compare_state(opts[k].state_dict(),restored_opts[k].state_dict(),cfg['smoke']['resume_atol'],cfg['smoke']['resume_rtol']))
        with torch.no_grad():
            out,_,_=forward(restored[k],cache[0]);checks[k]['outputs']=compare_state(reference[k],{n:out[n] for n in reference[k]},cfg['smoke']['resume_atol'],cfg['smoke']['resume_rtol'])
        assert torch.equal(reference[k]['candidate_indices'],out['candidate_indices'])
    assert state_digest(sampler.state_dict())==state_digest(replay.state_dict())
    assert_frozen(frozen,before,sources)
    save_json(root/'smoke_response.json',dict(passed=True,before_loss=first,after_loss=last,updates_before_checkpoint=cfg['smoke']['steps'],continuation_updates=cfg['smoke']['resume_steps'],
        parameter_max_changes=updated,resume=checks,sampler_exact=True,common_initial_digest=common,frozen_parameters_and_buffers_before=before,frozen_parameters_and_buffers_after=digests(frozen),
        frozen_gradients_absent=True,finite_nonzero_component_gradients=True,training_entry='direct router + retrieval_mass_loss,not run_matching',formal_reset_required=True,validation_used=False))
    print(json.dumps(dict(stage='smoke_passed',before=first,after=last,resume=checks)),flush=True)


def train_paired(cfg,resume=False):
    root=Path(cfg['output']);assert json.loads((root/'locked_protocol.json').read_text())==cfg
    assert json.loads((root/'smoke_response.json').read_text())['passed']
    out=root/'training'
    if out.exists() and not resume:raise FileExistsError('Use --resume for existing training')
    f,r,s,parent,device,model,context,projection,refiner,train,frozen,sources=setup(cfg)
    out.mkdir(exist_ok=True);before=digests(frozen)
    seed_all(cfg['training']['seed']);modules={k:m.to(device) for k,m in build_region_variants(r).items()};initial=common_digest(modules)
    opts={k:optimizer(m,cfg) for k,m in modules.items()};sampler=PairedSampler(len(train),cfg['training']['batch_size'],cfg['training']['sampler_seed'])
    start_step=0
    if resume:
        saved=torch.load(out/'last.pt',map_location='cpu',weights_only=False);assert saved['config']==cfg and saved['initial']==initial
        for k in modules:modules[k].load_state_dict(saved['routers'][k]);opts[k].load_state_dict(saved['optimizers'][k])
        sampler.load_state_dict(saved['sampler']);restore_rng(saved['rng']);start_step=saved['step']
        # Discard only uncheckpointed logs; updates after checkpoint replay.
        for name in ['training.jsonl','shared_schedule.jsonl']:
            p=out/name;lines=[l for l in p.read_text().splitlines() if json.loads(l)['step']<=start_step];p.write_text('\n'.join(lines)+'\n')
    else:
        torch.save(pack(modules,opts,0,sampler,cfg,initial),out/'initial.pt')
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats(device)
    with (out/'training.jsonl').open('a') as log,(out/'shared_schedule.jsonl').open('a') as schedule:
        for i in range(start_step+1,cfg['training']['steps']+1):
            epoch,ids=sampler.next();train.set_epoch(epoch)
            batch=prepare(default_collate([train[j] for j in ids]),device);data=inputs(model,batch,parent)
            record=dict(step=i,epoch=epoch,indices=ids,sample_ids=batch['id'],transform_seeds=[train.transform_record(j)['transform_seed'] for j in ids])
            schedule.write(json.dumps(record)+'\n')
            row=dict(step=i,epoch=epoch,**{k:step(m,opts[k],data,cfg) for k,m in modules.items()})
            if any(row[k]['skipped'] for k in modules):raise RuntimeError('All-invalid batch: equal5000 updates would not be satisfied')
            log.write(json.dumps(row)+'\n')
            if i%100==0:
                log.flush();schedule.flush();assert_frozen(frozen,before,sources)
                save_json(out/'progress.json',dict(elapsed_this_invocation_seconds=time.perf_counter()-start,**row));print(json.dumps(dict(stage='train',**row)),flush=True)
            if i%cfg['training']['checkpoint_every']==0 or i==cfg['training']['steps']:
                torch.save(pack(modules,opts,i,sampler,cfg,initial),out/'last.tmp.pt');(out/'last.tmp.pt').replace(out/'last.pt')
    assert_frozen(frozen,before,sources)
    for k,m in modules.items():
        assert all(int(v['step'])==cfg['training']['steps'] for v in opts[k].state.values())
        torch.save(dict(router=m.state_dict(),optimizer=opts[k].state_dict(),step=cfg['training']['steps'],config=cfg,initial_common_digest=initial),out/(k+'_step05000.pt'))
    save_json(out/'completion.json',dict(completed=True,steps_per_branch=cfg['training']['steps'],seed=cfg['training']['seed'],fresh_after_smoke=True,common_initial_digest=initial,
        shared_schedule_sha256=sha256_file(out/'shared_schedule.jsonl'),same_actual_batches_and_augmentations=True,frozen_before=before,frozen_after=digests(frozen),frozen_source_sha256=sources,
        checkpoint_sha256={k:sha256_file(out/(k+'_step05000.pt')) for k in modules},
        wall_seconds_this_invocation=time.perf_counter()-start,peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,validation_used_for_training_or_selection=False,OS_test_evaluated=False,UBC_evaluated=False))
    print('Paired fixed5000 training completed',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='configs/structure_region_training.json');parser.add_argument('--phase',choices=['smoke','train','evaluate'],required=True);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    if args.phase=='smoke':smoke(cfg)
    elif args.phase=='train':train_paired(cfg,args.resume)
    else:
        from scripts.evaluate_region_foundation import evaluate
        evaluate(cfg)


if __name__=='__main__':main()
