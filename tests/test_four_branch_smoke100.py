"""Smoke accounting/skip/resume tests; synthetic updates get a separate ledger."""
import copy
import io
import json
import os
from pathlib import Path

import pytest
import torch

from sdgm.four_branch_smoke_audit import SmokeProgress, audited_step, compare_states, has_supervision, object_digest


CONFIG=dict(auxiliary_weight=1.,initial_selection_weight=1.,final_selection_weight=1.,geometry_weight=1.,distillation_weight=1.)


def labels(queries=0,geometry=False,distillation=0):
    return dict(supervised_queries=queries,branch_assignment=torch.tensor([[geometry,False,False,False]]),
                distillation_log=dict(samples=distillation))


@pytest.mark.parametrize('detail',[labels(queries=1),labels(geometry=True),labels(distillation=1)])
def test_any_effective_supervised_component_qualifies(detail):
    assert has_supervision(detail,CONFIG)


def test_zero_loss_is_not_the_skip_criterion():
    parameter=torch.nn.Parameter(torch.tensor([1.]))
    loss=(parameter-1).square().sum()
    assert loss==0 and has_supervision(labels(queries=1),CONFIG)
    assert not has_supervision(labels(queries=1,geometry=True,distillation=1),{key:0. for key in CONFIG})


def test_no_supervision_does_not_decay_weights_or_touch_existing_momentum():
    parameter=torch.nn.Parameter(torch.tensor([1.]))
    optimizer=torch.optim.AdamW([parameter],lr=.001,weight_decay=.0001,foreach=False,fused=False)
    optimizer.state[parameter]=dict(step=torch.tensor(50.),exp_avg=torch.tensor([.2]),exp_avg_sq=torch.tensor([.1]))
    before=copy.deepcopy(optimizer.state_dict());value=parameter.detach().clone();hooks=[]
    optimizer.register_step_post_hook(lambda *args:hooks.append(True))
    optimizer.zero_grad(set_to_none=True)
    progress=SmokeProgress();result=audited_step(parameter.sum()*0,labels(),[parameter],optimizer,CONFIG,progress,1.)
    assert result['skipped'] and hooks==[]
    assert torch.equal(parameter,value) and object_digest(optimizer.state_dict())==object_digest(before)
    assert progress.state_dict()==dict(loops=1,actual_updates=0,natural_skips=1)


def test_saved_model_optimizer_schedule_and_counts_resume_same_next_batch():
    torch.manual_seed(123)
    model=torch.nn.Linear(2,1)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,foreach=False,fused=False)
    progress=SmokeProgress();counts=dict(continuous=0,replay=0)
    ledger=os.environ.get('SDGM_SMOKE_TEST_UPDATE_LEDGER')
    def hook(chain):
        def record(*args):
            counts[chain]+=1
            if ledger:
                with Path(ledger).open('a') as file:file.write(json.dumps(dict(kind='synthetic_CPU_unit_test',chain=chain,update=counts[chain]))+'\n')
        return record
    optimizer.register_step_post_hook(hook('continuous'))
    batches=[(torch.tensor([[1.,2.]]),torch.tensor([[1.]])),(torch.tensor([[2.,1.]]),torch.tensor([[3.]]))]
    def step(module,opt,state,index):
        opt.zero_grad(set_to_none=True);x,y=batches[index]
        return audited_step((module(x)-y).square().mean(),labels(queries=1),list(module.parameters()),opt,CONFIG,state,1.)
    step(model,optimizer,progress,0)
    saved=copy.deepcopy(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),progress=progress.state_dict(),next_batch=1,rng=torch.get_rng_state()))
    buffer=io.BytesIO();torch.save(saved,buffer);buffer.seek(0)
    step(model,optimizer,progress,1)
    restored=torch.load(buffer,weights_only=False)
    replay=torch.nn.Linear(2,1);replay.load_state_dict(restored['model'])
    replay_opt=torch.optim.AdamW(replay.parameters(),lr=.001,weight_decay=.0001,foreach=False,fused=False)
    replay_opt.load_state_dict(restored['optimizer']);replay_opt.register_step_post_hook(hook('replay'))
    replay_progress=SmokeProgress(**restored['progress']);torch.set_rng_state(restored['rng'])
    step(replay,replay_opt,replay_progress,restored['next_batch'])
    assert compare_states(model.state_dict(),replay.state_dict(),0.,0.)['bitwise']
    assert compare_states(optimizer.state_dict(),replay_opt.state_dict(),0.,0.)['bitwise']
    assert progress.state_dict()==replay_progress.state_dict()==dict(loops=2,actual_updates=2,natural_skips=0)
    assert counts==dict(continuous=2,replay=1) # Three synthetic updates, not GPU main-chain updates.


def test_natural_skips_count_toward_loop_cap_without_relaxing_supervision():
    progress=SmokeProgress()
    while progress.actual_updates<100 and progress.loops<150:progress.advance(True)
    assert progress.state_dict()==dict(loops=150,actual_updates=0,natural_skips=150)


def test_comparison_does_not_hide_difference_outside_predeclared_tolerance():
    with pytest.raises(AssertionError):compare_states(dict(x=torch.tensor([1.])),dict(x=torch.tensor([2.])),1e-6,1e-4)
