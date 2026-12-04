"""Locked scope and warmed-state skip tests; no optimizer updates in tests."""
import copy
import json
from pathlib import Path

import pytest
import torch

from sdgm.cardinality_smoke_audit import validate_smoke,assert_update_clock
from sdgm.four_branch_smoke_audit import SmokeProgress,audited_step,object_digest,compare_states


def configs():
    read=lambda p:json.loads(Path(p).read_text())
    return (read('configs/cardinality_4x1_smoke100_20261204.json'),
            read('configs/cardinality_4x1_20261203.json'),read('configs/cardinality_1x1_20261203.json'))


def test_locked_protocol_matches_independent_single():
    c,p,s=configs();assert validate_smoke(c,p,s)==s['training']['optimizer']


@pytest.mark.parametrize('field,value',[('target_actual_updates',101),('max_main_loops',151),
                                        ('restore_replay_updates',3),('monitor_updates',[0,50,100])])
def test_reject_budget_and_monitor_drift(field,value):
    c,p,s=configs();c['smoke'][field]=value
    with pytest.raises(ValueError):validate_smoke(c,p,s)


def test_reject_unreviewed_optimizer_or_data_scope():
    c,p,s=configs();p['training']['optimizer']['learning_rate']=.002
    with pytest.raises(ValueError):validate_smoke(c,p,s)
    c,p,s=configs();c['sample_policy']['split']='val'
    with pytest.raises(ValueError):validate_smoke(c,p,s)


def test_skip_preserves_real_adamw_warm_state_and_scheduler_without_updates():
    p=torch.nn.Parameter(torch.tensor([2.]))
    optimizer=torch.optim.AdamW([p],lr=.001,weight_decay=.0001,foreach=False,fused=False)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.)
    optimizer.state[p]=dict(step=torch.tensor(50.),exp_avg=torch.tensor([.3]),exp_avg_sq=torch.tensor([.2]))
    before=object_digest(dict(parameter=p,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict()))
    def forbidden(*a,**k):raise AssertionError('No step permitted in the test')
    optimizer.step=forbidden
    detail=dict(supervised_queries=0,branch_assignment=torch.zeros((2,1),dtype=torch.bool),distillation_log=dict(samples=0))
    weights={k+'_weight':1. for k in ['auxiliary','initial_selection','final_selection','geometry','distillation']}
    progress=SmokeProgress();row=audited_step(p.sum()*0,detail,[p],optimizer,weights,progress,1.)
    assert row['skipped'] and progress.actual_updates==0 and p.grad is None
    assert before==object_digest(dict(parameter=p,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict()))


def test_update_clock_detects_scheduler_and_hook_mismatch():
    p=torch.nn.Parameter(torch.tensor([2.]));o=torch.optim.AdamW([p],lr=.001)
    scheduler=torch.optim.lr_scheduler.LambdaLR(o,lambda _:1.)
    assert_update_clock(o,scheduler,SmokeProgress(),0)
    with pytest.raises(AssertionError):assert_update_clock(o,scheduler,SmokeProgress(1,1,0),1)
    with pytest.raises(AssertionError):assert_update_clock(o,scheduler,SmokeProgress(),1)


def test_loop_cap_counts_skips_and_tolerance_does_not_hide_errors():
    p=SmokeProgress()
    for _ in range(150):p.advance(True)
    assert p.state_dict()==dict(loops=150,actual_updates=0,natural_skips=150)
    with pytest.raises(AssertionError):compare_states(torch.tensor([1.]),torch.tensor([1.1]),1e-6,1e-4)


def test_sar_group_prefix_counts_real_parameters_without_double_dot():
    from sdgm.cardinality_smoke_audit import parameter_group_changes
    changes=dict(parameters={'sar_adapter.0.weight':dict(l2=3.),'sar_adapter.2.weight':dict(l2=4.),'generator.queries':dict(l2=2.)})
    assert parameter_group_changes(changes,['sar_adapter','queries'])==dict(sar_adapter=5.,queries=2.)
    with pytest.raises(ValueError):parameter_group_changes(changes,['missing'])
