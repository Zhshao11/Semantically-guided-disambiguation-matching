import copy
import gzip
import json

import pytest
import torch

from sdgm.continued_module_lifecycle import FourEpochSelection,extend_parent_stream
from sdgm.continued_mechanism_rates import mechanism_rates
from sdgm.module_lifecycle import SelectionState,AccumulationLedger
from sdgm.module_protocol import ParentStream
from scripts.continue_no_teacher_four_group import restore_complete
from scripts.run_no_teacher_four_group import checkpoint
from scripts.run_k4h1_scratch import rng_state,restore_rng
from sdgm.four_branch_smoke_audit import object_digest


def inherited_selection():
    old=SelectionState();old.observe_epoch(1,'a',.3,pairs=176,complete=True);old.observe_epoch(2,'b',.4,pairs=176,complete=True)
    new=FourEpochSelection()
    for k,v in old.state_dict().items():setattr(new,k,v)
    return old,new


def test_four_observations_ties_keep_earlier_and_original_guard_remains():
    old,new=inherited_selection();prior=copy.deepcopy(new.observations)
    new.observe_epoch(3,'c',.4,pairs=176,complete=True);assert new.best['epoch']==2
    new.observe_epoch(4,'d',.5,pairs=176,complete=True);assert new.best['epoch']==4
    assert new.observations[:2]==prior
    with pytest.raises(ValueError):new.observe_epoch(5,'e',1.,pairs=176,complete=True)
    with pytest.raises(ValueError):old.observe_epoch(3,'c',.4,pairs=176,complete=True)
    with pytest.raises(PermissionError):new.consume_test({})


def test_wrong_observation_or_incomplete_val_rejected():
    _,s=inherited_selection()
    with pytest.raises(ValueError):s.observe_epoch(4,'c',.4,pairs=176,complete=True)
    with pytest.raises(ValueError):s.observe_epoch(3,'c',.4,pairs=175,complete=True)
    with pytest.raises(ValueError):s.observe_epoch(3,'c',.4,pairs=176,complete=False)


def test_explicit_horizon_extension_preserves_future_parent_order_and_tokens():
    records=[dict(pair_id=f'p{i}') for i in range(40)];members={'p2','p8','p11','p20','p31'}
    old=ParentStream(records,members)
    for _ in range(2):
        while old.position<len(records):old.next_microbatch(4)
        old.finish_epoch()
    extended,migration=extend_parent_stream(records,members,old.state_dict())
    assert migration['old_identity']!=migration['new_identity']
    assert extended.state_dict()['filtered_presentations']==10
    reference=ParentStream(records,members,epochs=4)
    for _ in range(2):
        while reference.position<len(records):reference.next_microbatch(4)
        reference.finish_epoch()
    assert extended.state_dict()==reference.state_dict()
    result=[]
    for _ in range(2):
        while extended.position<len(records):
            a=extended.next_microbatch(4);b=reference.next_microbatch(4);assert a==b;result+=a
        extended.finish_epoch();reference.finish_epoch()
    assert len(result)==10 and len({(r['epoch'],r['pair_id']) for r in result})==10
    assert all(r['presentation_token']>=80 for r in result)
    assert sorted({r['epoch'] for r in result})==[2,3]
    with pytest.raises(ValueError):extend_parent_stream(records,members,ParentStream(records,members).state_dict())


def test_cpu_toy_full_optimizer_scheduler_rng_resume_matches_next_step():
    torch.manual_seed(39)
    m=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Dropout(.2),torch.nn.Linear(4,1))
    opt=torch.optim.AdamW(m.parameters(),lr=.001);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    def step(model,optimizer,scheduler):
        optimizer.zero_grad(set_to_none=True);model(torch.randn(2,3)).square().mean().backward();optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
    step(m,opt,sched)
    parent=[dict(pair_id=f'p{i}') for i in range(4)];stream=ParentStream(parent,{'p0','p2'});ledger=AccumulationLedger();selection=SelectionState();identity={'same':'toy'}
    saved=copy.deepcopy(checkpoint(m,opt,sched,stream,ledger,selection,identity,{},0,{}))
    step(m,opt,sched);expected=object_digest(dict(model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),rng=rng_state()))
    other=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Dropout(.2),torch.nn.Linear(4,1))
    oo=torch.optim.AdamW(other.parameters(),lr=.001);ss=torch.optim.lr_scheduler.LambdaLR(oo,lambda _:1.)
    audit=restore_complete(saved,other,oo,ss,ParentStream(parent,{'p0','p2'}),AccumulationLedger(),SelectionState(),identity)
    assert audit['passed'] and ss.last_epoch==1 and len(oo.state)>0
    step(other,oo,ss)
    assert expected==object_digest(dict(model=other.state_dict(),optimizer=oo.state_dict(),scheduler=ss.state_dict(),rng=rng_state()))
    assert oo.param_groups[0]['lr']==.001 and ss.last_epoch==2
    # Synthetic CPU property only; no GPU bitwise or real-model update claim.


def test_saved_rate_denominators_and_empty_promotion(tmp_path):
    c=[dict(candidate_id=0,input_slot=0,active_valid=True,raw_valid=True,correction_delta=0.),
       dict(candidate_id=1,input_slot=1,active_valid=True,raw_valid=True,correction_delta=.2)]
    src=dict(source_id=0,source_xy=[30.,30.],candidates=c,stages=dict(before_correction=dict(option_slot=0),after_correction=dict(option_id=1)),
      model_selected_slot=1,final_correspondence=dict(present=True,eligible=True,candidate_id=1,common_filter_kept=True,common_ransac_inlier=True))
    d=dict(source_id=0,active_correct_ids=[1],promoted_existing_correct_identity=True,feedback_cancels_correct_promotion=False,
      raw_pool_has_correct=True,active_pool_has_correct=True,selected_active_candidate_correct=True,final_eligible_endpoint_correct=True)
    path=tmp_path/'saved.gz'
    with gzip.open(path,'wt') as f:
        for i in range(176):f.write(json.dumps(dict(trace=dict(method='B1',records=[src]),offline_diagnostic=dict(sources=[d])))+'\n')
    r=mechanism_rates(path)
    assert r['B1_correct_nonwinner_favorable']==dict(numerator=176,denominator=176,fraction=1.)
    assert r['B2_correct_promotion_inlier_retained']['denominator']==176
    assert r['B3_stages']['inlier']['correct_source_grid_coverage']['denominator']==176*256
    d['promoted_existing_correct_identity']=False
    with gzip.open(path,'wt') as f:
        for i in range(176):f.write(json.dumps(dict(trace=dict(method='B1',records=[src]),offline_diagnostic=dict(sources=[d])))+'\n')
    assert mechanism_rates(path)['B2_correct_promotion_inlier_retained']['fraction'] is None
