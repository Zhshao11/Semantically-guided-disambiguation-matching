import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from sdgm.deferred_contracts import HypothesisBank
from sdgm.deferred_geometry import uniform_hypothesis_pool,update_support,support_tuple,select_candidates,highest_structure
from deferred_test_helpers import CONFIG,NUMERICS,analytic_prepared


def test_uniform_pool_budget_private_seed_unique_votes_and_replay_exact():
    prepared,_=analytic_prepared();bank=prepared.bank
    numpy_before=np.random.get_state();torch_before=torch.get_rng_state().clone()
    a=uniform_hypothesis_pool(bank,CONFIG,NUMERICS,{'case':1})
    b=uniform_hypothesis_pool(bank,CONFIG,NUMERICS,{'case':1})
    torch.testing.assert_close(a.hypothesis_affine_coarse,b.hypothesis_affine_coarse,atol=0,rtol=0)
    assert a.diagnostics[0]['attempts']==256 and a.hypothesis_valid.sum()<=4
    assert all(np.array_equal(x,y) for x,y in zip(numpy_before,np.random.get_state())) and torch.equal(torch_before,torch.get_rng_state())
    order=torch.tensor([2,0,3,1]);replay=HypothesisBank(a.hypothesis_affine_coarse[:,order],a.hypothesis_valid[:,order],a.hypothesis_id[:,order],a.diagnostics)
    result=uniform_hypothesis_pool(bank,CONFIG,NUMERICS,{'case':2},replay)
    assert result is replay
    torch.testing.assert_close(result.hypothesis_id,replay.hypothesis_id,atol=0,rtol=0)
    state=update_support(bank,a,bank.candidate_xy_coarse,bank.effective_valid,8.)
    assert state['candidate_support'].shape==(1,16,4,4)
    assert (state['unique_source_support']<=16).all()


def test_candidate_permutation_preserves_physical_uniform_draws_and_hypotheses():
    prepared,_=analytic_prepared();bank=prepared.bank;p=torch.tensor([2,0,3,1])
    changed=replace(bank,candidate_xy_coarse=bank.candidate_xy_coarse[:,:,p],candidate_score=bank.candidate_score[:,:,p],candidate_valid=bank.candidate_valid[:,:,p],candidate_id=bank.candidate_id[:,:,p])
    a=uniform_hypothesis_pool(bank,CONFIG,NUMERICS,{'case':5});b=uniform_hypothesis_pool(changed,CONFIG,NUMERICS,{'case':5})
    assert a.diagnostics[0]['sampled_candidate_ids']==b.diagnostics[0]['sampled_candidate_ids']
    torch.testing.assert_close(a.hypothesis_affine_coarse,b.hypothesis_affine_coarse,atol=0,rtol=0)
    torch.testing.assert_close(a.hypothesis_id,b.hypothesis_id,atol=0,rtol=0)


def test_duplicate_candidates_do_not_increase_unique_votes_and_rank_formula():
    prepared,pool=analytic_prepared();bank=prepared.bank
    xy=bank.source_xy[:,:,None].expand(-1,-1,4,-1).clone();identity=torch.eye(3)[:2].expand(1,4,2,3).clone()
    pool=replace(pool,hypothesis_affine_coarse=identity)
    state=update_support(bank,pool,xy,bank.effective_valid,8.)
    assert state['candidate_support'][0,:,:,0].sum()==64
    assert state['unique_source_support'][0,0]==16
    valid=bank.effective_valid[0].numpy()
    stats=support_tuple(identity[0,0].numpy(),bank.source_xy[0].numpy(),xy[0].numpy(),valid,(256,256),bank.coverage_cells[0].numpy(),[4,4],8.,17)
    assert stats['unique_support']==16 and stats['source_coverage']==1.
    assert stats['rank_key']==(-16,-1.,0.,17)


@pytest.mark.parametrize('n',[0,1,2])
def test_too_few_sources_returns_empty_pool(n):
    prepared,_=analytic_prepared(n=n);p=uniform_hypothesis_pool(prepared.bank,CONFIG,NUMERICS,{})
    assert not p.hypothesis_valid.any() and p.diagnostics[0]['attempts']==0


@pytest.mark.parametrize('count',[0,1,4])
def test_hypothesis_slots_do_not_follow_candidate_slots(count):
    prepared,pool=analytic_prepared();valid=torch.zeros_like(pool.hypothesis_valid);valid[:,:count]=True
    pool=replace(pool,hypothesis_valid=valid,hypothesis_id=torch.tensor([[9,2,18,1]]))
    state=update_support(prepared.bank,pool,prepared.bank.candidate_xy_coarse,prepared.bank.effective_valid,8.)
    assert torch.isinf(state['candidate_residual'][...,count:]).all()
    assert state['unique_source_support'].shape==(1,4)
    assert not state['candidate_support'][...,count:].any()


def test_selector_exact_ties_use_local_then_structure_then_stable_id():
    prepared,_=analytic_prepared();bank=prepared.bank;xy=bank.source_xy[:,:,None].expand(-1,-1,4,-1).clone()
    local=torch.zeros_like(bank.candidate_score);matrix=torch.eye(3)[:2][None]
    chosen=select_candidates(bank,xy,bank.effective_valid,local,matrix);assert (chosen==0).all()
    local[:,:,2]=1;chosen=select_candidates(bank,xy,bank.effective_valid,local,matrix);assert (chosen==2).all()
    tied=replace(bank,candidate_score=torch.ones_like(bank.candidate_score))
    chosen=select_candidates(tied,xy,tied.effective_valid,torch.zeros_like(local),matrix);assert (chosen==3).all()
    assert (highest_structure(tied)==3).all()


def test_collinear_duplicate_and_near_singular_proposals_consume_budget():
    prepared,_=analytic_prepared();b=prepared.bank;source=b.source_xy.clone();source[0,:,1]=40
    pool=uniform_hypothesis_pool(replace(b,source_xy=source),CONFIG,NUMERICS,{})
    assert not pool.hypothesis_valid.any() and pool.diagnostics[0]['attempts']==256
    assert pool.diagnostics[0]['rejected'].get('source_near_collinear',0)>0
    broken=b.candidate_xy_coarse.clone();broken[0,0,0,0]=float('nan')
    with pytest.raises(ValueError,match='Nonfinite'):uniform_hypothesis_pool(replace(b,candidate_xy_coarse=broken),CONFIG,NUMERICS,{})
    repeat=b.source_xy.clone();repeat[:]=repeat[:,:1]
    pool=uniform_hypothesis_pool(replace(b,source_xy=repeat),CONFIG,NUMERICS,{})
    assert not pool.hypothesis_valid.any() and pool.diagnostics[0]['rejected'].get('source_duplicate',0)>0
    singular=pool.hypothesis_affine_coarse.clone();singular[:,:,1,:]=0
    replay=HypothesisBank(singular,torch.tensor([[True,False,False,False]]),torch.tensor([[3,-1,-1,-1]]),({},))
    with pytest.raises(ValueError,match='Degenerate'):uniform_hypothesis_pool(b,CONFIG,NUMERICS,{},replay)


@pytest.mark.parametrize('b,n',[(5,16),(1,257)])
def test_batch_and_source_bounds_explicitly_reject_overflow(b,n):
    from sdgm.deferred_contracts import CandidateBank
    source=torch.zeros(b,n,2);xy=torch.zeros(b,n,4,2)
    bank=CandidateBank(source,torch.ones(b,n,dtype=torch.bool),xy,torch.ones(b,n,4),
        torch.ones(b,n,4,dtype=torch.bool),torch.arange(4).expand(b,n,4),
        (256,256),(256,256),torch.ones(b,16,dtype=torch.bool),tuple(str(i) for i in range(b)))
    with pytest.raises(ValueError,match='resource'):bank.validate()
