"""Synthetic mechanism contracts, never create an optimizer or read images."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sdgm.cardinality_ablation import CardinalityAffine, prepare_inputs
from sdgm.candidate_mechanisms import (METHODS, MechanismAffine, mechanism_forward,
    mechanism_loss, review_candidates, terminal_once)
from sdgm.candidate_support import affine_support, joint_support
from sdgm.four_branch_geometry import project
from sdgm.four_branch_smoke_audit import object_digest
from test_cardinality_4x1 import case
from test_four_branch_localization import case as local_case


def settings(method):
    return dict(method=method,bypass=False,initialization_seed=2026120401,hidden_dim=32,residual_bound=1.,
                support_mode='cross_source',readout_mode='relational',query_allocation='four_candidates',
                affine=dict(max_triangles=4,anchor_pool=10,min_area_px2=64.,max_condition=100.,
                            max_abs_barycentric=4.,sigma_px=8.,factor_mode='valid_geometry'))


def model_case(method):
    cfg,x,gt,correct=case()
    cfg['semantics']['enabled']=False
    model=MechanismAffine(cfg,settings(method))
    return cfg,x,gt,correct,model


@pytest.mark.parametrize('method',METHODS)
def test_bypass_exact_rng_diagnostics_and_checkpoint(method):
    cfg,x,_,_,m=model_case(method)
    old=CardinalityAffine(cfg)
    before=torch.random.get_rng_state().clone()
    m.load_endpoint(old.state_dict())
    assert torch.equal(before,torch.random.get_rng_state())
    m.mechanism_config['bypass']=True
    state=object_digest(m.state_dict())
    a=old(**x);b=m(**x)
    for key in ['initial_logits','final_logits','final_prob','affine_soft','affine_hard','selected_candidate']:
        torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
    assert state==object_digest(m.state_dict()) and torch.equal(before,torch.random.get_rng_state())
    if method=='baseline_continue':assert sum(p.numel() for p in m.parameters())==sum(p.numel() for p in old.parameters())


@pytest.mark.parametrize('method',METHODS[1:3])
def test_active_zero_head_and_nonzero_test_state_gradients(method):
    cfg,x,_,_,m=model_case(method)
    state=object_digest(m.state_dict());a=m(**x)
    assert a['diagnostics']['mechanism']['delta'].eq(0).all()
    a['initial_logits'][...,:4].sum().backward()
    assert m.correction.network[-1].weight.grad.norm()>0
    assert m.correction.network[0].weight.grad.norm()==0
    m.zero_grad(set_to_none=True)
    assert state==object_digest(m.state_dict())
    with torch.no_grad():m.correction.network[-1].weight.fill_(.05)
    b=m(**x);b['initial_logits'][...,:4].sum().backward()
    assert m.correction.network[0].weight.grad.norm()>0
    assert b['diagnostics']['mechanism']['delta'].abs().max()>0
    assert b['diagnostics']['mechanism']['delta'].abs().max()<=1.
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())


def permute(x,source_order,candidate_order):
    result=copy.deepcopy(x)
    for key in ['source_xy','source_valid','source_features','candidate_xy','candidate_valid','candidate_features','candidate_logits']:
        result[key]=result[key][:,source_order]
    for key in ['candidate_xy','candidate_valid','candidate_features','candidate_logits']:
        value=result[key];index=candidate_order[None]
        while index.ndim<value.ndim:index=index[...,None]
        result[key]=value.gather(2,index.expand(*index.shape[:-1],value.shape[-1]) if value.ndim==4 else index)
    return result


@pytest.mark.parametrize('method',METHODS[:3])
def test_permutation_equivariance_and_all_invalid(method):
    _,x,_,_,m=model_case(method)
    if method!='baseline_continue':
        with torch.no_grad():m.correction.network[-1].weight.fill_(.02)
    a=m(**x);n=x['source_xy'].shape[1]
    so=torch.randperm(n);co=torch.stack([torch.randperm(4) for _ in range(n)])
    z=permute(x,so,co);b=m(**z)
    expected=a['initial_logits'][:,:,so,:4].gather(-1,co[None,None])
    torch.testing.assert_close(b['initial_logits'][...,:4],expected,atol=2e-6,rtol=1e-6)
    torch.testing.assert_close(a['affine_soft'],b['affine_soft'],atol=3e-5,rtol=1e-6)
    z['candidate_valid'].zero_();c=m(**z)
    assert not c['hard_valid'].any() and c['final_prob'][...,-1].eq(1).all()
    with pytest.raises(TypeError):m(**x,gt_affine=torch.eye(3)[None])


def test_b1_one_vote_per_neighbor_no_probability_gating_or_order_chain():
    _,x,_,_,m=model_case('candidate_joint_support')
    layer=m.relations[-1];d=m.config['module']['hidden_dim']
    hidden=torch.ones(1,16,4,d)
    # Equal compatibility c=.5; adding four identical candidates cannot x4 it.
    with torch.no_grad():layer.support_score.weight.zero_();layer.support_score.bias.zero_()
    neighbors=torch.arange(16).roll(1)[None,:,None]
    nv=torch.ones_like(neighbors,dtype=torch.bool)
    x=prepare_inputs(**x,module_config=m.config['module'])
    s,log=joint_support(layer,hidden,x,neighbors,nv)
    torch.testing.assert_close(s,torch.full_like(s,.5))
    assert log['valid_neighbor_count'].eq(1).all()
    one=copy.deepcopy(x);one['candidate_valid'][:,:,1:]=False
    so,_=joint_support(layer,hidden,one,neighbors,nv)
    torch.testing.assert_close(so[:,:,0],s[:,:,0],atol=0,rtol=0)
    empty,_=joint_support(layer,hidden,x,neighbors,nv&False)
    assert empty.eq(0).all()
    # .5 is support, never a GT-correct flag; repeated wrong structure scores equally.
    assert 'correct' not in log


@pytest.mark.parametrize('linear',[[[1,0],[0,1]],[[0,-1],[1,0]],[[1.3,.4],[-.2,.7]]])
def test_b2_affine_invariance_shuffled_candidate_ids_and_factor_accounting(linear):
    _,x,_,_,m=model_case('affine_higher_order_support')
    A=torch.tensor(linear,dtype=torch.float32)
    truth=x['source_xy']@A.T+torch.tensor([20.,30.])
    k=torch.arange(16)%4
    x['candidate_xy']=truth[:,:,None].expand(-1,-1,4,-1).clone()+torch.tensor([[[[25.,-30.],[40.,40.],[-50.,30.],[60.,-40.]]]])
    x['candidate_xy'][0,torch.arange(16),k]=truth[0]
    stats,valid,log=affine_support(x,m.mechanism_config['affine'])
    exact=log['best_residual_px'][0].gather(-1,k[:,None,None].expand(-1,4,1)).squeeze(-1)
    assert exact[log['triangle_valid'][0]].max()<1e-4
    assert log['valid_combination_count'].max()<=64
    torch.testing.assert_close(stats[...,0],log['support_per_factor'].mean(2),atol=1e-7,rtol=1e-6)
    assert log['shared_anchor_comparison_count'].max()>0
    assert log['shared_anchor_conflict_count'].shape==(1,16,4)
    # Structured distractors can be accidentally consistent too; no correctness claim.
    assert log['support'].max()<=1.000001


def test_b2_degenerate_and_coefficient_checks():
    _,x,_,_,m=model_case('affine_higher_order_support')
    x['source_xy'][...,1]=100
    x['source_xy'][0,:,0]=torch.arange(16)*10+20
    stats,valid,log=affine_support(x,m.mechanism_config['affine'])
    assert not valid.any() and stats.eq(0).all()
    assert not log['triangle_valid'].any() and log['rejection_counts'][...,1].sum()>0


def test_b3_distinct_queries_pixel_units_frozen_reuse_and_failure(monkeypatch):
    args=local_case();ref=args['refiner'];raw=args['candidate_xy'].clone()
    x=dict(source_xy=args['source_xy'],candidate_xy=raw,candidate_valid=torch.ones(1,16,4,dtype=torch.bool),source_valid=args['source_valid'])
    before=object_digest(ref.state_dict());seen=[]
    original=ref.local_cost
    def spy(maps,source,centers,*rest):seen.append(centers.clone());return original(maps,source,centers,*rest)
    monkeypatch.setattr(ref,'local_cost',spy)
    local=review_candidates(ref,args['maps'],x,args['source_support'],args['target_support'],32)
    assert len(seen)==2 and seen[0].shape==(1,16,4,2)
    torch.testing.assert_close(seen[0],raw,atol=0,rtol=0)
    torch.testing.assert_close(local['candidate_xy_active'],raw,atol=2e-5,rtol=1e-6)
    assert local['actual_candidate_queries']==64 and local['evidence'].shape==(1,16,4,13)
    assert object_digest(ref.state_dict())==before and torch.equal(x['candidate_xy'],raw)
    output=dict(affine_hard=args['coarse_transform'][0][None,None],hard_valid=torch.ones(1,1,dtype=torch.bool),
                selected_candidate=torch.zeros(1,1,16,dtype=torch.long),selected_valid=torch.ones(1,1,16,dtype=torch.bool))
    monkeypatch.setattr(ref,'forward',lambda *a,**k:pytest.fail('second full locator call'))
    active=dict(x,candidate_xy=local['candidate_xy_active'])
    final=terminal_once('refine_before_select',output,active,x,local,0,ref,args['maps'],args['source_support'],args['target_support'],args['foundation'])
    assert final['backend_calls']==1 and final['final']['valid']
    assert final['selected']['accepted'].shape==final['inliers'].shape==(16,)
    assert all(p.grad is None and not p.requires_grad for p in ref.parameters())
    with pytest.raises(PermissionError):mechanism_loss({}, {},method='refine_before_select')


def test_b3_outside_and_empty_safe_raw_preserved():
    args=local_case();raw=args['candidate_xy'].clone();raw[:,:,1]=1000
    x=dict(source_xy=args['source_xy'],candidate_xy=raw,candidate_valid=torch.ones(1,16,4,dtype=torch.bool),source_valid=args['source_valid'])
    result=review_candidates(args['refiner'],args['maps'],x,args['source_support'],args['target_support'],5)
    assert not result['refine_valid'][:,:,1].any()
    torch.testing.assert_close(result['candidate_xy_active'][:,:,1],raw[:,:,1],atol=0,rtol=0)
    x['candidate_valid'].zero_()
    empty=review_candidates(args['refiner'],args['maps'],x,args['source_support'],args['target_support'],5)
    assert empty['actual_candidate_queries']==0 and empty['evidence'].eq(0).all()

@pytest.fixture(autouse=True)
def forbid_optimizers(monkeypatch):
    previous=torch.get_num_threads();torch.set_num_threads(1)
    monkeypatch.setattr(torch.optim.Optimizer,'__init__',lambda *a,**k:pytest.fail('No optimizer permitted'))
    yield
    torch.set_num_threads(previous)


def test_b3_active_coordinates_features_feedback_diagnostics_and_gradients(tmp_path):
    from sdgm.candidate_mechanism_diagnostics import pair_diagnostics,export_pair
    from sdgm.four_branch_geometry import control_grid
    cfg,x,gt,_,m=model_case('refine_before_select')
    args=local_case()
    pyramid=dict(sar8=torch.randn(1,128,32,32))
    initial=object_digest(x)
    out,active,local=mechanism_forward(m,x,refiner=args['refiner'],maps=args['maps'],pyramid=pyramid,
        source_support=args['source_support'],target_support=args['target_support'])
    assert initial==object_digest(x)
    assert active['candidate_xy'].data_ptr()!=x['candidate_xy'].data_ptr()
    expected=active['candidate_xy'][:,None]-project(out['diagnostics']['initial_affine_soft'].detach(),x['source_xy'])[:,:,:,None]
    torch.testing.assert_close(expected,out['diagnostics']['feedback_residual_px'],atol=0,rtol=0)
    out['initial_logits'][...,:4].sum().backward()
    assert m.correction.network[-1].weight.grad.norm()>0
    assert all(p.grad is None for p in args['refiner'].parameters())
    original=CardinalityAffine(cfg);original.load_state_dict({k:v for k,v in m.state_dict().items() if not k.startswith('correction.')})
    base=original(**x)
    controls=control_grid((256,256),x['source_xy'])
    cv=torch.ones(controls.shape[:2],dtype=torch.bool)
    meta=dict(sample_ids=['synthetic'],source_ids=[list(range(16))],candidate_ids=[torch.arange(64).reshape(16,4).tolist()])
    terminal=dict(selected=None,final=None,inliers=None,backend_calls=0,failure_stage='synthetic_not_run')
    before=object_digest(dict(output=out,state=m.state_dict(),rng=torch.random.get_rng_state()))
    row,arrays=pair_diagnostics(out,base,x,active,local,terminal,meta,0,torch.cat([gt,gt.new_tensor([[[0.,0.,1.]]])],1),controls,cv)
    assert before==object_digest(dict(output=out,state=m.state_dict(),rng=torch.random.get_rng_state()))
    saved=export_pair(tmp_path,row,arrays,dict(config=settings('refine_before_select')))
    assert saved['metadata_sha256'] and saved['arrays_sha256']
    archive=np.load(tmp_path/'candidates.npz',allow_pickle=False)
    assert archive['candidate_id'].shape==(16,4)
    assert archive['gt_in_initial_window'].shape==(16,4)


def test_b2_shared_anchor_conflicts_and_insufficient_masks():
    _,x,_,_,m=model_case('affine_higher_order_support')
    _,_,log=affine_support(x,m.mechanism_config['affine'])
    assert log['shared_anchor_conflict_count'].sum()>0
    z=copy.deepcopy(x);z['source_valid'][:,3:]=False
    stats,valid,_=affine_support(z,m.mechanism_config['affine'])
    assert not valid.any() and stats.eq(0).all()


def test_b1_low_rank_candidate_receives_ungated_support():
    _,x,_,_,m=model_case('candidate_joint_support')
    # Controlled learned compatibility uses a chosen hidden channel, independent
    # of original low candidate logit and any hard winner.
    x=prepare_inputs(**x,module_config=m.config['module'])
    layer=m.relations[-1];d=m.config['module']['hidden_dim']
    hidden=torch.zeros(1,16,4,d);hidden[:,:,3,0]=4.
    with torch.no_grad():
        layer.left.weight.zero_();layer.left.bias.zero_();layer.left.weight[0,0]=1.
        layer.right.weight.zero_();layer.relative.weight.zero_()
        layer.support_score.weight.zero_();layer.support_score.bias.zero_();layer.support_score.weight[0,0]=2.
    x['candidate_logits'][:,:,3]=-100.
    neighbors=torch.arange(16).roll(1)[None,:,None];keep=torch.ones_like(neighbors,dtype=torch.bool)
    support,_=joint_support(layer,hidden,x,neighbors,keep)
    assert (support[:,:,3]>support[:,:,0]).all()


@pytest.mark.parametrize('method',METHODS[:3])
def test_uneven_batch_masks_all_reject_and_loss_gt_boundary(method,monkeypatch):
    from sdgm.cardinality_ablation_loss import cardinality_loss
    from sdgm.four_branch_geometry import control_grid
    _,x,gt,_,m=model_case(method)
    z={k:(v.expand(2,*v.shape[1:]).clone() if isinstance(v,torch.Tensor) else v) for k,v in x.items()}
    z['source_valid'][1,6:]=False;z['candidate_valid'][1,2:,2:]=False
    out=m(**z);c=control_grid((256,256),z['source_xy']);v=torch.ones(c.shape[:2],dtype=torch.bool)
    before=object_digest(out)
    l1,_=cardinality_loss(out,z,gt.expand(2,-1,-1),z['source_valid'],c,v,m.config['loss'])
    different=gt.expand(2,-1,-1).clone();different[:,:,2]+=20
    l2,_=cardinality_loss(out,z,different,z['source_valid'],c,v,m.config['loss'])
    assert before==object_digest(out) and l1!=l2
    monkeypatch.setattr(m.reject,'forward',lambda a:torch.full((*a.shape[:-1],1),100.))
    monkeypatch.setattr(m.feedback_reject,'forward',lambda a:torch.zeros((*a.shape[:-1],1)))
    rejected=m(**z);assert not rejected['selected_valid'].any() and not rejected['hard_valid'].any()


def test_future_actions_fail_before_optimization_and_resume():
    from sdgm.candidate_mechanism_future import require_training_protocol,evaluation_eligibility,validate_resume
    cfg=json.loads(Path('configs/candidate_mechanism_baseline_continue_20261204.json').read_text())
    with pytest.raises(PermissionError):require_training_protocol(cfg)
    with pytest.raises(PermissionError):evaluation_eligibility(cfg)
    with pytest.raises(PermissionError):validate_resume({},cfg,{})


def test_b3_nonzero_two_scale_offsets_are_original_pixels(monkeypatch):
    args=local_case();ref=args['refiner']
    with torch.no_grad():
        for p in ref.residual.parameters():p.zero_()
    def analytic(maps,source,centers,offset,scale,source_support,target_support):
        wanted=offset.new_tensor([4.,-4.] if scale==4 else [2.,0.])
        slot=(offset-wanted).square().sum(-1).argmin()
        shape=(*centers.shape[:-1],len(offset))
        prob=centers.new_zeros(shape);prob[...,slot]=1.
        valid=torch.ones(shape,dtype=torch.bool)
        return dict(score=prob.clone(),prob=prob,valid=valid,active=valid.any(-1),positions=centers[...,None,:]+offset)
    monkeypatch.setattr(ref,'local_cost',analytic)
    raw=args['candidate_xy'].clone()
    x=dict(source_xy=args['source_xy'],candidate_xy=raw,candidate_valid=torch.ones(1,16,4,dtype=torch.bool),source_valid=args['source_valid'])
    result=review_candidates(ref,args['maps'],x,args['source_support'],args['target_support'],32)
    torch.testing.assert_close(result['first'],raw+raw.new_tensor([4.,-4.]),atol=0,rtol=0)
    torch.testing.assert_close(result['candidate_xy_active'],raw+raw.new_tensor([6.,-4.]),atol=0,rtol=0)
    assert result['shared_affine_prior'] is None


def test_b3_permutation_equivariance_including_refined_endpoints():
    args=local_case();_,x,_,_,m=model_case('refine_before_select')
    pyramid=dict(sar8=torch.randn(1,128,32,32))
    with torch.no_grad():m.correction.network[-1].weight.fill_(.02)
    kwargs=dict(refiner=args['refiner'],maps=args['maps'],pyramid=pyramid,source_support=args['source_support'],target_support=args['target_support'])
    out,active,local=mechanism_forward(m,x,**kwargs)
    so=torch.randperm(16);co=torch.stack([torch.randperm(4) for _ in range(16)])
    z=permute(x,so,co)
    other,other_active,other_local=mechanism_forward(m,z,**kwargs)
    expected=active['candidate_xy'][:,so].gather(2,co[None,...,None].expand(-1,-1,-1,2))
    torch.testing.assert_close(other_active['candidate_xy'],expected,atol=1e-5,rtol=1e-6)
    expected_logits=out['initial_logits'][:,:,so,:4].gather(-1,co[None,None])
    torch.testing.assert_close(other['initial_logits'][...,:4],expected_logits,atol=2e-6,rtol=1e-6)


def test_recovery_requires_same_candidate_identity_already_correct():
    from scripts.report_candidate_mechanisms import existing_recovery
    raw=np.array([[True,False,False,False],[True,False,False,False]])
    active=np.array([[True,True,False,False],[True,False,False,False]])
    # Source0 has an original correct nonwinner but selects a DIFFERENT newly
    # corrected identity; only source1 counts as recovering existing identity.
    result=existing_recovery(raw,active,np.array([2,2]),np.array([1,0]))
    assert result['recovered_existing_nonwinner']==1
    assert result['active_correct_but_selected_identity_not_raw_correct']==1


def test_disabled_offline_diagnostics_is_noop():
    from sdgm.candidate_mechanism_diagnostics import pair_diagnostics
    before=torch.random.get_rng_state().clone()
    assert pair_diagnostics(None,None,None,None,None,None,None,0,None,None,None,enabled=False)==(None,None)
    assert torch.equal(before,torch.random.get_rng_state())
