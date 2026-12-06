"""Equal-budget center comparison. Artificial tensors only; no optimizer."""
import copy
import importlib.util
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch
from torch import nn

from sdgm.b2_node_interventions import prepared_b2_path, validate_config, frozen_read
from sdgm.module_method_adapter import extract_for_common_fit
from sdgm.four_branch_smoke_audit import object_digest
from sdgm.b2_node_checkpoints import offline_label_flows
from test_b2_node_interventions import b2, cfg, meta_for, synthetic_scope
from test_four_branch_localization import case as local_case

BASE='53b8d562dd3dc12cefd8c59766ba169b76afed3a'


def center_config(enabled=True):
    return dict(cfg(),path='b2_selected_center_localize',selected_center_enabled=enabled)


class Locator(nn.Module):
    def __init__(self,kind='zero'):
        super().__init__();self.weight=nn.Parameter(torch.tensor(0.));self.register_buffer('marker',torch.tensor(1.));self.kind=kind;self.seen=[]
    def forward(self,maps,source,center,valid,ss,ts):
        assert not self.training and not torch.is_grad_enabled()
        self.seen.append((source.clone(),center.clone(),valid.clone()))
        xy=center.clone();ok=valid.clone();q=torch.full_like(valid,.9,dtype=xy.dtype)
        if self.kind=='move':xy+=torch.tensor([1.,-1.])
        if self.kind=='invalid':ok[:]=False
        if self.kind=='low':q[:]=.1
        if self.kind=='nan':xy[:]=torch.nan;ok[:]=False
        if self.kind=='outside':xy[...,0]=300.;ok[:]=False
        if self.kind=='quality_by_center':q=torch.where(center[...,0]-source[...,0,None]>3.,.1,.9)
        stage=dict(active=valid.clone(),valid=valid[...,None].clone(),prob=torch.ones_like(valid[...,None],dtype=xy.dtype))
        return dict(first=xy,refined=xy,residual=torch.zeros_like(xy),valid=ok,probability=q,stage4=stage,stage2=stage)


def terminal_case(batch=1):
    args=local_case();source=args['source_xy'].repeat(batch,1,1);n=source.shape[1]
    slot=torch.arange(n)%4
    candidates=source[:,:,None].repeat(1,1,4,1)+torch.tensor([18.,18.])
    candidates[:,torch.arange(n),slot]=source+torch.tensor([4.,1.])
    x=dict(source_xy=source,candidate_xy=candidates,source_valid=torch.ones(batch,n,dtype=torch.bool),candidate_valid=torch.ones(batch,n,4,dtype=torch.bool))
    affine=torch.eye(3)[:2].repeat(batch,1,1,1);affine[:,:,:,2]=torch.tensor([2.,0.])
    out=dict(selected_candidate=slot[None,None].repeat(batch,1,1),selected_valid=torch.ones(batch,1,n,dtype=torch.bool),affine_hard=affine,hard_valid=torch.ones(batch,1,dtype=torch.bool))
    meta=meta_for(x)
    kw=dict(refiner=Locator().eval(),maps={k:v.repeat(batch,1,1,1) for k,v in args['maps'].items()},source_support=args['source_support'].repeat(batch,1,1,1),target_support=args['target_support'].repeat(batch,1,1,1),foundation=copy.deepcopy(args['foundation']))
    kw['foundation']['refiner']['chunk_queries']=5
    return x,out,meta,kw


def export(x,out,meta,kw,index=0,policy='selected_candidate',capture=True):
    details={}
    packet=extract_for_common_fit('B2',out,x,x,None,index,meta['source_ids'][index],meta['candidate_ids'][index],**kw,checkpoint_details=details,localization_center=policy,capture_center_details=capture)
    return packet,details


def toolkit(packet,mask):
    p=Path('artifacts/k4h1_independent_metrics_20261205/provided_toolkit/registration_metrics.py')
    spec=importlib.util.spec_from_file_location('independent_metrics_center_test',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    ids=np.flatnonzero(packet.eligible)
    s,t,q,kept=module.filter_initial_matches(packet.source_xy[ids],packet.target_xy[ids],packet.scores[ids],mask0=mask,mask1=mask)
    result=module.common_affine_output(s,t)
    return ids[kept],result


def test_default_adapter_exact_pre_review_source_packets_details_rng():
    x,out,meta,kw=terminal_case();source=subprocess.check_output(['git','show',BASE+':sdgm/module_method_adapter.py'],text=True)
    ns={'__name__':'sdgm._old_center_adapter','__package__':'sdgm'};exec(compile(source,'old_adapter.py','exec'),ns)
    for method in ['B0','B1','B2']:
        d1={};d2={};before=object_digest((x,out,kw['refiner'].state_dict()));rng=torch.get_rng_state().clone()
        a=ns['extract_for_common_fit'](method,out,x,x,None,0,meta['source_ids'][0],meta['candidate_ids'][0],**kw,checkpoint_details=d1)
        b=extract_for_common_fit(method,out,x,x,None,0,meta['source_ids'][0],meta['candidate_ids'][0],**kw,checkpoint_details=d2)
        assert object_digest(vars(a))==object_digest(vars(b)) and object_digest(d1)==object_digest(d2)
        assert before==object_digest((x,out,kw['refiner'].state_dict())) and torch.equal(rng,torch.get_rng_state())


def test_center_only_replacement_same_mask_budget_mixed_slots_new_endpoints_quality():
    x,out,meta,kw=terminal_case();before=object_digest((x,out));ref,rd=export(x,out,meta,kw,policy='affine');reference_calls=len(kw['refiner'].seen);kw['refiner'].seen.clear()
    variant,vd=export(x,out,meta,kw)
    r=rd['localization_center'];v=vd['localization_center']
    np.testing.assert_array_equal(r['query_eligible'],v['query_eligible'])
    assert len(kw['refiner'].seen)==reference_calls==v['locator_forward_calls']==4
    assert v['query_count']==16 and sum(z[0].shape[1] for z in kw['refiner'].seen)==16
    np.testing.assert_array_equal(v['actual_centers'],x['candidate_xy'][0,torch.arange(16),out['selected_candidate'][0,0]].numpy())
    np.testing.assert_array_equal(variant.target_xy,v['actual_centers'])
    np.testing.assert_array_equal(ref.target_xy,r['affine_centers'])
    np.testing.assert_array_equal(variant.scores,v['quality'])
    assert before==object_digest((x,out)) and variant.candidate_ids==ref.candidate_ids
    kept,(fitted,matrix,status)=toolkit(variant,np.ones((256,256),bool))
    assert len(kept)==16 and matrix is not None
    np.testing.assert_allclose(np.asarray(matrix)[:2,2],[4.,1.],atol=1e-5,rtol=0)


@pytest.mark.parametrize('kind',['invalid','low','nan','outside','quality_by_center'])
def test_new_valid_quality_drive_native_filter_terminal_no_fallback_acceptance(kind):
    x,out,meta,kw=terminal_case();reference,_=export(x,out,meta,kw,policy='affine')
    assert reference.eligible.all()
    kw['refiner']=Locator(kind).eval();packet,details=export(x,out,meta,kw)
    d=details['localization_center']
    assert not packet.eligible.any() and not d['native_accepted'].any()
    np.testing.assert_array_equal(packet.scores,d['quality'])
    assert not d['coordinate_fallback'] and d['quality_source']=='this_localization_pass'
    if kind=='nan':assert np.isnan(packet.target_xy).all()
    if kind=='outside':assert (packet.target_xy[:,0]==300.).all()
    if kind in ['low','quality_by_center']:assert (packet.scores<.5).all() and d['valid'].all()
    kept,(_,matrix,status)=toolkit(packet,np.ones((256,256),bool));assert not len(kept) and matrix is None


def test_nonzero_local_displacement_keeps_identity_scores_pool_and_upstream_matrix():
    x,out,meta,kw=terminal_case();kw['refiner']=Locator('move').eval();before=object_digest((x,out))
    p,d=export(x,out,meta,kw);centers=d['localization_center']['selected_candidate_centers']
    np.testing.assert_array_equal(p.target_xy,centers+[1.,-1.]);assert before==object_digest((x,out))
    assert p.candidate_ids==[meta['candidate_ids'][0][i][out['selected_candidate'][0,0,i]] for i in range(16)]


@pytest.mark.parametrize('mode',['hard_invalid','all_null','all_invalid','three','mixed_batch','bad_selected'])
def test_boundaries_and_reference_query_eligibility(mode):
    x,out,meta,kw=terminal_case(batch=2 if mode=='mixed_batch' else 1)
    if mode=='hard_invalid':out['hard_valid'][:]=False
    if mode in ['all_null','all_invalid']:
        out['selected_candidate'][:]=-1;out['selected_valid'][:]=False
        if mode=='all_invalid':x['candidate_valid'][:]=False
    if mode=='three':out['selected_valid'][:,:,3:]=False
    if mode=='mixed_batch':out['selected_valid'][1,:,7:]=False
    if mode=='bad_selected':x['candidate_xy'][0,0,out['selected_candidate'][0,0,0]]=torch.nan
    if mode=='bad_selected':
        with pytest.raises(ValueError,match='preserve reference query eligibility'):export(x,out,meta,kw)
        assert not kw['refiner'].seen;return
    for i in range(len(x['source_xy'])):
        kw['refiner'].seen.clear();p,d=export(x,out,meta,kw,index=i)
        if mode=='hard_invalid':assert not len(p.source_xy) and not kw['refiner'].seen;continue
        expected=out['selected_valid'][i,0].numpy()
        np.testing.assert_array_equal(d['localization_center']['query_eligible'],expected)
        assert sum(z[0].shape[1] for z in kw['refiner'].seen)==int(expected.sum())
        kept,(_,matrix,_)=toolkit(p,np.ones((256,256),bool))
        if mode in ['all_null','all_invalid','three']:assert matrix is None


def test_query_mask_uses_reference_finite_centers_not_replacement_centers():
    x,out,meta,kw=terminal_case();out['affine_hard'][0,0,0,0]=torch.nan
    # Inconsistent hard_valid + nonfinite matrix preserves the original explicit
    # homogeneous-matrix error; neither policy may use finite candidates to query.
    for policy in ['affine','selected_candidate']:
        with pytest.raises(ValueError,match='finite 2x3 or 3x3'):export(x,out,meta,kw,policy=policy)
        assert not kw['refiner'].seen


def test_complete_path_recording_disabled_exact_GT_isolated_and_frozen_state_restored():
    _,x,gt,_,model=b2();args=local_case();meta=meta_for(x);head=args['refiner']
    kw={k:args[k] for k in ['maps','source_support','target_support','foundation']};kw['refiner']=head
    original=prepared_b2_path(model,x,cfg(),meta,0,**kw)
    disabled=prepared_b2_path(model,x,center_config(False),meta,0,**kw)
    assert object_digest(original)==object_digest(disabled)
    # Intentionally start mixed modes/flags; variant must restore them, no BN/RNG mutation.
    head.train();next(head.parameters()).requires_grad_(True)
    state=object_digest(head.state_dict());modes=[m.training for m in head.modules()];flags=[p.requires_grad for p in head.parameters()];rng=torch.get_rng_state().clone()
    off=prepared_b2_path(model,x,center_config(),meta,0,**kw)
    on=prepared_b2_path(model,x,center_config(),meta,0,**kw,record=True,code_version='synthetic',checkpoint_source={'scope':'synthetic'})
    assert object_digest(vars(off['packet']))==object_digest(vars(on['packet']))
    assert torch.equal(rng,torch.get_rng_state()) and state==object_digest(head.state_dict())
    assert modes==[m.training for m in head.modules()] and flags==[p.requires_grad for p in head.parameters()]
    assert all(p.grad is None for p in head.parameters())
    for key in ['final_logits','selected_candidate','selected_valid','selected_weight','affine_hard']:
        torch.testing.assert_close(original['output'][key],on['output'][key],atol=0,rtol=0)
    a=offline_label_flows(on['trace'],gt[0].numpy());other=gt[0].numpy().copy();other[:,2]+=100
    b=offline_label_flows(on['trace'],other);assert a!=b
    assert object_digest(vars(off['packet']))==object_digest(vars(on['packet']))
    for record in on['trace']['records']:
        d=record['node_observations']['selected_center_localization']
        assert d['status']==('observed' if d['query_eligible'] else 'not_queried') and d['quality_source']=='this_localization_pass'
        if not d['query_eligible']:assert d['endpoint'] is None and d['quality'] is None
        assert record['node_observations']['terminal']['inlier'] is None
    budget=on['trace']['b2_node_extension']['localization_budget']
    assert budget['query_count']==sum(r['node_observations']['selected_center_localization']['query_eligible'] for r in on['trace']['records'])
    assert budget['extra_localization_passes']==0
    # Internal B2 scoring remains differentiable; terminal read cannot leak gradients.
    logits=on['output']['final_logits'];torch.where(torch.isfinite(logits),logits,0.).sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.score.parameters())
    assert all(p.grad is None for p in head.parameters())


def test_selected_candidate_identity_follows_permutation_not_slot_number():
    x,out,meta,kw=terminal_case();p,_=export(x,out,meta,kw)
    order=torch.tensor([2,0,3,1]);xx=copy.deepcopy(x);oo=copy.deepcopy(out);mm=copy.deepcopy(meta)
    xx['candidate_xy']=xx['candidate_xy'][:,:,order];xx['candidate_valid']=xx['candidate_valid'][:,:,order]
    oo['selected_candidate']=order.argsort()[out['selected_candidate']]
    mm['candidate_ids']=[[[r[j] for j in order] for r in meta['candidate_ids'][0]]]
    q,_=export(xx,oo,mm,kw)
    assert object_digest(vars(p))==object_digest(vars(q))


@pytest.mark.parametrize('flag',['feedback_enabled','support_enabled','refine_enabled'])
def test_three_active_interventions_and_retired_extra_pass_cannot_combine(flag):
    with pytest.raises(ValueError):validate_config(dict(center_config(),**{flag:True}))


def test_replacement_not_exposed_as_other_methods_or_GT_api():
    x,out,meta,kw=terminal_case()
    with pytest.raises(ValueError):extract_for_common_fit('B1',out,x,x,None,0,meta['source_ids'][0],meta['candidate_ids'][0],**kw,localization_center='selected_candidate')
    with pytest.raises(TypeError):export(x,out,meta,dict(kw,reference_affine=torch.eye(3)))


@pytest.mark.parametrize('failure',['unsupported','low_quality'])
def test_actual_two_stage_locator_failure_uses_its_new_valid_and_quality(failure):
    x,out,meta,kw=terminal_case();real=local_case()['refiner'];kw['refiner']=real
    if failure=='unsupported':kw['target_support'].zero_()
    else:
        with torch.no_grad():real.quality[-1].bias.fill_(-2.)
    state=object_digest(real.state_dict());packet,d=export(x,out,meta,kw)
    assert not packet.eligible.any() and state==object_digest(real.state_dict())
    if failure=='unsupported':assert not d['localization_center']['valid'].any()
    else:assert (d['localization_center']['quality']<.5).all()
    kept,(_,matrix,_)=toolkit(packet,np.ones((256,256),bool));assert not len(kept) and matrix is None


def test_all_six_own_relation_parameters_have_synthetic_original_loss_gradient():
    from sdgm.candidate_mechanisms import mechanism_loss
    from sdgm.four_branch_geometry import control_grid
    config,x,gt,_,model=b2();out=model(**x);controls=control_grid((256,256),x['source_xy'])
    loss,detail=mechanism_loss(out,x,gt,torch.ones_like(x['source_valid']),controls,torch.ones(controls.shape[:2],dtype=torch.bool),config['loss'],method='affine_higher_order_support')
    state=object_digest(model.state_dict());loss.backward()
    keys=[]
    for name,p in model.named_parameters():
        if name.startswith('relations.1.') and name.split('.')[2] in ['left','right','relative','support_score']:
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0,name
            keys.append(name)
    assert len(keys)==6 and state==object_digest(model.state_dict())
