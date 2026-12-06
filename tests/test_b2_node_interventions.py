"""All inputs synthetic; optimizer forbidden; no real image/model forward."""
import copy
import json
from pathlib import Path
import subprocess
import types

import numpy as np
import pytest
import torch
from torch import nn

from sdgm.b2_node_interventions import (PendingResearchDecision,validate_config,b2_forward,reference_export,
    acceptance_competition,refine_selected_coordinates,joint_support_observation)
from sdgm.b2_node_checkpoints import b2_checkpoints,offline_label_flows
from sdgm.candidate_mechanisms import MechanismAffine
from sdgm.candidate_mechanism_checkpoints import mechanism_checkpoints
from sdgm.candidate_support import joint_support
from sdgm.cardinality_ablation import prepare_inputs
from sdgm.four_branch_smoke_audit import object_digest
from sdgm.local_refinement import LocalEvidenceRefiner
from sdgm.module_method_adapter import extract_for_common_fit
from sdgm.module_evaluation import Correspondences,estimate_common
from test_candidate_mechanisms import model_case,permute,settings
from test_cardinality_4x1 import case
from test_four_branch_localization import case as local_case

BASE='d495c20a8484d6d7e96e375c15d4f36973dea227'


@pytest.fixture(autouse=True)
def synthetic_scope(monkeypatch):
    old=torch.get_num_threads();torch.set_num_threads(1)
    monkeypatch.setattr(torch.optim.Optimizer,'__init__',lambda *a,**k:pytest.fail('No optimizer'))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261206)
        yield
    torch.set_num_threads(old)


def cfg(path='b2_reference',scale=1.):
    return dict(path=path,feedback_enabled=path=='b2_feedback_scale',support_enabled=path=='b2_support_accept',
        refine_enabled=path=='b2_postselect_refine',feedback_scale=scale,
        permissions=dict(training=False,optimizer=False,real_forward=False,module_val=False,module_test=False,timing=False))


def b2():return model_case('affine_higher_order_support')


def meta_for(x):
    b,n,k=x['candidate_valid'].shape
    return dict(sample_ids=[f'synthetic/pair-{i}' for i in range(b)],source_ids=[[f'source-{j}' for j in range(n)] for i in range(b)],
        candidate_ids=[[[f'candidate-{j}-{c}' for c in range(k)] for j in range(n)] for i in range(b)])


def trace(c,o,x,meta=None,**kw):
    return b2_checkpoints(c,o,x,meta_for(x) if meta is None else meta,code_version='synthetic-base',
        checkpoint_source=dict(scope='random_synthetic_only',model_sha='synthetic'),enabled=True,**kw)


@pytest.mark.parametrize('method',['baseline_continue','candidate_joint_support','affine_higher_order_support'])
def test_shared_default_numerics_equal_pre_edit_source(method):
    config,x,_,_,current=model_case(method)
    source=subprocess.check_output(['git','show',BASE+':sdgm/cardinality_ablation.py'],text=True)
    namespace={'__name__':'sdgm._old_b2_review','__package__':'sdgm'}
    exec(compile(source,'pre_review_cardinality.py','exec'),namespace)
    old=namespace['CardinalityAffine'](config)
    old.mechanism_config=copy.deepcopy(current.mechanism_config)
    if hasattr(current,'correction'):old.correction=copy.deepcopy(current.correction)
    old._prefit_adjustment=types.MethodType(MechanismAffine._prefit_adjustment,old)
    old._feedback_geometry=types.MethodType(MechanismAffine._feedback_geometry,old)
    old.load_state_dict(current.state_dict(),strict=True)
    rng=torch.get_rng_state().clone();a=old(**x);b=current(**x)
    for key in ['initial_logits','final_logits','final_prob','selected_candidate','selected_valid','selected_weight','affine_soft','affine_hard','soft_valid','hard_valid']:
        torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    assert torch.equal(rng,torch.get_rng_state())


def test_reference_and_scale1_and_disabled_paths_exact():
    _,x,_,_,m=b2();state=object_digest(m.state_dict());original=m(**x)
    for config in [cfg(),cfg('b2_feedback_scale'),dict(cfg('b2_support_accept'),support_enabled=False),dict(cfg('b2_postselect_refine'),refine_enabled=False)]:
        result=b2_forward(m,x,config)
        for key in ['initial_logits','final_logits','final_prob','affine_hard','selected_candidate']:
            torch.testing.assert_close(original[key],result[key],atol=0,rtol=0)
    assert state==object_digest(m.state_dict())


def test_scale0_removes_actual_additive_updates_both_candidate_and_null_only():
    _,x,_,_,m=b2();a=b2_forward(m,x,cfg('b2_feedback_scale',1.),capture_nodes=True);b=b2_forward(m,x,cfg('b2_feedback_scale',0.),capture_nodes=True)
    torch.testing.assert_close(b['final_logits'],a['initial_logits'],atol=0,rtol=0)
    for key in ['edge_features','explicit_evidence','initial_logits','auxiliary_logits']:
        torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
    for key in ['initial_affine_soft','feedback_geometry','feedback_candidate_update','feedback_null_update']:
        torch.testing.assert_close(a['diagnostics'][key],b['diagnostics'][key],atol=0,rtol=0)
    assert a['diagnostics']['feedback_candidate_update'].abs().sum()>0
    assert a['diagnostics']['feedback_null_update'].abs().sum()>0
    # Fits after the changed competition are allowed to change; never claim fixed downstream transforms.


def test_nonzero_production_nodes_remain_blocked_not_silent_reference():
    _,x,_,_,m=b2()
    for name in ['b2_support_accept','b2_postselect_refine']:
        with pytest.raises(PendingResearchDecision):b2_forward(m,x,cfg(name))


def test_support_formula_and_source_exclusive_neighbor_normalization():
    _,x,_,_,m=b2();a=b2_forward(m,x,cfg(),capture_support=True)
    obs=joint_support_observation(m,x,a,weight_source='b2_existing_last_relation')
    d=a['diagnostics'];clean=prepare_inputs(**x,module_config=m.config['module'])
    expected,log=joint_support(m.relations[-1],d['relation_input_for_joint_support'],clean,d['neighbor_indices'],d['neighbor_valid'])
    torch.testing.assert_close(obs['value'],expected,atol=0,rtol=0)
    rows=torch.arange(x['source_xy'].shape[1])[None,:,None]
    assert not ((d['neighbor_indices']==rows)&d['neighbor_valid']).any()
    assert obs['acceptance_increment'] is None
    with pytest.raises(PendingResearchDecision):joint_support_observation(m,x,a,weight_source='B1_weights')
    # Duplicate alternatives of a single neighbor do not multiply its vote.
    layer=m.relations[-1]
    with torch.no_grad():layer.support_score.weight.zero_();layer.support_score.bias.zero_()
    full=joint_support_observation(m,x,a,weight_source='b2_existing_last_relation')['value']
    torch.testing.assert_close(full,torch.full_like(full,.5),atol=0,rtol=0)
    clean['candidate_valid'][:,:,1:]=False
    sparse,_=joint_support(layer,d['relation_input_for_joint_support'],clean,d['neighbor_indices'],d['neighbor_valid'])
    torch.testing.assert_close(sparse[:,:,0],full[:,:,0],atol=0,rtol=0)


def fake_competition():
    logits=torch.tensor([[[[.2,.1,-.1,-.2,.3],[1.,.5,0.,-.1,.2],[0.,0.,0.,0.,1.]]]])
    valid=torch.tensor([[[True,True,True,True],[True,True,True,True],[False,False,False,False]]])
    prob=logits.masked_fill(torch.cat([~valid[:,None],torch.zeros(1,1,3,1,dtype=torch.bool)],-1),-torch.inf).softmax(-1)
    pick=prob.argmax(-1);ok=(pick<4)&valid.any(-1)[:,None]
    o=dict(final_logits=logits,selected_valid=ok,selected_candidate=torch.where(ok,pick,-1))
    x=dict(candidate_valid=valid,source_valid=torch.ones(1,3,dtype=torch.bool))
    return o,x


def test_support_zero_exact_and_nonzero_only_acceptance_of_bound_identity():
    o,x=fake_competition();state=object_digest(o);zero=torch.zeros(1,1,3)
    base=acceptance_competition(o,x,zero,synthetic_only=True)
    assert torch.equal(base['accepted'],o['selected_valid'])
    changed=acceptance_competition(o,x,torch.tensor([[[.2,-2.,10.]]]),synthetic_only=True)
    assert changed['retained_candidate_slot'].tolist()==[[[0,0,-1]]]
    assert changed['accepted'].tolist()==[[[True,False,False]]]
    assert torch.equal(changed['retained_candidate_slot'],base['retained_candidate_slot'])
    assert state==object_digest(o)
    with pytest.raises(PendingResearchDecision):acceptance_competition(o,x,zero,synthetic_only=False)


class SyntheticLocator(nn.Module):
    def __init__(self,kind='zero'):
        super().__init__();self.anchor=nn.Parameter(torch.tensor(0.));self.kind=kind;self.seen=[]
    def forward(self,maps,source,centers,valid,ss,ts):
        self.seen.append((source.detach().clone(),centers.detach().clone()))
        xy=centers.clone();ok=torch.ones_like(valid);a=ok.clone();b=ok.clone()
        if self.kind=='move':xy=xy+torch.tensor([1.,-1.])
        if self.kind=='nan':xy[:]=torch.nan
        if self.kind=='outside':xy[...,0]=300.
        if self.kind=='invalid':ok[:]=False
        if self.kind=='inactive':b[:]=False
        probability=torch.ones_like(ok,dtype=xy.dtype)*.99
        if self.kind=='badquality':probability[:]=torch.nan
        return dict(refined=xy,valid=ok,probability=probability,
            stage4=dict(active=a),stage2=dict(active=b))


def refine_case():
    source=torch.tensor([[[40.,40.],[80.,40.],[40.,80.]],[[40.,40.],[80.,40.],[40.,80.]]])
    selected=torch.tensor([[True,False,True],[False,True,False]])
    support=torch.ones(2,1,256,256,dtype=torch.bool)
    return dict(maps={},source_xy=source,original_xy=source+2.,selected=selected,source_support=support,target_support=support,
        chunk=1,enabled=True,coordinate_origin='existing_native_endpoint',synthetic_only=True)


def test_refine_disabled_and_zero_displacement_exact_selected_only_batch_counts():
    r=refine_case();m=SyntheticLocator();off=refine_selected_coordinates(m,**dict(r,enabled=False))
    assert not m.seen and torch.equal(off['target_xy'],r['original_xy'])
    modes=[z.training for z in m.modules()];flags=[p.requires_grad for p in m.parameters()];state=object_digest(m.state_dict());rng=torch.get_rng_state().clone()
    zero=refine_selected_coordinates(m,**r)
    assert torch.equal(zero['target_xy'],r['original_xy']) and zero['attempted'].sum()==3
    assert len(m.seen)==3 and all(v[1].shape[1:]==(1,1,2) for v in m.seen)
    assert modes==[z.training for z in m.modules()] and flags==[p.requires_grad for p in m.parameters()]
    assert state==object_digest(m.state_dict()) and torch.equal(rng,torch.get_rng_state())


def test_nonzero_coordinate_move_preserves_unselected_rows_and_original_packet_scores():
    r=refine_case();m=SyntheticLocator('move');result=refine_selected_coordinates(m,**r)
    expected=r['original_xy'].clone();expected[r['selected']]+=torch.tensor([1.,-1.])
    torch.testing.assert_close(result['target_xy'],expected,atol=0,rtol=0)
    assert result['keep_original_selection'] and result['keep_original_quality']
    assert torch.equal(r['original_xy'],r['source_xy']+2.)


@pytest.mark.parametrize('kind,reason',[('nan','finite_endpoint'),('outside','endpoint_inside'),('invalid','locator_valid'),('inactive','stage2_active'),('badquality','finite_local_probability')])
def test_refine_engineering_failure_keeps_original_coordinate_and_qualification(kind,reason):
    r=refine_case();result=refine_selected_coordinates(SyntheticLocator(kind),**r)
    assert torch.equal(result['target_xy'],r['original_xy'])
    for b,s in r['selected'].nonzero().tolist():
        assert reason in result['fallback_reasons'][b][s] and result['status'][b][s]=='fallback_original'
    # Failure does not output a false selected mask or manufacture an eligibility change.
    assert result['keep_original_selection']


def test_actual_locator_operator_uses_physical_features_and_frozen_B2_compatible_interface():
    args=local_case();head=args['refiner'];r=refine_case()
    maps={k:v.expand(2,-1,-1,-1).clone() for k,v in args['maps'].items()}
    result=refine_selected_coordinates(head,**dict(r,maps=maps))
    assert result['engineering_valid'][r['selected']].all()
    torch.testing.assert_close(result['target_xy'],r['original_xy'],atol=1e-5,rtol=0)
    assert all(p.grad is None for p in head.parameters())


def test_all_invalid_reject_empty_and_three_points_insufficient():
    _,x,_,_,m=b2();x=copy.deepcopy(x);x['candidate_valid'].zero_()
    out=b2_forward(m,x,cfg('b2_feedback_scale',0.));assert not out['selected_valid'].any() and not out['hard_valid'].any()
    d=acceptance_competition(out,x,torch.ones_like(out['selected_weight'])*100,synthetic_only=True)
    assert not d['accepted'].any() and (d['retained_candidate_slot']==-1).all()
    r=refine_case();r['selected'].zero_();loc=SyntheticLocator('move')
    assert torch.equal(refine_selected_coordinates(loc,**r)['target_xy'],r['original_xy']) and not loc.seen
    packet=Correspondences(np.empty((0,2)),np.empty((0,2)),np.empty(0),np.empty(0,bool),[],[],'B2','synthetic')
    mask=np.ones((256,256),bool);assert not estimate_common(packet,mask,mask)['success']
    xy=np.array([[20.,20.],[50.,20.],[20.,50.]])
    packet=Correspondences(xy,xy,np.ones(3),np.ones(3,bool),['a','b','c'],['x','y','z'],'B2','synthetic')
    assert not estimate_common(packet,mask,mask)['success']


def test_trace_disabled_enabled_RNG_and_GT_isolation_unknown_downstream():
    _,x,gt,_,m=b2();out=b2_forward(m,x,cfg(),capture_support=True);state=object_digest(out);rng=torch.get_rng_state().clone()
    assert b2_checkpoints(None,None,None,None,code_version=None,checkpoint_source=None,enabled=False) is None
    support=joint_support_observation(m,x,out,weight_source='b2_existing_last_relation')
    t=trace(cfg(),out,x,support=support)
    a=offline_label_flows(t,gt[0].numpy());matrix=gt[0].numpy().copy();matrix[:,2]+=100.;b=offline_label_flows(t,matrix)
    assert a!=b and state==object_digest(out) and torch.equal(rng,torch.get_rng_state())
    for r in t['records']:
        assert r['final_correspondence']['eligible'] is None and r['final_correspondence']['present'] is None
        for node,field in [('native_acceptance','accepted'),('common_filter','kept'),('terminal','inlier')]:
            assert r['node_observations'][node]['status']=='not_executed' and r['node_observations'][node][field] is None
        assert r['node_observations']['feedback']['null_unscaled_increment'] is not None


def test_stable_identity_after_candidate_reordering_not_rank_or_nearest():
    _,x,_,_,m=b2();meta=meta_for(x);a=trace(cfg(),b2_forward(m,x,cfg(),capture_nodes=True),x,meta)
    n=x['source_xy'].shape[1];so=torch.arange(n);co=torch.tensor([[3,1,0,2]]).repeat(n,1)
    xx=permute(x,so,co);mm=copy.deepcopy(meta)
    mm['candidate_ids']=[[[meta['candidate_ids'][0][s][j] for j in co[s].tolist()] for s in range(n)]]
    b=trace(cfg(),b2_forward(m,xx,cfg(),capture_nodes=True),xx,mm)
    for ra,rb in zip(a['records'],b['records']):
        aa={c['candidate_id']:c['raw_xy'] for c in ra['candidates']};bb={c['candidate_id']:c['raw_xy'] for c in rb['candidates']}
        assert aa==bb
    mm['source_ids'][0][1]=mm['source_ids'][0][0]
    with pytest.raises(ValueError):trace(cfg(),b2_forward(m,xx,cfg(),capture_nodes=True),xx,mm)


def test_synthetic_backward_feedback_and_selected_coordinate_branch_frozen():
    _,x,_,_,m=b2();before=object_digest(m.state_dict());o=b2_forward(m,x,cfg('b2_feedback_scale',0.))
    finite=torch.where(torch.isfinite(o['final_logits']),o['final_logits'],0.);finite.sum().backward()
    assert any(p.grad is not None and p.grad.norm()>0 for p in m.score.parameters())
    assert all(p.grad is None or p.grad.eq(0).all() for p in m.feedback.parameters())
    assert before==object_digest(m.state_dict())
    r=refine_case();r['original_xy'].requires_grad_();loc=SyntheticLocator('move')
    result=refine_selected_coordinates(loc,**r)
    assert not result['target_xy'].requires_grad and loc.anchor.grad is None


def test_exact_reference_terminal_export_reuses_original_B2_adapter():
    args=local_case();_,x,_,_,m=b2();out=m(**x)
    assert out['hard_valid'].all() and out['selected_valid'].any()
    # The provided synthetic feature maps need only match source count/config.
    meta=meta_for(x);d1={};d2={}
    kw=dict(refiner=args['refiner'],maps=args['maps'],source_support=args['source_support'],
        target_support=args['target_support'],foundation=args['foundation'])
    a=reference_export(out,x,0,meta['source_ids'][0],meta['candidate_ids'][0],details=d1,**kw)
    b=extract_for_common_fit('B2',out,x,x,None,0,meta['source_ids'][0],meta['candidate_ids'][0],checkpoint_details=d2,**kw)
    assert object_digest(vars(a))==object_digest(vars(b)) and object_digest(d1)==object_digest(d2)


def test_strict_state_loading_no_new_keys_missing_weights_rejected():
    cfgm,x,_,_,m=b2();state=copy.deepcopy(m.state_dict());other=MechanismAffine(cfgm,settings('affine_higher_order_support'))
    other.load_state_dict(state,strict=True);assert set(state)==set(other.state_dict())
    bad=copy.deepcopy(state);bad.pop(next(iter(bad)))
    with pytest.raises(RuntimeError):other.load_state_dict(bad,strict=True)


@pytest.mark.parametrize('bad',[dict(cfg(),feedback_enabled=True,support_enabled=True),dict(cfg(),permissions={'real_forward':True}),
    dict(cfg(),feedback_scale=0.),dict(cfg('b2_feedback_scale'),feedback_scale=float('nan')),dict(cfg('b2_feedback_scale'),feedback_scale=-1.)])
def test_mutual_exclusion_and_review_permissions(bad):
    with pytest.raises((ValueError,PermissionError)):validate_config(bad)


def test_refinement_trace_records_displacement_validity_fallback_without_fabricating_downstream():
    _,x,_,_,m=b2();out=b2_forward(m,x,cfg(),capture_nodes=True)
    selected=out['selected_valid'][:,0]
    # Bind a declared synthetic original coordinate node, do not claim B2 real assembly.
    original=x['source_xy'].clone()
    support=torch.ones(1,1,256,256,dtype=torch.bool)
    r=refine_selected_coordinates(SyntheticLocator('move'),{},x['source_xy'],original,selected,support,support,
        chunk=3,enabled=True,coordinate_origin='selected_raw_candidate',synthetic_only=True)
    t=trace(cfg(),out,x,refinement=r)
    for j,s in enumerate(t['records']):
        d=s['node_observations']['coordinate_refinement']
        assert d['attempted']==bool(selected[0,j])
        assert d['displacement_px']==pytest.approx(2**.5 if selected[0,j] else 0.)
        assert s['node_observations']['terminal']['inlier'] is None


def test_offline_counts_cover_correct_and_wrong_promotion_costs_and_original_correct_loss():
    def row(before,aftercorr,feedback):
        return dict(source_id=1,source_xy=[20.,20.],
            candidates=[dict(candidate_id='good',raw_valid=True,raw_xy=[20.,20.]),
                        dict(candidate_id='wrong',raw_valid=True,raw_xy=[50.,50.])],
            stages=dict(before_correction=dict(option_id=before),after_correction=dict(option_id=aftercorr),after_feedback=dict(option_id=feedback)),
            node_observations=dict(native_acceptance=dict(status='not_executed'),terminal=dict(status='not_executed')))
    t=dict(pair_id='synthetic',records=[row('wrong','good','good'),row('good','wrong','wrong')])
    r=offline_label_flows(t,np.eye(3))['sources']
    assert r[0]['correct_promotion'] and r[0]['correct_promotion_feedback_same_id_retained']
    assert r[1]['incorrect_promotion'] and r[1]['original_correct_option_lost']
    assert all(x['correct_promotion_native_retained'] is None for x in r)


def test_capture_off_on_full_output_numerics_and_rng_equal():
    _,x,_,_,m=b2();before=object_digest(m.state_dict());rng=torch.get_rng_state().clone()
    a=b2_forward(m,x,cfg());b=b2_forward(m,x,cfg(),capture_nodes=True)
    stripped=dict(b,diagnostics=dict(b['diagnostics']))
    for name in ['feedback_candidate_update','feedback_null_update','feedback_scale','relation_input_for_joint_support']:
        stripped['diagnostics'].pop(name)
    assert object_digest(a)==object_digest(stripped)
    assert object_digest(m.state_dict())==before and torch.equal(rng,torch.get_rng_state())


def test_prepared_assembly_reference_feedback1_and_trace_share_original_export_exactly():
    from sdgm.b2_node_interventions import prepared_b2_path
    args=local_case();_,x,_,_,m=b2();meta=meta_for(x)
    kwargs=dict(generator=m,inputs=x,meta=meta,index=0,refiner=args['refiner'],maps=args['maps'],
        source_support=args['source_support'],target_support=args['target_support'],foundation=args['foundation'])
    state=object_digest(m.state_dict());rng=torch.get_rng_state().clone()
    a=prepared_b2_path(config=cfg(),**kwargs)
    b=prepared_b2_path(config=cfg('b2_feedback_scale',1.),record=True,
        code_version='synthetic',checkpoint_source={'scope':'synthetic'},**kwargs)
    assert object_digest(vars(a['packet']))==object_digest(vars(b['packet']))
    assert a['trace'] is None and b['trace']['records'][0]['node_observations']['common_filter']['kept'] is None
    assert b['trace']['records'][0]['node_observations']['native_acceptance']['status']=='observed'
    assert object_digest(m.state_dict())==state and torch.equal(rng,torch.get_rng_state())
