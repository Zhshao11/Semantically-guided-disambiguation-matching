"""Review fixes: one B3 eligibility mask, real8/12 labels, no optimizers."""
import copy
import json
from pathlib import Path
import subprocess

import pytest
import torch

from sdgm.cardinality_ablation import CardinalityAffine
from sdgm.candidate_mechanisms import (MechanismAffine, mechanism_forward, mechanism_loss,
    terminal_once, B3_LABEL_POLICY)
from sdgm.candidate_mechanism_diagnostics import pair_diagnostics, review_coverage_nodes
from sdgm.four_branch_geometry import control_grid, project
from sdgm.four_branch_smoke_audit import object_digest
from test_candidate_mechanisms import settings
from test_cardinality_4x1 import case
from test_four_branch_localization import case as locator_case


@pytest.fixture(autouse=True)
def no_optimizer(monkeypatch):
    before=torch.get_num_threads();torch.set_num_threads(1)
    monkeypatch.setattr(torch.optim.Optimizer,'__init__',lambda *a,**k:pytest.fail('Optimizer forbidden'))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026120402)
        yield
    torch.set_num_threads(before)


def make_case(monkeypatch, *, active=None, errors=None):
    cfg,x,gt,_=case();cfg['semantics']['enabled']=False
    cfg['loss'].update(positive_radius_px=8.,negative_radius_px=12.,selection_epsilon=.1)
    truth=project(gt[:,None],x['source_xy'])[:,0]
    x['candidate_xy']=truth[:,:,None]+truth.new_tensor([[0.,0.],[24.,0.],[40.,0.],[0.,24.]])
    raw=copy.deepcopy(x)
    args=locator_case();ref=args['refiner'];old=ref.forward
    mask=torch.ones_like(x['candidate_valid']) if active is None else active
    delta=truth.new_tensor([[0.,0.],[0.,0.],[32.,0.],[0.,20.]]) if errors is None else errors
    def scripted(*a,**kw):
        result=old(*a,**kw)
        result['refined']=(truth[:,:,None]+delta).clone()
        result['valid']=mask.clone()
        return result
    monkeypatch.setattr(ref,'forward',scripted)
    model=MechanismAffine(cfg,settings('refine_before_select'))
    pyramid=dict(sar8=torch.randn(1,128,32,32))
    kwargs=dict(refiner=ref,maps=args['maps'],pyramid=pyramid,
                source_support=args['source_support'],target_support=args['target_support'],chunk=32)
    return cfg,x,gt,raw,truth,model,args,kwargs


def loss(out,active,gt,model,**kw):
    controls=control_grid((256,256),active['source_xy'])
    return mechanism_loss(out,active,gt,active['source_valid'],controls,
        torch.ones(controls.shape[:2],dtype=torch.bool),model.config['loss'],
        method='refine_before_select',label_policy=B3_LABEL_POLICY,**kw)


def test_raw_correct_failed_review_is_excluded_everywhere_and_new_refined_correct_is_positive(monkeypatch):
    mask=torch.ones(1,16,4,dtype=torch.bool);mask[:,:,0]=False
    cfg,x,gt,raw,truth,m,args,kwargs=make_case(monkeypatch,active=mask)
    # Give the failed RAW-CORRECT item huge score. Eligibility must win over it.
    monkeypatch.setattr(m.score,'forward',lambda z:z.new_tensor([100.,4.,-4.,-4.]).expand(*z.shape[:-1]))
    monkeypatch.setattr(m.reject,'forward',lambda z:z.new_full((*z.shape[:-1],1),-10.))
    monkeypatch.setattr(m.feedback,'forward',lambda z:z.new_zeros((*z.shape[:-1],1)))
    monkeypatch.setattr(m.feedback_reject,'forward',lambda z:z.new_zeros((*z.shape[:-1],1)))
    import sdgm.cardinality_ablation as core
    real=core.weighted_affine;fits=[]
    def spy(source,target,weights,*a):fits.append((target.detach().clone(),weights.detach().clone()));return real(source,target,weights,*a)
    monkeypatch.setattr(core,'weighted_affine',spy)
    out,active,local=mechanism_forward(m,x,**kwargs)
    assert object_digest(x)==object_digest(raw)
    assert torch.equal(active['candidate_valid'],mask)
    torch.testing.assert_close(active['candidate_xy'][:,:,0],raw['candidate_xy'][:,:,0],atol=0,rtol=0)
    assert out['selected_candidate'].eq(1).all() and out['hard_valid'].all()
    assert out['final_prob'][...,:4][~mask[:,None]].eq(0).all()
    for key in ['initial_logits','final_logits']:
        assert torch.isneginf(out[key][...,:4][~mask[:,None]]).all()
    assert torch.isneginf(out['auxiliary_logits'][...,:4][~mask]).all()
    assert len(fits)==3  # initial soft, feedback soft, final hard all H1
    for targets,weights in fits:
        assert weights[~mask[:,None]].eq(0).all()
        assert targets[~mask].eq(0).all()
        torch.testing.assert_close(targets[mask],active['candidate_xy'][mask],atol=0,rtol=0)
    assert out['diagnostics']['feedback_geometry'][~mask[:,None]].eq(0).all()
    total,detail=loss(out,active,gt,m)
    assert torch.isfinite(total) and detail['labels']['positive'][:,:,1].all()
    assert not detail['labels']['positive'][:,:,0].any() and not detail['labels']['allowed'][:,:,0].any()
    assert not detail['labels']['null_target'].any()
    # The same mask and same endpoints reach terminal, no second locator call.
    monkeypatch.setattr(args['refiner'],'forward',lambda *a,**k:pytest.fail('duplicate full localization'))
    final=terminal_once('refine_before_select',out,active,x,local,0,args['refiner'],args['maps'],
                        args['source_support'],args['target_support'],args['foundation'])
    assert final['backend_calls']==1 and final['final']['valid']
    assert final['localized']['valid'].all()


def test_all_active_invalid_null_supervision_finite_recovery_and_no_terminal_call(monkeypatch):
    mask=torch.zeros(1,16,4,dtype=torch.bool)
    _,x,gt,_,_,m,args,kwargs=make_case(monkeypatch,active=mask)
    out,active,local=mechanism_forward(m,x,**kwargs)
    assert not active['candidate_valid'].any() and out['final_prob'][...,-1].eq(1).all()
    assert not out['soft_valid'].any() and not out['hard_valid'].any() and out['selected_candidate'].eq(-1).all()
    assert out['affine_soft'].eq(0).all() and out['affine_hard'].eq(0).all()
    assert out['diagnostics']['feedback_geometry'].eq(0).all()
    total,detail=loss(out,active,gt,m)
    assert torch.isfinite(total)
    assert detail['labels']['null_target'].all() and detail['labels']['supervised'].all()
    assert not detail['labels']['positive'].any() and not detail['labels']['negative'].any() and not detail['labels']['ambiguous'].any()
    assert detail['geometry']==0 and detail['all_soft_invalid'].all() and detail['selection_branch_weights'].eq(1).all()
    total.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    assert all(p.grad is None for p in args['refiner'].parameters())
    result=terminal_once('refine_before_select',out,active,x,local,0,args['refiner'],args['maps'],args['source_support'],args['target_support'],args['foundation'])
    assert result['backend_calls']==0 and result['final'] is None


@pytest.mark.parametrize('distances,positive,negative,ambiguous,supervised,null',[
    ([8.,12.,12.01,9.],[1,0,0,0],[0,0,1,0],[0,1,0,1],True,False),
    ([8.01,12.,12.01,9.],[0,0,0,0],[0,0,1,0],[1,1,0,1],False,False),
    ([13.,20.,30.,40.],[0,0,0,0],[1,1,1,1],[0,0,0,0],True,True),
])
def test_active_label_boundaries_and_ambiguity_apply_to_all_selection_losses(monkeypatch,distances,positive,negative,ambiguous,supervised,null):
    errors=torch.tensor([[d,0.] for d in distances])
    _,x,gt,_,_,m,_,kwargs=make_case(monkeypatch,errors=errors)
    out,active,_=mechanism_forward(m,x,**kwargs);total,d=loss(out,active,gt,m)
    for name,expected in [('positive',positive),('negative',negative),('ambiguous',ambiguous)]:
        assert d['labels'][name][0,0].tolist()==[bool(v) for v in expected]
    assert bool(d['labels']['supervised'][0,0])==supervised and bool(d['labels']['null_target'][0,0])==null
    assert d['shared_labels_for']==['auxiliary','initial_selection','final_selection']
    assert all(torch.isfinite(d[k]) for k in ['auxiliary','initial_selection','final_selection','geometry','distillation'])


def test_loss_qualification_and_tolerance_mismatch_fail_closed(monkeypatch):
    _,x,gt,_,_,m,_,kwargs=make_case(monkeypatch)
    out,active,local=mechanism_forward(m,x,**kwargs)
    altered=dict(active,candidate_valid=~active['candidate_valid'])
    with pytest.raises(ValueError,match='eligibility'):loss(out,altered,gt,m)
    altered=dict(active,candidate_xy=active['candidate_xy']+1)
    with pytest.raises(ValueError,match='coordinates'):loss(out,altered,gt,m)
    bad=dict(m.config['loss'],positive_radius_px=2.)
    controls=control_grid((256,256),x['source_xy'])
    with pytest.raises(ValueError,match='tolerances'):
        mechanism_loss(out,active,gt,x['source_valid'],controls,torch.ones(controls.shape[:2],dtype=torch.bool),bad,
                       method='refine_before_select',label_policy=B3_LABEL_POLICY)
    with pytest.raises(ValueError,match='eligibility'):
        m(**dict(active,candidate_valid=~active['candidate_valid']),mechanism_context=local)


def test_failed_raw_correct_coverage_loss_and_newly_correct_are_separate_nodes(monkeypatch):
    mask=torch.ones(1,16,4,dtype=torch.bool);mask[:,:,0]=False
    errors=torch.tensor([[0.,0.],[30.,0.],[32.,0.],[0.,20.]])
    _,x,gt,raw,truth,m,_,kwargs=make_case(monkeypatch,active=mask,errors=errors)
    # Source1's previously WRONG candidate1 refines exactly to GT, rescuing it.
    original=kwargs['refiner'].forward
    def second(*a,**kw):
        out=original(*a,**kw);out['refined'][0,1,1]=truth[0,1];return out
    monkeypatch.setattr(kwargs['refiner'],'forward',second)
    out,active,local=mechanism_forward(m,x,**kwargs)
    raw_correct=(raw['candidate_xy']-truth[:,:,None]).norm(dim=-1)<=2
    current=active['candidate_valid'] & ((active['candidate_xy']-truth[:,:,None]).norm(dim=-1)<=2)
    masks,counts=review_coverage_nodes(raw_correct[0],current[0],active['candidate_valid'][0])
    assert counts['raw_correct_review_failed']==16
    assert counts['raw_coverage_lost_at_eligibility']==16
    assert counts['raw_coverage_lost_after_review']==15
    assert counts['fallback_coordinate_coverage_removed_by_eligibility']==15
    assert counts['newly_correct_refined_candidate']==1
    baseline=CardinalityAffine(m.config);baseline.load_state_dict({k:v for k,v in m.state_dict().items() if not k.startswith('correction.')})
    old=baseline(**raw)
    # Explicit original baseline winners are raw-correct for this diagnostic.
    old['final_logits']=torch.full_like(old['final_logits'],-10.);old['final_logits'][...,0]=10.
    controls=control_grid((256,256),x['source_xy']);valid=torch.ones(controls.shape[:2],dtype=torch.bool)
    meta=dict(sample_ids=['synthetic'],source_ids=[list(range(16))],candidate_ids=[torch.arange(64).reshape(16,4).tolist()])
    terminal=dict(localized=None,selected=None,final=None,inliers=None,backend_calls=0,failure_stage='not_requested')
    row,arrays=pair_diagnostics(out,old,raw,active,local,terminal,meta,0,gt,controls,valid)
    assert row['stages']['review_eligibility']['net_coverage_loss_with_failed_raw_correct']==15
    assert row['active_correct_unique_sources']==1 and row['raw_correct_unique_sources']==16
    assert int((arrays['first_lost_stage_index']==0).sum())==15
    assert arrays['candidate_valid_active'].sum()==48


def test_nonfinite_and_outside_refined_endpoint_becomes_ineligible(monkeypatch):
    _,x,gt,raw,_,m,_,kwargs=make_case(monkeypatch)
    original=kwargs['refiner'].forward
    def corrupt(*a,**kw):
        r=original(*a,**kw);r['refined'][:,:,0]=float('nan');r['refined'][:,:,1,0]=256.;return r
    monkeypatch.setattr(kwargs['refiner'],'forward',corrupt)
    out,active,local=mechanism_forward(m,x,**kwargs)
    assert not active['candidate_valid'][...,:2].any()
    torch.testing.assert_close(active['candidate_xy'][...,:2,:],raw['candidate_xy'][...,:2,:],atol=0,rtol=0)
    assert torch.isfinite(local['evidence']).all()
    total,_=loss(out,active,gt,m);assert torch.isfinite(total)


@pytest.mark.parametrize('method',['baseline_continue','candidate_joint_support','affine_higher_order_support'])
def test_common_hook_regresses_executed_old_forward_loss_and_gradients(method):
    # Load frozen source text from the previous delivery, not a mirrored model.
    import sdgm.candidate_mechanisms as current
    old_core=subprocess.check_output(['git','show','194789d:sdgm/cardinality_ablation.py'],text=True)
    ns={'__name__':'sdgm._review_old_cardinality','__package__':'sdgm'}
    exec(compile(old_core,'194789d/cardinality_ablation.py','exec'),ns)
    old_mech=subprocess.check_output(['git','show','194789d:sdgm/candidate_mechanisms.py'],text=True)
    old_mech=old_mech.replace('from .cardinality_ablation import CardinalityAffine, prepare_inputs','')
    ns.update(__name__='sdgm._review_old_mechanisms')
    exec(compile(old_mech,'194789d/candidate_mechanisms.py','exec'),ns)
    cfg,x,gt,_=case();cfg['semantics']['enabled']=False
    old=ns['MechanismAffine'](cfg,settings(method));new=MechanismAffine(cfg,settings(method))
    if method!='baseline_continue':
        with torch.no_grad():old.correction.network[-1].weight.fill_(.02)
    new.load_state_dict(old.state_dict(),strict=True)
    a=old(**x);b=new(**x)
    for key in ['initial_logits','final_logits','final_prob','affine_soft','affine_hard','selected_candidate','selected_weight']:
        torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
    controls=control_grid((256,256),x['source_xy']);cv=torch.ones(controls.shape[:2],dtype=torch.bool)
    from sdgm.cardinality_ablation_loss import cardinality_loss
    la,_=cardinality_loss(a,x,gt,x['source_valid'],controls,cv,cfg['loss'])
    lb,_=cardinality_loss(b,x,gt,x['source_valid'],controls,cv,cfg['loss'])
    torch.testing.assert_close(la,lb,atol=0,rtol=0)
    la.backward();lb.backward()
    for (name,p),(other,q) in zip(old.named_parameters(),new.named_parameters()):
        assert name==other
        if p.grad is None:assert q.grad is None
        else:torch.testing.assert_close(p.grad,q.grad,atol=0,rtol=0)


def test_all_invalid_still_uses_real_gt_distillation_sar_gradients_and_frozen_teacher(monkeypatch):
    from test_four_branch_affine import semantic_fixture
    cfg,x,gt,provider,optical,structure,fields=semantic_fixture()
    cfg['module'].update(candidate_count=4,hypothesis_count=1)
    cfg['module']['preferences']=cfg['module']['preferences'][:1]
    m=MechanismAffine(cfg,settings('refine_before_select'))
    args=locator_case();orig=args['refiner'].forward
    def no_reviews(*a,**kw):
        r=orig(*a,**kw);r['valid'].zero_();return r
    monkeypatch.setattr(args['refiner'],'forward',no_reviews)
    before=object_digest(dict(model=m.state_dict(),provider=provider.state_dict(),locator=args['refiner'].state_dict()))
    out,active,_=mechanism_forward(m,x,semantic_fields=fields,refiner=args['refiner'],maps=args['maps'],
        pyramid=dict(sar8=structure),source_support=args['source_support'],target_support=args['target_support'])
    total,d=loss(out,active,gt,m,semantic_fields=fields)
    assert d['distillation_log']['samples']>0 and d['distillation']>0
    assert d['auxiliary']==d['initial_selection']==d['final_selection']==d['geometry']==0
    total.backward()
    assert any(p.grad is not None and p.grad.norm()>0 for p in provider.sar_adapter.parameters())
    assert all(p.grad is None for p in provider.teacher.parameters()) and not provider.teacher.training
    assert all(p.grad is None for p in args['refiner'].parameters())
    assert before==object_digest(dict(model=m.state_dict(),provider=provider.state_dict(),locator=args['refiner'].state_dict()))
    assert optical.grad is None and structure.grad is None


def test_active_loss_backward_reaches_shared_scoring_and_new_head_without_state_change(monkeypatch):
    _,x,gt,_,_,m,args,kwargs=make_case(monkeypatch)
    before=object_digest(dict(model=m.state_dict(),locator=args['refiner'].state_dict()))
    out,active,_=mechanism_forward(m,x,**kwargs)
    total,d=loss(out,active,gt,m);total.backward()
    assert m.correction.network[-1].weight.grad.norm()>0
    assert m.queries.grad.norm()>0 and any(p.grad is not None and p.grad.norm()>0 for p in m.score.parameters())
    assert m.correction.network[0].weight.grad.norm()==0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    assert all(p.grad is None for p in args['refiner'].parameters())
    assert before==object_digest(dict(model=m.state_dict(),locator=args['refiner'].state_dict()))
    m.zero_grad(set_to_none=True)
    with torch.no_grad():m.correction.network[-1].weight.fill_(.02)
    out,active,_=mechanism_forward(m,x,**kwargs);total,d=loss(out,active,gt,m);total.backward()
    assert m.correction.network[0].weight.grad.norm()>0


def test_terminal_refuses_changed_active_endpoints_before_calling_backend(monkeypatch):
    _,x,gt,_,_,m,args,kwargs=make_case(monkeypatch)
    out,active,local=mechanism_forward(m,x,**kwargs)
    with pytest.raises(ValueError,match='coordinates'):
        terminal_once('refine_before_select',out,dict(active,candidate_xy=active['candidate_xy']+1),x,local,0,
            args['refiner'],args['maps'],args['source_support'],args['target_support'],args['foundation'])


def test_failed_raw_positive_does_not_override_active_ambiguity(monkeypatch):
    mask=torch.ones(1,16,4,dtype=torch.bool);mask[:,:,0]=False
    errors=torch.tensor([[0.,0.],[9.,0.],[20.,0.],[30.,0.]])
    _,x,gt,_,_,m,_,kwargs=make_case(monkeypatch,active=mask,errors=errors)
    out,active,_=mechanism_forward(m,x,**kwargs);total,d=loss(out,active,gt,m)
    assert not d['labels']['positive'].any()
    assert d['labels']['ambiguous'][:,:,1].all()
    assert not d['labels']['supervised'].any() and not d['labels']['null_target'].any()
    assert d['auxiliary']==d['initial_selection']==d['final_selection']==0
    assert torch.isfinite(total)


@pytest.mark.parametrize('all_invalid',[False,True])
def test_preselection_diagnostic_choices_obey_same_active_eligibility(monkeypatch,all_invalid):
    mask=torch.ones(1,16,4,dtype=torch.bool);mask[:,:,0]=False
    if all_invalid:mask.zero_()
    _,x,gt,raw,_,m,_,kwargs=make_case(monkeypatch,active=mask)
    monkeypatch.setattr(m.score,'forward',lambda z:z.new_tensor([100.,4.,-4.,-4.]).expand(*z.shape[:-1]))
    out,active,local=mechanism_forward(m,x,**kwargs)
    baseline=CardinalityAffine(m.config)
    baseline.load_state_dict({k:v for k,v in m.state_dict().items() if not k.startswith('correction.')})
    controls=control_grid((256,256),x['source_xy']);valid=torch.ones(controls.shape[:2],dtype=torch.bool)
    meta=dict(sample_ids=['synthetic'],source_ids=[list(range(16))],candidate_ids=[torch.arange(64).reshape(16,4).tolist()])
    terminal=dict(localized=None,selected=None,final=None,inliers=None,backend_calls=0,failure_stage='not_requested')
    row,arrays=pair_diagnostics(out,baseline(**raw),raw,active,local,terminal,meta,0,gt,controls,valid)
    for stage in ['before_support','after_correction','after_feedback']:
        choice=arrays[stage+'_choice'];chosen=choice<4
        assert active['candidate_valid'][0,torch.arange(16)[chosen],choice[chosen]].all()
        if all_invalid:assert choice.eq(4).all()


def test_review_coverage_loss_cause_separates_failed_moved_and_mixed():
    raw=torch.tensor([[1,0,0,0],[1,0,0,0],[1,1,0,0]],dtype=torch.bool)
    active=torch.tensor([[0,1,1,1],[1,1,1,1],[0,1,1,1]],dtype=torch.bool)
    current=torch.zeros_like(raw)
    masks,counts=review_coverage_nodes(raw,current,active)
    assert masks['coverage_loss_failed_only'].tolist()==[True,False,False]
    assert masks['coverage_loss_valid_refinement_only'].tolist()==[False,True,False]
    assert masks['coverage_loss_mixed_failure_and_movement'].tolist()==[False,False,True]
