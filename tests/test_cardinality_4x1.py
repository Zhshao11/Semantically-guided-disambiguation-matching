"""K4/H1 engineering checks only: synthetic input and zero-update reference."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sdgm.cardinality_ablation import CardinalityAffine,top_one_inputs
from sdgm.cardinality_ablation_loss import cardinality_loss
from sdgm.cardinality_control import (generator_from_single_zero,load_single_zero,native_grid_identity,
    original_four_inputs,refine_and_fit_single)
from sdgm.four_branch_geometry import control_grid,project
from sdgm.four_branch_smoke_audit import object_digest
from test_four_branch_affine import fixture,semantic_fixture

CFG=Path('configs/cardinality_4x1_20261203.json')


@pytest.fixture(autouse=True)
def zero_updates(monkeypatch):
    threads=torch.get_num_threads();torch.set_num_threads(1)
    monkeypatch.setattr(torch.optim.Optimizer,'__init__',lambda *a,**k:pytest.fail('Optimizer forbidden in engineering checks'))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026120304);yield
    torch.set_num_threads(threads)


def case():
    cfg,x,gt,correct=fixture(batch=1)
    cfg['module'].update(candidate_count=4,hypothesis_count=1)
    cfg['module']['preferences']=cfg['module']['preferences'][:1]
    return cfg,x,gt,correct


def loss(model,x,gt,cfg,fields=None):
    out=model(**x,semantic_fields=fields)
    controls=control_grid((256,256),x['source_xy'])
    total,detail=cardinality_loss(out,x,gt,x['source_valid'],controls,torch.ones(controls.shape[:2],dtype=torch.bool),cfg['loss'],semantic_fields=fields)
    return out,total,detail


def test_true_shapes_and_all_fit_calls_have_only_one_hypothesis(monkeypatch):
    import sdgm.cardinality_ablation as module
    cfg,x,gt,_=case();model=CardinalityAffine(cfg);seen=[];original=module.weighted_affine
    def spy(source,target,weights,*args):
        seen.append(tuple(weights.shape));return original(source,target,weights,*args)
    monkeypatch.setattr(module,'weighted_affine',spy)
    out=model(**x)
    assert model.queries.shape==(1,32) and model.fixed_preferences.shape==(1,3)
    assert out['final_prob'].shape==(1,1,16,5) and out['affine_hard'].shape==(1,1,2,3)
    assert seen==[(1,1,16,4)]*3  # initial soft, final soft, final hard; no four explanations


def test_original_candidate_bank_preserved_and_native_identity():
    cfg,x,_,_=case();full,ids=original_four_inputs(x)
    assert full is x and ids is None
    for name in ['candidate_xy','candidate_features','candidate_logits','candidate_valid']:
        assert full[name].data_ptr()==x[name].data_ptr()
    native=dict(source_xy=torch.tensor([[[3.5,3.5],[27.5,11.5]]]),source_valid=torch.ones(1,2,dtype=torch.bool),
        candidate_xy=torch.tensor([[[[3.5,3.5],[11.5,3.5],[19.5,3.5],[27.5,3.5]],[[3.5,11.5],[11.5,11.5],[19.5,11.5],[27.5,11.5]]]]),
        candidate_valid=torch.tensor([[[1,1,0,0],[1,1,1,1]]],dtype=torch.bool))
    identity=native_grid_identity(native)
    assert identity['source_ids'].tolist()==[[0,35]]
    assert identity['candidate_ids'].tolist()==[[[0,1,-1,-1],[32,33,34,35]]]


@pytest.mark.parametrize('method',['A','R'])
def test_real_candidate_functions_and_schedule_match_old_single_top1(method):
    from sdgm.coarse import StructuralRetriever
    from sdgm.matching_foundation import generate_candidates
    from sdgm.relation_foundation import frozen_relation_inputs
    from sdgm.structure_region_routing import StructuralRegionRouter
    model=StructuralRetriever(.1,image_hw=(256,256)).requires_grad_(False).eval()
    router=StructuralRegionRouter(**json.loads(Path('configs/structure_region_routing.json').read_text())['module']).requires_grad_(False).eval()
    pyramid=dict(optical8=torch.randn(1,128,32,32),sar8=torch.randn(1,128,32,32),scores=torch.randn(1,144,1024))
    support=torch.ones(1,1,256,256,dtype=torch.bool);support[:,:,:12,:20]=False
    before=object_digest(dict(model=model.state_dict(),router=router.state_dict()))
    expected=generate_candidates(model,None,pyramid,None,support,support,method,region_router=router)
    full,_=frozen_relation_inputs(model,None,pyramid,None,support,support,method,['synthetic'],{},router)
    result,_=original_four_inputs(full);one,chosen=top_one_inputs(full)
    # Execute the two actual Runtime.inputs methods without constructing a
    # training runtime, opening images, or creating an optimizer.
    import subprocess
    from scripts.train_cardinality_1x1 import Runtime as CurrentRuntime
    from scripts.train_cardinality_4x1 import Runtime as NewRuntime
    historical=subprocess.check_output(['git','show','18b15d5b2edd7d8c4ddd3944ee10d4378fb0ec8f:scripts/train_cardinality_1x1.py'],text=True)
    namespace={'__name__':'historical_cardinality_fixture'}
    exec(compile(historical,'historical_train_cardinality_1x1.py','exec'),namespace)
    OldRuntime=namespace['Runtime']
    cfg=json.loads(CFG.read_text());cfg['candidate_policy']['A_probability']=1. if method=='A' else 0.
    batch=dict(id=['synthetic'],source_support=support,target_support=support)
    old=object.__new__(OldRuntime);new=object.__new__(NewRuntime);current=object.__new__(CurrentRuntime)
    for runtime in [old,new,current]:
        runtime.cfg=cfg;runtime.device=torch.device('cpu');runtime.wrapper=SimpleNamespace(model=model,context=None,projection=None,region_router=router)
    ox,om=old.inputs(batch,pyramid);nx,nm=new.inputs(batch,pyramid)
    cx,cm=current.inputs(batch,pyramid);assert cm==om
    for key in ox:
        if isinstance(ox[key],torch.Tensor):torch.testing.assert_close(cx[key],ox[key],atol=0,rtol=0)
        else:assert cx[key]==ox[key]
    assert om['full_candidate_fingerprint']==nm['candidate_fingerprint']==nm['full_candidate_fingerprint']
    assert nm['candidate_methods']==om['candidate_methods']==[method]
    assert nx['candidate_xy'].shape==(1,144,4,2) and ox['candidate_xy'].shape==(1,144,1,2)
    assert nm['original_top1_indices'] is None
    for key in ['candidate_xy','candidate_logits','candidate_features','candidate_valid']:
        torch.testing.assert_close(nx[key],full[key],atol=0,rtol=0)
    for field,original in [('candidate_xy','pixel_xy'),('candidate_logits','scores'),('candidate_valid','valid')]:
        torch.testing.assert_close(result[field],expected[original],atol=0,rtol=0)
    ids=native_grid_identity(result)['candidate_ids']
    torch.testing.assert_close(ids,torch.where(result['candidate_valid']&result['source_valid'][...,None],expected['indices'],-1),atol=0,rtol=0)
    for key in ['candidate_xy','candidate_logits','candidate_features','candidate_valid']:
        index=chosen[...,None]
        while index.ndim<full[key].ndim:index=index[...,None]
        expected_one=full[key].gather(2,index.expand(*chosen.shape,1,*full[key].shape[3:]))
        if key=='candidate_valid':expected_one=expected_one&full['source_valid'][...,None]
        torch.testing.assert_close(one[key],expected_one,atol=0,rtol=0)
    assert before==object_digest(dict(model=model.state_dict(),router=router.state_dict()))


@pytest.mark.parametrize('semantics',[False,True])
def test_masked4_regresses1_forward_loss_gradients_without_slot_leakage(semantics):
    cfg,x,gt,_=case();one,chosen=top_one_inputs(x)
    fields=None
    if semantics:
        cfg,x,gt,provider,optical,structure,fields=semantic_fixture()
        cfg['module'].update(candidate_count=4,hypothesis_count=1)
        cfg['module']['preferences']=cfg['module']['preferences'][:1]
        one,chosen=top_one_inputs(x)
    c1=copy.deepcopy(cfg);c1['module']['candidate_count']=1
    m1=CardinalityAffine(c1);m4=CardinalityAffine(cfg);m4.load_state_dict(m1.state_dict(),strict=True)
    masked=copy.deepcopy(x);masked['candidate_valid'].zero_()
    masked['candidate_valid'].scatter_(2,chosen[...,None],one['candidate_valid'])
    # Deliberately corrupt invalid slots: their values may not leak into graph or scores.
    for key in ['candidate_xy','candidate_features','candidate_logits']:
        mask=masked['candidate_valid']
        while mask.ndim<masked[key].ndim:mask=mask[...,None]
        masked[key]=torch.where(mask,masked[key],torch.full_like(masked[key],float('nan')))
    a,la,da=loss(m1,one,gt,c1,fields);b,lb,db=loss(m4,masked,gt,cfg,fields)
    for key in ['initial_logits','final_logits','final_prob']:
        valid_values=b[key][...,:4].gather(-1,chosen[:,None,:,None])
        restored=torch.cat([valid_values,b[key][...,-1:]],-1)
        torch.testing.assert_close(restored,a[key],atol=1e-6,rtol=1e-6)
    for key in ['hard_valid','soft_valid','selected_valid']:
        torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
    for key in ['affine_hard','affine_soft']:
        torch.testing.assert_close(a[key],b[key],atol=3e-5,rtol=1e-6)
    torch.testing.assert_close(la,lb,atol=1e-6,rtol=1e-6)
    for key in ['auxiliary','initial_selection','final_selection','geometry']:
        torch.testing.assert_close(da[key],db[key],atol=1e-6,rtol=1e-6)
    la.backward(retain_graph=True);lb.backward();max_grad=0.
    for (name,p),(other,q) in zip(m1.named_parameters(),m4.named_parameters()):
        assert name==other
        if p.grad is None:assert q.grad is None
        else:
            torch.testing.assert_close(p.grad,q.grad,atol=2e-5,rtol=1e-5)
            max_grad=max(max_grad,float((p.grad-q.grad).abs().max()))
    result=dict(passed=True,semantics=semantics,invalid_evidence_was_nan=True,
        loss_absolute_difference=float((la-lb).abs().detach()),
        hard_affine_max_element_difference=float((a['affine_hard']-b['affine_hard']).abs().max().detach()),
        soft_affine_max_element_difference=float((a['affine_soft']-b['affine_soft']).abs().max().detach()),
        hard_projection_RMSE_px=float((project(a['affine_hard'].double(),control_grid((256,256),x['source_xy']).double())-
                                      project(b['affine_hard'].double(),control_grid((256,256),x['source_xy']).double())).square().sum(-1).mean().sqrt().detach()),
        soft_projection_RMSE_px=float((project(a['affine_soft'].double(),control_grid((256,256),x['source_xy']).double())-
                                      project(b['affine_soft'].double(),control_grid((256,256),x['source_xy']).double())).square().sum(-1).mean().sqrt().detach()),
        parameter_gradient_max_absolute_difference=max_grad,
        tolerances=dict(logits_loss_atol=1e-6,logits_loss_rtol=1e-6,affine_atol=3e-5,affine_rtol=1e-6,gradient_atol=2e-5,gradient_rtol=1e-5))
    destination=Path('artifacts/cardinality_4x1_20261203/tests')
    destination.mkdir(exist_ok=True,parents=True)
    (destination/('masked1_regression_semantic_'+str(semantics)+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    m1.zero_grad(set_to_none=True);m4.zero_grad(set_to_none=True)
    if semantics:provider.zero_grad(set_to_none=True)


def controlled_scores(monkeypatch,model,correct,reject_first=False):
    n=len(correct);scores=torch.full((1,1,n,4),-30.)
    scores.scatter_(-1,correct[None,None,:,None],30.)
    null=torch.full((1,1,n,1),-30.)
    if reject_first:null[:,:,0]=60.
    monkeypatch.setattr(model.score,'forward',lambda _:scores)
    monkeypatch.setattr(model.reject,'forward',lambda _:null)
    monkeypatch.setattr(model.feedback,'forward',lambda _:torch.zeros_like(scores[...,None]))
    monkeypatch.setattr(model.feedback_reject,'forward',lambda _:torch.zeros_like(null))


def test_mixed_candidate_numbers_one_edge_per_source_and_rejection(monkeypatch):
    cfg,x,gt,correct=case();m=CardinalityAffine(cfg);controlled_scores(monkeypatch,m,correct,True)
    out=m(**x);assert out['hard_valid'].all()
    torch.testing.assert_close(out['selected_candidate'][0,0,1:],correct[1:],atol=0,rtol=0)
    assert out['selected_candidate'][0,0,0]==-1 and not out['selected_valid'][0,0,0]
    assert int(out['diagnostics']['hard_fit'][0][0]['distinct_sources'])==15
    torch.testing.assert_close(out['affine_hard'],gt[:,None],atol=3e-5,rtol=1e-6)


@pytest.mark.parametrize('kind',['all_invalid','all_reject','insufficient','collinear','valid_nonfinite','soft_invalid'])
def test_failures_preserve_existing_rules(monkeypatch,kind):
    cfg,x,gt,correct=case();m=CardinalityAffine(cfg)
    if kind=='all_invalid':x['candidate_valid'].zero_()
    if kind=='insufficient':x['source_valid'][:,3:]=False
    if kind=='collinear':x['source_xy'][...,1]=100
    if kind=='valid_nonfinite':
        x['candidate_xy'][0,0,0,0]=float('nan')
        with pytest.raises(ValueError,match='Nonfinite'):m(**x)
        return
    if kind in ['all_reject','soft_invalid']:
        monkeypatch.setattr(m.reject,'forward',lambda z:torch.full((*z.shape[:-1],1),100.))
        monkeypatch.setattr(m.feedback_reject,'forward',lambda z:torch.zeros((*z.shape[:-1],1)))
    out,total,detail=loss(m,x,gt,cfg)
    assert torch.isfinite(total) and not out['hard_valid'].any()
    assert not out['affine_hard'].any()
    if kind in ['all_invalid','all_reject','soft_invalid']:
        assert not out['selected_valid'].any() and out['selected_candidate'].eq(-1).all()
    if kind in ['all_invalid','soft_invalid']:
        assert detail['all_soft_invalid'].all() and detail['recovery'].all()
        assert not detail['branch_assignment'].any() and detail['geometry']==0
        assert detail['selection_branch_weights'].eq(1).all()


def test_feedback_is_one_round_original_pixel_residual_no_GT(monkeypatch):
    import sdgm.cardinality_ablation as module
    cfg,x,gt,_=case();m=CardinalityAffine(cfg);seen=[]
    original=m.feedback.forward
    def spy(value):seen.append(value.detach());return original(value)
    monkeypatch.setattr(m.feedback,'forward',spy)
    out=m(**x);assert len(seen)==1
    matrix=out['diagnostics']['initial_affine_soft']
    expected=x['candidate_xy'][:,None]-project(matrix.detach(),x['source_xy'])[:,:,:,None]
    torch.testing.assert_close(out['diagnostics']['feedback_residual_px'],expected,atol=0,rtol=0)
    assert out['diagnostics']['feedback_affine_detached']
    with pytest.raises(TypeError):m(**x,gt_affine=gt)


def test_single_epsilon_is_weight_one_in_normal_and_recovery():
    cfg,x,gt,_=case();m=CardinalityAffine(cfg);out,total,detail=loss(m,x,gt,cfg)
    assert detail['selection_branch_weights'].eq(1).all()
    cfg0=copy.deepcopy(cfg);cfg0['loss']['selection_epsilon']=0
    _,old,_=loss(m,x,gt,cfg0)
    torch.testing.assert_close(total,old,atol=0,rtol=0)
    a,=torch.autograd.grad(total,m.queries,retain_graph=True);b,=torch.autograd.grad(old,m.queries)
    torch.testing.assert_close(a,b,atol=0,rtol=0)


def test_backward_frozen_statistics_and_cleaned_gradients_no_parameter_change():
    cfg,x,gt,provider,optical,structure,fields=semantic_fixture()
    cfg['module'].update(candidate_count=4,hypothesis_count=1);cfg['module']['preferences']=cfg['module']['preferences'][:1]
    m=CardinalityAffine(cfg);snapshot=object_digest(dict(generator=m.state_dict(),provider=provider.state_dict()))
    out,total,detail=loss(m,x,gt,cfg,fields);total.backward()
    assert torch.isfinite(m.queries.grad).all() and m.queries.grad.norm()>0
    assert any(p.grad is not None and p.grad.norm()>0 for p in provider.sar_adapter.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in list(m.parameters())+list(provider.parameters()))
    assert all(p.grad is None and not p.requires_grad for p in provider.teacher.parameters())
    assert not provider.teacher.training and optical.grad is None and structure.grad is None
    assert snapshot==object_digest(dict(generator=m.state_dict(),provider=provider.state_dict()))
    m.zero_grad(set_to_none=True);provider.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in list(m.parameters())+list(provider.parameters()))


def test_real_single_zero_mapping_rng_preservation_and_reload(tmp_path):
    cfg=json.loads(CFG.read_text());g=json.loads(Path(cfg['generator_config']).read_text())
    zero=load_single_zero(cfg['ablation']['zero_initialization_path'],cfg['ablation']['zero_initialization_sha256'])
    before=torch.random.get_rng_state().clone();m=generator_from_single_zero(g,zero)
    assert torch.equal(before,torch.random.get_rng_state())
    for name,value in m.state_dict().items():assert torch.equal(value,zero['model']['generator'][name])
    path=tmp_path/'initial.pt';torch.save(dict(model=m.state_dict(),config=g),path)
    saved=torch.load(path,weights_only=False);other=CardinalityAffine(g);other.load_state_dict(saved['model'],strict=True)
    assert saved['config']==g and object_digest(m.state_dict())==object_digest(other.state_dict())
    broken=copy.deepcopy(zero['model']['generator']);broken['extra_unreviewed']=torch.zeros(1)
    with pytest.raises(RuntimeError):m.load_state_dict(broken,strict=True)


def test_prepared_zero_uses_saved_artifact_and_rejects_updated_reference(tmp_path):
    from sdgm.cardinality_control import prepared_reference,sha256
    cfg=json.loads(CFG.read_text());zero=load_single_zero(cfg['ablation']['zero_initialization_path'],cfg['ablation']['zero_initialization_sha256'])
    prepared=prepared_reference(cfg,zero)
    assert prepared['initialization_only'] and prepared['progress']['actual_updates']==0
    updated=copy.deepcopy(zero);updated['progress']['actual_updates']=1
    path=tmp_path/'synthetic_nonzero.pt';torch.save(updated,path)
    with pytest.raises(ValueError,match='ZERO'):load_single_zero(path,sha256(path))


def test_single_locator_wrapper_exact_original_chain_and_freeze():
    from test_four_branch_localization import case as locator_case
    from sdgm.four_branch_localization import refine_one_branch,filter_and_fit
    args=locator_case();h=0;ref=args['refiner'];before=object_digest(ref.state_dict())
    source=args['source_xy'];coarse=args['coarse_transform'][h];active=args['selected_valid'][h]&args['source_valid'][0]
    centers=torch.einsum('ij,nj->ni',coarse[:,:2],source[0])+coarse[:,2]
    direct=refine_one_branch(ref,args['maps'],source,centers,active,args['source_support'],args['target_support'],args['foundation']['refiner']['chunk_queries'])
    selected,final,inliers=filter_and_fit(source[0].numpy(),direct['refined'],direct['valid'],direct['probability'],coarse.numpy(),args['foundation'])
    result=refine_and_fit_single(ref,args['maps'],source,coarse,True,args['selected_valid'][h],args['source_valid'],args['source_support'],args['target_support'],args['foundation'])
    for key in direct:np.testing.assert_array_equal(result['localized'][key],direct[key])
    np.testing.assert_array_equal(result['selected']['accepted'],selected['accepted'])
    np.testing.assert_array_equal(result['inliers'],inliers);assert result['final']==final
    assert before==object_digest(ref.state_dict()) and not ref.training
    assert all(p.grad is None and not p.requires_grad for p in ref.parameters())
    invalid=refine_and_fit_single(ref,args['maps'],source,coarse,False,args['selected_valid'][h],args['source_valid'],args['source_support'],args['target_support'],args['foundation'])
    assert invalid['localized'] is None and invalid['final'] is None


def test_authorization_guards_precede_runtime_and_optimizer(monkeypatch):
    from scripts.train_cardinality_1x1 import run_training
    from scripts import train_cardinality_4x1,evaluate_cardinality_4x1
    cfg=json.loads(CFG.read_text())
    with pytest.raises(PermissionError):run_training(cfg,{},runtime_type=lambda _:pytest.fail('Runtime must not construct'))
    train_only=copy.deepcopy(cfg);train_only['training_authorized']=True
    with pytest.raises(PermissionError):run_training(train_only,{},runtime_type=lambda _:pytest.fail('Full evaluation remains unauthorized'))
    monkeypatch.setattr('sys.argv',['train_cardinality_4x1'])
    with pytest.raises(PermissionError):train_cardinality_4x1.main()
    monkeypatch.setattr('sys.argv',['evaluate_cardinality_4x1'])
    with pytest.raises(PermissionError):evaluate_cardinality_4x1.main()


def test_paired_summary_keeps_pair_domain_and_success_denominators():
    from scripts.summarize_cardinality_4x1 import paired_summary
    old=[dict(sample_id=str(i),source_group_id='g'+str(i//2),domain_fingerprint=str(i),coarse_success=i<2,final_success=i<2) for i in range(4)]
    new=copy.deepcopy(old);new[0]['final_success']=False;new[3]['final_success']=True
    result=paired_summary(old,new)
    assert result['final']['failure_to_success']==1 and result['final']['success_to_failure']==1
    new[0]['domain_fingerprint']='changed'
    with pytest.raises(ValueError):paired_summary(old,new)


def test_additional4x4_summary_retains_fixed_slots_without_union_selector():
    from scripts.summarize_cardinality_4x1 import additional_fixed_slots
    new=[dict(sample_id=str(i),source_group_id='g'+str(i//2),domain_fingerprint=str(i),coarse_success=i<2,final_success=i<2) for i in range(4)]
    old=copy.deepcopy(new)
    for i,row in enumerate(old):row.update(coarse_success=[i==h for h in range(4)],final_success=[i==h for h in range(4)])
    result=additional_fixed_slots(old,new)
    assert len(result)==8 and [r['fixed_slot'] for r in result]==[1,2,3,4]*2
    assert all(r['reference_success']==1 and r['new4x1_success']==2 for r in result)
