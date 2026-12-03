"""Cardinality-only generalization, original4x4 regression, no optimizer updates."""
import copy
import json
from pathlib import Path

import torch

from sdgm.cardinality_ablation import CardinalityAffine,top_one_inputs
from sdgm.cardinality_ablation_loss import cardinality_loss
from sdgm.four_branch_affine import FourBranchAffine
from sdgm.four_branch_loss import four_branch_loss
from sdgm.four_branch_geometry import control_grid
from test_four_branch_affine import fixture


def test_default4x4_forward_loss_and_gradients_regress_original():
    cfg,x,gt,_=fixture();cfg['semantics']['enabled']=False
    torch.manual_seed(123);old=FourBranchAffine(cfg);new=CardinalityAffine(cfg);new.load_state_dict(old.state_dict(),strict=True)
    a=old(**x);b=new(**x)
    for key in ['initial_logits','final_logits','final_prob','affine_hard','affine_soft','selected_valid','hard_valid','selected_candidate']:
        torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
    controls=control_grid((256,256),x['source_xy']);valid=torch.ones(controls.shape[:2],dtype=torch.bool)
    la,da=four_branch_loss(a,x,gt,x['source_valid'],controls,valid,cfg['loss'])
    lb,db=cardinality_loss(b,x,gt,x['source_valid'],controls,valid,cfg['loss'])
    torch.testing.assert_close(la,lb,atol=0,rtol=0);la.backward();lb.backward()
    for (na,pa),(nb,pb) in zip(old.named_parameters(),new.named_parameters()):
        assert na==nb
        if pa.grad is None:assert pb.grad is None
        else:torch.testing.assert_close(pa.grad,pb.grad,atol=0,rtol=0)


def test_one_candidate_chosen_before_graph_topscore_no_valid_invention_and_ties():
    _,x,_,_=fixture();x=copy.deepcopy(x)
    x['candidate_logits'].fill_(0.);x['candidate_valid'][:,0]=False
    one,ids=top_one_inputs(x)
    assert one['candidate_xy'].shape[-2]==one['candidate_features'].shape[-2]==1
    assert not one['candidate_valid'][:,0].any() and torch.equal(one['source_valid'],x['source_valid'])
    for i in range(1,x['source_xy'].shape[1]):
        xy=x['candidate_xy'][:,i];targetid=((xy[...,1]-3.5)/8).round().long()*32+((xy[...,0]-3.5)/8).round().long()
        torch.testing.assert_close(ids[:,i],targetid.argmin(-1))


def single_case():
    cfg,x,gt,_=fixture();cfg['semantics']['enabled']=False;cfg['module'].update(candidate_count=1,hypothesis_count=1)
    cfg['module']['preferences']=cfg['module']['preferences'][:1];one,_=top_one_inputs(x)
    model=CardinalityAffine(cfg);out=model(**one);controls=control_grid((256,256),one['source_xy']);valid=torch.ones(controls.shape[:2],dtype=torch.bool)
    return cfg,one,gt,model,out,controls,valid


def test_single_true_cardinality_gradients_and_epsilon_reduces_to_weight_one():
    cfg,x,gt,m,o,c,v=single_case()
    assert o['final_prob'].shape[1]==1 and o['final_prob'].shape[-1]==2 and m.queries.shape[0]==1
    loss,detail=cardinality_loss(o,x,gt,x['source_valid'],c,v,cfg['loss'])
    assert torch.isfinite(loss) and torch.all(detail['selection_branch_weights']==1)
    conf=copy.deepcopy(cfg['loss']);conf['selection_epsilon']=0.
    old,_=cardinality_loss(o,x,gt,x['source_valid'],c,v,conf)
    torch.testing.assert_close(loss,old,atol=0,rtol=0)
    ga,=torch.autograd.grad(loss,m.queries,retain_graph=True);gb,=torch.autograd.grad(old,m.queries,retain_graph=True)
    torch.testing.assert_close(ga,gb,atol=0,rtol=0);assert torch.isfinite(ga).all() and ga.norm()>0


def test_single_all_invalid_keeps_null_and_invalid_transform_without_fake_match():
    cfg,x,gt,m,o,c,v=single_case();x['candidate_valid'].zero_();o=m(**x)
    loss,detail=cardinality_loss(o,x,gt,x['source_valid'],c,v,cfg['loss'])
    assert torch.isfinite(loss) and not o['hard_valid'].any() and not o['selected_valid'].any()
    assert o['selected_candidate'].eq(-1).all() and o['final_prob'][...,-1].eq(1).all()
    assert detail['all_soft_invalid'].all()


def test_single_semantic_path_and_adapter_get_gradients_teacher_and_images_frozen():
    from test_four_branch_affine import semantic_fixture
    cfg,x,gt,provider,optical,structure,fields=semantic_fixture()
    cfg['module'].update(candidate_count=1,hypothesis_count=1);cfg['module']['preferences']=cfg['module']['preferences'][:1]
    one,_=top_one_inputs(x);m=CardinalityAffine(cfg);o=m(**one,semantic_fields=fields)
    assert o['diagnostics']['semantic_sample_valid'].shape==(1,16,1,9)
    controls=control_grid((256,256),one['source_xy']);valid=torch.ones(controls.shape[:2],dtype=torch.bool)
    loss,detail=cardinality_loss(o,one,gt,one['source_valid'],controls,valid,cfg['loss'],semantic_fields=fields)
    loss.backward()
    assert torch.isfinite(m.queries.grad).all() and m.queries.grad.norm()>0
    assert any(p.grad is not None and p.grad.norm()>0 for p in provider.sar_adapter.parameters())
    assert any(p.grad is not None and p.grad.norm()>0 for p in m.semantic_projection.parameters())
    assert not provider.teacher.training and all(p.grad is None for p in provider.teacher.parameters())
    assert optical.grad is None and structure.grad is None


def test_top1_source_candidate_permutation_keeps_same_physical_candidate():
    cfg,x,gt,_=fixture();one,_=top_one_inputs(x)
    order=torch.tensor([2,0,3,1]);z=copy.deepcopy(x)
    for key in ['candidate_xy','candidate_logits','candidate_features','candidate_valid']:z[key]=z[key][:,:,order]
    other,_=top_one_inputs(z)
    for key in ['candidate_xy','candidate_logits','candidate_features','candidate_valid']:torch.testing.assert_close(one[key],other[key],atol=0,rtol=0)
