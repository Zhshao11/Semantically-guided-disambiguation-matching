import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import sdgm.matching_foundation as foundation
import sdgm.relation_foundation as adapter
from sdgm.coarse import StructuralRetriever,sample_support
from sdgm.context_descriptors import ContextDescriptorHead,orthogonal_projection
from sdgm.structure_region_routing import StructuralRegionRouter
from scripts.train_candidate_relation import load_config,train

CFG=json.loads((Path(__file__).parents[1]/'configs/matching_foundation.json').read_text())


class FrozenLocator(nn.Module):
    def project(self,p):return p
    def forward(self,maps,source,centers,valid,source_support,target_support):
        support=sample_support(target_support,centers.flatten(1,2),(256,256)).reshape(valid.shape)
        support &= sample_support(source_support,source,(256,256))[:,:,None]
        return dict(refined=centers,valid=valid&support,probability=torch.ones_like(valid,dtype=torch.float32)*.99,first=centers)


def fixture(monkeypatch):
    model=StructuralRetriever(image_hw=(256,256)).requires_grad_(False).eval()
    index=torch.tensor([2,9,20,29])
    yy,xx=torch.meshgrid(index,index,indexing='ij');ids=(yy*32+xx).flatten()
    model.source_feature_xy=torch.stack([xx,yy],-1).reshape(-1,2)
    features=torch.nn.functional.normalize(torch.randn(1,128,32,32),dim=1)
    scores=torch.full((1,16,1024),-5.);scores[0,torch.arange(16),ids]=5
    pyramid=dict(optical8=features,sar8=features.clone(),scores=scores)
    monkeypatch.setattr(foundation,'frozen_pyramid',lambda *a:pyramid)
    monkeypatch.setattr(adapter,'frozen_pyramid',lambda *a:pyramid)
    context=ContextDescriptorHead();refiner=FrozenLocator();projection=orthogonal_projection(1)
    optical=torch.randn(1,1,256,256);support=torch.ones(1,1,256,256,dtype=torch.bool)
    source_mask=support.clone();source_mask[:,:,70:90,65:85]=False;source_mask[:,:,:5,100:200]=False
    target_mask=support.clone();target_mask[:,:,150:180,100:130]=False;target_mask[:,:,-5:,20:100]=False
    args=(model,context,refiner,projection,optical,optical.clone(),source_mask,target_mask)
    return args,pyramid


@pytest.mark.parametrize('method',['A','R'])
def test_disabled_exact_original_complete_result_with_irregular_native_masks(monkeypatch,method):
    args,_=fixture(monkeypatch);router=StructuralRegionRouter() if method=='R' else None
    a=foundation.run_matching(*args,method,CFG,region_router=router)
    b=adapter.run_relation_matching(*args,method,CFG,enabled=False,region_router=router)
    assert a['final']['valid'] and b['final']['valid']
    for name in ['candidates','candidate_valid','refined','refined_valid','selected_xy','selected_slots','selected_valid','registered_sar','registered_valid']:
        np.testing.assert_array_equal(a[name],b[name])
    assert a['final']==b['final'] and a['selection_reason']==b['selection_reason']


class ForcedDecision(nn.Module):
    def __init__(self,have_hypothesis=True):super().__init__();self.have=have_hypothesis
    def forward(self,**inputs):
        b,n=inputs['source_valid'].shape
        valid=inputs['source_valid']&inputs['candidate_valid'][:,:,0]&self.have
        matrix=torch.tensor([[[[1.,0,0],[0,1,0]]]*4]).expand(b,-1,-1,-1).clone()
        hv=torch.zeros(b,4,dtype=torch.bool);hv[:,0]=self.have
        return dict(selected_candidate=torch.where(valid,torch.zeros(b,n,dtype=torch.long),-torch.ones(b,n,dtype=torch.long)),selected_valid=valid,
            selected_hypothesis=torch.full((b,),0 if self.have else -1,dtype=torch.long),selected_probability=valid.float()*.8,
            hypothesis_affine=matrix,hypothesis_valid=hv,rejection_reason=['ok' if self.have else 'no_numerically_valid_hypothesis']*b)


@pytest.mark.parametrize('have',[True,False])
def test_one_or_zero_backend_calls_and_conditional_probability_weights(monkeypatch,have):
    args,_=fixture(monkeypatch);calls=[];original=adapter.robust_affine
    def backend(source,target,weight,config,seed):
        calls.append((source.copy(),target.copy(),weight.copy(),copy.deepcopy(config),seed))
        return original(source,target,weight,config,seed)
    monkeypatch.setattr(adapter,'robust_affine',backend)
    r=adapter.run_relation_matching(*args,'A',CFG,ForcedDecision(have),sample_ids=['unit'],sampling_context={'eval':1})
    assert len(calls)==int(have)==r['backend_calls']
    assert r['candidate_structural_logits'].shape==(16,4)
    if have:
        np.testing.assert_allclose(calls[0][2],.8)
        assert calls[0][3]==CFG['geometry'] and calls[0][4]==CFG['geometry']['seed']+1
        assert r['final']['valid'] and (r['selected_slots'][r['selected_valid']]==0).all()
        assert r['refined_valid'][:,1:].sum()==0
    else:
        assert not r['final']['valid'] and r['final']['matrix'] is None
        assert not r['selected_valid'].any() and r['final']['reason']=='no_numerically_valid_hypothesis'


def test_frozen_input_adapter_excludes_route_evidence_and_preserves_native_queries(monkeypatch):
    args,p=fixture(monkeypatch);model,context,_,projection,_,_,ss,ts=args
    x,candidates=adapter.frozen_relation_inputs(model,context,p,projection,ss,ts,'A',['test'],{'eval':1})
    assert 'region_analysis' not in x and 'candidate_origin' not in x
    torch.testing.assert_close(x['source_valid'],sample_support(ss,model.source_pixel_xy,(256,256)))
    assert x['source_features'].shape==(1,16,128) and x['candidate_features'].shape==(1,16,4,128)
    torch.testing.assert_close(x['candidate_logits'],candidates['scores'],atol=0,rtol=0)


def test_prepared_comparison_reuses_one_module_object_and_no_automatic_run(monkeypatch):
    calls=[];shared=nn.Identity()
    def fake(*args,**kwargs):calls.append((args[8],args[10] if len(args)>10 else None,kwargs));return {}
    monkeypatch.setattr(adapter,'run_relation_matching',fake)
    results=adapter.prepared_four_way(None,None,None,None,None,None,None,None,CFG,shared,None,['x'],{'fixed':1})
    assert set(results)=={'A_original_selection','R_original_selection','A_shared_module2','R_shared_module2'}
    assert calls[1][1] is calls[3][1] is shared
    assert calls[0][2]['enabled'] is calls[2][2]['enabled'] is False


def test_training_guard_precedes_optimizer_or_any_data_access(monkeypatch,tmp_path):
    cfg=load_config('configs/candidate_relation_disambiguation.json')
    cfg['training_entry']['output']=str(tmp_path/'must_not_exist')
    monkeypatch.setattr(torch.optim,'AdamW',lambda *a,**k:pytest.fail('Optimizer creation forbidden'))
    with pytest.raises(RuntimeError,match='Training disabled'):train(cfg)
    assert not (tmp_path/'must_not_exist').exists()
    for name in cfg['ablation_overrides']:
        variant=load_config('configs/candidate_relation_disambiguation.json',name)
        assert not variant['training_authorized']
