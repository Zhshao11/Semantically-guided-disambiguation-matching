import numpy as np
import pytest
import torch

from sdgm.deferred_contracts import FeatureGeometry
from sdgm.deferred_pipeline import run_prepared
from sdgm.locator_stage_intervention import StageIntervention
from deferred_test_helpers import analytic_prepared,locator,NUMERICS,FOUNDATION


@pytest.mark.parametrize('stage,stride,offset',[('128',2,.5),('256',1,0.)])
def test_forced_zero_roundtrip_preserves_continuous_pixel_coordinates(stage,stride,offset):
    model,cfg=locator();wrapper=StageIntervention(model,'coarse_passthrough')
    g=FeatureGeometry((256,256),(256//stride,256//stride),(stride,stride),(offset,offset))
    xy=torch.tensor([[[[3.5,19.5],[120.23,199.34],[250.7,250.9],[0.,0.]]]])
    valid=torch.tensor([[[True,True,True,False]]]);source=torch.tensor([[[50.2,60.3]]])
    result=wrapper.refine_stage(source,xy,valid,{}, {},(g,g),stage=stage)
    assert torch.equal(result['refined_xy'][valid],xy[valid])
    assert torch.equal(result['refined_valid'],valid) and result['delta_xy'].eq(0).all()
    assert result['diagnostics']['roundtrip_max_abs_px']<=1e-5
    assert not result['diagnostics']['query_executed'] and result['diagnostics']['sampled_candidates']==0


def test_three_interventions_same_initial_pool_and_explicit_mask_policy():
    p,h=analytic_prepared(shift=(4.,0.),random_field=True);model,cfg=locator()
    results={}
    for kind in ['coarse_passthrough','only128','full128_256']:
        wrapper=StageIntervention(model,kind)
        r=run_prepared(p,wrapper,'multi_late_shared',cfg,NUMERICS,FOUNDATION['geometry'],pool=h)
        results[kind]=r
        assert r['hypothesis_bank'] is h and r['candidate_bank'] is p.bank
        assert r['backend_calls']==2
    direct=results['coarse_passthrough'];only=results['only128'];full=results['full128_256']
    torch.testing.assert_close(direct['stage256']['refined_xy'],p.bank.candidate_xy_coarse,atol=0,rtol=0)
    assert direct['refined_valid'].equal(p.bank.effective_valid)
    assert only['refined_valid'].equal(only['stage128']['refined_valid'])
    torch.testing.assert_close(only['stage256']['refined_xy'],full['stage128']['refined_xy'],atol=0,rtol=0)
    assert direct['refinement_candidates128']==direct['refinement_candidates256']==0
    assert only['refinement_candidates128']==64 and only['refinement_candidates256']==0
    assert full['refinement_candidates128']==full['refinement_candidates256']==64


def test_zero_passthrough_does_not_inherit_query_hole_rejection():
    p,h=analytic_prepared();model,cfg=locator()
    target=p.stage_features['128']['sar'];changed=dict(target);changed['valid']=torch.zeros_like(target['valid'])
    from dataclasses import replace
    stages=dict(p.stage_features);stages['128']={**stages['128'],'sar':changed};p=replace(p,stage_features=stages)
    direct=run_prepared(p,StageIntervention(model,'coarse_passthrough'),'multi_late_shared',cfg,NUMERICS,FOUNDATION['geometry'],pool=h)
    normal=run_prepared(p,StageIntervention(model,'only128'),'multi_late_shared',cfg,NUMERICS,FOUNDATION['geometry'],pool=h)
    assert direct['refined_valid'].all() and not normal['refined_valid'].any()
    assert direct['refinement_candidates128']==0 and normal['refinement_candidates128']==64


def test_window_opportunity_distinct_from_actual_response_peak_and_ties():
    from sdgm.locator_stage_evidence import response_diagnostics
    from deferred_test_helpers import field
    model,cfg=locator();p,h=analytic_prepared(n=1)
    g=p.stage_features['256']['sar']['geometry'];target=p.stage_features['256']['sar']
    center=torch.tensor([[[[100.,100.]]]]);valid=torch.ones(1,1,1,dtype=torch.bool)
    offset=torch.stack(torch.meshgrid(torch.arange(-4.,5.),torch.arange(-4.,5.),indexing='ij'),-1).flip(-1).reshape(-1,2)
    score=torch.zeros(1,1,1,81);score[...,0]=1.;score[...,8]=1.
    state=dict(refined_valid=valid,diagnostics=dict(query_centers=center,offset_xy_original_px=offset,
        clean_cost=score,probability=torch.softmax(score/.1,-1),sample_valid=torch.ones_like(score,dtype=torch.bool),
        input_valid=valid,predicted_xy_unmasked=center))
    d=response_diagnostics(state,target,torch.tensor([[[100.,100.]]]),torch.ones(1,1,dtype=torch.bool))
    assert d['window_gt_inside'].all() and d['gt_reachable'].all()
    assert d['peak_gt_distance'].item()>4 and d['peak_tie_count'].item()==2
    assert d['gt_neighborhood_max_score'].item()==0 and d['gt_vs_max_margin'].item()==-1
    assert d['gt_neighborhood_probability_mass'].item()<.01
