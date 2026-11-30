import copy

import pytest
import torch

from sdgm.deferred_contracts import FeatureGeometry
from sdgm.deferred_refinement import sample_feature,exposed_pyramid
from sdgm.local_refinement import frozen_pyramid
from sdgm.coarse import StructuralRetriever
from deferred_test_helpers import locator,analytic_field,field


@pytest.mark.parametrize('hw,feature_hw,stride,offset',[
    ((256,256),(128,128),(2.,2.),(.5,.5)),
    ((256,256),(256,256),(1.,1.),(0.,0.)),
    ((120,240),(30,80),(3.,4.),(1.,1.5)),
    ((100,180),(40,50),(3.5,2.3),(2.1,1.2)),
])
def test_geometry_roundtrip_and_noninteger_analytic_ramp(hw,feature_hw,stride,offset):
    g=FeatureGeometry(hw,feature_hw,stride,offset)
    index=torch.tensor([[[7.25,9.7],[23.3,18.2]]]);xy=g.to_pixel(index)
    torch.testing.assert_close(g.to_index(xy),index)
    y,x=torch.meshgrid(torch.arange(feature_hw[0]),torch.arange(feature_hw[1]),indexing='ij')
    ramp=g.to_pixel(torch.stack([x,y],-1).float()).permute(2,0,1)[None]
    sampled,valid=sample_feature(ramp,xy,g,torch.ones(1,1,*feature_hw,dtype=torch.bool))
    assert valid.all();torch.testing.assert_close(sampled,xy,atol=2e-5,rtol=2e-6)
    expected=2*(index+.5)/torch.tensor([feature_hw[1],feature_hw[0]])-1
    torch.testing.assert_close(g.to_normalized(xy),expected)


def test_actual_adapter256_and_encoder128_exposed_without_changing_old_pyramid():
    torch.manual_seed(42);model=StructuralRetriever(image_hw=(256,256)).requires_grad_(False).eval()
    optical=torch.randn(1,1,256,256);sar=torch.randn_like(optical)
    before={k:v.clone() for k,v in model.state_dict().items()}
    actual=exposed_pyramid(model,optical,sar);old=frozen_pyramid(model,optical,sar)
    assert actual['optical1'].shape==(1,16,256,256) and actual['optical2'].shape==(1,32,128,128)
    for key in old:torch.testing.assert_close(actual[key],old[key],atol=0,rtol=0)
    for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k],atol=0,rtol=0)


def test_two_levels_use_real_new_evidence_accumulate_pixel_deltas_and_fixed_source():
    m,c=locator();source=torch.tensor([[[110.3,118.7]]]);coarse=torch.tensor([[[[116.,116.]]]])
    valid=torch.ones(1,1,1,dtype=torch.bool);shift=(2.25,-1.5)
    fields=[];results=[];center=coarse
    for stage,stride,offset in [('128',2,.5),('256',1,0.)]:
        g=FeatureGeometry((256,256),(256//stride,256//stride),(stride,stride),(offset,offset))
        of=field(analytic_field(g.feature_hw,stride,offset),g);sf=field(analytic_field(g.feature_hw,stride,offset,shift),g)
        result=m.refine_stage(source,center,valid,of,sf,(g,g),None,stage=stage)
        assert result['refined_valid'].all()
        torch.testing.assert_close(result['refined_xy'],center+result['delta_xy'])
        assert result['delta_xy'].abs().sum()>0
        fields.append((of,sf));results.append(result);center=result['refined_xy']
    final=m.finish(results[0],results[1],fields[1][1]);truth=source[:,:,None]+torch.tensor(shift)
    assert torch.linalg.vector_norm(final['refined_xy']-truth)<1.5
    torch.testing.assert_close(results[1]['diagnostics']['query_centers'],results[0]['refined_xy'])
    assert not torch.equal(results[1]['diagnostics']['query_centers'],coarse)
    torch.testing.assert_close(final['refined_xy'],coarse+results[0]['delta_xy']+final['delta_xy'])
    assert source.tolist()==[[[110.30000305175781,118.69999694824219]]]
    # Changing only real256 target evidence must change final coordinates.
    g=fields[1][1]['geometry'];changed=field(analytic_field(g.feature_hw,1,0.,(-2.,2.)),g)
    second=m.refine_stage(source,results[0]['refined_xy'],valid,fields[1][0],changed,(g,g),None,stage='256')
    assert (second['refined_xy']-results[1]['refined_xy']).norm()>1


def test_holes_outside_and_all_invalid_windows_never_produce_false_peaks():
    m,c=locator();g=FeatureGeometry((256,256),(256,256),(1,1),(0,0))
    feature=analytic_field((256,256),1,0)
    mask=torch.ones(1,1,256,256,dtype=torch.bool);mask[:,:,80:120,80:120]=False
    optical=field(feature,g);sar=field(feature,g,mask)
    source=torch.tensor([[[90.,90.],[128.,128.],[128.,128.]]]);center=torch.tensor([[[[90.,90.]],[[400.,400.]],[[128.,128.]]]])
    result=m.refine_stage(source,center,torch.ones(1,3,1,dtype=torch.bool),optical,sar,(g,g),None,stage='256')
    assert not result['refined_valid'][0,:2].any() and result['refined_valid'][0,2].all()
    assert (result['diagnostics']['probability'][0,:2]==0).all() and torch.isfinite(result['refined_xy']).all()
    invalid=center.clone();invalid[:]=float('nan')
    empty=m.refine_stage(source,invalid,torch.zeros(1,3,1,dtype=torch.bool),optical,sar,(g,g),None,stage='256')
    assert empty['diagnostics']['sampled_candidates']==0 and not empty['refined_valid'].any()
    assert torch.isfinite(empty['refined_xy']).all()


def test_chunking_and_single_candidate_vs_bank_same_evidence():
    m,c=locator(chunk=1);other,_=locator(chunk=48);other.load_state_dict(m.state_dict())
    g=FeatureGeometry((256,256),(128,128),(2,2),(.5,.5))
    of=field(analytic_field((128,128),2,.5),g);sf=field(analytic_field((128,128),2,.5,(3.,-2.)),g)
    source=torch.tensor([[[80.,100.],[150.,160.]]]);center=source[:,:,None].expand(-1,-1,4,-1).clone();center[:,:,1,0]+=5
    valid=torch.ones(1,2,4,dtype=torch.bool)
    a=m.refine_stage(source,center,valid,of,sf,(g,g),None,stage='128');b=other.refine_stage(source,center,valid,of,sf,(g,g),None,stage='128')
    for k in ['refined_xy','delta_xy','local_score','refined_valid']:torch.testing.assert_close(a[k],b[k],atol=1e-5,rtol=2e-6)
    single=m.refine_stage(source[:,:1],center[:,:1,1:2],valid[:,:1,1:2],of,sf,(g,g),None,stage='128')
    torch.testing.assert_close(single['refined_xy'],a['refined_xy'][:,:1,1:2],atol=1e-5,rtol=2e-6)
    with pytest.raises(NotImplementedError):m.refine_stage(source,center,valid,of,sf,(g,g),{'affine':1},stage='128')


def test_new_projection_is_explicitly_untrained_and_existing_copies_are_frozen():
    m,c=locator()
    assert 'UNTRAINED' in m.status
    assert all(not p.requires_grad for p in m.projection128.parameters())
    assert all(not p.requires_grad for p in m.residual.parameters())
    assert all(not p.requires_grad for p in m.quality.parameters())
    assert all(p.requires_grad for p in m.projection256.parameters())


def test_internal_source_hole_invalidates_local_evidence_without_changing_source_contract():
    m,c=locator();g=FeatureGeometry((256,256),(256,256),(1,1),(0,0))
    feature=analytic_field((256,256),1,0);mask=torch.ones(1,1,256,256,dtype=torch.bool);mask[:,:,110:115,110:115]=False
    optical=field(feature,g,mask);sar=field(feature,g)
    xy=torch.tensor([[[112.2,112.3]]]);center=xy[:,:,None]
    r=m.refine_stage(xy,center,torch.ones(1,1,1,dtype=torch.bool),optical,sar,(g,g),None,stage='256')
    assert not r['refined_valid'].any() and r['diagnostics']['probability'].sum()==0


def test_untrained_projection_initialization_restores_global_cpu_rng():
    from sdgm.local_refinement import LocalEvidenceRefiner
    from sdgm.deferred_refinement import SharedTwoScaleLocator
    from deferred_test_helpers import FOUNDATION,CONFIG
    legacy=LocalEvidenceRefiner(FOUNDATION['refiner'])
    before=torch.get_rng_state().clone();SharedTwoScaleLocator(legacy,CONFIG)
    assert torch.equal(before,torch.get_rng_state())
