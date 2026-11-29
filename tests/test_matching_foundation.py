import inspect
import json
from pathlib import Path

import numpy as np
import torch

from sdgm.coarse import StructuralRetriever
from sdgm.geometry import transform_points
from sdgm.local_refinement import frozen_pyramid,LocalEvidenceRefiner,masked_probabilities,shared_refinement_loss
from sdgm.matching_foundation import run_matching
from sdgm.multicandidate_geometry import diverse_hypotheses,choose_after_refinement,robust_affine


CFG=json.loads((Path(__file__).parents[1]/'configs/matching_foundation.json').read_text())


def test_actual_pyramid_matches_coarse_and_pool_centers():
    model=StructuralRetriever(image_hw=(256,256)).requires_grad_(False).eval()
    o=torch.randn(1,1,256,256);s=torch.randn_like(o)
    a=frozen_pyramid(model,o,s);b=model(o,s)
    torch.testing.assert_close(a['optical8'],b['optical_descriptors'],atol=0,rtol=0)
    torch.testing.assert_close(a['scores'],b['scores'],atol=0,rtol=0)
    assert a['optical4'].shape==(1,64,64,64) and a['optical2'].shape==(1,32,128,128)
    from sdgm.local_refinement import sample_map
    y,x=torch.meshgrid(torch.arange(64)*4+1.5,torch.arange(64)*4+1.5,indexing='ij')
    ramp=torch.stack([x,y])[None]
    xy=torch.tensor([[[37.2,91.6]]])
    torch.testing.assert_close(sample_map(ramp,xy),xy)


def analytic_map(stride,shift):
    axis=torch.arange(256//stride)*stride+(stride-1)/2
    y,x=torch.meshgrid(axis,axis,indexing='ij')
    values=[]
    for freq in [.025,.05,.1,.16,.2,.24,.28,.32]:
        for coordinate,delta in [(x,shift[0]),(y,shift[1])]:
            values.extend([torch.cos((coordinate-delta)*freq),torch.sin((coordinate-delta)*freq)])
    return torch.nn.functional.normalize(torch.stack(values)[None],dim=1)


def test_refiner_queries_real_local_evidence_and_predicts_fractional_offsets():
    refiner=LocalEvidenceRefiner(CFG['refiner']).eval()
    src=torch.tensor([[[120.,128.]]]);center=torch.tensor([[[[128.,128.]]]])
    support=torch.ones(1,1,256,256,dtype=torch.bool);valid=torch.ones(1,1,1,dtype=torch.bool)
    outputs=[]
    for shift in [[2.25,-1.5],[-3.25,2.5]]:
        maps={side+str(scale):analytic_map(scale,shift if side=='sar' else [0,0]) for side in ['optical','sar'] for scale in [4,2]}
        r=refiner(maps,src,center,valid,support,support)
        gt=src+torch.tensor(shift)
        assert (r['refined'][0,0,0]-gt[0,0]).norm()<1.5
        assert (r['refined'][0,0,0]-center[0,0,0]).norm()>2
        assert not torch.equal(r['refined'],r['refined'].round())
        outputs.append(r['refined'])
    assert (outputs[0]-outputs[1]).norm()>4


def test_empty_local_windows_are_finite_and_rejected():
    p,active=masked_probabilities(torch.randn(2,3),torch.zeros(2,3,dtype=torch.bool))
    assert not active.any() and torch.equal(p,torch.zeros_like(p))
    head=LocalEvidenceRefiner(CFG['refiner'])
    maps={side+str(s):torch.randn(1,32,256//s,256//s) for side in ['optical','sar'] for s in [4,2]}
    support=torch.zeros(1,1,256,256,dtype=torch.bool)
    r=head(maps,torch.tensor([[[100.,100.]]]),torch.tensor([[[[105.,100.]]]]),torch.ones(1,1,1,dtype=torch.bool),support,support)
    assert not r['valid'].any() and torch.isfinite(r['refined']).all()
    loss,_=shared_refinement_loss(r,torch.tensor([[[103.,100.]]]),torch.zeros(1,1,dtype=torch.bool),torch.tensor([[[[105.,100.]]]]),torch.zeros(1,1,1,dtype=torch.bool),CFG['training'])
    assert loss.item()==0 and torch.isfinite(loss)


def test_multiple_geometry_hypotheses_survive_until_local_evidence_selects():
    axis=np.linspace(20,230,7);y,x=np.meshgrid(axis,axis,indexing='ij');source=np.stack([x,y],-1).reshape(-1,2)
    true=np.array([[1.01,.05,4.],[-.04,.99,8.],[0,0,1]])
    alternate=true.copy();alternate[0,2]+=32
    rng=np.random.default_rng(16)
    candidates=np.stack([transform_points(alternate,source),rng.uniform(0,255,source.shape),transform_points(true,source),rng.uniform(0,255,source.shape)],1)
    valid=np.ones(candidates.shape[:2],bool)
    cfg=CFG['geometry'];h=diverse_hypotheses(source,candidates,valid,cfg,18)
    probes=source
    assert len(h['matrices'])>1
    assert any(np.median(np.linalg.norm(transform_points(m,probes)-transform_points(true,probes),axis=-1))<1 for m in h['matrices'])
    assert any(np.median(np.linalg.norm(transform_points(m,probes)-transform_points(alternate,probes),axis=-1))<1 for m in h['matrices'])
    probability=np.full(valid.shape,.05);probability[:,0]=.6;probability[:,2]=.95
    result=choose_after_refinement(source,candidates,valid,probability,h,cfg,.5)
    assert result['accepted'].sum()==len(source) and np.mean(result['slots']==2)>.95
    empty=choose_after_refinement(source,candidates,valid,np.zeros(valid.shape),h,cfg,.5)
    assert not empty['accepted'].any() and (empty['slots']==-1).all()
    probability[:,0]=.95
    ambiguous=choose_after_refinement(source,candidates,valid,probability,h,cfg,.5)
    assert not ambiguous['accepted'].any() and ambiguous['reason']=='ambiguous_distinct_refined_geometries'


def test_robust_estimator_handles_outliers_and_explicit_degeneracy():
    rng=np.random.default_rng(42);source=rng.uniform(0,255,(80,2))
    matrix=np.array([[.97,.1,7.],[-.08,1.02,-3.],[0,0,1]])
    target=transform_points(matrix,source)+rng.normal(0,.15,source.shape)
    target[:25]=rng.uniform(0,255,(25,2))
    result=robust_affine(source,target,np.ones(80),CFG['geometry'],32)
    assert result['valid'] and result['inlier_count']>=50
    assert np.sqrt(((transform_points(result['matrix'],source)-transform_points(matrix,source))**2).sum(-1).mean())<.2
    degenerate=np.stack([np.arange(20),np.arange(20)],-1)
    failure=robust_affine(degenerate,degenerate,np.ones(20),CFG['geometry'],32)
    assert not failure['valid'] and failure['matrix'] is None


def test_inference_has_no_GT_or_branch_specific_downstream_arguments():
    names=set(inspect.signature(run_matching).parameters)
    assert not names&{'gt','matrix','transform','teacher','labels'}
    assert set(inspect.signature(LocalEvidenceRefiner.forward).parameters)=={'self','maps','source','centers','candidate_valid','source_support','target_support'}


def test_SAR_to_optical_render_uses_forward_optical_to_SAR_as_inverse_warp():
    import cv2
    optical=np.zeros((256,256),np.float32);optical[70,110]=1
    optical_to_sar=np.array([[1,0,13.],[0,1,-9.]])
    sar=cv2.warpAffine(optical,optical_to_sar,(256,256),flags=cv2.INTER_NEAREST)
    registered=cv2.warpAffine(sar,optical_to_sar,(256,256),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
    assert np.unravel_index(registered.argmax(),registered.shape)==(70,110)
    np.testing.assert_array_equal(optical,registered)
