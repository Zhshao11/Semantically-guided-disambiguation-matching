import copy
import inspect

import numpy as np
import pytest
import torch

from sdgm.coarse import spatial_candidates,StructuralRetriever,supervision_geometry
from sdgm.context_descriptors import orthogonal_projection
from sdgm.local_refinement import LocalEvidenceRefiner
from sdgm.matching_foundation import run_matching
from sdgm.region_routing_config import load_region_config,build_region_variants
from sdgm.structure_region_routing import LocalSoftRegions,StructuralRegionRouter,anchor_geometry,retrieval_mass_loss,routing_variants


def fixture(seed=8,batch=2,channels=8,hw=(8,8),queries=5):
    torch.manual_seed(seed)
    o=torch.randn(batch,channels,*hw);s=torch.randn_like(o)
    mo=torch.ones(batch,*hw,dtype=torch.bool);ms=torch.ones_like(mo)
    y,x=torch.meshgrid(torch.arange(hw[0]),torch.arange(hw[1]),indexing='ij')
    xy=torch.stack([(x+.5)*128/hw[1]-.5,(y+.5)*128/hw[0]-.5],-1).float().reshape(-1,2)
    q=xy[torch.linspace(0,len(xy)-1,queries).round().long()][None].expand(batch,-1,-1).clone()
    scores=torch.randn(batch,queries,len(xy))
    return o,s,q,mo,ms,scores,xy


def router(**kwargs):
    defaults=dict(channels=8,region_dim=6,compatibility_dim=5,anchor_hw=(2,2),image_hw=(128,128))
    defaults.update(kwargs);return StructuralRegionRouter(**defaults)


def test_assignment_and_pooling_match_independent_numpy_sums_with_unequal_masks():
    torch.manual_seed(3)
    region=LocalSoftRegions(3,2,(2,3),1,.7,1e-6,True)
    feature=torch.randn(2,3,4,6);mask=torch.rand(2,4,6)>.3
    actual=region(feature,mask)
    normalized=torch.nn.functional.normalize(torch.where(mask[:,None],feature,torch.zeros_like(feature)),dim=1).detach().numpy()
    weight=region.assignment.weight.detach().numpy()[:,:,0,0];bias=region.assignment.bias.detach().numpy()
    phi_weight=region.phi.weight.detach().numpy()[:,:,0,0];phi_bias=region.phi.bias.detach().numpy()
    expected=np.zeros((2,24,6));values=np.zeros((2,24,2))
    for b in range(2):
        for y in range(4):
            for x in range(6):
                p=y*6+x;values[b,p]=phi_weight@normalized[b,:,y,x]+phi_bias
                if not mask[b,y,x]:continue
                nrx=int(np.clip(np.round((x+.5)/2-.5),0,2));nry=int(np.clip(np.round((y+.5)/2-.5),0,1))
                permitted=[];logits=[]
                for ry in range(2):
                    for rx in range(3):
                        if max(abs(rx-nrx),abs(ry-nry))>1:continue
                        r=ry*3+rx;distance=((x-((rx+.5)*2-.5))/2)**2+((y-((ry+.5)*2-.5))/2)**2
                        permitted.append(r);logits.append(weight[r]@normalized[b,:,y,x]+bias[r]-.7*distance)
                prob=np.exp(np.array(logits)-np.max(logits));prob/=prob.sum();expected[b,p,permitted]=prob
    np.testing.assert_allclose(actual['assignment'].detach(),expected,atol=2e-7,rtol=2e-6)
    mass=expected.sum(1);pooled=np.einsum('bpr,bpd->brd',expected,values)/np.maximum(mass[:,:,None],1e-6)
    np.testing.assert_allclose(actual['pooled'].detach(),pooled,atol=2e-7,rtol=2e-6)
    torch.testing.assert_close(actual['assignment'].sum(-1),mask.flatten(1).float())
    torch.testing.assert_close(actual['mass'].sum(-1),mask.flatten(1).sum(-1).float())


def test_empty_slots_explicitly_zero_pooled_features_and_compatibility():
    o,s,q,mo,ms,scores,_=fixture(batch=1)
    mo.zero_();mo[:,0,0]=True
    model=router(anchor_hw=(4,4));result=model(o,s,q,mo,ms,scores)
    regions=result['optical_regions'];empty=~regions['slot_valid']
    assert empty.any() and regions['empty_slots'].item()>=12
    assert torch.equal(regions['pooled'][empty],torch.zeros_like(regions['pooled'][empty]))
    assert (result['compatibility'][empty]==0).all()
    assert not result['compatibility_valid'][empty].any()


@pytest.mark.parametrize('invalid_side',['optical','sar','both'])
def test_all_invalid_inputs_have_safe_empty_candidates_and_differentiable_zero_loss(invalid_side):
    o,s,q,mo,ms,scores,_=fixture()
    if invalid_side in ['optical','both']:mo.zero_();o.fill_(float('nan'))
    if invalid_side in ['sar','both']:ms.zero_();s.fill_(float('nan'))
    model=router();result=model(o,s,q,mo,ms,scores,return_candidate_descriptors=True)
    assert not result['candidate_valid'].any() and (result['candidate_indices']==-1).all()
    assert torch.isfinite(result['candidate_xy']).all() and (result['candidate_score']==0).all()
    assert torch.isfinite(result['candidate_descriptors']).all() and (result['candidate_descriptors']==0).all()
    assert torch.isfinite(result['compatibility']).all() and torch.isfinite(result['routing_bias']).all()
    positive=torch.zeros_like(scores,dtype=torch.bool)
    loss,status=retrieval_mass_loss(result,positive,torch.ones(scores.shape[:2],dtype=torch.bool))
    assert loss.item()==0 and status['skip_update'] and status['valid_queries']==0
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() and p.grad.count_nonzero()==0 for p in model.parameters())


def test_invalid_feature_values_and_invalid_target_logits_cannot_change_routing():
    o,s,q,mo,ms,scores,_=fixture();mo[:,2,3]=False;ms[:,4,5]=False
    model=router();a=model(o,s,q,mo,ms,scores,return_candidate_descriptors=True)
    oo=o.clone();ss=s.clone();oo.masked_fill_(~mo[:,None],float('nan'));ss.masked_fill_(~ms[:,None],1e20)
    changed=scores.clone().masked_fill(~ms.flatten(1)[:,None],float('nan'))
    b=model(oo,ss,q,mo,ms,changed,return_candidate_descriptors=True)
    for key in ['mixed_scores','routing_scores','candidate_xy','candidate_score','candidate_indices','candidate_descriptors']:
        torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)


@pytest.mark.parametrize('shutdown',['flag','zero_cap','zero_strength'])
def test_router_off_exact_original4_with_ties_and_masks(shutdown):
    o,s,q,mo,ms,scores,xy=fixture();scores.zero_();ms[:,1::2,1::2]=False
    model=router(max_residual_std_ratio=0. if shutdown=='zero_cap' else .1)
    if shutdown=='zero_strength':
        with torch.no_grad():model.raw_strength.fill_(-1000)
    actual=model(o,s,q,mo,ms,scores,routing_enabled=shutdown!='flag')
    expected=spatial_candidates(scores,ms.flatten(1),xy,count=4,nms_radius_px=24)
    for key,oldkey in [('candidate_indices','indices'),('candidate_xy','pixel_xy'),('candidate_score','scores'),('candidate_valid','valid')]:
        torch.testing.assert_close(actual[key],expected[oldkey],atol=0,rtol=0)
    assert (actual['candidate_origin']==0).all()


def test_four_candidate_contract_prefix_base_scores_and_exhaustion_without_duplicates():
    o,s,q,mo,ms,scores,xy=fixture();model=router()
    result=model(o,s,q,mo,ms,scores,return_candidate_descriptors=True)
    original=spatial_candidates(scores,ms.flatten(1),xy,count=4,nms_radius_px=24)
    torch.testing.assert_close(result['candidate_indices'][...,:2],original['indices'][...,:2])
    expected=scores.gather(-1,result['candidate_indices'].clamp_min(0))
    torch.testing.assert_close(result['candidate_score'][result['candidate_valid']],expected[result['candidate_valid']],atol=0,rtol=0)
    assert result['candidate_xy'].shape==(2,5,4,2) and result['candidate_descriptors'].shape==(2,5,4,8)
    for i in range(4):
        for j in range(i):assert not ((result['candidate_indices'][...,i]==result['candidate_indices'][...,j])&result['candidate_valid'][...,i]&result['candidate_valid'][...,j]).any()
    ms.zero_();ms[:,0,0]=True;ms[:,-1,-1]=True
    sparse=model(o,s,q,mo,ms,scores)
    assert (sparse['candidate_valid'].sum(-1)==2).all() and (sparse['candidate_indices'][...,2:]==-1).all()


def test_continuous_source_assignments_match_pixel_center_bilinear_interpolation():
    o,s,_,mo,ms,scores,_=fixture(batch=1,queries=3)
    q=torch.tensor([[[37.25,49.5],[0.,0.],[float('nan'),30.]]])
    model=router();result=model(o,s,q,mo,ms,scores)
    assignment=result['optical_regions']['assignment'][0].detach().numpy().reshape(8,8,4)
    for i in [0,1]:
        fx=np.clip((q[0,i,0].item()+.5)/16-.5,0,7);fy=np.clip((q[0,i,1].item()+.5)/16-.5,0,7)
        x0=int(np.floor(fx));y0=int(np.floor(fy));dx=fx-x0;dy=fy-y0
        expected=assignment[y0,x0]*(1-dx)*(1-dy)+assignment[y0,min(x0+1,7)]*dx*(1-dy)+assignment[min(y0+1,7),x0]*(1-dx)*dy+assignment[min(y0+1,7),min(x0+1,7)]*dx*dy
        np.testing.assert_allclose(result['source_assignment'][0,i].detach(),expected,atol=1e-7)
    assert not result['source_valid'][0,2] and not result['candidate_valid'][0,2].any()
    assert (result['source_assignment'][0,2]==0).all()


def test_bias_bounded_centered_on_valid_targets_and_no_same_index_cross_region_gate():
    o,s,q,mo,ms,scores,_=fixture();ms[:,0,:]=False;model=router()
    result=model(o,s,q,mo,ms,scores)
    assert result['alpha']>0 and result['alpha']<=result['alpha_max']
    assert result['routing_bias'].abs().max()<=result['alpha_max']+1e-7
    centered=result['routing_scores']-result['routing_mean']
    centered_mean=(centered*ms.flatten(1)[:,None]).sum(-1)/ms.flatten(1).sum(-1)[:,None]
    torch.testing.assert_close(centered_mean,torch.zeros(scores.shape[:2]),atol=1e-7,rtol=0)
    assert not torch.isfinite(result['mixed_scores'].masked_select(~ms.flatten(1)[:,None].expand_as(scores))).any()
    assert result['compatibility_valid'].all()  # all16cross-region pairs, not4diagonal pairs
    assert torch.isfinite(result['compatibility'][:,0,-1]).all()


def test_full_target_search_can_supplement_a_far_compatible_region():
    o,s,q,mo,ms,scores,xy=fixture(batch=1,channels=2,queries=1)
    o.zero_();o[:,0]=1;s.zero_();s[:,1]=1;s[:,:,4:,4:]=0;s[:,0,4:,4:]=1
    scores.zero_();scores[:,:,0]=3;scores[:,:,7]=2
    model=router(channels=2,region_dim=2,compatibility_dim=2,neighbor_radius=0,learn_content=False)
    with torch.no_grad():
        for region in [model.optical,model.sar]:region.phi.weight.copy_(torch.eye(2)[:,:,None,None]);region.phi.bias.zero_()
        model.compatibility_o.weight.copy_(torch.eye(2));model.compatibility_s.weight.copy_(torch.eye(2))
    result=model(o,s,q,mo,ms,scores)
    assert ((result['candidate_xy'][0,0,2:]>=64).all(-1)&result['candidate_valid'][0,0,2:]).any()
    assert (result['candidate_origin'][0,0,2:]==1).all()


def test_dense_loss_matches_numpy_and_gradients_reach_only_new_module():
    o,s,q,mo,ms,scores,_=fixture();o.requires_grad_();s.requires_grad_();scores.requires_grad_()
    model=router();before={k:v.detach().clone() for k,v in model.state_dict().items()}
    result=model(o,s,q,mo,ms,scores)
    positive=torch.zeros_like(scores,dtype=torch.bool);positive[...,20:23]=True
    supervised=torch.tensor([[1,1,1,1,1],[1,0,0,0,0]],dtype=torch.bool)
    loss,status=retrieval_mass_loss(result,positive,supervised)
    rows=result['mixed_scores'].detach().double().numpy()[supervised.numpy()]
    expected=[]
    for row in rows:
        exponent=np.exp(row-row.max());expected.append(np.log(exponent.sum())-np.log(exponent[20:23].sum()))
    np.testing.assert_allclose(loss.detach(),np.mean(expected),atol=1e-6)
    loss.backward()
    for group in [model.optical.assignment,model.sar.assignment,model.optical.phi,model.sar.phi,model.compatibility_o,model.compatibility_s]:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in group.parameters())
        assert sum(p.grad.abs().sum() for p in group.parameters())>0
    assert model.raw_strength.grad is not None and model.raw_strength.grad.abs()>0
    assert o.grad is None and s.grad is None and scores.grad is None
    assert status['valid_queries']==6
    for key,value in model.state_dict().items():assert torch.equal(value,before[key])  # Backward only; never optimizer.step().


def test_empty_positives_and_invalid_supervision_are_excluded_not_filled():
    o,s,q,mo,ms,scores,_=fixture();result=router()(o,s,q,mo,ms,scores)
    positive=torch.zeros_like(scores,dtype=torch.bool);positive[:,0,10]=True
    loss,status=retrieval_mass_loss(result,positive,torch.ones(scores.shape[:2],dtype=torch.bool))
    assert torch.isfinite(loss) and status['valid_queries']==2 and status['empty_positive']==8


def test_GT_outside_image_is_loss_only_and_explicitly_excluded():
    o,s,q,mo,ms,scores,xy=fixture();model=router();result=model(o,s,q,mo,ms,scores)
    matrix=torch.eye(3)[None].expand(2,-1,-1).clone();matrix[:,0,2]=80
    geometry=supervision_geometry(matrix,q[0],xy,positive_radius_px=8,image_hw=(128,128),target_support=torch.ones(2,1,128,128,dtype=torch.bool))
    assert geometry['gt_outside'].any()
    loss,status=retrieval_mass_loss(result,geometry['positive'],geometry['supervised'])
    assert torch.isfinite(loss) and status['valid_queries']==int(geometry['supervised'].sum())
    assert not (status['valid_mask']&geometry['gt_outside']).any()


def test_single_target_grid_has_one_valid_candidate_and_three_invalid_slots():
    o=torch.randn(1,8,1,1);s=torch.randn_like(o);mask=torch.ones(1,1,1,dtype=torch.bool)
    model=router(anchor_hw=(1,1))
    result=model(o,s,torch.tensor([[[63.5,63.5]]]),mask,mask,torch.tensor([[[2.]]]))
    assert result['candidate_indices'].tolist()==[[[0,-1,-1,-1]]]
    assert result['candidate_valid'].tolist()==[[[True,False,False,False]]]
    assert result['candidate_score'].tolist()==[[[2.,0.,0.,0.]]]


def test_fixed_spatial_ablation_has_identical_other_weights_and_feature_independent_assignment():
    torch.manual_seed(61)
    pair=routing_variants(channels=8,region_dim=6,compatibility_dim=5,anchor_hw=(2,2),image_hw=(128,128))
    learned,fixed=pair['region_learned'],pair['region_spatial']
    assert fixed.optical.assignment is None and fixed.sar.assignment is None
    for key,value in fixed.state_dict().items():
        assert torch.equal(value,learned.state_dict()[key])
        if key in dict(fixed.named_parameters()):assert dict(fixed.named_parameters())[key].data_ptr()!=dict(learned.named_parameters())[key].data_ptr()
    o,s,q,mo,ms,scores,_=fixture()
    a=fixed(o,s,q,mo,ms,scores);b=fixed(o*2+torch.randn_like(o),s,q,mo,ms,scores)
    torch.testing.assert_close(a['optical_regions']['assignment'],b['optical_regions']['assignment'],atol=0,rtol=0)
    assert not torch.equal(a['optical_regions']['pooled'],b['optical_regions']['pooled'])


def test_review_config_scale_and_no_GT_or_silent_semantic_path():
    cfg=load_region_config();torch.manual_seed(cfg['audit_seed']);pair=build_region_variants(cfg)
    assert pair['region_learned'].alpha_max.item()==pytest.approx(1.4346930859021165*.1)
    assert pair['region_learned'].strength.item()==pytest.approx(1.4346930859021165*.01)
    assert not {'gt','matrix','transform','labels'}&set(inspect.signature(StructuralRegionRouter.forward).parameters)
    o,s,q,mo,ms,scores,_=fixture()
    with pytest.raises(NotImplementedError):router()(o,s,q,mo,ms,scores,semantic_o=torch.zeros(1))


def test_frozen_downstream_identity_when_region_module_is_disabled():
    from pathlib import Path
    import json
    cfg=json.loads((Path(__file__).parents[1]/'configs/matching_foundation.json').read_text())
    cfg=copy.deepcopy(cfg);cfg['geometry'].update(proposal_trials=64,final_trials=64,hypotheses=2)
    torch.manual_seed(11)
    model=StructuralRetriever(image_hw=(256,256)).requires_grad_(False).eval()
    context=torch.nn.Identity();refiner=LocalEvidenceRefiner(cfg['refiner']).eval()
    class Disabled(StructuralRegionRouter):
        def forward(self,*args,**kwargs):return super().forward(*args,**kwargs,routing_enabled=False)
    regional=Disabled(region_dim=8,compatibility_dim=8)
    o=torch.randn(1,1,256,256);s=torch.randn_like(o);mask=torch.ones_like(o,dtype=torch.bool)
    a=run_matching(model,context,refiner,None,o,s,mask,mask,'A',cfg)
    r=run_matching(model,context,refiner,None,o,s,mask,mask,'R',cfg,region_router=regional)
    for key in ['candidates','candidate_valid','refined','refined_valid','selected_xy','selected_slots','selected_valid','local_probability']:
        np.testing.assert_array_equal(a[key],r[key])
    assert a['final']==r['final'] and 'candidate_analysis' in r
