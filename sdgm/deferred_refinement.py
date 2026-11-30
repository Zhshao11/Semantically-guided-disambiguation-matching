"""Actual128/256 evidence; unchanged old local cost/soft-offset/residual math.

The256 feature projection is NEW and UNTRAINED. Old pretrained64/128 locator
remains intact. These are real matching operations, never zero-offset stubs.
"""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from .coarse import sample_support
from .local_refinement import masked_probabilities,offsets
from .deferred_contracts import FeatureGeometry


def native_feature_mask(native_support,geometry):
    h,w=geometry.feature_hw
    y,x=torch.meshgrid(torch.arange(h,device=native_support.device,dtype=torch.float32),torch.arange(w,device=native_support.device,dtype=torch.float32),indexing='ij')
    points=geometry.to_pixel(torch.stack([x,y],-1).reshape(-1,2))
    return sample_support(native_support,points,geometry.image_hw).reshape(len(native_support),1,h,w)


def sample_feature(feature,xy,geometry,feature_valid):
    """Original pixels -> actual feature index -> normalized grid, not Wf-scaled pixels."""
    if tuple(feature.shape[-2:])!=geometry.feature_hw or feature_valid.shape!=(len(feature),1,*geometry.feature_hw):
        raise ValueError('Feature geometry/mask mismatch')
    finite=torch.isfinite(xy).all(-1)
    safe=torch.where(finite[...,None],xy,torch.zeros_like(xy))
    grid=geometry.to_normalized(safe)
    shape=xy.shape[1:-1]
    grid=grid.reshape(len(feature),1,-1,2)
    clean=torch.where(feature_valid,feature,torch.zeros_like(feature))
    if not torch.isfinite(clean).all():raise ValueError('Nonfinite supported feature')
    value=F.grid_sample(clean,grid,mode='bilinear',align_corners=False,padding_mode='zeros')[:,:,0].transpose(1,2).reshape(len(feature),*shape,feature.shape[1])
    support=F.grid_sample(feature_valid.to(feature.dtype),grid,mode='bilinear',align_corners=False,padding_mode='zeros')[:,0,0].reshape(len(feature),*shape)
    valid=finite & (support>=1-1e-6)
    return torch.where(valid[...,None],value,torch.zeros_like(value)),valid


@torch.no_grad()
def exposed_pyramid(model,optical,sar):
    """Tap actual adapter/encoder tensors in ONE pass; never upsample evidence."""
    result={}
    for side,image,adapter in [('optical',optical,model.optical_adapter),('sar',sar,model.sar_adapter)]:
        x=adapter(image)
        result[side+'1']=F.normalize(x,dim=1,eps=1e-6)
        for index,layer in enumerate(model.encoder):
            x=layer(x)
            if index in [4,9,14]:result[side+str(2**((index+1)//5))]=F.normalize(x,dim=1,eps=1e-6)
    q=result['optical8'].flatten(2).index_select(2,model.source_feature_xy[:,1]*model.feature_hw[1]+model.source_feature_xy[:,0]).transpose(1,2)
    result['scores']=torch.bmm(q,result['sar8'].flatten(2))/model.temperature
    return result


class SharedTwoScaleLocator(nn.Module):
    def __init__(self,legacy_locator,config):
        super().__init__();self.config=copy.deepcopy(config)
        if config['refinement_mode']!='shared':raise NotImplementedError('Affine-conditioned localization not implemented')
        self.projection128=nn.ModuleDict({side:copy.deepcopy(getattr(legacy_locator,side)[1]).requires_grad_(False) for side in ['optical','sar']})
        # Fixed local RNG initialization; no global-state pollution.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config['refinement']['new_projection_seed'])
            self.projection256=nn.ModuleDict({side:nn.Conv2d(16,32,1) for side in ['optical','sar']})
        self.residual=copy.deepcopy(legacy_locator.residual).requires_grad_(False)
        self.quality=copy.deepcopy(legacy_locator.quality).requires_grad_(False)
        for stage in ['128','256']:
            window=config['stage_'+stage+'_window']
            if window['radius_original_px']<=0 or window['spacing_original_px']<=0:raise ValueError('Positive local query windows required')
            count=len(offsets(window['radius_original_px'],window['spacing_original_px']))
            if count!=81:raise NotImplementedError('Frozen old residual/quality heads require81 queries per stage')
        self.status='256 projection UNTRAINED;128 projection/residual/local quality frozen reused;new128/256 distribution unvalidated'
        self.eval()

    def project(self,pyramid,source_support,target_support,image_hw=(256,256)):
        output={}
        for stage,stride,heads in [('128',2,self.projection128),('256',1,self.projection256)]:
            pair={}
            for side,support in [('optical',source_support),('sar',target_support)]:
                feature=F.normalize(heads[side](pyramid[side+str(stride)].detach()),dim=1,eps=1e-6)
                geometry=FeatureGeometry(tuple(image_hw),tuple(feature.shape[-2:]),(stride,stride),((stride-1)/2,(stride-1)/2))
                pair[side]=dict(feature=feature,valid=native_feature_mask(support,geometry),geometry=geometry,native_support=support)
            output[stage]=pair
        return output

    def refine_stage(self,source_xy,candidate_xy,candidate_valid,source_features,target_features,
                     feature_geometry,optional_hypothesis_context=None,*,stage):
        if optional_hypothesis_context is not None:raise NotImplementedError('Hypothesis-conditioned refinement is not implemented')
        if self.config['refinement_mode']!='shared':raise NotImplementedError('Only shared localization implemented')
        window=self.config['stage_'+stage+'_window']
        offset=offsets(window['radius_original_px'],window['spacing_original_px']).to(candidate_xy)
        b,n,k=candidate_valid.shape;p=len(offset)
        refined=candidate_xy.new_zeros((b,n,k,2));delta=torch.zeros_like(refined)
        local_score=candidate_xy.new_zeros((b,n,k));valid=candidate_valid.new_zeros((b,n,k))
        costs=candidate_xy.new_zeros((b,n,k,p));prob=torch.zeros_like(costs);samples_valid=candidate_valid.new_zeros((b,n,k,p))
        centers=torch.where(candidate_valid[...,None],candidate_xy,torch.zeros_like(candidate_xy))
        query_centers=centers.clone();sampled=0
        sg,tg=feature_geometry
        for batch in range(b):
            active=torch.nonzero(candidate_valid[batch],as_tuple=False)
            for begin in range(0,len(active),self.config['refinement']['chunk_candidates']):
                ids=active[begin:begin+self.config['refinement']['chunk_candidates']];i,j=ids[:,0],ids[:,1]
                src=source_xy[batch,i][None];center=centers[batch,i,j][None]
                positions=center[:,:,None]+offset
                q,qvalid=sample_feature(source_features['feature'][batch:batch+1],src,sg,source_features['valid'][batch:batch+1])
                target,tvalid=sample_feature(target_features['feature'][batch:batch+1],positions,tg,target_features['valid'][batch:batch+1])
                # Same point-source normalized descriptor vs local target cost
                # and softmax offset estimator as old local_cost / forward.
                score=(F.normalize(q,dim=-1)[:,:,None]*F.normalize(target,dim=-1)).sum(-1)
                native_target=sample_support(target_features['native_support'][batch:batch+1],positions.flatten(1,2),tg.image_hw).reshape(tvalid.shape)
                native_source=sample_support(source_features['native_support'][batch:batch+1],src,sg.image_hw)
                allowed=tvalid & qvalid[:,:,None] & native_target & native_source[:,:,None]
                probability,ok=masked_probabilities(score/self.config['refinement']['temperature'],allowed)
                shift=(probability[...,None]*offset).sum(-2)
                predicted=center+shift
                _,predicted_support=sample_feature(target_features['feature'][batch:batch+1],predicted,tg,target_features['valid'][batch:batch+1])
                ok &= predicted_support & sample_support(target_features['native_support'][batch:batch+1],predicted,tg.image_hw)
                clean=torch.where(allowed,score,torch.zeros_like(score))
                refined[batch,i,j]=torch.where(ok[...,None],predicted,torch.zeros_like(predicted))[0]
                delta[batch,i,j]=torch.where(ok[...,None],shift,torch.zeros_like(shift))[0]
                valid[batch,i,j]=ok[0];costs[batch,i,j]=clean[0];prob[batch,i,j]=probability[0];samples_valid[batch,i,j]=allowed[0]
                local_score[batch,i,j]=torch.where(ok,probability.amax(-1),torch.zeros_like(ok,dtype=probability.dtype))[0]
                sampled+=len(ids)
        return dict(refined_xy=refined,delta_xy=delta,local_score=local_score,refined_valid=valid,
                    diagnostics=dict(query_centers=query_centers,offset_xy_original_px=offset,clean_cost=costs,probability=prob,
                        sample_valid=samples_valid,active=valid,sampled_candidates=sampled,
                        source_geometry=sg.manifest(),target_geometry=tg.manifest(),stage=stage))

    def finish(self,first,second,target_features):
        """Reuse original bounded residual and sigmoid local-quality math/weights."""
        a,b=first['diagnostics'],second['diagnostics']
        clean_a,clean_b=a['clean_cost'],b['clean_cost']
        valid=first['refined_valid'] & second['refined_valid']
        residual=torch.zeros_like(second['refined_xy']);quality=torch.zeros_like(second['local_score'])
        # Compact invalid slots before learned local residual/quality scoring.
        for batch in range(len(valid)):
            ids=torch.nonzero(valid[batch],as_tuple=False)
            if len(ids):
                i,j=ids[:,0],ids[:,1]
                residual[batch,i,j]=torch.tanh(self.residual(clean_b[batch,i,j]))*self.config['refinement']['continuous_residual_bound_px']
                summary=torch.stack([a['probability'][batch,i,j].amax(-1),b['probability'][batch,i,j].amax(-1),a['sample_valid'][batch,i,j].float().mean(-1),b['sample_valid'][batch,i,j].float().mean(-1)],-1)
                quality[batch,i,j]=torch.sigmoid(self.quality(torch.cat([clean_a[batch,i,j],clean_b[batch,i,j],summary],-1)).squeeze(-1))
        refined=second['refined_xy']+residual
        # Validate the final residual-updated position without sampling invalid
        # slots. This leaves source eligibility untouched.
        for batch in range(len(valid)):
            ids=torch.nonzero(valid[batch],as_tuple=False)
            if len(ids):
                xy=refined[batch,ids[:,0],ids[:,1]][None]
                _,support=sample_feature(target_features['feature'][batch:batch+1],xy,target_features['geometry'],target_features['valid'][batch:batch+1])
                support &= sample_support(target_features['native_support'][batch:batch+1],xy,target_features['geometry'].image_hw)
                valid[batch,ids[:,0],ids[:,1]] &= support[0]
        return dict(refined_xy=torch.where(valid[...,None],refined,torch.zeros_like(refined)),
            delta_xy=torch.where(valid[...,None],second['delta_xy']+residual,torch.zeros_like(residual)),
            local_score=torch.where(valid,quality,torch.zeros_like(quality)),refined_valid=valid,
            diagnostics=dict(continuous_residual_xy=residual,quality_probability=quality,
                             confidence_status='old local head on new128/256 evidence:unvalidated,not module2 pair-quality'))
