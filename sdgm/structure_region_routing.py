"""Spatially local point->region->point structural routing, with a 4-point API.

GT enters only retrieval_mass_loss, never the partition/compatibility/candidate
forward. All score adjustment remains in dense retrieval; candidate scores are
gathered from the original structural logits, including region-sourced slots.
"""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .coarse import spatial_candidates
from .semantic_routing import sample_native_map
from .semantic_supplement import supplement_from_full_grid


def anchor_geometry(hw, anchor_hw, neighbor_radius, *, device, dtype):
    """Feature-grid anchors; local slot indices never constrain cross-image C."""
    h,w=hw;ah,aw=anchor_hw
    if not (1<=ah<=h and 1<=aw<=w) or neighbor_radius<0:
        raise ValueError('Anchors must fit the grid and neighbor radius be nonnegative')
    y,x=torch.meshgrid(torch.arange(h,device=device,dtype=dtype),torch.arange(w,device=device,dtype=dtype),indexing='ij')
    ry,rx=torch.meshgrid(torch.arange(ah,device=device),torch.arange(aw,device=device),indexing='ij')
    spacing=torch.tensor([w/aw,h/ah],device=device,dtype=dtype)
    points=torch.stack([x,y],-1).reshape(-1,2)
    slots=torch.stack([rx,ry],-1).reshape(-1,2)
    centers=(slots.to(dtype)+.5)*spacing-.5
    nearest=torch.round((points+.5)/spacing-.5).long()
    nearest=nearest.clamp_min(0).minimum(torch.tensor([aw-1,ah-1],device=device))
    nearby=(slots[None]-nearest[:,None]).abs().amax(-1)<=neighbor_radius
    d2=((points[:,None]-centers[None])/spacing).square().sum(-1)
    return centers,nearby,d2


class LocalSoftRegions(nn.Module):
    def __init__(self,channels,region_dim,anchor_hw,neighbor_radius,distance_weight,mass_epsilon,learn_content):
        super().__init__()
        self.anchor_hw=tuple(anchor_hw);self.neighbor_radius=neighbor_radius
        self.distance_weight=distance_weight;self.mass_epsilon=mass_epsilon
        self.phi=nn.Conv2d(channels,region_dim,1)
        self.assignment=nn.Conv2d(channels,math.prod(anchor_hw),1) if learn_content else None
        if self.assignment is not None:
            nn.init.normal_(self.assignment.weight,std=.02);nn.init.zeros_(self.assignment.bias)

    def forward(self,feature,mask):
        if mask.shape!=(feature.shape[0],*feature.shape[-2:]) or mask.dtype!=torch.bool:
            raise ValueError('Region mask must be boolean BxHxW')
        clean=torch.where(mask[:,None],feature,torch.zeros_like(feature))
        if not torch.isfinite(clean).all():raise ValueError('Nonfinite feature at a valid point')
        clean=F.normalize(clean,dim=1,eps=1e-6)
        centers,nearby,d2=anchor_geometry(feature.shape[-2:],self.anchor_hw,self.neighbor_radius,device=feature.device,dtype=feature.dtype)
        # Logits B,P,R; softmax over REGION SLOTS for each spatial point.
        spatial=-self.distance_weight*d2
        if self.assignment is None:logits=spatial[None].expand(len(feature),-1,-1)
        else:logits=self.assignment(clean).flatten(2).transpose(1,2)+spatial[None]
        assignment=F.softmax(logits.masked_fill(~nearby[None],-torch.inf),dim=-1)
        assignment=assignment*mask.flatten(1)[...,None]
        mass=assignment.sum(dim=1)  # Sum POINTS, no equal-area balancing.
        slot_valid=mass>self.mass_epsilon
        values=self.phi(clean).flatten(2).transpose(1,2)
        numerator=torch.bmm(assignment.transpose(1,2),values)
        pooled=numerator/mass.clamp_min(self.mass_epsilon)[...,None]
        pooled=torch.where(slot_valid[...,None],pooled,torch.zeros_like(pooled))
        count=mask.flatten(1).sum(-1)
        entropy=-(assignment*assignment.clamp_min(1e-12).log()).sum(-1)
        return dict(assignment=assignment,pooled=pooled,mass=mass,slot_valid=slot_valid,
            centers=centers,nearby=nearby,
            occupancy=mass/count.clamp_min(1)[:,None],
            entropy_mean=entropy.sum(-1)/count.clamp_min(1),empty_slots=(~slot_valid).sum(-1),valid_points=count)


class StructuralRegionRouter(nn.Module):
    """New trainable routing parameters only; frozen input features are detached."""
    def __init__(self,channels=128,region_dim=64,compatibility_dim=64,anchor_hw=(8,8),
                 neighbor_radius=1,distance_weight=1.,mass_epsilon=1e-6,image_hw=(256,256),
                 reference_structural_std=1.4346930859021165,max_residual_std_ratio=.1,
                 initial_strength_fraction=.1,route_temperature=.1,nms_radius_px=24.,learn_content=True):
        super().__init__()
        if reference_structural_std<=0 or max_residual_std_ratio<0 or route_temperature<=0:
            raise ValueError('Invalid structural scale/bias bound/routing temperature')
        if not 0<initial_strength_fraction<1 or distance_weight<0 or mass_epsilon<=0 or nms_radius_px<0:
            raise ValueError('Invalid initialization/locality/mass/NMS settings')
        self.image_hw=tuple(image_hw);self.channels=channels;self.learn_content=learn_content
        self.route_temperature=route_temperature;self.nms_radius_px=nms_radius_px
        self.optical=LocalSoftRegions(channels,region_dim,anchor_hw,neighbor_radius,distance_weight,mass_epsilon,learn_content)
        self.sar=LocalSoftRegions(channels,region_dim,anchor_hw,neighbor_radius,distance_weight,mass_epsilon,learn_content)
        self.compatibility_o=nn.Linear(region_dim,compatibility_dim,bias=False)
        self.compatibility_s=nn.Linear(region_dim,compatibility_dim,bias=False)
        self.register_buffer('alpha_max',torch.tensor(reference_structural_std*max_residual_std_ratio))
        self.raw_strength=nn.Parameter(torch.tensor(math.log(initial_strength_fraction/(1-initial_strength_fraction))))

    @property
    def strength(self):return self.alpha_max*torch.sigmoid(self.raw_strength)

    def sample_source_assignment(self,regions,source_xy,source_mask):
        xy=source_xy.detach()
        finite=torch.isfinite(xy).all(-1)
        extent=xy.new_tensor([self.image_hw[1]-1,self.image_hw[0]-1])
        inside=finite&(xy>=0).all(-1)&(xy<=extent).all(-1)
        safe=torch.where(finite[...,None],xy,torch.zeros_like(xy))
        field=regions['assignment'].transpose(1,2).reshape(len(xy),-1,*source_mask.shape[-2:])
        # Same half-pixel / align_corners=False / border feature extension as
        # existing native-map sampling. Coarse support is a conservative
        # standalone validity fallback, not native query eligibility when the
        # foundation supplies that contract explicitly. Partial assignments
        # remain usable after renormalization; no evidence stays exactly zero.
        a=sample_native_map(field,safe,self.image_hw).transpose(1,2)
        support=sample_native_map(source_mask[:,None].to(a.dtype),safe,self.image_hw)[:,0]
        valid=inside&(support>=1-1e-6)
        a=a/a.sum(-1,keepdim=True).clamp_min(1e-8)
        return a*inside[...,None],valid

    def forward(self,F_o,F_s,X,mask_o,mask_s,S_struct,*,routing_enabled=True,
                return_candidate_descriptors=False,semantic_o=None,semantic_s=None,source_query_valid=None):
        if semantic_o is not None or semantic_s is not None:
            raise NotImplementedError('v1 uses structural features only; semantic inputs require a separately reviewed extension')
        if F_o.ndim!=4 or F_s.ndim!=4 or F_o.shape[:2]!=F_s.shape[:2] or F_o.shape[1]!=self.channels:
            raise ValueError('Expected optical/SAR BxDxHxW structural features with matching B,D')
        if X.ndim!=3 or X.shape[0]!=len(F_o) or X.shape[-1]!=2:
            raise ValueError('X must be BxNx2 original pixel coordinates')
        if not X.is_floating_point() or any(t.dtype!=F_o.dtype or t.device!=F_o.device for t in [F_s,X,S_struct]):
            raise ValueError('Floating features, coordinates and logits must share dtype and device')
        if S_struct.shape!=(len(F_o),X.shape[1],F_s.shape[-2]*F_s.shape[-1]):
            raise ValueError('S_struct must cover ALL target grid positions')
        optical=self.optical(F_o.detach(),mask_o);sar=self.sar(F_s.detach(),mask_s)
        a_source,coarse_source_valid=self.sample_source_assignment(optical,X,mask_o)
        if source_query_valid is None:
            source_valid=coarse_source_valid
        else:
            if source_query_valid.shape!=X.shape[:2] or source_query_valid.dtype!=torch.bool or source_query_valid.device!=X.device:
                raise ValueError('Explicit source_query_valid must be boolean BxN on the input device')
            extent=X.new_tensor([self.image_hw[1]-1,self.image_hw[0]-1])
            inside=torch.isfinite(X).all(-1)&(X>=0).all(-1)&(X<=extent).all(-1)
            source_valid=source_query_valid.detach()&inside
        a_source=a_source*source_valid[...,None]
        routing_source_valid=source_valid&(a_source.sum(-1)>1e-8)
        target_valid=mask_s.flatten(1)
        support=source_valid[...,None]&target_valid[:,None]
        base=torch.where(support,S_struct.detach(),torch.zeros_like(S_struct))
        if not torch.isfinite(base).all():raise ValueError('Nonfinite structural logit at a valid query/target')
        zo=F.normalize(self.compatibility_o(optical['pooled']),dim=-1,eps=1e-6)
        zs=F.normalize(self.compatibility_s(sar['pooled']),dim=-1,eps=1e-6)
        compatibility=torch.bmm(zo,zs.transpose(1,2)).clamp(-1,1)
        pair_valid=optical['slot_valid'][...,None]&sar['slot_valid'][:,None]
        compatibility=torch.where(pair_valid,compatibility,torch.zeros_like(compatibility))
        # Dense cross-image compatibility: no diagonal prior or spatial/top-k
        # filtering across images. Both assignments are convex point weights.
        routing=torch.bmm(torch.bmm(a_source,compatibility),sar['assignment'].transpose(1,2))
        mean=(routing*target_valid[:,None]).sum(-1,keepdim=True)/target_valid.sum(-1).clamp_min(1)[:,None,None]
        bias=self.strength*torch.tanh((routing-mean)/self.route_temperature)
        bias=torch.where(support,bias,torch.zeros_like(bias))
        enabled=bool(routing_enabled) and float(self.strength.detach())>0
        finite_mixed=base+bias if enabled else base
        if not enabled:bias=torch.zeros_like(bias)
        mixed=finite_mixed.masked_fill(~support,-torch.inf)
        h,w=F_s.shape[-2:]
        y,x=torch.meshgrid(torch.arange(h,device=F_s.device,dtype=X.dtype),torch.arange(w,device=F_s.device,dtype=X.dtype),indexing='ij')
        target_xy=torch.stack([(x+.5)*self.image_hw[1]/w-.5,(y+.5)*self.image_hw[0]/h-.5],-1).reshape(-1,2)
        original=spatial_candidates(base,target_valid,target_xy,count=min(4,len(target_xy)),nms_radius_px=self.nms_radius_px)
        missing=4-original['indices'].shape[-1]
        if missing:
            # The native1024 grid never needs this; retain the four-slot API
            # even for tiny review fixtures without fabricating duplicate points.
            for key,fill in [('indices',-1),('scores',0),('valid',False)]:
                original[key]=torch.cat([original[key],original[key].new_full((*base.shape[:2],missing),fill)],-1)
            original['pixel_xy']=torch.cat([original['pixel_xy'],target_xy.new_zeros((*base.shape[:2],missing,2))],-2)
        if enabled:
            fused=supplement_from_full_grid(original,finite_mixed,target_valid,target_xy,radius=self.nms_radius_px)
            # A native-valid point can have no coarse regional evidence.
            # Explicit per-query structural fallback avoids relying on 2+2
            # equivalence when its residual is identically zero.
            chosen={key:torch.where(routing_source_valid[(...,)+(None,)*(value.ndim-2)],value,original[key]) for key,value in fused.items()}
            provenance=torch.tensor([0,0,1,1],device=F_s.device).view(1,1,4).expand_as(chosen['indices']).clone()
            provenance=torch.where(routing_source_valid[...,None],provenance,torch.zeros_like(provenance))
        else:
            # Exact original API call; do NOT assume 2+2 equals 4 under ties.
            chosen=original;provenance=torch.zeros_like(chosen['indices'])
        valid=chosen['valid']&source_valid[...,None]
        indices=torch.where(valid,chosen['indices'],-torch.ones_like(chosen['indices']))
        base_score=base.gather(-1,indices.clamp_min(0))
        fused_score=finite_mixed.gather(-1,indices.clamp_min(0))
        result=dict(candidate_xy=torch.where(valid[...,None],chosen['pixel_xy'],torch.zeros_like(chosen['pixel_xy'])),
            candidate_score=torch.where(valid,base_score,torch.zeros_like(base_score)),candidate_valid=valid,
            candidate_indices=indices,candidate_origin=torch.where(valid,provenance,-torch.ones_like(provenance)),
            candidate_fused_score=torch.where(valid,fused_score,torch.zeros_like(fused_score)),
            mixed_scores=mixed,base_scores=base.masked_fill(~support,-torch.inf),routing_scores=routing,routing_mean=mean,
            routing_bias=bias,alpha=self.strength,alpha_max=self.alpha_max,
            source_valid=source_valid,target_valid=target_valid,source_assignment=a_source,
            routing_source_valid=routing_source_valid,coarse_source_valid=coarse_source_valid,
            optical_regions=optical,sar_regions=sar,compatibility=compatibility,compatibility_valid=pair_valid)
        if return_candidate_descriptors:
            safe_feature=torch.where(mask_s[:,None],F_s.detach(),torch.zeros_like(F_s))
            descriptors=sample_native_map(safe_feature,result['candidate_xy'].reshape(len(F_s),-1,2),self.image_hw)
            descriptors=F.normalize(descriptors.transpose(1,2).reshape(len(F_s),X.shape[1],4,-1),dim=-1,eps=1e-6)
            result['candidate_descriptors']=torch.where(valid[...,None],descriptors,torch.zeros_like(descriptors))
        return result


def routing_variants(**kwargs):
    learned=StructuralRegionRouter(**kwargs,learn_content=True)
    fixed=copy.deepcopy(learned)
    fixed.learn_content=False;fixed.optical.assignment=None;fixed.sar.assignment=None
    # Copy, not share, all remaining projection/compatibility/alpha weights.
    return dict(region_learned=learned,region_spatial=fixed)


def retrieval_mass_loss(output,positive,supervised):
    """GT-neighborhood mask only here; global valid-query mean, logsumexp stable."""
    scores=output['mixed_scores']
    if positive.shape!=scores.shape or supervised.shape!=scores.shape[:2]:raise ValueError('Loss geometry shape mismatch')
    positive=positive.detach().bool()&output['target_valid'][:,None]
    keep=supervised.detach().bool()&output['source_valid']&positive.any(-1)&output['target_valid'].any(-1)[:,None]
    if keep.any():
        values=scores[keep]
        loss=(torch.logsumexp(values,dim=-1)-torch.logsumexp(values.masked_fill(~positive[keep],-torch.inf),dim=-1)).mean()
    else:loss=torch.where(torch.isfinite(scores),scores,torch.zeros_like(scores)).sum()*0
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite regional retrieval loss')
    return loss,dict(valid_queries=int(keep.sum()),empty_positive=int((~positive.any(-1)).sum()),
        excluded_queries=int((~keep).sum()),valid_mask=keep,skip_update=not bool(keep.any()))
