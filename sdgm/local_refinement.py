"""Frozen actual encoder pyramid and one local-evidence refiner shared by A/B."""

import torch
from torch import nn
from torch.nn import functional as F

from .coarse import sample_support


@torch.no_grad()
def frozen_pyramid(model, optical, sar):
    """Identical existing modules/weights. Pool centers are s*k+(s-1)/2."""
    result={}
    for side,image,adapter in [('optical',optical,model.optical_adapter),('sar',sar,model.sar_adapter)]:
        x=adapter(image)
        for index,layer in enumerate(model.encoder):
            x=layer(x)
            if index in [4,9,14]:result[side+str(2**((index+1)//5))]=F.normalize(x,dim=1,eps=1e-6)
    q=result['optical8'].flatten(2).index_select(2,model.source_feature_xy[:,1]*model.feature_hw[1]+model.source_feature_xy[:,0]).transpose(1,2)
    result['scores']=torch.bmm(q,result['sar8'].flatten(2))/model.temperature
    return result


def sample_map(feature, xy, image_hw=(256,256)):
    """B,...,2 original pixel-center positions -> B,...,C. No GT or warp."""
    shape=xy.shape[1:-1]
    scale=xy.new_tensor([image_hw[1],image_hw[0]])
    grid=(2*(xy.reshape(len(xy),1,-1,2)+0.5)/scale-1)
    sampled=F.grid_sample(feature,grid,align_corners=False,padding_mode='zeros',mode='bilinear')
    return sampled[:,:,0].transpose(1,2).reshape(len(xy),*shape,feature.shape[1])


def offsets(radius,spacing):
    axis=torch.arange(-radius,radius+spacing,spacing,dtype=torch.float32)
    yy,xx=torch.meshgrid(axis,axis,indexing='ij')
    return torch.stack([xx,yy],-1).reshape(-1,2)


def masked_probabilities(logits, valid):
    active=valid.any(-1)
    safe=torch.where(active[...,None],logits.masked_fill(~valid,-torch.inf),torch.zeros_like(logits))
    p=F.softmax(safe,dim=-1)*valid
    return p/p.sum(-1,keepdim=True).clamp_min(1e-8),active


class LocalEvidenceRefiner(nn.Module):
    def __init__(self, config):
        super().__init__();self.config=config
        dim=config['projection_dim']
        self.optical=nn.ModuleList([nn.Conv2d(c,dim,1) for c in config['channels']])
        self.sar=nn.ModuleList([nn.Conv2d(c,dim,1) for c in config['channels']])
        self.register_buffer('offset4',offsets(config['stage1_radius_px'],config['stage1_spacing_px']))
        self.register_buffer('offset2',offsets(config['stage2_radius_px'],config['stage2_spacing_px']))
        n=len(self.offset2)
        self.residual=nn.Sequential(nn.Linear(n,64),nn.GELU(),nn.Linear(64,2))
        # Initial residual is zero; projected local matching costs still learn.
        nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)
        self.quality=nn.Sequential(nn.Linear(len(self.offset4)+n+4,64),nn.GELU(),nn.Linear(64,1))

    def project(self,pyramid):
        return {side+str(scale):F.normalize(head(pyramid[side+str(scale)].detach()),dim=1,eps=1e-6)
            for side,heads in [('optical',self.optical),('sar',self.sar)] for scale,head in zip([4,2],heads)}

    def local_cost(self,maps,source,centers,offset,scale,source_support,target_support):
        positions=centers[...,None,:]+offset
        q=F.normalize(sample_map(maps['optical'+str(scale)],source),dim=-1,eps=1e-6)
        t=F.normalize(sample_map(maps['sar'+str(scale)],positions),dim=-1,eps=1e-6)
        score=(q[:,:,None,None,:]*t).sum(-1)
        valid=sample_support(target_support,positions.reshape(len(positions),-1,2),(256,256)).reshape(score.shape)
        valid&=sample_support(source_support,source,(256,256))[:,:,None,None]
        prob,active=masked_probabilities(score/self.config['temperature'],valid)
        return dict(score=score,valid=valid,prob=prob,active=active,positions=positions)

    def forward(self,maps,source,centers,candidate_valid,source_support,target_support):
        """All K candidates stay distinct until AFTER this evidence query."""
        a=self.local_cost(maps,source,centers,self.offset4,4,source_support,target_support)
        first=centers+(a['prob'][...,None]*self.offset4).sum(-2)
        b=self.local_cost(maps,source,first,self.offset2,2,source_support,target_support)
        clean4=torch.where(a['valid'],a['score'],torch.zeros_like(a['score']))
        clean2=torch.where(b['valid'],b['score'],torch.zeros_like(b['score']))
        residual=torch.tanh(self.residual(clean2))*self.config['continuous_residual_bound_px']
        refined=first+(b['prob'][...,None]*self.offset2).sum(-2)+residual
        summary=torch.stack([a['prob'].amax(-1),b['prob'].amax(-1),a['valid'].float().mean(-1),b['valid'].float().mean(-1)],-1)
        quality=self.quality(torch.cat([clean4,clean2,summary],-1)).squeeze(-1)
        valid=candidate_valid&a['active']&b['active']
        valid&=sample_support(target_support,refined.reshape(len(refined),-1,2),(256,256)).reshape(valid.shape)
        return dict(refined=refined,first=first,valid=valid,quality_logit=quality,probability=torch.sigmoid(quality),stage4=a,stage2=b,residual=residual)


def shared_refinement_loss(result,source_gt,source_valid,centers,candidate_valid,config):
    """Labels used here only; inference never receives transform or GT points."""
    gt=source_gt[:,:,None,:]
    capture=((gt-centers).abs().amax(-1)<=config['capture_radius_px'])&candidate_valid&source_valid[:,:,None]
    losses=[];counts={}
    for name,sigma in zip(['stage4','stage2'],config['heatmap_sigma_px']):
        stage=result[name];distance=(stage['positions']-gt[...,None,:]).square().sum(-1)
        # Require actual GT inside this particular local query's grid extent.
        inside=((gt-stage['positions'].amin(-2))>=0).all(-1)&((gt-stage['positions'].amax(-2))<=0).all(-1)
        keep=capture&inside&stage['active']
        target=torch.exp(-distance/(2*sigma*sigma))*stage['valid']
        target=target/target.sum(-1,keepdim=True).clamp_min(1e-8)
        ce=-(target*stage['prob'].clamp_min(1e-8).log()).sum(-1)
        losses.append(ce[keep].mean() if keep.any() else ce.sum()*0)
        counts[name+'_positive']=int(keep.sum())
    coordinate=F.smooth_l1_loss(result['refined'],gt.expand_as(result['refined']),reduction='none').sum(-1)
    coord=coordinate[capture].mean() if capture.any() else coordinate.sum()*0
    error=(result['refined'].detach()-gt).norm(dim=-1)
    correct=(error<=config['correct_local_px'])&source_valid[:,:,None]
    eligible=candidate_valid&source_valid[:,:,None]&result['stage4']['active']&result['stage2']['active']
    bce=F.binary_cross_entropy_with_logits(result['quality_logit'],correct.float(),reduction='none')
    terms=[bce[eligible&v].mean() for v in [correct,~correct] if (eligible&v).any()]
    quality=sum(terms)/len(terms) if terms else bce.sum()*0
    total=sum(losses)+config['coordinate_weight']*coord+config['confidence_weight']*quality
    if not torch.isfinite(total):raise FloatingPointError('Nonfinite local refinement loss')
    return total,dict(**counts,capture=int(capture.sum()),quality_positives=int((correct&eligible).sum()),
        quality_negatives=int((~correct&eligible).sum()),coordinate=float(coord.detach()),quality=float(quality.detach()),
        local_error_mean=float(error[capture].mean()) if capture.any() else None)
