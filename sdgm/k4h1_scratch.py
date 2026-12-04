"""K4/H1 architecture with every ACTIVE project component randomly initialized.

DINOv2 is the sole external pretrained component. No checkpoint loader exists
for structural/router/locator/generator/SAR heads in this constructor.
Independent original losses train each detached interface; hard retrieval is
not falsely described as differentiable end-to-end. Context/B/256 paths are
inactive in A/R K4H1 and are not instantiated as unused random modules.
"""
import copy
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .coarse import StructuralRetriever,supervision_geometry,neighborhood_mass_loss,sample_support,spatial_candidates
from .cardinality_ablation import CardinalityAffine
from .cardinality_ablation_loss import cardinality_loss
from .four_branch_semantics import SemanticProvider
from .deferred_contracts import FeatureGeometry
from .four_branch_geometry import project
from .local_refinement import LocalEvidenceRefiner,shared_refinement_loss
from .semantic_routing import sample_native_map
from .structure_region_routing import StructuralRegionRouter,retrieval_mass_loss
from .multicandidate_geometry import choose_after_refinement
from .geometry import homogeneous


class ScratchK4H1(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config=copy.deepcopy(config)
        self.structure=StructuralRetriever(.1,image_hw=(256,256))
        self.router=StructuralRegionRouter(**config['router'])
        self.locator=LocalEvidenceRefiner(config['foundation']['refiner'])
        self.generator=CardinalityAffine(config['generator'])
        self.semantics=SemanticProvider(config['generator']['semantics'])
        assert self.generator.queries.shape==(1,128)
        self.train()

    def train(self,mode=True):
        super().train(mode)
        self.semantics.teacher.eval()
        return self

    def pyramid(self,optical,sar):
        result={}
        for side,image,adapter in [('optical',optical,self.structure.optical_adapter),('sar',sar,self.structure.sar_adapter)]:
            x=adapter(image)
            for index,layer in enumerate(self.structure.encoder):
                x=layer(x)
                if index in [4,9,14]:result[side+str(2**((index+1)//5))]=F.normalize(x,dim=1,eps=1e-6)
        ids=self.structure.source_feature_xy[:,1]*32+self.structure.source_feature_xy[:,0]
        query=result['optical8'].flatten(2).index_select(2,ids).transpose(1,2)
        result['scores']=torch.bmm(query,result['sar8'].flatten(2))/.1
        return result

    def banks(self,pyramid,source_support,target_support):
        m=self.structure;b=len(source_support)
        tv=sample_support(target_support,m.target_pixel_xy,(256,256))
        sv=sample_support(source_support,m.source_pixel_xy,(256,256))
        mo=sample_support(source_support,m.target_pixel_xy,(256,256)).reshape(b,32,32)
        ms=tv.reshape(b,32,32)
        region=self.router(pyramid['optical8'],pyramid['sar8'],m.source_pixel_xy[None].expand(b,-1,-1),mo,ms,
                           pyramid['scores'].detach(),source_query_valid=sv)
        a=spatial_candidates(pyramid['scores'].detach(),tv,m.target_pixel_xy,count=4,nms_radius_px=24)
        r=dict(pixel_xy=region['candidate_xy'],valid=region['candidate_valid'],scores=region['candidate_score'],indices=region['candidate_indices'])
        return a,r,region

    def inputs(self,pyramid,a,r,source_support,pair_ids):
        # Original A/R equal mixture by stable inference-available pair identity.
        # No augmentation/GT/epoch or validation feedback changes this policy.
        choice=torch.tensor([int.from_bytes(hashlib.sha256(('K4H1-AR-v1/'+sid).encode()).digest()[:8],'little')<2**63
                             for sid in pair_ids],device=source_support.device)
        bank={key:torch.where(choice.reshape(-1,*([1]*(a[key].ndim-1))),a[key],r[key]) for key in a}
        source=self.structure.source_pixel_xy[None].expand(len(source_support),-1,-1)
        cf=sample_native_map(pyramid['sar8'].detach(),bank['pixel_xy'].flatten(1,2),(256,256)).transpose(1,2).reshape(len(source),144,4,128)
        sf=sample_native_map(pyramid['optical8'].detach(),source,(256,256)).transpose(1,2)
        x=dict(source_xy=source,candidate_xy=bank['pixel_xy'].detach(),candidate_logits=bank['scores'].detach(),
            source_features=F.normalize(sf,dim=-1),candidate_features=F.normalize(cf,dim=-1),
            source_valid=sample_support(source_support,source,(256,256)),candidate_valid=bank['valid'].detach(),
            source_image_hw=(256,256),target_image_hw=(256,256))
        return x,choice

    def semantic_fields(self,batch,pyramid):
        return self.semantics(batch['image0']*255,pyramid['sar8'].detach(),batch['valid0'][:,None],batch['valid1'][:,None],
                              FeatureGeometry((256,256),(32,32),(8.,8.),(3.5,3.5)))

    def loss(self,batch,step):
        p=self.pyramid(batch['image0'],batch['image1'])
        detached={k:v.detach() for k,v in p.items()}
        ss,ts=batch['valid0'][:,None],batch['valid1'][:,None]
        matrix=torch.eye(3,device=p['scores'].device)[None].repeat(len(ss),1,1);matrix[:,:2]=batch['A']
        geo=supervision_geometry(matrix,self.structure.source_pixel_xy,self.structure.target_pixel_xy,8.,(256,256),ss,ts)
        structural=neighborhood_mass_loss(p['scores'],geo)
        a,r,region=self.banks(detached,ss,ts)
        regional,region_log=retrieval_mass_loss(region,geo['positive'],geo['supervised'])
        # Native A/R candidate banks, same source rows, no GT-injected center.
        centers=torch.cat([a['pixel_xy'],r['pixel_xy']],2).detach()
        cv=torch.cat([a['valid'],r['valid']],2)
        # Fixed deterministic24 query training budget, rotates with update index.
        ids=(torch.arange(24,device=matrix.device)*5+step)%144
        maps=self.locator.project(detached)
        local=self.locator(maps,self.structure.source_pixel_xy[None].expand(len(ss),-1,-1)[:,ids],centers[:,ids],cv[:,ids],ss,ts)
        local_parts=[]
        for j in [0,1]:
            sl=slice(j*4,(j+1)*4)
            item={k:({z:v[:,:,sl] for z,v in value.items()} if isinstance(value,dict) else value[:,:,sl]) for k,value in local.items()}
            value,_=shared_refinement_loss(item,geo['gt_pixel_xy'][:,ids],geo['supervised'][:,ids],centers[:,ids,sl],cv[:,ids,sl],self.config['locator_training'])
            local_parts.append(value)
        localization=sum(local_parts)/2
        x,choice=self.inputs(detached,a,r,ss,batch['pair_names'])
        fields=self.semantic_fields(batch,detached)
        output=self.generator(**x,semantic_fields=fields)
        # Training geometry supervision uses the SAME fixed16x16 grid definition.
        axis=torch.arange(16,device=matrix.device,dtype=torch.float32)*16+7.5
        yy,xx=torch.meshgrid(axis,axis,indexing='ij')
        controls=torch.stack([xx,yy],-1).reshape(1,-1,2).expand(len(ss),-1,-1)
        truth=project(matrix[:,:2][:,None],controls)[:,0]
        keep=sample_support(ss,controls,(256,256))&sample_support(ts,truth,(256,256))
        generated,detail=cardinality_loss(output,x,matrix,geo['supervised'],controls,keep,self.config['generator']['loss'],semantic_fields=fields)
        terms=dict(structure=structural,region=regional,locator=localization,k4h1=generated)
        total=sum(terms.values())
        if not torch.isfinite(total):raise FloatingPointError('Nonfinite scratch loss')
        return total,dict(terms={k:float(v.detach()) for k,v in terms.items()},supervised_queries=int(geo['supervised'].sum()),
            region_supervised=region_log['valid_queries'],soft_valid=int(output['soft_valid'].sum()),hard_valid=int(output['hard_valid'].sum()),
            losses=[float(detail[k].detach()) for k in ['distillation','auxiliary','initial_selection','final_selection','geometry']],
            AR=['A' if v else 'R' for v in choice.tolist()])

    @torch.inference_mode()
    def predict_tensors(self,image0,image1,valid0,valid1,pair_ids):
        p=self.pyramid(image0,image1)
        a,r,_=self.banks(p,valid0[:,None],valid1[:,None])
        x,choice=self.inputs(p,a,r,valid0[:,None],pair_ids)
        fields=self.semantic_fields(dict(image0=image0,valid0=valid0,valid1=valid1),p)
        out=self.generator(**x,semantic_fields=fields)
        # K4/H1 singleton A*x initialization; no multiple global hypotheses.
        source=x['source_xy']
        matrix=out['affine_hard'][:,0]
        centers=torch.einsum('bij,bnj->bni',matrix[:,:,:2],source)+matrix[:,:,2,None].transpose(1,2)
        keep=out['selected_valid'][:,0]&out['hard_valid'][:,0,None]
        local=self.locator(self.locator.project(p),source,centers[:,:,None],keep[...,None],valid0[:,None],valid1[:,None])
        return dict(source=source,target=local['refined'][:,:,0],valid=local['valid'][:,:,0]&keep,
                    score=local['probability'][:,:,0],coarse=matrix,coarse_valid=out['hard_valid'][:,0],
                    selected_candidate=out['selected_candidate'][:,0],candidate_xy=x['candidate_xy'],candidate_valid=x['candidate_valid'],
                    AR=choice)

    @torch.inference_mode()
    def native_correspondences(self,pred,index=0):
        """Native singleton selector then ONE common external estimator elsewhere.

        Original choose_after_refinement contains its deterministic local3-fit
        loop. The old robust_affine final estimator is not invoked here.
        """
        source=pred['source'][index].double().cpu().numpy()
        target=pred['target'][index].double().cpu().numpy()
        quality=pred['score'][index].double().cpu().numpy()
        valid=pred['valid'][index].cpu().numpy()
        if not bool(pred['coarse_valid'][index]):
            return source[:0],target[:0],quality[:0],dict(reason='coarse_invalid',native_accepted=0)
        coarse=pred['coarse'][index].double().cpu().numpy()
        selected=choose_after_refinement(source,target[:,None],valid[:,None],quality[:,None],
            dict(matrices=[homogeneous(coarse)]),self.config['foundation']['geometry'],self.config['foundation']['refiner']['confidence_threshold'])
        accepted=selected['accepted']
        return source[accepted],target[accepted],quality[accepted],dict(reason=selected['reason'],native_accepted=int(accepted.sum()))
