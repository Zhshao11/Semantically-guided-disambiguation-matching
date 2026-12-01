import copy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from sdgm.coarse import StructuralRetriever
from sdgm.deferred_contracts import CandidateBank,HypothesisBank,FeatureGeometry
from sdgm.deferred_pipeline import PreparedMatching
from sdgm.deferred_refinement import SharedTwoScaleLocator
from sdgm.local_refinement import LocalEvidenceRefiner

ROOT=Path(__file__).parents[1]
CONFIG=json.loads((ROOT/'configs/deferred_refinement_review.json').read_text())
FOUNDATION=json.loads((ROOT/'configs/matching_foundation.json').read_text())
NUMERICS=json.loads((ROOT/'configs/candidate_relation_disambiguation.json').read_text())['hypotheses']


def locator(chunk=48):
    c=copy.deepcopy(CONFIG);c['refinement']['chunk_candidates']=chunk
    torch.manual_seed(29);legacy=LocalEvidenceRefiner(FOUNDATION['refiner'])
    # Explicit analytic-test fixture only: retain actual offset estimator and
    # head architecture; make bounded residual zero and local quality pass.
    with torch.no_grad():
        legacy.residual[-1].weight.zero_();legacy.residual[-1].bias.zero_()
        legacy.quality[-1].weight.zero_();legacy.quality[-1].bias.fill_(8.)
    return SharedTwoScaleLocator(legacy,c),c


def analytic_field(hw,stride,offset,shift=(0.,0.)):
    y,x=torch.meshgrid(torch.arange(hw[0],dtype=torch.float32)*stride+offset,torch.arange(hw[1],dtype=torch.float32)*stride+offset,indexing='ij')
    channels=[]
    for frequency in [.025,.05,.075,.1,.13,.17,.21,.27]:
        for coordinate,delta in [(x,shift[0]),(y,shift[1])]:channels.extend([torch.cos((coordinate-delta)*frequency),torch.sin((coordinate-delta)*frequency)])
    return F.normalize(torch.stack(channels)[None],dim=1)


def field(feature,geometry,support=None):
    from sdgm.deferred_refinement import native_feature_mask
    if support is None:support=torch.ones(1,1,*geometry.image_hw,dtype=torch.bool)
    return dict(feature=feature,geometry=geometry,valid=native_feature_mask(support,geometry),native_support=support)


def analytic_prepared(n=16,shift=(2.25,-1.5),random_field=False):
    axis=torch.tensor([45.,95.,145.,195.]);y,x=torch.meshgrid(axis,axis,indexing='ij')
    source=torch.stack([x,y],-1).reshape(1,-1,2)[:,:n]
    candidates=source[:,:,None].repeat(1,1,4,1);candidates[:,:,0,0]+=28
    candidates[:,:,2,1]+=28;candidates[:,:,3]+=torch.tensor([-24.,-24.])
    score=torch.tensor([9.,8.,6.,4.])[None,None].expand(1,n,4).clone()
    valid=torch.ones(1,n,4,dtype=torch.bool);identity=torch.tensor([300,200,400,100])[None,None].expand(1,n,4).clone()
    bank=CandidateBank(source,torch.ones(1,n,dtype=torch.bool),candidates,score,valid,identity,(256,256),(256,256),torch.ones(1,16,dtype=torch.bool),('analytic',)).validate()
    stages={}
    for stage,stride,offset in [('128',2,.5),('256',1,0.)]:
        geometry=FeatureGeometry((256,256),(256//stride,256//stride),(stride,stride),(offset,offset))
        if random_field:
            generator=torch.Generator().manual_seed(40+stride)
            optical=F.normalize(torch.randn(1,32,*geometry.feature_hw,generator=generator),dim=1)
            yy,xx=torch.meshgrid(torch.arange(geometry.feature_hw[0]),torch.arange(geometry.feature_hw[1]),indexing='ij')
            xy=torch.stack([xx,yy],-1).float()
            index=xy-torch.tensor(shift)/stride
            grid=2*(index+.5)/torch.tensor([geometry.feature_hw[1],geometry.feature_hw[0]])-1
            sar=F.normalize(F.grid_sample(optical,grid[None],align_corners=False,padding_mode='zeros'),dim=1)
        else:
            optical=analytic_field(geometry.feature_hw,stride,offset)
            sar=analytic_field(geometry.feature_hw,stride,offset,shift)
        stages[stage]=dict(optical=field(optical,geometry),sar=field(sar,geometry))
    images=dict(optical=torch.zeros(1,1,256,256),sar=torch.zeros(1,1,256,256),source_support=torch.ones(1,1,256,256,dtype=torch.bool),target_support=torch.ones(1,1,256,256,dtype=torch.bool))
    prepared=PreparedMatching(bank,stages,images,dict(encoding_calls=0,synthetic_analytic_features=True))
    affine=torch.eye(3)[:2].expand(1,4,2,3).clone();affine[0,0,0,2]=28
    pool_valid=torch.tensor([[True,True,False,False]])
    pool=HypothesisBank(affine,pool_valid,torch.tensor([[10,20,-1,-1]]),(dict(fixed_analytic_fixture=True),))
    return prepared,pool


def runtime_fixture(prepared,locator_model,config):
    """Current synthetic caller/model contract, independently of any archive."""
    from torch import nn
    from sdgm.deferred_identity import build_runtime_context
    class EncoderContract(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('source_pixel_xy',prepared.bank.source_xy[0].clone())
            self.register_buffer('fixture_weight',torch.tensor([1.234]))
            self.image_hw=(256,256);self.feature_hw=(32,32);self.temperature=.1
    model=EncoderContract();legacy=LocalEvidenceRefiner(FOUNDATION['refiner']).requires_grad_(False).eval()
    context=build_runtime_context(model,legacy,locator_model,prepared.images,prepared.bank.sample_ids,config,NUMERICS,FOUNDATION)
    return model,legacy,context
