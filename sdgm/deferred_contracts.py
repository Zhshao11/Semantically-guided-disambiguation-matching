"""Immutable candidate/hypothesis identity and explicit feature pixel geometry."""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class FeatureGeometry:
    image_hw: tuple
    feature_hw: tuple
    stride_xy: tuple
    offset_xy: tuple

    def __post_init__(self):
        if any(len(v)!=2 for v in [self.image_hw,self.feature_hw,self.stride_xy,self.offset_xy]):
            raise ValueError('Geometry entries require two dimensions')
        if any(not math.isfinite(v) for v in self.image_hw+self.feature_hw+self.stride_xy+self.offset_xy):
            raise ValueError('Nonfinite feature geometry')
        if any(type(v) is not int for v in self.image_hw+self.feature_hw):
            raise ValueError('Image/feature sizes must be integers')
        if any(v<=0 for v in self.image_hw+self.feature_hw+self.stride_xy):
            raise ValueError('Positive image/feature dimensions and stride required')

    def to_index(self,xy):
        return (xy-xy.new_tensor(self.offset_xy))/xy.new_tensor(self.stride_xy)

    def to_pixel(self,index):
        return index*index.new_tensor(self.stride_xy)+index.new_tensor(self.offset_xy)

    def to_normalized(self,xy):
        index=self.to_index(xy)
        return 2*(index+.5)/index.new_tensor([self.feature_hw[1],self.feature_hw[0]])-1

    def manifest(self):
        return dict(image_hw=list(self.image_hw),feature_hw=list(self.feature_hw),stride_xy=list(self.stride_xy),offset_xy=list(self.offset_xy))


@dataclass(frozen=True)
class CandidateBank:
    source_xy: torch.Tensor
    source_valid: torch.Tensor
    candidate_xy_coarse: torch.Tensor
    candidate_score: torch.Tensor
    candidate_valid: torch.Tensor
    candidate_id: torch.Tensor
    source_image_hw: tuple
    target_image_hw: tuple
    coverage_cells: torch.Tensor
    sample_ids: tuple

    def validate(self):
        b,n,k=self.candidate_valid.shape
        if k!=4 or self.source_xy.shape!=(b,n,2) or self.candidate_xy_coarse.shape!=(b,n,k,2):
            raise ValueError('Require B,N,4 pixel candidates')
        if self.source_valid.shape!=(b,n) or self.candidate_id.shape!=(b,n,k) or self.candidate_score.shape!=(b,n,k):
            raise ValueError('Candidate bank shape mismatch')
        if self.source_valid.dtype!=torch.bool or self.candidate_valid.dtype!=torch.bool or self.candidate_id.dtype!=torch.long:
            raise ValueError('Boolean masks and long stable IDs required')
        if not 1<=b<=4 or n>256 or len(self.sample_ids)!=b:
            raise ValueError('Explicit review resource/sample identity bounds exceeded')
        valid=self.effective_valid
        for value,mask in [(self.source_xy,self.source_valid),(self.candidate_xy_coarse,valid)]:
            if not torch.isfinite(value[mask]).all():raise ValueError('Nonfinite declared-valid coordinate')
        if not torch.isfinite(self.candidate_score[valid]).all():raise ValueError('Nonfinite valid structural score')
        if (self.candidate_id[valid]<0).any():raise ValueError('Valid candidate ID must be nonnegative')
        for i in range(b):
            for j in range(n):
                ids=self.candidate_id[i,j,valid[i,j]]
                if ids.unique().numel()!=ids.numel():raise ValueError('Duplicate stable candidate ID within one query')
        for xy,mask,hw in [(self.source_xy,self.source_valid,self.source_image_hw),(self.candidate_xy_coarse,valid,self.target_image_hw)]:
            extent=xy.new_tensor([hw[1]-1,hw[0]-1])
            inside=(xy>=0).all(-1)&(xy<=extent).all(-1)
            if (mask&~inside).any():raise ValueError('Declared-valid coordinate outside native extent')
        if self.coverage_cells.shape[0]!=b or self.coverage_cells.dtype!=torch.bool:raise ValueError('Invalid coverage domain')
        return self

    @property
    def effective_valid(self):return self.candidate_valid & self.source_valid[...,None]


@dataclass(frozen=True)
class HypothesisBank:
    hypothesis_affine_coarse: torch.Tensor
    hypothesis_valid: torch.Tensor
    hypothesis_id: torch.Tensor
    diagnostics: tuple

    def validate(self,batch):
        if self.hypothesis_affine_coarse.shape!=(batch,4,2,3) or self.hypothesis_valid.shape!=(batch,4) or self.hypothesis_id.shape!=(batch,4):
            raise ValueError('Hypothesis pool must have H=4 slots,independent of K')
        if self.hypothesis_valid.dtype!=torch.bool or self.hypothesis_id.dtype!=torch.long:raise ValueError('Invalid hypothesis masks/IDs')
        if not torch.isfinite(self.hypothesis_affine_coarse[self.hypothesis_valid]).all():raise ValueError('Nonfinite valid affine')
        for b in range(batch):
            ids=self.hypothesis_id[b,self.hypothesis_valid[b]]
            if (ids<0).any() or ids.unique().numel()!=ids.numel():raise ValueError('Valid hypothesis IDs must be unique')
        return self
