"""Read-only diagnostic interventions; NOT trained/deployable new locators."""
import torch

from .local_refinement import offsets


class StageIntervention:
    """Keep candidate/hypothesis identity and downstream unchanged.

    Bypassed stages return zero displacement and INPUT geometric validity. They
    do not query evidence and cannot inherit normal-query rejection masks.
    Actual normal128/256 evidence and masks are recorded in a separate full run.
    """
    def __init__(self,locator,kind,tolerance_px=1e-5):
        if kind not in ('coarse_passthrough','only128','full128_256'):
            raise ValueError('Unknown coordinate intervention')
        self.locator=locator;self.kind=kind;self.config=locator.config
        self.tolerance_px=tolerance_px;self.status='DIAGNOSTIC_ONLY_'+kind

    def eval(self):self.locator.eval();return self

    def refine_stage(self,source_xy,candidate_xy,candidate_valid,source_features,target_features,feature_geometry,optional_hypothesis_context=None,*,stage):
        normal=self.kind=='full128_256' or (self.kind=='only128' and stage=='128')
        if normal:return self.locator.refine_stage(source_xy,candidate_xy,candidate_valid,source_features,target_features,feature_geometry,optional_hypothesis_context,stage=stage)
        if optional_hypothesis_context is not None:raise ValueError('No hypothesis-conditioned query')
        geometry=feature_geometry[1]
        safe=torch.where(candidate_valid[...,None],candidate_xy,0.)
        roundtrip=geometry.to_pixel(geometry.to_index(safe))
        difference=(roundtrip-safe).abs()[candidate_valid]
        maximum=float(difference.max()) if difference.numel() else 0.
        if maximum>self.tolerance_px:raise RuntimeError('Zero-delta geometry roundtrip moved native coordinates')
        window=self.config['stage_'+stage+'_window'];offset=offsets(window['radius_original_px'],window['spacing_original_px']).to(candidate_xy)
        shape=(*candidate_valid.shape,len(offset));zeros=candidate_xy.new_zeros(shape)
        return dict(refined_xy=safe.clone(),delta_xy=torch.zeros_like(safe),
            refined_valid=candidate_valid.clone(),local_score=candidate_valid.to(candidate_xy.dtype),
            diagnostics=dict(query_centers=safe,offset_xy_original_px=offset,clean_cost=zeros,
                probability=zeros.clone(),sample_valid=torch.zeros(shape,dtype=torch.bool,device=candidate_valid.device),
                input_valid=candidate_valid.clone(),active=candidate_valid.clone(),sampled_candidates=0,
                predicted_xy_unmasked=safe.clone(),query_executed=False,roundtrip_max_abs_px=maximum,
                source_geometry=feature_geometry[0].manifest(),target_geometry=feature_geometry[1].manifest(),stage=stage,
                temperature=float(self.config['refinement']['temperature'])))

    def finish(self,first,second,target_features):
        if self.kind=='full128_256':return self.locator.finish(first,second,target_features)
        # Entire256 update, including transferred residual, is disabled. Never
        # call the quality head, gate, or recover a mask from the normal full run.
        valid=second['refined_valid']
        return dict(refined_xy=second['refined_xy'].clone(),delta_xy=torch.zeros_like(second['refined_xy']),
            local_score=valid.to(second['local_score'].dtype),refined_valid=valid.clone(),
            diagnostics=dict(continuous_residual_xy=torch.zeros_like(second['refined_xy']),
                predicted_xy_unmasked=second['refined_xy'].clone(),quality_probability=torch.zeros_like(second['local_score']),
                confidence_status='diagnostic_intervention;neutral valid weights;quality not evaluated or used',query_executed=False))
