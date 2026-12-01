"""Trainable shared candidate locator, isolated from the frozen review baseline.

A: new 256 projections only. B: same projections plus the transferred residual
head. 128 projection and local-quality head remain frozen in both modes.
Quality is diagnostic ONLY: pipeline compatibility returns neutral fit weights,
so it neither filters nor ranks/weights correspondences in the new comparison.
"""
import copy

import torch
from torch.nn import functional as F

from .coarse import sample_support
from .deferred_refinement import SharedTwoScaleLocator, native_feature_mask, sample_feature
from .local_refinement import masked_probabilities, offsets

MODES = ('projection256_only', 'projection256_and_residual')


class AdaptableSharedLocator(SharedTwoScaleLocator):
    def __init__(self, legacy_locator, config, mode):
        if mode not in MODES:
            raise ValueError('Unsupported adaptation mode: '+str(mode))
        super().__init__(legacy_locator, config)
        self.adaptation_mode = mode
        self.config['locator_adaptation'] = dict(mode=mode, version=1,
            quality_policy='diagnostic_only_neutral_fit_weight', train_128=False)
        self.requires_grad_(False)
        self.projection256.requires_grad_(True)
        self.residual.requires_grad_(mode == MODES[1])
        self.status = ('ADAPTATION_INITIALIZED_NOT_TRAINED; '+mode+
            '; frozen128 and diagnostic-only frozen local quality; no hypothesis input')
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        # Copied modules cannot acquire running-statistic changes when training
        # an adapter. Current heads have none, but make the contract explicit.
        self.projection128.eval()
        self.quality.eval()
        if getattr(self, 'adaptation_mode', MODES[0]) == MODES[0]:
            self.residual.eval()
        return self

    def parameter_contract(self):
        return dict(mode=self.adaptation_mode,
            trainable_names=[n for n,p in self.named_parameters() if p.requires_grad],
            frozen_names=[n for n,p in self.named_parameters() if not p.requires_grad],
            trainable_count=sum(p.numel() for p in self.parameters() if p.requires_grad),
            quality_policy='diagnostic_only_neutral_fit_weight',
            stage128='frozen estimator; loss/coordinates monitored, not optimized in A or B')

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def project_inputs(self, F_o128, F_s128, F_o256, F_s256,
                       feature_geometry, source_context):
        allowed = {'source_support','target_support','source_valid'}
        if set(source_context) != allowed:
            raise ValueError('source_context must contain only native masks and source_valid; no GT/hypotheses')
        if set(feature_geometry) != {'128','256'}:
            raise ValueError('Both actual feature geometries are required')
        result = {}
        for stage,heads,raw,channels in [
                ('128',self.projection128,(F_o128,F_s128),32),
                ('256',self.projection256,(F_o256,F_s256),16)]:
            result[stage] = {}
            if set(feature_geometry[stage]) != {'optical','sar'}:
                raise ValueError('Each stage needs optical/sar feature geometry')
            for side,value in zip(['optical','sar'],raw):
                geometry = feature_geometry[stage][side]
                if geometry.image_hw != (256,256):
                    raise ValueError('Complete adapter contract is native256')
                stride = 2 if stage == '128' else 1
                if (geometry.feature_hw != (256//stride,256//stride) or
                    tuple(geometry.stride_xy) != (stride,stride) or
                    tuple(geometry.offset_xy) != ((stride-1)/2,(stride-1)/2)):
                    raise ValueError('Actual128/256 geometry required; no resized feature substitute')
                support = source_context['source_support' if side=='optical' else 'target_support']
                if value.ndim != 4 or value.shape[1:] != (channels,*geometry.feature_hw):
                    raise ValueError('Actual raw feature channel/size mismatch at '+stage+'.'+side)
                if support.shape != (len(value),1,*geometry.image_hw) or support.dtype != torch.bool:
                    raise ValueError('Boolean native support required')
                if not torch.isfinite(value).all():
                    raise ValueError('Nonfinite frozen encoder features')
                feature = F.normalize(heads[side](value.detach()),dim=1,eps=1e-6)
                result[stage][side] = dict(feature=feature,geometry=geometry,
                    valid=native_feature_mask(support,geometry),native_support=support)
        return result

    def refine_stage(self, source_xy, candidate_xy, candidate_valid,
                     source_features, target_features, feature_geometry,
                     optional_hypothesis_context=None, *, stage):
        """Same local evidence/soft-offset math, with autograd-safe masks.

        Boolean tensors used by differentiable where/softmax are never modified
        in place after use. Compact each candidate once, irrespective of H.
        """
        if optional_hypothesis_context is not None:
            raise NotImplementedError('Hypothesis-conditioned localization is unsupported')
        if stage not in ('128','256'):
            raise ValueError('Unknown local scale')
        window = self.config['stage_'+stage+'_window']
        offset = offsets(window['radius_original_px'],window['spacing_original_px']).to(candidate_xy)
        b,n,k = candidate_valid.shape
        xy = torch.zeros_like(candidate_xy);delta = torch.zeros_like(xy)
        proposed_xy = torch.zeros_like(xy)
        local_score = candidate_xy.new_zeros((b,n,k));valid = torch.zeros_like(candidate_valid)
        costs = candidate_xy.new_zeros((b,n,k,len(offset)))
        probability = torch.zeros_like(costs);samples_valid = candidate_valid.new_zeros(costs.shape)
        centers = torch.where(candidate_valid[...,None],candidate_xy,torch.zeros_like(candidate_xy))
        sampled = 0
        sg,tg = feature_geometry
        for batch in range(b):
            active = torch.nonzero(candidate_valid[batch],as_tuple=False)
            for begin in range(0,len(active),self.config['refinement']['chunk_candidates']):
                indices = active[begin:begin+self.config['refinement']['chunk_candidates']]
                i,j = indices[:,0],indices[:,1]
                src = source_xy[batch,i][None];center = centers[batch,i,j][None]
                positions = center[:,:,None]+offset
                q,qvalid = sample_feature(source_features['feature'][batch:batch+1],src,sg,source_features['valid'][batch:batch+1])
                target,tvalid = sample_feature(target_features['feature'][batch:batch+1],positions,tg,target_features['valid'][batch:batch+1])
                score = (F.normalize(q,dim=-1)[:,:,None]*F.normalize(target,dim=-1)).sum(-1)
                native_target = sample_support(target_features['native_support'][batch:batch+1],positions.flatten(1,2),tg.image_hw).reshape(tvalid.shape)
                native_source = sample_support(source_features['native_support'][batch:batch+1],src,sg.image_hw)
                allowed = tvalid & qvalid[:,:,None] & native_target & native_source[:,:,None]
                prob,query_ok = masked_probabilities(score/self.config['refinement']['temperature'],allowed)
                shift = (prob[...,None]*offset).sum(-2)
                predicted = center+shift
                _,support = sample_feature(target_features['feature'][batch:batch+1],predicted,tg,target_features['valid'][batch:batch+1])
                ok = query_ok & support & sample_support(target_features['native_support'][batch:batch+1],predicted,tg.image_hw)
                proposed_xy[batch,i,j] = predicted[0]
                xy[batch,i,j] = torch.where(ok[...,None],predicted,0.)[0]
                delta[batch,i,j] = torch.where(ok[...,None],shift,0.)[0]
                valid[batch,i,j] = ok[0]
                costs[batch,i,j] = torch.where(allowed,score,0.)[0]
                probability[batch,i,j] = prob[0];samples_valid[batch,i,j] = allowed[0]
                local_score[batch,i,j] = torch.where(ok,prob.amax(-1),0.)[0]
                sampled += len(indices)
        return dict(refined_xy=xy,delta_xy=delta,local_score=local_score,refined_valid=valid,
            diagnostics=dict(query_centers=centers,offset_xy_original_px=offset,
                clean_cost=costs,probability=probability,sample_valid=samples_valid,
                input_valid=candidate_valid,predicted_xy_unmasked=proposed_xy,active=valid,sampled_candidates=sampled,
                source_geometry=sg.manifest(),target_geometry=tg.manifest(),stage=stage,
                temperature=float(self.config['refinement']['temperature'])))

    def finish(self, first, second, target_features):
        a,b = first['diagnostics'],second['diagnostics']
        prevalid = first['refined_valid'] & second['refined_valid']
        residual = torch.zeros_like(second['refined_xy'])
        quality = torch.zeros_like(second['local_score'])
        for batch in range(len(prevalid)):
            ids = torch.nonzero(prevalid[batch],as_tuple=False)
            if len(ids):
                i,j = ids[:,0],ids[:,1]
                residual[batch,i,j] = torch.tanh(self.residual(b['clean_cost'][batch,i,j]))*self.config['refinement']['continuous_residual_bound_px']
                # Frozen diagnostic only. No gate, ranking, fit weight or loss
                # uses this value in this round's adapter protocol.
                with torch.no_grad():
                    summary = torch.stack([a['probability'][batch,i,j].amax(-1),b['probability'][batch,i,j].amax(-1),a['sample_valid'][batch,i,j].float().mean(-1),b['sample_valid'][batch,i,j].float().mean(-1)],-1)
                    quality[batch,i,j] = torch.sigmoid(self.quality(torch.cat([a['clean_cost'][batch,i,j],b['clean_cost'][batch,i,j],summary],-1)).squeeze(-1))
        # Keep the unmasked prediction for reachable-coordinate supervision.
        # Inference still masks by prevalid/support below. A prediction that
        # leaves support must not turn its training target into constant zero.
        proposed = second['diagnostics']['predicted_xy_unmasked']+residual
        support = torch.zeros_like(prevalid)
        for batch in range(len(prevalid)):
            ids = torch.nonzero(prevalid[batch],as_tuple=False)
            if len(ids):
                i,j = ids[:,0],ids[:,1];points = proposed[batch,i,j][None]
                _,feature_ok = sample_feature(target_features['feature'][batch:batch+1],points,target_features['geometry'],target_features['valid'][batch:batch+1])
                support[batch,i,j] = (feature_ok & sample_support(target_features['native_support'][batch:batch+1],points,target_features['geometry'].image_hw))[0]
        valid = prevalid & support
        return dict(refined_xy=torch.where(valid[...,None],proposed,0.),
            delta_xy=torch.where(valid[...,None],second['delta_xy']+residual,0.),
            local_score=valid.to(second['local_score'].dtype),refined_valid=valid,
            diagnostics=dict(continuous_residual_xy=residual,predicted_xy_unmasked=proposed,quality_probability=quality,
                confidence_status='diagnostic_only; local_score=1 for valid candidates,0 otherwise; no quality gating/weighting/ranking'))

    def forward(self, F_o128, F_s128, F_o256, F_s256, source_xy,
                candidate_xy, candidate_valid, feature_geometry, source_context):
        if candidate_valid.ndim != 3:
            raise ValueError('Expected [B,N,K] validity, without H')
        b,n,k = candidate_valid.shape
        if not 1<=b<=4 or n>256 or k!=4:
            raise ValueError('Fixed review boundary B<=4,N<=256,K=4')
        if source_xy.shape!=(b,n,2) or candidate_xy.shape!=(b,n,k,2):
            raise ValueError('Source/candidate shape mismatch')
        if candidate_valid.dtype != torch.bool:
            raise ValueError('Boolean candidate validity required')
        source_valid = source_context.get('source_valid')
        if source_valid is None or source_valid.shape!=(b,n) or source_valid.dtype!=torch.bool:
            raise ValueError('Boolean source_valid[B,N] required')
        if not torch.isfinite(source_xy[source_valid]).all() or not torch.isfinite(candidate_xy[candidate_valid & source_valid[...,None]]).all():
            raise ValueError('Nonfinite valid coordinates')
        features = self.project_inputs(F_o128,F_s128,F_o256,F_s256,feature_geometry,source_context)
        if any(len(side['feature'])!=b for stage in features.values() for side in stage.values()):
            raise ValueError('Feature batch mismatch')
        active = candidate_valid & source_valid[...,None]
        first = self.refine_stage(source_xy,candidate_xy,active,features['128']['optical'],features['128']['sar'],
            (feature_geometry['128']['optical'],feature_geometry['128']['sar']),stage='128')
        second = self.refine_stage(source_xy,first['refined_xy'],first['refined_valid'],features['256']['optical'],features['256']['sar'],
            (feature_geometry['256']['optical'],feature_geometry['256']['sar']),stage='256')
        final = self.finish(first,second,features['256']['sar'])
        return dict(delta128=first['delta_xy'],xy128=first['refined_xy'],
            delta256=final['delta_xy'],refined_xy=final['refined_xy'],refined_valid=final['refined_valid'],
            local_quality=final['diagnostics']['quality_probability'],quality_policy='diagnostic_only',
            local_evidence={'128':first['diagnostics'],'256':second['diagnostics']},
            stage128=first,stage256=second,final=final,stage_features=features)


def paired_locators(legacy_locator,config):
    """Independent A/B storage with exactly equal initial state_dict values."""
    a = AdaptableSharedLocator(legacy_locator,config,MODES[0])
    b = AdaptableSharedLocator(legacy_locator,config,MODES[1])
    b.load_state_dict(copy.deepcopy(a.state_dict()),strict=True)
    return dict(zip(MODES,[a,b]))
