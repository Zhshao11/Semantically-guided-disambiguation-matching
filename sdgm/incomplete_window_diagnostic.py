"""Read-only128 interventions and cached-response probes, never a trained module."""
import numpy as np
import torch

from .locator_stage_intervention import StageIntervention


def freeze_incomplete(first, coarse_xy, coarse_valid):
    """Use actual pre-intervention support, without GT or output-valid gating.

    Every original geometric slot with fewer than81 query samples reverts to
    its coarse coordinate/validity. Complete slots retain the normal result.
    Original diagnostics stay intact; applied and normal deltas are distinct.
    """
    samples = first['diagnostics']['sample_valid']
    if samples.shape[-1] != 81:
        raise ValueError('Locked diagnostic requires the original81-point window')
    if not torch.equal(first['diagnostics']['input_valid'], coarse_valid):
        raise ValueError('Expected all original geometric candidate slots')
    incomplete = coarse_valid & (samples.sum(-1) < 81)
    valid = torch.where(incomplete, coarse_valid, first['refined_valid'])
    xy = torch.where(incomplete[..., None], coarse_xy, first['refined_xy'])
    delta = torch.where(incomplete[..., None], torch.zeros_like(first['delta_xy']), first['delta_xy'])
    return dict(first, refined_xy=xy, delta_xy=delta, refined_valid=valid,
        local_score=torch.where(incomplete, coarse_valid.to(first['local_score'].dtype), first['local_score']),
        diagnostics=dict(first['diagnostics'], incomplete_fallback=incomplete,
            normal_refined_valid=first['refined_valid'], normal_delta_xy=first['delta_xy'],
            intervention='query_count<81;zero128 increment;original geometric valid;noGT'))


class IncompleteWindowIntervention(StageIntervention):
    def __init__(self, locator):
        super().__init__(locator, 'only128')
        self.status = 'DIAGNOSTIC_ONLY_INCOMPLETE128_ZERO;no256 query'
        self.normal128 = None

    def refine_stage(self, source_xy, candidate_xy, candidate_valid, source_features,
                     target_features, feature_geometry, optional_hypothesis_context=None, *, stage):
        normal = super().refine_stage(source_xy, candidate_xy, candidate_valid, source_features,
            target_features, feature_geometry, optional_hypothesis_context, stage=stage)
        if stage != '128':
            return normal
        self.normal128 = normal
        return freeze_incomplete(normal, candidate_xy, candidate_valid)


def cached_readout(score, valid, offset, temperature):
    """Independent float64 stable masked-softmax expectation; no model forward."""
    score = np.asarray(score, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    offset = np.asarray(offset, dtype=np.float64)
    if score.shape != valid.shape or offset.shape != (score.shape[-1], 2):
        raise ValueError('Response/offset shape mismatch')
    if temperature <= 0 or not np.isfinite(score[valid]).all():
        raise ValueError('Finite valid scores and positive temperature required')
    available = valid.any(-1)
    logits = np.where(valid, score / temperature, -np.inf)
    maximum = np.max(logits, axis=-1, keepdims=True)
    maximum = np.where(available[..., None], maximum, 0.)
    probability = np.exp(logits - maximum)
    mass = probability.sum(-1, keepdims=True)
    probability = np.divide(probability, mass, out=np.zeros_like(probability), where=mass > 0)
    return probability @ offset, available


def response_probes(score, valid, offset, temperature):
    """Predeclared mirror masks include center column; no GT-selected occlusion."""
    offset = np.asarray(offset)
    flat, available = cached_readout(np.zeros_like(score), valid, offset, temperature)
    actual, _ = cached_readout(score, valid, offset, temperature)
    keep_left = np.asarray(valid) & (offset[:, 0] <= 0)
    keep_right = np.asarray(valid) & (offset[:, 0] >= 0)
    left, left_ok = cached_readout(score, keep_left, offset, temperature)
    right, right_ok = cached_readout(score, keep_right, offset, temperature)
    return dict(flat_centroid_delta=flat, actual_readout_delta=actual, available=available,
        left_delta=left, right_delta=right, left_available=left_ok, right_available=right_ok,
        complete_window=np.asarray(valid).all(-1))
