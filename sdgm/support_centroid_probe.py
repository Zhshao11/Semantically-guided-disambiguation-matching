"""Fixed-response diagnostic readouts; no learned module or feature query."""
import numpy as np
import torch


def response_statistics(score, probability, valid, offset, temperature, delta):
    """Per-slot statistics on the ORIGINAL cached probabilities, not a new softmax.

    The uniform distribution is a reference for diagnostics only. Cached
    probabilities are neither renormalized nor sharpened. Empty support gets
    an availability flag; its undefined scalar statistics remain NaN.
    """
    score = np.asarray(score)
    p = np.asarray(probability, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    offset = np.asarray(offset, dtype=np.float64)
    delta = np.asarray(delta)
    if score.dtype != np.float32 or delta.dtype != np.float32:
        raise ValueError('Original float32 response and delta required')
    if score.shape != p.shape or score.shape != valid.shape or score.shape[-1] != 81:
        raise ValueError('Locked original81-point response shape required')
    if offset.shape != (81, 2) or delta.shape != (*score.shape[:-1], 2):
        raise ValueError('Offset/delta shape mismatch')
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Finite positive original temperature required')
    if not np.isfinite(score[valid]).all() or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('Invalid cached response')
    if (p[~valid] != 0).any():
        raise ValueError('Cached probability outside valid support')
    m = valid.sum(-1)
    available = m > 0
    c = np.divide((valid[..., None] * offset).sum(-2), m[..., None],
        out=np.zeros((*m.shape, 2), dtype=np.float64), where=available[..., None])
    uniform = np.divide(valid, m[..., None], out=np.zeros_like(p), where=available[..., None])
    reconstructed_delta = (p[..., None] * offset).sum(-2)
    response_deviation = ((p - uniform)[..., None] * offset).sum(-2)
    residual = delta - c.astype(np.float32)  # Native float32 arithmetic, same original delta.
    if not np.isfinite(delta).all():
        raise ValueError('Nonfinite original delta')
    safe_p = np.where(p > 0, p, 1.)
    entropy = -(p * np.log(safe_p)).sum(-1)
    log_m = np.log(np.maximum(m, 1))
    kl = (p * (np.log(safe_p) + log_m[..., None])).sum(-1)
    raw_span = np.where(valid, score, -np.inf).max(-1).astype(np.float64) - np.where(valid, score, np.inf).min(-1).astype(np.float64)
    # This is the actual float32 operation feeding the unchanged softmax.
    logits = score / np.float32(temperature)
    logit_span = np.where(valid, logits, -np.inf).max(-1).astype(np.float64) - np.where(valid, logits, np.inf).min(-1).astype(np.float64)
    scalar = dict(probability_mass=p.sum(-1), probability_mass_error=p.sum(-1)-available,
        total_variation_uniform=.5*np.abs(p-uniform).sum(-1),
        l2_probability_uniform=np.linalg.norm(p-uniform, axis=-1), kl_probability_uniform=kl,
        entropy_nats=entropy, raw_correlation_span=raw_span, actual_logit_span=logit_span,
        max_probability=p.max(-1), delta_minus_centroid_norm_px=np.linalg.norm(residual.astype(float), axis=-1),
        delta_reconstruction_error_px=np.linalg.norm(reconstructed_delta-delta, axis=-1),
        decomposition_error_px=np.linalg.norm(c+response_deviation-reconstructed_delta, axis=-1))
    scalar = {k: np.where(available, v, np.nan) for k, v in scalar.items()}
    return dict(valid_sample_count=m, response_available=available, centroid_delta64=c,
        centroid_delta32=c.astype(np.float32), response_deviation64=response_deviation,
        corrected_delta32=residual, **scalar)


def probe_coordinates(cache, stats):
    """Complete outputs are copied bitwise; only incomplete increments change.

    Validity is common and fixed, including possible out-of-support probe
    coordinates. Never clip or validate the corrected position against a new
    feature query. Convex-hull/image-domain violations are diagnostic only.
    """
    geometric = cache['candidate_valid'] & cache['source_valid'][:, None]
    normal_valid = cache['normal_valid128']
    if not np.array_equal(normal_valid, cache['fallback_valid128']):
        raise ValueError('Previous original/zero validity differs: not a readout-only comparison')
    inc = geometric & (stats['valid_sample_count'] < 81)
    if not np.array_equal(stats['valid_sample_count'], cache['response128_valid_sample_count']):
        raise ValueError('Cached support count changed')
    if not np.array_equal(cache['incomplete128'] & geometric, inc):
        raise ValueError('Original incomplete group changed')
    xy = cache['normal_xy128'].copy()
    xy[inc] = cache['candidate_xy_coarse'][inc] + stats['corrected_delta32'][inc]
    applied = cache['normal_delta128'].copy()
    applied[inc] = stats['corrected_delta32'][inc]
    return dict(corrected_xy128=xy, corrected_valid128=normal_valid.copy(),
        corrected_applied_delta128=applied, incomplete128=inc)


def outside_support_hull(vectors, support, offset, epsilon=1e-6):
    """Diagnostic convex-hull membership with shared-mask grouping (no clipping)."""
    import cv2
    vectors = np.asarray(vectors, dtype=np.float64)
    support = np.asarray(support, dtype=bool)
    offset = np.asarray(offset, dtype=np.float64)
    shape = support.shape[:-1]
    masks = support.reshape(-1, support.shape[-1]); points = vectors.reshape(-1, 2)
    _, first, group = np.unique(np.packbits(masks, axis=-1), axis=0,
                                return_index=True, return_inverse=True)
    outside = np.zeros(len(masks), dtype=bool)
    for g, sample in enumerate(first):
        selected = group == g; v = points[selected]
        hull = cv2.convexHull(offset[masks[sample]].astype(np.float32)).reshape(-1, 2) if masks[sample].any() else np.empty((0, 2))
        if not len(hull):
            outside[selected] = True
        elif len(hull) == 1:
            outside[selected] = np.linalg.norm(v-hull[0], axis=-1) > epsilon
        elif len(hull) == 2:
            a,b = hull; line = b-a; length = np.linalg.norm(line)
            distance = np.abs(line[0]*(v[:,1]-a[1])-line[1]*(v[:,0]-a[0])) / length
            t = ((v-a)*line).sum(-1) / (length*length)
            outside[selected] = (distance > epsilon) | (t < -epsilon) | (t > 1+epsilon)
        else:
            edge = np.roll(hull, -1, axis=0)-hull
            cross = edge[:,0]*(v[:,None,1]-hull[:,1])-edge[:,1]*(v[:,None,0]-hull[:,0])
            area = (hull[:,0]*np.roll(hull[:,1],-1)-hull[:,1]*np.roll(hull[:,0],-1)).sum()
            signed = cross if area > 0 else -cross
            outside[selected] = (signed < -epsilon*np.linalg.norm(edge,axis=-1)).any(-1)
    return outside.reshape(shape)


class Cached128Readout:
    """Plain readout adapter for the unchanged backend, with zero local queries."""
    def __init__(self, cache, coordinates, config, kind):
        if kind not in ['original', 'zero', 'decentered']:
            raise ValueError('Unknown fixed-response readout')
        self.cache = cache; self.coordinates = coordinates; self.config = config; self.kind = kind
        self.status = 'FIXED_RESPONSE_MECHANISM_PROBE_' + kind

    def refine_stage(self, source_xy, candidate_xy, candidate_valid, source_features,
                     target_features, feature_geometry, optional_hypothesis_context=None, *, stage):
        if optional_hypothesis_context is not None:
            raise ValueError('No hypothesis input to readout')
        tensor = lambda a: torch.as_tensor(a, device=candidate_xy.device)
        if stage == '128':
            if not torch.equal(source_xy, tensor(self.cache['source_xy'])[None]):
                raise ValueError('Fixed source identity changed')
            if not torch.equal(candidate_xy, tensor(self.cache['candidate_xy_coarse'])[None]):
                raise ValueError('Fixed coarse coordinates changed')
            geometric = self.cache['candidate_valid'] & self.cache['source_valid'][:, None]
            if not torch.equal(candidate_valid, tensor(geometric)[None]):
                raise ValueError('Fixed candidate validity changed')
            if self.kind == 'original':
                xy, delta = self.cache['normal_xy128'], self.cache['normal_delta128']
            elif self.kind == 'zero':
                xy, delta = self.cache['fallback_xy128'], self.cache['fallback_applied_delta128']
            else:
                xy, delta = self.coordinates['corrected_xy128'], self.coordinates['corrected_applied_delta128']
            valid = tensor(self.cache['normal_valid128'])[None]
            diagnostics = dict(input_valid=candidate_valid, query_centers=candidate_xy,
                clean_cost=tensor(self.cache['normal_score128'])[None],
                probability=tensor(self.cache['normal_probability128'])[None],
                sample_valid=tensor(self.cache['normal_sample_valid128'])[None],
                offset_xy_original_px=tensor(self.cache['offset_xy']),
                sampled_candidates=0, query_executed=False, query_origin='immutable_response_cache',
                temperature=float(self.cache['temperature']), predicted_xy_unmasked=tensor(xy)[None])
            return dict(refined_xy=tensor(xy)[None], delta_xy=tensor(delta)[None],
                refined_valid=valid, local_score=valid.to(candidate_xy.dtype), diagnostics=diagnostics)
        if stage != '256':
            raise ValueError('Unknown stage')
        return dict(refined_xy=candidate_xy.clone(), delta_xy=torch.zeros_like(candidate_xy),
            refined_valid=candidate_valid.clone(), local_score=candidate_valid.to(candidate_xy.dtype),
            diagnostics=dict(input_valid=candidate_valid, sampled_candidates=0, query_executed=False,
                query_origin='identity_connector_no256', predicted_xy_unmasked=candidate_xy.clone()))

    def finish(self, first, second, target_features):
        return dict(second, diagnostics=dict(second['diagnostics'],
            quality_probability=torch.zeros_like(second['local_score']),
            confidence_status='unchanged neutral fit weights;no quality or residual evaluation'))
