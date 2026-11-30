"""Detached, sample-identity seeded affine search; K candidates is not H hypotheses.

All public coordinates and distances are original pixel centers / pixels.
Normalized coordinates are used only for numerical tests and the three-point
solve. No GT, global RNG, cross-sample operation or differentiable solve.
"""
import hashlib
import json

import numpy as np
import torch


STAT_NAMES = (
    'support_fraction', 'source_coverage', 'target_coverage', 'balanced_support',
    'bounded_mean_residual', 'bounded_median_residual', 'soft_support',
    'available_source_fraction',
)


def stable_seed(global_seed, sample_id, context):
    payload = json.dumps([int(global_seed), str(sample_id), context],
                         sort_keys=True, separators=(',', ':'), allow_nan=False)
    return int.from_bytes(hashlib.sha256(payload.encode('utf8')).digest()[:8], 'little')


def image_sizes(hw, batch):
    a = np.asarray(hw, dtype=np.float64)
    if a.shape == (2,):
        a = np.broadcast_to(a, (batch, 2)).copy()
    if a.shape != (batch, 2) or not np.isfinite(a).all() or (a < 2).any():
        raise ValueError('Image sizes must be finite (H,W) or Bx2, at least2')
    return a


def normalization_matrix(hw):
    h, w = hw
    return np.array([[2/w, 0, 1/w-1], [0, 2/h, 1/h-1], [0, 0, 1.]])


def project(affine, xy):
    return xy @ affine[:, :2].T + affine[:, 2]


def anchors(hw, grid=(3, 3)):
    y, x = np.meshgrid(np.linspace(0, hw[0]-1, grid[0]),
                       np.linspace(0, hw[1]-1, grid[1]), indexing='ij')
    return np.stack([x, y], -1).reshape(-1, 2)


def projection_distance(first, second, source_hw, grid=(3, 3)):
    delta = project(first, anchors(source_hw, grid)) - project(second, anchors(source_hw, grid))
    return float(np.sqrt(np.square(delta).sum(-1).mean()))


def solve_three(source, target, source_hw, target_hw, config):
    """Independent six-parameter normalized solve -> source pixel to target pixel."""
    p = np.asarray(source, dtype=np.float64)
    q = np.asarray(target, dtype=np.float64)
    if p.shape != (3, 2) or q.shape != (3, 2) or not np.isfinite(p).all() or not np.isfinite(q).all():
        return None, 'nonfinite_or_wrong_shape'
    ns, nt = normalization_matrix(source_hw), normalization_matrix(target_hw)
    pn, qn = project(ns[:2], p), project(nt[:2], q)
    for name, points in [('source', pn), ('target', qn)]:
        distance = np.linalg.norm(points[:, None] - points[None], axis=-1)
        if distance[np.triu_indices(3, 1)].min() <= config['min_pair_distance_normalized']:
            return None, name+'_duplicate'
        u, v = points[1]-points[0], points[2]-points[0]
        area = abs(u[0]*v[1]-u[1]*v[0])/2
        if area < config['min_triangle_area_normalized']:
            return None, name+'_near_collinear'
        design = np.column_stack([points, np.ones(3)])
        singular = np.linalg.svd(design, compute_uv=False)
        if singular[-1] <= singular[0]*config['rank_relative_tolerance'] or singular[0]/singular[-1] > config['max_condition']:
            return None, name+'_rank_or_condition'
    try:
        coefficients = np.linalg.solve(np.column_stack([pn, np.ones(3)]), qn)
        normalized = np.eye(3)
        normalized[:2] = coefficients.T
        singular = np.linalg.svd(normalized[:2, :2], compute_uv=False)
        if singular[-1] < config['min_linear_singular_normalized'] or singular[0]/singular[-1] > config['max_condition']:
            return None, 'singular_linear'
        pixel = np.linalg.inv(nt) @ normalized @ ns
    except np.linalg.LinAlgError:
        return None, 'solve_failed'
    if not np.isfinite(pixel).all():
        return None, 'nonfinite_affine'
    return pixel[:2], 'ok'


def cell_ids(xy, hw, grid):
    scale = np.array([grid[1]/hw[1], grid[0]/hw[0]])
    cell = np.floor((xy+.5)*scale).astype(np.int64)
    cell = np.clip(cell, [0, 0], [grid[1]-1, grid[0]-1])
    return cell[..., 1]*grid[1]+cell[..., 0]


def support_statistics(affine, source, candidates, source_valid, candidate_valid,
                       source_hw, target_hw, config):
    """One source vote, independent of how many of its candidates agree.

    Coverage denominator: cells occupied by currently available sources /
    all valid target candidates. Balanced support averages per-cell capped
    support counts / cap, over those two sets of available cells, then halves.
    Each supported source contributes at its nearest valid target candidate.
    """
    available = source_valid & candidate_valid.any(-1)
    valid = candidate_valid & available[:, None]
    residual = np.linalg.norm(candidates-project(affine, source)[:, None], axis=-1)
    residual = np.where(valid, residual, np.inf)
    nearest_slot = residual.argmin(-1) if len(source) else np.empty(0, dtype=int)
    nearest = residual.min(-1) if len(source) else np.empty(0)
    supported = available & (nearest <= config['support_radius_px'])
    src_cells = cell_ids(source, source_hw, config['coverage_grid'])
    dst_cells = cell_ids(candidates, target_hw, config['coverage_grid'])
    src_available = np.unique(src_cells[available])
    dst_available = np.unique(dst_cells[valid])
    supported_target = dst_cells[np.arange(len(source)), nearest_slot][supported]
    cap = config['cell_support_cap']
    def coverage(all_cells, chosen):
        counts = np.array([(chosen == c).sum() for c in all_cells])
        return (float((counts > 0).mean()), float(np.minimum(counts, cap).mean()/cap)) if len(counts) else (0., 0.)
    sc, sb = coverage(src_available, src_cells[supported])
    tc, tb = coverage(dst_available, supported_target)
    distances = nearest[supported]
    count = int(supported.sum())
    radius = config['support_radius_px']
    mean = float(distances.mean()) if count else 0.
    median = float(np.median(distances)) if count else 0.
    stats = np.array([count/max(int(available.sum()), 1), sc, tc, (sb+tb)/2,
                      np.tanh(mean/radius), np.tanh(median/radius),
                      float(np.exp(-.5*(nearest[available]/radius)**2).mean()) if available.any() else 0.,
                      float(available.mean()) if len(available) else 0.])
    return dict(count=count, mean_residual=mean, median_residual=median,
                balanced=(sb+tb)/2, source_coverage=sc, target_coverage=tc,
                supported=supported, nearest_residual=nearest, stats=stats)


def rank_key(stats, order=0):
    return (-stats['balanced'], -stats['count'], stats['median_residual'], order)


def _cpu(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


class AffineHypothesisPool:
    def __init__(self, config):
        self.config = dict(config)
        c = self.config
        if c['max_hypotheses'] != 4 or not 1 <= c['max_attempts'] <= 256:
            raise ValueError('v1 requires Hmax4 and bounded1..256 attempts')
        if not 0 < c['uniform_exploration'] <= 1 or c['min_unique_support'] < 4:
            raise ValueError('Invalid exploration/support configuration')
        for key in ['support_radius_px', 'cell_support_cap', 'dedup_radius_px',
                    'min_pair_distance_normalized', 'min_triangle_area_normalized',
                    'rank_relative_tolerance', 'max_condition', 'min_linear_singular_normalized']:
            if not np.isfinite(c[key]) or c[key] <= 0:
                raise ValueError('Nonpositive numerical setting: '+key)
        if any(v < 1 for v in c['coverage_grid']+c['dedup_grid']):
            raise ValueError('Invalid spatial statistics grids')

    @torch.no_grad()
    def __call__(self, source_xy, candidate_xy, initial_logits, source_valid,
                 candidate_valid, source_image_hw, target_image_hw, sample_ids,
                 sampling_context, replay=None):
        c = self.config
        output_numpy_dtype = _cpu(source_xy).dtype
        source = _cpu(source_xy).astype(np.float64)
        target = _cpu(candidate_xy).astype(np.float64)
        sv = _cpu(source_valid).astype(bool)
        cv = _cpu(candidate_valid).astype(bool) & sv[..., None]
        logits = _cpu(initial_logits).astype(np.float64)
        b, n, k = cv.shape
        if k != 4 or source.shape != (b, n, 2) or target.shape != (b, n, 4, 2) or logits.shape != (b, n, 5):
            raise ValueError('Expected B,N,4 candidates and initial5 logits')
        if b > c['max_batch'] or n > c['max_sources'] or len(sample_ids) != b:
            raise ValueError('Pool resource limit/sample identity mismatch')
        sh, th = image_sizes(_cpu(source_image_hw), b), image_sizes(_cpu(target_image_hw), b)
        # Ignore arbitrary placeholders outside the declared valid sets.
        source = np.where(sv[..., None], source, 0.)
        target = np.where(cv[..., None], target, 0.)
        if not np.isfinite(source).all() or not np.isfinite(target).all():
            raise ValueError('Nonfinite valid coordinates')
        hmax, attempts = c['max_hypotheses'], c['max_attempts']
        affine = np.zeros((b, hmax, 2, 3)); affine[:, :, 0, 0] = 1; affine[:, :, 1, 1] = 1
        valid = np.zeros((b, hmax), bool); statistics = np.zeros((b, hmax, len(STAT_NAMES)))
        counts = np.zeros((b, hmax), np.int64)
        samples = np.full((b, attempts, 3), -1, np.int64); slots = samples.copy()
        diagnostics = []
        if replay is not None:
            ra, rv = _cpu(replay['affine']), _cpu(replay['valid']).astype(bool)
            if ra.shape != affine.shape or rv.shape != valid.shape:
                raise ValueError('Replay requires exact B,Hmax,2,3 and B,Hmax shapes')
        if isinstance(sampling_context, list) and len(sampling_context) != b:
            raise ValueError('Per-sample contexts must have lengthB')
        for batch in range(b):
            context = sampling_context[batch] if isinstance(sampling_context, list) else sampling_context
            if isinstance(sampling_context, list) and len(sampling_context) != b:
                raise ValueError('Per-sample contexts must have lengthB')
            seed = stable_seed(c['global_seed'], sample_ids[batch], context)
            rng = np.random.default_rng(seed)
            eligible = np.flatnonzero(cv[batch].any(-1))
            info = dict(seed=seed, attempts=0, numerical_proposals=0, supported_proposals=0,
                        rejected={}, replay=replay is not None, eligible_sources=len(eligible))
            def reject(reason):
                info['rejected'][reason] = info['rejected'].get(reason, 0)+1
            proposals = []
            if replay is not None:
                for h in np.flatnonzero(rv[batch]):
                    m = ra[batch, h].astype(np.float64)
                    if not np.isfinite(m).all():
                        raise ValueError('Nonfinite valid replay affine')
                    # Replay is a fixed numerical pool, never resampled,
                    # reordered or silently deduplicated. Validate its support.
                    normalized = normalization_matrix(th[batch]) @ np.vstack([m, [0, 0, 1]]) @ np.linalg.inv(normalization_matrix(sh[batch]))
                    singular = np.linalg.svd(normalized[:2, :2], compute_uv=False)
                    if singular[-1] < c['min_linear_singular_normalized'] or singular[0]/singular[-1] > c['max_condition']:
                        raise ValueError('Degenerate valid replay affine')
                    stat = support_statistics(m, source[batch], target[batch], sv[batch], cv[batch], sh[batch], th[batch], c)
                    if stat['count'] < c['min_unique_support']:
                        raise ValueError('Replay marks an unsupported affine valid')
                    proposals.append((h, m, stat))
            elif len(eligible) >= 3:
                local_logits = logits[batch, eligible].copy()
                legal = np.concatenate([cv[batch, eligible], np.ones((len(eligible), 1), bool)], -1)
                local_logits = np.where(legal, local_logits, -np.inf)
                if not np.isfinite(local_logits[legal]).all():
                    raise ValueError('Nonfinite valid initial logits')
                shifted = local_logits-local_logits.max(-1, keepdims=True)
                probability = np.exp(shifted); probability /= probability.sum(-1, keepdims=True)
                weights = 1-probability[:, -1]
                weights = weights/weights.sum() if weights.sum() > 0 else np.ones(len(eligible))/len(eligible)
                explore = c['uniform_exploration']
                weights = (1-explore)*weights+explore/len(eligible)
                for attempt in range(attempts):
                    info['attempts'] += 1
                    chosen = rng.choice(eligible, 3, replace=False, p=weights)
                    selected = []
                    for i in chosen:
                        available = np.flatnonzero(cv[batch, i])
                        s = logits[batch, i, available]; p = np.exp(s-s.max()); p /= p.sum()
                        p = (1-explore)*p+explore/len(available)
                        selected.append(int(rng.choice(available, p=p)))
                    samples[batch, attempt] = chosen; slots[batch, attempt] = selected
                    m, reason = solve_three(source[batch, chosen], target[batch, chosen, selected], sh[batch], th[batch], c)
                    if m is None:
                        reject(reason); continue
                    # Statistics/dedup use the exact matrix precision exposed
                    # by the public pool, so saved-pool replay is identical.
                    m = m.astype(output_numpy_dtype).astype(np.float64)
                    if not np.isfinite(m).all():
                        reject('output_dtype_overflow'); continue
                    info['numerical_proposals'] += 1
                    stat = support_statistics(m, source[batch], target[batch], sv[batch], cv[batch], sh[batch], th[batch], c)
                    if stat['count'] < c['min_unique_support']:
                        reject('insufficient_unique_support'); continue
                    proposals.append((attempt, m, stat)); info['supported_proposals'] += 1
                kept = []
                for order, m, stat in sorted(proposals, key=lambda row: rank_key(row[2], row[0])):
                    if any(projection_distance(m, old[1], sh[batch], c['dedup_grid']) < c['dedup_radius_px'] for old in kept):
                        reject('duplicate_projection'); continue
                    kept.append((len(kept), m, stat))
                    if len(kept) == hmax:
                        break
                proposals = kept
            for h, m, stat in proposals:
                affine[batch, h] = m; valid[batch, h] = True
                statistics[batch, h] = stat['stats']; counts[batch, h] = stat['count']
            info['retained'] = int(valid[batch].sum())
            diagnostics.append(info)
        device, dtype = source_xy.device, source_xy.dtype
        result = dict(affine=torch.as_tensor(affine, dtype=dtype, device=device),
                      valid=torch.as_tensor(valid, device=device),
                      statistics=torch.as_tensor(statistics, dtype=dtype, device=device),
                      support_count=torch.as_tensor(counts, device=device),
                      sampled_source_indices=torch.as_tensor(samples, device=device),
                      sampled_candidate_indices=torch.as_tensor(slots, device=device),
                      diagnostics=diagnostics, statistic_names=STAT_NAMES)
        if not torch.isfinite(result['affine']).all():
            raise ValueError('Affine exceeds output dtype range')
        return result
