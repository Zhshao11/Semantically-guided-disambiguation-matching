"""Differentiable weighted affine least squares; no random sampling or ranking.

Public matrices map source pixel centers to target pixel centers. Invalid slots
contain ZERO matrices and must always be interpreted with their validity mask.
"""
import torch

from .candidate_relation_disambiguation import normalize_coordinates, sizes_tensor


def project(matrix, points):
    return torch.einsum('bhij,bnj->bhni', matrix[..., :2], points) + matrix[..., 2][:, :, None]


def control_grid(hw, reference, grid=(17, 17)):
    sizes = sizes_tensor(hw, len(reference), reference)
    ys = torch.linspace(0, 1, grid[0], device=reference.device, dtype=reference.dtype)
    xs = torch.linspace(0, 1, grid[1], device=reference.device, dtype=reference.dtype)
    y, x = torch.meshgrid(ys, xs, indexing='ij')
    return torch.stack([x, y], -1).flatten(0, 1)[None] * (sizes.flip(-1)-1)[:, None]


def projection_rmse(first, second, points):
    return (project(first, points)-project(second, points)).square().sum(-1).mean(-1).sqrt()


def weighted_affine(source_xy, candidate_xy, weights, source_hw, target_hw, config):
    """weights[B,H,N,K], summed per source <=1; rejection has no weight.

    Collapsing targets to their weighted mean at each source is the EXACT
    minimizer of the requested NK-edge objective (not a selection claim).
    Only valid, full-rank systems reach QR least squares, in float64. Rank and
    conditioning are checked BEFORE solving; no ridge can certify degeneracy.
    Diagnostic thresholds/branch validity are intentionally nondifferentiable.
    """
    b, h, n, k = weights.shape
    if source_xy.shape != (b, n, 2) or candidate_xy.shape != (b, n, k, 2):
        raise ValueError('Weighted fit shape mismatch')
    if not torch.isfinite(weights).all() or (weights < 0).any() or (weights.sum(-1) > 1+1e-5).any():
        raise ValueError('Finite nonnegative edge weights with per-source sum<=1 required')
    active_edge = weights.detach().sum(1) > 0
    active_source = active_edge.any(-1)
    source = torch.where(active_source[..., None], source_xy.detach(), 0.).double()
    target = torch.where(active_edge[..., None], candidate_xy.detach(), 0.).double()
    if not torch.isfinite(source).all() or not torch.isfinite(target).all():
        raise ValueError('Nonfinite positive-weight coordinates')
    sh = sizes_tensor(source_hw, b, source)
    th = sizes_tensor(target_hw, b, source)
    src = normalize_coordinates(source, sh)
    dst = normalize_coordinates(target, th)
    all_matrices, all_valid, records = [], [], []
    for batch in range(b):
        matrices, valid, logs = [], [], []
        for branch in range(h):
            w = weights[batch, branch].double()
            mass = w.sum(-1)
            accepted = mass.detach() >= config['min_source_weight']
            total = mass.sum()
            ess = total.square()/mass.square().sum().clamp_min(1e-30)
            unique = source[batch, accepted].unique(dim=0).shape[0]
            mean_target = (dst[batch]*w[..., None]).sum(-2)/mass.clamp_min(1e-30)[:, None]
            design = torch.cat([src[batch], torch.ones_like(src[batch, :, :1])], -1)
            positive = mass.detach() > 0
            # Zero weights are excluded from sqrt, avoiding its infinite derivative.
            root = (mass[positive]/total.clamp_min(1e-30)).sqrt()
            x = design[positive]*root[:, None]
            y = mean_target[positive]*root[:, None]
            rank, condition = 0, 1e30
            coverage_source = coverage_target = 0.
            if accepted.any():
                def coverage(points):
                    span = points.amax(0)-points.amin(0)
                    return float((span.prod()/4).detach())
                coverage_source = coverage(src[batch, accepted])
                coverage_target = coverage(mean_target[accepted])
            if len(x):
                singular = torch.linalg.svdvals(x.detach())
                rank = int((singular > singular[0]*config['rank_relative_tolerance']).sum())
                if len(singular) == 3:
                    condition = min(float(singular[0]/singular[-1].clamp_min(1e-30)), 1e30)
            reason = 'ok'
            if unique < config['min_unique_sources']:
                reason = 'insufficient_distinct_sources'
            elif float(total.detach()) < config['min_total_weight'] or float(ess.detach()) < config['min_effective_sources']:
                reason = 'insufficient_weight_or_effective_support'
            elif rank != 3 or condition > config['max_design_condition']:
                reason = 'source_design_degenerate'
            elif coverage_source < config['min_source_coverage']:
                reason = 'source_coverage_too_small'
            matrix = weights.new_zeros(2, 3) + weights[batch, branch].sum()*0
            linear_min, linear_condition = 0., 1e30
            if reason == 'ok':
                # QR on a full-rank rectangular design. No inverse/normal equations.
                q, r = torch.linalg.qr(x, mode='reduced')
                coefficients = torch.linalg.solve_triangular(r, q.transpose(-1, -2) @ y, upper=True)
                normalized = coefficients.T
                singular_linear = torch.linalg.svdvals(normalized[:, :2].detach())
                linear_min = float(singular_linear[-1])
                linear_condition = min(float(singular_linear[0]/singular_linear[-1].clamp_min(1e-30)), 1e30)
                # Source design degeneracy and output collapse are separate checks.
                if linear_min < config['min_linear_singular'] or linear_condition > config['max_linear_condition']:
                    reason = 'output_linear_near_singular'
                elif coverage_target < config['min_target_coverage']:
                    reason = 'target_coverage_too_small'
                else:
                    scale_s = 2/sh[batch].flip(-1)
                    bias_s = 1/sh[batch].flip(-1)-1
                    scale_t = th[batch].flip(-1)/2
                    bias_t = (th[batch].flip(-1)-1)/2
                    linear = scale_t[:, None]*normalized[:, :2]*scale_s[None]
                    shift = scale_t*(normalized[:, :2] @ bias_s+normalized[:, 2])+bias_t
                    solved = torch.cat([linear, shift[:, None]], -1).to(weights.dtype)
                    if not torch.isfinite(solved).all():
                        reason = 'nonfinite_solution'
                    else:
                        matrix = solved
            matrices.append(matrix); valid.append(reason == 'ok')
            logs.append(dict(reason=reason, total_weight=float(total.detach()), effective_sources=float(ess.detach()),
                             distinct_sources=unique, accepted_sources=int(accepted.sum()), design_rank=rank,
                             design_condition=condition, source_coverage=coverage_source, target_coverage=coverage_target,
                             linear_min_singular=linear_min, linear_condition=linear_condition))
        all_matrices.append(torch.stack(matrices)); all_valid.append(valid); records.append(logs)
    matrices = torch.stack(all_matrices) if b else weights.new_zeros((0, h, 2, 3))
    return matrices, torch.tensor(all_valid, device=weights.device, dtype=torch.bool).reshape(b, h), records
