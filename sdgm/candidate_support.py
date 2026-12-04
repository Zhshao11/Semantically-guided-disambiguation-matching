"""GT-free prefit residuals. Native pixel centers, source-exclusive votes.

All numeric defaults are reviewable engineering initial values, never tuned
on development data. Candidate indices are used only for gathering/diagnostics.
"""
import itertools

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .candidate_relation_disambiguation import normalize_coordinates


class BoundedScoreHead(nn.Module):
    def __init__(self, dimension, hidden, bound):
        super().__init__()
        if hidden < 1 or not 0 < bound <= 10:
            raise ValueError('Positive hidden dimension and bounded logit residual required')
        self.bound = float(bound)
        self.network = nn.Sequential(nn.Linear(dimension, hidden), nn.GELU(), nn.Linear(hidden, 1))
        # One zero final layer, no second zero gate. First backward trains the
        # final layer; upstream becomes reachable after it departs from zero.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features, valid):
        return self.bound * torch.tanh(self.network(features).squeeze(-1)) * valid


def joint_support(layer, hidden, inputs, neighbors, neighbor_valid):
    """Reuse LAST EXISTING relation layer's compatibility weights, no new graph.

    c=sigmoid(existing support_score(GELU(left(h_i)+right(h_j)+relative(dx,dy))))
    u=mean_valid_neighbors(max_valid_candidates(c)). No choice probability.
    dx/dy are normalized coordinates, learned cues, NOT affine invariants.
    """
    source = normalize_coordinates(inputs['source_xy'], inputs['source_image_hw'])
    target = normalize_coordinates(inputs['candidate_xy'], inputs['target_image_hw'])
    valid = inputs['candidate_valid']
    b, n, k, _ = hidden.shape
    batch = torch.arange(b, device=hidden.device)[:, None]
    votes, keeps = [], []
    for j in range(neighbors.shape[-1]):
        index = neighbors[..., j]
        nh, ny, nx, nv = hidden[batch, index], target[batch, index], source[batch, index], valid[batch, index]
        dx = (source-nx)[:, :, None, None].expand(-1, -1, k, k, -1)
        dy = target[:, :, :, None]-ny[:, :, None]
        pair = F.gelu(layer.left(hidden)[:, :, :, None]+layer.right(nh)[:, :, None]+
                      layer.relative(torch.cat([dx, dy], -1)))
        allowed = valid[..., None] & nv[:, :, None] & neighbor_valid[..., j, None, None]
        compatible = torch.sigmoid(layer.support_score(pair).squeeze(-1))
        votes.append(compatible.masked_fill(~allowed, 0.).amax(-1))
        keeps.append(allowed.any(-1))
    if votes:
        vote = torch.stack(votes, -1)
        keep = torch.stack(keeps, -1)
    else:
        vote = hidden.new_zeros((b, n, k, 0))
        keep = valid.new_zeros((b, n, k, 0))
    count = keep.sum(-1)
    support = vote.sum(-1)/count.clamp_min(1)
    return support, dict(support=support, neighbor_support=vote, neighbor_support_valid=keep,
                         supporting_source_indices=neighbors, valid_neighbor_count=count)


@torch.no_grad()
def source_triangles(source, valid, config):
    """Deterministic source-only factors, lexicographic geometry tie breaks.

    Pool mixes nearest and farthest source locations; deduplicate coordinates.
    Greedy selection prefers fewer reused anchors then larger area, lower
    condition, smaller coefficients, then physical coordinates. All factors
    remain correlated evidence; their supports are averaged, never vote-summed.
    """
    points = source.detach().double().cpu().numpy()
    masks = valid.detach().cpu().numpy()
    b, n, _ = points.shape
    t = config['max_triangles']
    ids = np.zeros((b, n, t, 3), dtype=np.int64)
    bary = np.zeros((b, n, t, 3), dtype=np.float64)
    ok = np.zeros((b, n, t), dtype=bool)
    area_out = np.zeros((b, n, t))
    cond_out = np.zeros_like(area_out)
    # attempted, area rejected, condition rejected, coefficient rejected, passed
    reasons = np.zeros((b, n, 5), dtype=np.int64)
    overlap = np.zeros((b, n))
    for batch in range(b):
        x = points[batch]
        physical = sorted(np.flatnonzero(masks[batch]), key=lambda j: (x[j, 1], x[j, 0]))
        # Duplicate physical anchors cannot be resolved from geometry alone.
        # Exclude all duplicates rather than choosing by input row identity.
        counts = {}
        for j in physical:
            key = tuple(x[j]); counts[key] = counts.get(key, 0)+1
        unique = [j for j in physical if counts[tuple(x[j])] == 1]
        for i in physical:
            order = sorted((j for j in unique if j != i and not np.array_equal(x[j], x[i])),
                           key=lambda j: (float(((x[i]-x[j])**2).sum()), x[j, 1], x[j, 0]))
            pool_size = config['anchor_pool']
            half = pool_size//2
            pool = sorted(set(order[:half]+order[-(pool_size-half):]), key=lambda j: (x[j, 1], x[j, 0]))
            combos = np.asarray(list(itertools.combinations(pool, 3)), dtype=np.int64).reshape(-1, 3)
            if not len(combos):
                continue
            tri = x[combos]
            design = np.stack([tri[:, 0]-tri[:, 2], tri[:, 1]-tri[:, 2]], -1)
            area = np.abs(np.linalg.det(design))/2
            reasons[batch, i, 0] = len(combos)
            area_good = area >= config['min_area_px2']
            reasons[batch, i, 1] = (~area_good).sum()
            good_ids = np.flatnonzero(area_good)
            if not len(good_ids):
                continue
            singular = np.linalg.svd(design[good_ids], compute_uv=False)
            condition = singular[:, 0]/singular[:, 1].clip(1e-15)
            condition_good = condition <= config['max_condition']
            reasons[batch, i, 2] = (~condition_good).sum()
            condition = condition[condition_good]
            good_ids = good_ids[condition_good]
            if not len(good_ids):
                continue
            two = np.linalg.solve(design[good_ids], (x[i]-tri[good_ids, 2])[..., None])[..., 0]
            lam = np.column_stack([two, 1-two.sum(-1)])
            coefficient_good = np.abs(lam).max(-1) <= config['max_abs_barycentric']
            reasons[batch, i, 3] = (~coefficient_good).sum()
            choices = [(int(j), l, float(c)) for j, l, c in zip(good_ids[coefficient_good], lam[coefficient_good], condition[coefficient_good])]
            reasons[batch, i, 4] = len(choices)
            used = {}
            for slot in range(min(t, len(choices))):
                best = min(range(len(choices)), key=lambda z: (
                    sum(used.get(int(a), 0) for a in combos[choices[z][0]]),
                    -area[choices[z][0]], choices[z][2], float(np.abs(choices[z][1]).max()),
                    tuple(x[combos[choices[z][0]]].ravel())))
                j, l, c = choices.pop(best)
                ids[batch, i, slot] = combos[j]
                bary[batch, i, slot] = l
                area_out[batch, i, slot] = area[j]
                cond_out[batch, i, slot] = c
                ok[batch, i, slot] = True
                for a in combos[j]:
                    used[int(a)] = used.get(int(a), 0)+1
            total = sum(used.values())
            overlap[batch, i] = (total-len(used))/max(total, 1)
    device = source.device
    return dict(triangle_indices=torch.as_tensor(ids, device=device),
                barycentric=torch.as_tensor(bary, device=device, dtype=source.dtype),
                triangle_valid=torch.as_tensor(ok, device=device),
                triangle_area_px2=torch.as_tensor(area_out, device=device, dtype=source.dtype),
                triangle_condition=torch.as_tensor(cond_out, device=device, dtype=source.dtype),
                rejection_counts=torch.as_tensor(reasons, device=device),
                shared_anchor_ratio=torch.as_tensor(overlap, device=device, dtype=source.dtype))


def affine_support(inputs, config):
    """At most 4 triangles x 64 combinations, one max-kernel per triangle.

    No global affine proposal, GT, terminal backend, or learned candidate ID.
    Residual divided by sqrt(1+sum(lambda^2)), in original image pixels.
    """
    if config['factor_mode'] != 'valid_geometry':
        raise NotImplementedError('shuffled_relation reserved for a separately reviewed control')
    factors = source_triangles(inputs['source_xy'], inputs['source_valid'], config)
    xy, valid = inputs['candidate_xy'], inputs['candidate_valid']
    b, n, k, _ = xy.shape
    ti = factors['triangle_indices']
    bi = torch.arange(b, device=xy.device)[:, None, None, None]
    anchor_xy = xy[bi, ti]  # B,N,T,3,K,2
    anchor_valid = valid[bi, ti]
    # Canonical physical candidate order makes equal residual ties independent
    # of candidate list permutation. Invalid candidates sort last.
    order = anchor_xy[..., 0].masked_fill(~anchor_valid, torch.inf).argsort(dim=-1, stable=True)
    yy = anchor_xy[..., 1].gather(-1, order)
    ordered_valid = anchor_valid.gather(-1, order)
    order = order.gather(-1, yy.masked_fill(~ordered_valid, torch.inf).argsort(dim=-1, stable=True))
    coordinates = anchor_xy.gather(-2, order[..., None].expand_as(anchor_xy))
    legal = anchor_valid.gather(-1, order)
    combos = torch.tensor(list(itertools.product(range(k), repeat=3)), device=xy.device)
    predictions = sum(factors['barycentric'][..., q, None, None]*coordinates[..., q, combos[:, q], :] for q in range(3))
    combination_valid = factors['triangle_valid'][..., None]
    for q in range(3):
        combination_valid = combination_valid & legal[..., q, combos[:, q]]
    scale = (1+factors['barycentric'].square().sum(-1)).sqrt()
    residual = (xy[:, :, None, :, None]-predictions[..., None, :, :]).norm(dim=-1)/scale[..., None, None]
    residual = residual.masked_fill(~combination_valid[..., None, :], torch.inf)
    best_two, best_order = residual.sort(dim=-1, stable=True)
    best, second = best_two[..., 0], best_two[..., 1]
    best_combo = best_order[..., 0]
    winning = combos[best_combo]  # B,N,T,K,3, in canonical ordering
    physical_winners = torch.stack([order[..., q, :].unsqueeze(-2).expand(-1,-1,-1,k,-1).gather(-1, winning[...,q,None]).squeeze(-1) for q in range(3)], -1)
    has = combination_valid.any(-1)
    support_per_factor = torch.exp(-best.square()/(2*config['sigma_px']**2)) * has[..., None]
    support = support_per_factor.sum(2)/has.sum(2).clamp_min(1)[..., None]
    # Explicit disagreements of best combinations on each shared anchor.
    t = ti.shape[2]
    conflicts = torch.zeros((b,n,k), dtype=torch.long, device=xy.device)
    comparisons = torch.zeros_like(conflicts)
    for a in range(t):
        for c in range(a+1,t):
            for q in range(3):
                for r in range(3):
                    shared = (ti[:,:,a,q] == ti[:,:,c,r]) & has[:,:,a] & has[:,:,c]
                    comparisons += shared[...,None]
                    conflicts += shared[...,None] & (physical_winners[:,:,a,:,q] != physical_winners[:,:,c,:,r])
    stats = torch.stack([support, support_per_factor.square().sum(2)/has.sum(2).clamp_min(1)[...,None],
                         conflicts.to(xy.dtype)/comparisons.clamp_min(1)], -1)
    log = dict(**factors, support=support, support_per_factor=support_per_factor,
               best_residual_px=best, second_residual_px=second,
               best_anchor_candidate_slots=physical_winners,
               valid_combination_count=combination_valid.sum(-1),
               shared_anchor_conflict_count=conflicts, shared_anchor_comparison_count=comparisons)
    return stats, has.any(2)[...,None] & valid, log
