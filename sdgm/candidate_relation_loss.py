"""GT-only supervision boundary; all labels/geometry targets are detached."""
import torch
from torch.nn import functional as F

from .candidate_relation_disambiguation import sizes_tensor


def _inside(xy, hw):
    extent = hw.flip(-1)-1
    while extent.ndim < xy.ndim:
        extent = extent.unsqueeze(1)
    return torch.isfinite(xy).all(-1) & (xy >= 0).all(-1) & (xy <= extent).all(-1)


def _set_loss(logits, positive):
    has_positive = positive.any(-1)
    target = torch.cat([positive, (~has_positive)[..., None]], -1)
    return torch.logsumexp(logits, -1)-torch.logsumexp(logits.masked_fill(~target, -torch.inf), -1)


def _sample_mean(values, valid, zero):
    count = valid.sum(-1)
    per_sample = torch.where(valid, values, torch.zeros_like(values)).sum(-1)/count.clamp_min(1)
    eligible = count > 0
    return per_sample[eligible].mean() if eligible.any() else zero


def relation_loss(output, inputs, gt_affine, query_supervised, control_xy,
                  control_valid, config):
    """Controls are fixed task-domain probes, NOT sampled minimal triples.

    The caller supplies native source+GT-target support for controls/queries.
    Bounds and finite-GT checks are applied here as well. Conditioned positives
    are exactly the initial positives; an incompatible hypothesis never turns
    a correct candidate into a null target. Reductions: query -> hypothesis ->
    sample, with each eligible sample receiving equal weight.
    """
    logits = output['initial_logits']
    zero = torch.where(torch.isfinite(logits), logits, torch.zeros_like(logits)).sum()*0
    b, n, _ = logits.shape
    if query_supervised.shape != (b, n) or query_supervised.dtype != torch.bool:
        raise ValueError('Expected boolean B,N query supervision')
    if control_xy.ndim != 3 or control_xy.shape[0] != b or control_xy.shape[-1] != 2 or control_valid.shape != control_xy.shape[:2] or control_valid.dtype != torch.bool:
        raise ValueError('Expected B,M,2 controls and boolean B,M mask')
    gt = gt_affine.detach()
    if gt.shape == (b, 3, 3):
        if not torch.allclose(gt[:, 2], gt.new_tensor([0, 0, 1]).expand(b, -1), equal_nan=False):
            raise ValueError('Affine homogeneous row required')
        gt = gt[:, :2]
    if gt.shape != (b, 2, 3):
        raise ValueError('GT must be B,2,3 or affine B,3,3')
    gt_finite = torch.isfinite(gt).all((-1, -2))
    safe_gt = torch.where(gt_finite[:, None, None], gt, torch.zeros_like(gt))
    sh = sizes_tensor(inputs['source_image_hw'], b, logits)
    th = sizes_tensor(inputs['target_image_hw'], b, logits)
    source = inputs['source_xy'].detach()
    safe_source = torch.where(torch.isfinite(source), source, torch.zeros_like(source))
    truth = torch.einsum('bij,bnj->bni', safe_gt[..., :2], safe_source)+safe_gt[..., 2][:, None]
    sv = output['diagnostics']['source_valid']
    cv = output['diagnostics']['candidate_valid']
    keep = query_supervised.detach() & sv & gt_finite[:, None] & _inside(source, sh) & _inside(truth, th)
    distance = torch.linalg.vector_norm(inputs['candidate_xy'].detach()-truth[:, :, None], dim=-1)
    positive = cv & torch.isfinite(distance) & (distance <= config['positive_radius_px'])
    init_values = _set_loss(logits, positive)
    initial = _sample_mean(init_values, keep, zero)
    hv = output['hypothesis_valid'].detach()
    conditional = output['conditional_logits']
    safe_conditional = torch.where(hv[:, None, :, None], conditional, torch.zeros_like(conditional))
    cond_values = _set_loss(safe_conditional, positive[:, :, None].expand(-1, -1, hv.shape[1], -1))
    # Avoid evaluating losses at invalid hypotheses: safe null logits exist,
    # but a nonempty positive set would otherwise induce +inf there.
    cond_values = torch.where(hv[:, None] & keep[:, :, None], cond_values, torch.zeros_like(cond_values))
    query_count = keep.sum(-1)
    per_h = cond_values.sum(1)/query_count.clamp_min(1)[:, None]
    cond_eligible = hv & (query_count > 0)[:, None]
    conditional_loss = _sample_mean(per_h, cond_eligible, zero)
    points = control_xy.detach()
    safe_points = torch.where(torch.isfinite(points), points, torch.zeros_like(points))
    target_points = torch.einsum('bij,bmj->bmi', safe_gt[..., :2], safe_points)+safe_gt[..., 2][:, None]
    control_keep = control_valid.detach() & gt_finite[:, None] & _inside(points, sh) & _inside(target_points, th)
    prediction = torch.einsum('bhij,bmj->bhmi', output['hypothesis_affine'].detach()[..., :2], safe_points)+output['hypothesis_affine'].detach()[..., 2][:, :, None]
    squared = (prediction-target_points[:, None]).square().sum(-1)
    error = (torch.where(control_keep[:, None], squared, torch.zeros_like(squared)).sum(-1)/control_keep.sum(-1).clamp_min(1)[:, None]).sqrt().detach()
    geometric_supervision = hv & control_keep.any(-1)[:, None]
    rank_samples, quality_samples = [], []
    quality_target = (error <= config['quality_rmse_px']).to(logits.dtype)
    for i in range(b):
        active = geometric_supervision[i]
        if active.any():
            quality_samples.append(F.binary_cross_entropy_with_logits(output['hypothesis_quality_logits'][i, active], quality_target[i, active]))
        if active.sum() > 1:
            target = F.softmax(-error[i, active]/config['rank_temperature_px'], -1).detach()
            rank_samples.append(-(target*F.log_softmax(output['hypothesis_rank_logits'][i, active], -1)).sum())
    rank = torch.stack(rank_samples).mean() if rank_samples else zero
    quality = torch.stack(quality_samples).mean() if quality_samples else zero
    total = (config['initial_weight']*initial+config['conditional_weight']*conditional_loss+
             config['rank_weight']*rank+config['quality_weight']*quality)
    if not torch.isfinite(total):
        raise FloatingPointError('Nonfinite candidate-relation loss')
    supervised_count = int(keep.sum())
    return total, dict(initial=initial, conditional=conditional_loss, rank=rank, quality=quality,
                       positive=positive.detach(), query_supervised=keep.detach(),
                       null_target=(~positive.any(-1)).detach(), hypothesis_rmse_px=error,
                       hypothesis_quality_target=quality_target.detach(),
                       geometric_supervision=geometric_supervision,
                       initial_samples=int((query_count > 0).sum()),
                       conditional_samples=int(cond_eligible.any(-1).sum()),
                       conditional_hypotheses=int(cond_eligible.sum()),
                       control_supervised_samples=control_keep.any(-1).detach(),
                       positive_radius_px=float(config['positive_radius_px']),
                       quality_rmse_px=float(config['quality_rmse_px']),
                       supervised_queries=supervised_count, rank_samples=len(rank_samples),
                       quality_samples=len(quality_samples),
                       skip_update=supervised_count == 0 and not quality_samples)
