"""Same supervision and loss, dimension-only null-index generalization."""
import math
import torch
from torch.nn import functional as F
from .candidate_relation_disambiguation import sizes_tensor
from .candidate_relation_loss import _inside,_sample_mean
from .four_branch_geometry import project
from .four_branch_loss import candidate_labels,semantic_distillation

def dynamic_set_values(logits, labels):
    allowed, targets = labels['allowed'], labels['target_set']
    supervised = labels['supervised']
    while allowed.ndim < logits.ndim:
        allowed, targets, supervised = allowed[:, None], targets[:, None], supervised[:, None]
    # Ignored queries have a harmless null target to keep logsumexp finite.
    safe_target = targets | (~supervised[..., None] & F.one_hot(torch.tensor(logits.shape[-1]-1, device=logits.device), logits.shape[-1]).bool())
    safe = logits.masked_fill(~allowed, -torch.inf)
    return torch.logsumexp(safe, -1)-torch.logsumexp(safe.masked_fill(~safe_target, -torch.inf), -1)


def cardinality_loss(output, inputs, gt_affine, query_supervised, control_xy, control_valid, config,
                     *, semantic_fields=None, trusted_correspondence=None):
    logits = output['initial_logits']
    b, h, n, _ = logits.shape
    epsilon = config.get('selection_epsilon', 0.)
    if not math.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError('selection_epsilon must be finite and within [0,1]')
    zero = torch.where(torch.isfinite(logits), logits, 0.).sum()*0
    labels = candidate_labels(inputs, output, gt_affine, query_supervised, config)
    aux_values = dynamic_set_values(output['auxiliary_logits'], labels)
    auxiliary = _sample_mean(aux_values, labels['supervised'], zero)
    if control_xy.ndim != 3 or control_xy.shape[0] != b or control_xy.shape[-1] != 2 or control_valid.shape != control_xy.shape[:2] or control_valid.dtype != torch.bool:
        raise ValueError('Expected B,M,2 common controls and B,M boolean validity')
    points = control_xy.detach()
    sh, th = sizes_tensor(inputs['source_image_hw'], b, points), sizes_tensor(inputs['target_image_hw'], b, points)
    safe_points = torch.nan_to_num(points)
    target = project(labels['gt'][:, None], safe_points)[:, 0]
    keep = control_valid.detach() & labels['gt_finite'][:, None] & _inside(points, sh) & _inside(target, th)
    prediction = project(output['affine_soft'], safe_points)
    squared = (prediction-target[:, None]).square().sum(-1)
    error = (torch.where(keep[:, None], squared.detach(), 0.).sum(-1)/keep.sum(-1).clamp_min(1)[:, None]).sqrt()
    geometric = output['soft_valid'].detach() & keep.any(-1)[:, None]
    winner = error.masked_fill(~geometric, torch.inf).argmin(-1).detach()
    winner = torch.where(geometric.any(-1), winner, -torch.ones_like(winner))
    assignment = F.one_hot(winner.clamp_min(0), h).bool() & (winner >= 0)[:, None]
    all_invalid = ~output['soft_valid'].any(-1)
    no_controls = ~keep.any(-1)
    # Recovery supervises all branches EQUALLY; it does not fabricate a winner.
    recovery = all_invalid | no_controls
    responsible = assignment | recovery[:, None]
    selection_mask = responsible[:, :, None] & labels['supervised'][:, None]
    # This is supervision weighting, never forward branch probability mixing.
    # Recovery already supervises all branches equally: do not add epsilon to it.
    branch_weights = assignment.to(logits.dtype)*(1-epsilon)+epsilon/h
    branch_weights = torch.where(recovery[:, None], torch.full_like(branch_weights, 1/h), branch_weights)
    branch_weights = branch_weights*labels['supervised'].any(-1)[:, None]
    def selection(value):
        if epsilon > 0:
            valid = labels['supervised'][:, None].expand(-1, h, -1)
            count = valid.sum(-1)
            # Normalize EACH branch over its valid supervised source items,
            # THEN apply winner/weak weights; equal mean over eligible samples.
            per_branch = torch.where(valid, dynamic_set_values(value, labels), 0.).sum(-1)/count.clamp_min(1)
            per_sample = (per_branch*branch_weights).sum(-1)
            eligible = count.any(-1)
            return per_sample[eligible].mean() if eligible.any() else zero
        # Preserve the exact old reduction and backward path at epsilon=0.
        per_branch_count = selection_mask.sum(-1)
        per_branch = torch.where(selection_mask, dynamic_set_values(value, labels), 0.).sum(-1)/per_branch_count.clamp_min(1)
        return _sample_mean(per_branch, per_branch_count > 0, zero)
    initial = selection(logits)
    final = selection(output['final_logits'])
    geometry_values = F.smooth_l1_loss(prediction/config['geometry_scale_px'],
        target[:, None].expand_as(prediction)/config['geometry_scale_px'], reduction='none').sum(-1)
    chosen_values = torch.where(keep[:, None], geometry_values, 0.).sum(-1)/keep.sum(-1).clamp_min(1)[:, None]
    geometry = _sample_mean(chosen_values, assignment, zero)
    distillation, distill_log = zero, dict(samples=0, disabled=not output['diagnostics']['semantic_enabled'])
    if output['diagnostics']['semantic_enabled']:
        if semantic_fields is None:
            raise ValueError('Enabled semantics needs its original fields for explicit distillation loss')
        distillation, distill_log = semantic_distillation(semantic_fields, inputs, gt_affine, query_supervised, trusted_correspondence)
    components = dict(distillation=distillation, auxiliary=auxiliary, initial_selection=initial, final_selection=final, geometry=geometry)
    total = sum(config[name+'_weight']*value for name, value in components.items())
    if not torch.isfinite(total):
        raise FloatingPointError('Nonfinite four-branch loss')
    return total, dict(**components, labels=labels, winner=winner, branch_assignment=assignment,
        win_counts=assignment.sum(0).detach(), all_soft_invalid=all_invalid.detach(), no_controls=no_controls.detach(),
        recovery=responsible.detach() & recovery[:, None], recovery_rule='all branches averaged equally; geometry skipped',
        selection_epsilon=float(epsilon), selection_branch_weights=branch_weights.detach(),
        soft_rmse_px=error.detach(), distillation_log=distill_log, supervised_queries=int(labels['supervised'].sum()),
        positive_radius_px=config['positive_radius_px'], negative_radius_px=config['negative_radius_px'])
