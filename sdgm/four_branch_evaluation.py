"""Offline GT metrics and training logs; NEVER select a deployment branch."""
import itertools

import torch

from .candidate_relation_disambiguation import sizes_tensor
from .candidate_relation_loss import _inside
from .four_branch_geometry import project
from .four_branch_loss import detached_gt
from .locator_validation_metrics import distribution


def _distribution(values):
    return distribution(values.detach().cpu().numpy())


@torch.no_grad()
def branch_agreement(output, controls, control_valid):
    """Separate source-level agreement from Jaccard over (source,candidate) edges.

    Unavailable empty unions are JSON null, with explicit false availability.
    Hard affine validity does not gate correspondence-set comparison.
    """
    selected, accepted = output['selected_candidate'], output['selected_valid']
    prediction = project(output['affine_hard'].double(), torch.nan_to_num(controls).double())
    records = []
    for first, second in itertools.combinations(range(4), 2):
        source_union = (accepted[:, first] | accepted[:, second]).sum(-1)
        same = (accepted[:, first] & accepted[:, second] & (selected[:, first] == selected[:, second])).sum(-1)
        edge_union = accepted[:, first].sum(-1)+accepted[:, second].sum(-1)-same
        source_agreement = same.double()/source_union.clamp_min(1)
        edge_jaccard = same.double()/edge_union.clamp_min(1)
        def available_values(values, counts):
            return [float(value) if count > 0 else None for value, count in zip(values, counts)]
        difference = ((prediction[:, first]-prediction[:, second]).square().sum(-1)*control_valid).sum(-1)/control_valid.sum(-1).clamp_min(1)
        valid = output['hard_valid'][:, first] & output['hard_valid'][:, second] & control_valid.any(-1)
        records.append(dict(branches=[first+1, second+1],
                            source_selection_agreement=available_values(source_agreement, source_union),
                            source_selection_agreement_available=(source_union > 0).tolist(),
                            edge_jaccard=available_values(edge_jaccard, edge_union),
                            edge_jaccard_available=(edge_union > 0).tolist(),
                            same_edge_count=same.tolist(), source_union_count=source_union.tolist(), edge_union_count=edge_union.tolist(),
                            transform_rmse_px=difference.sqrt().tolist(), transform_available=valid.tolist()))
    return records


@torch.no_grad()
def evaluate_four_branches(output, inputs, gt_affine, control_xy, control_valid, query_supervised, config):
    """Same predeclared effective-domain probes as existing registration RMSE.

    Caller must supply the fixed source/GT-target support mask. Missing controls
    count as failures and are reported; failures NEVER disappear from denominators.
    Stage is explicitly before refinement. Matching success is separately defined
    as >=4 accepted GT-correct edges within the existing 8px coarse tolerance.
    """
    b = len(output['hard_valid'])
    gt, finite = detached_gt(gt_affine.double(), b)
    source = torch.nan_to_num(inputs['source_xy'].detach()).double()
    points = control_xy.detach().double()
    sh, th = sizes_tensor(inputs['source_image_hw'], b, points), sizes_tensor(inputs['target_image_hw'], b, points)
    target = project(gt[:, None], torch.nan_to_num(points))[:, 0]
    keep = control_valid & finite[:, None] & _inside(points, sh) & _inside(target, th)
    prediction = project(output['affine_hard'].double(), torch.nan_to_num(points))
    squared = (prediction-target[:, None]).square().sum(-1)
    rmse = (torch.where(keep[:, None], squared, 0.).sum(-1)/keep.sum(-1).clamp_min(1)[:, None]).sqrt()
    soft_prediction = project(output['affine_soft'].double(), torch.nan_to_num(points))
    gap_squared = (prediction-soft_prediction).square().sum(-1)
    gap = (torch.where(keep[:, None], gap_squared, 0.).sum(-1)/keep.sum(-1).clamp_min(1)[:, None]).sqrt()
    gap_validity = output['soft_valid'] & output['hard_valid'] & keep.any(-1)[:, None]
    metric_valid = output['hard_valid'] & keep.any(-1)[:, None]
    success = metric_valid & (rmse <= config['success_rmse_px'])
    truth = project(gt[:, None], source)[:, 0]
    target_size = sizes_tensor(inputs['target_image_hw'], b, source)
    query_keep = query_supervised & output['diagnostics']['source_valid'] & finite[:, None] & _inside(truth, target_size)
    slot = output['selected_candidate'].clamp_min(0)
    candidates = inputs['candidate_xy'][:, None].expand(-1, 4, -1, -1, -1)
    chosen = candidates.gather(3, slot[..., None, None].expand(-1, -1, -1, 1, 2)).squeeze(3)
    correct = output['selected_valid'] & query_keep[:, None] & ((chosen-truth[:, None]).norm(dim=-1) <= config['matching_radius_px'])
    matching = output['hard_valid'] & (correct.sum(-1) >= config['matching_min_sources'])
    rows = []
    for h in range(4):
        fit = [log[h] for log in output['diagnostics']['hard_fit']]
        valid_count = int(output['hard_valid'][:, h].sum())
        gap_valid = gap_validity[:, h]
        rows.append(dict(branch=h+1, pairs=b, valid_count=valid_count,
            validity_rate=valid_count/b if b else None,
            registration_success_count=int(success[:, h].sum()), registration_success_rate=float(success[:, h].float().mean()) if b else None,
            matching_success_count=int(matching[:, h].sum()), matching_success_rate=float(matching[:, h].float().mean()) if b else None,
            success_given_valid=int(success[:, h].sum())/valid_count if valid_count else None,
            affine_rmse_px=_distribution(rmse[metric_valid[:, h], h]),
            accepted_sources=_distribution(output['selected_valid'][:, h].sum(-1)),
            source_coverage=distribution([item['source_coverage'] for item in fit]),
            target_coverage=distribution([item['target_coverage'] for item in fit]),
            soft_hard_rmse_px=_distribution(gap[gap_valid, h])))
    agreement = branch_agreement(output, points, keep)
    repeats = [value for record in agreement for value, valid in zip(record['transform_rmse_px'], record['transform_available']) if valid]
    return dict(stage='hypothesis_output_before_any_refinement', units='original pixels', branches=rows,
        pairwise=agreement, pair_success=success.tolist(), pair_affine_rmse_px=rmse.tolist(), pair_rmse_available=metric_valid.tolist(),
        missing_control_pairs=int((~keep.any(-1)).sum()),
        any_branch_success_upper_bound=float(success.any(-1).float().mean()) if b else None,
        any_branch_interpretation='set upper bound ONLY; no deployable final selection exists',
        repeated_transform_fraction=sum(x <= config['repeat_rmse_px'] for x in repeats)/len(repeats) if repeats else None,
        thresholds=dict(config), invalid_counts_as_failure=True)


def branch_gradient_norms(loss, output, module):
    """Non-mutating autograd probes before backward; no optimizer/update.

    Report norms of branch logits and query rows. Shared network parameters
    have shared gradients, so these are NOT four independent parameter norms.
    """
    tensors = [output['initial_logits'], output['final_logits'], module.queries]
    grads = torch.autograd.grad(loss, tensors, retain_graph=True, allow_unused=True)
    def logit_norm(grad):
        return None if grad is None else grad.detach().square().sum((0, 2, 3)).sqrt().tolist()
    return dict(initial_logit_gradient_norm=logit_norm(grads[0]), final_logit_gradient_norm=logit_norm(grads[1]),
                query_gradient_norm=None if grads[2] is None else grads[2].detach().norm(dim=-1).tolist(),
                definition='per branch logits/query rows; shared parameters cannot be attributed independently')


@torch.no_grad()
def four_branch_diagnostics(output, loss_detail=None, gradient_norms=None):
    p = output['final_prob']
    sv = output['diagnostics']['source_valid']
    entropy = -(p*p.clamp_min(1e-30).log()).sum(-1)
    source_count = sv.sum().clamp_min(1)
    records = []
    for h in range(4):
        records.append(dict(branch=h+1, source_denominator=int(sv.sum()),
            reject_fraction=float(((output['selected_candidate'][:, h] < 0)&sv).sum()/source_count),
            soft_validity_rate=float(output['soft_valid'][:, h].float().mean()) if len(sv) else None,
            hard_validity_rate=float(output['hard_valid'][:, h].float().mean()) if len(sv) else None,
            selection_entropy_nats=float((entropy[:, h]*sv).sum()/source_count),
            wins=None if loss_detail is None else int(loss_detail['win_counts'][h]),
            win_fraction=None if loss_detail is None or not loss_detail['branch_assignment'].any() else
                float(loss_detail['win_counts'][h]/loss_detail['branch_assignment'].sum())))
    controls = output['diagnostics']['control_xy']
    pairwise = branch_agreement(output, controls, torch.ones(controls.shape[:2], dtype=torch.bool, device=controls.device))
    transform_values = [x for row in pairwise for x, valid in zip(row['transform_rmse_px'], row['transform_available']) if valid]
    threshold = output['diagnostics']['repeat_rmse_px']
    return dict(branches=records, pairwise=pairwise, gradients=gradient_norms,
                repeated_transform_fraction=sum(x <= threshold for x in transform_values)/len(transform_values) if transform_values else None,
                repeat_threshold_px=threshold,
                branch_idle_risk='best-branch supervision may leave branches idle; not solved by this implementation')
