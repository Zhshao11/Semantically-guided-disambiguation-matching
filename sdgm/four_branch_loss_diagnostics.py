"""Offline supervision-gradient and common-domain diagnostics; no forward edits."""
import torch

from .candidate_relation_disambiguation import sizes_tensor
from .candidate_relation_loss import _inside
from .four_branch_geometry import project
from .four_branch_loss import detached_gt


def query_gradient_sources(detail, module, loss_config):
    """Signed row gradients allow checking additive decomposition, not just norms.

    Shared parameters are not four separate networks; these values concern the
    four query rows only. Probes retain the graph and never accumulate .grad.
    """
    result, vectors = {}, []
    for name in ['distillation','auxiliary','initial_selection','final_selection','geometry']:
        weighted = detail[name]*loss_config[name+'_weight']
        gradient, = torch.autograd.grad(weighted, module.queries, retain_graph=True, allow_unused=True)
        gradient = torch.zeros_like(module.queries) if gradient is None else gradient.detach()
        vectors.append(gradient)
        result[name] = dict(weight=loss_config[name+'_weight'],query_row_norm=gradient.double().norm(dim=-1).tolist(),
                            query_row_gradient=gradient.cpu().tolist())
    return dict(components=result, summed_query_gradient=sum(vectors).cpu().tolist(),
                definition='gradient of weighted scalar loss components with respect to each global-query row; no optimizer')


def _distribution(value):
    if not value.numel():
        return dict(count=0,mean=None,median=None,p90=None,p95=None,minimum=None,maximum=None)
    value = value.double()
    return dict(count=value.numel(),mean=float(value.mean()),median=float(value.quantile(.5)),
                p90=float(value.quantile(.9)),p95=float(value.quantile(.95)),
                minimum=float(value.min()),maximum=float(value.max()))


@torch.no_grad()
def common_domain_diagnostics(output, inputs, gt_affine, controls, control_valid, detail):
    """Both transforms and their difference on EXACTLY the same GT-valid probes.

    Unavailable transforms/empty domains are null. Candidate maximum is the
    unconditional max probability over four candidates, excluding the null.
    """
    b = len(inputs['source_xy'])
    gt, finite = detached_gt(gt_affine.double(), b)
    xy = controls.detach().double()
    safe_xy = torch.nan_to_num(xy)
    target = project(gt[:,None], safe_xy)[:,0]
    sh = sizes_tensor(inputs['source_image_hw'], b, xy)
    th = sizes_tensor(inputs['target_image_hw'], b, xy)
    keep = control_valid.detach() & finite[:,None] & _inside(xy,sh) & _inside(target,th)
    soft = project(output['affine_soft'].detach().double(),safe_xy)
    hard = project(output['affine_hard'].detach().double(),safe_xy)
    soft_error = (soft-target[:,None]).norm(dim=-1)
    hard_error = (hard-target[:,None]).norm(dim=-1)
    gap = (soft-hard).norm(dim=-1)
    rows = []
    for i in range(b):
        branches = []
        for h in range(4):
            def projection_error(value, valid):
                if not valid or not keep[i].any():
                    return None
                distances = value[i,h,keep[i]]
                return dict(rmse_px=float(distances.square().mean().sqrt()),point_distance_px=_distribution(distances))
            probability = output['final_prob'][i,h]
            source_mask = output['diagnostics']['source_valid'][i]
            maximum = probability[:,:4].amax(-1)[source_mask]
            null = probability[:,4][source_mask]
            soft_valid = bool(output['soft_valid'][i,h])
            hard_valid = bool(output['hard_valid'][i,h])
            branches.append(dict(branch=h+1,soft_valid=soft_valid,hard_valid=hard_valid,
                soft_gt=projection_error(soft_error,soft_valid),hard_gt=projection_error(hard_error,hard_valid),
                soft_hard=projection_error(gap,soft_valid and hard_valid),
                max_candidate_probability=_distribution(maximum),null_probability=_distribution(null),
                soft_support_and_coverage=output['diagnostics']['soft_fit'][i][h],
                hard_support_and_coverage=output['diagnostics']['hard_fit'][i][h],
                responsibility_soft_rmse_px=float(detail['soft_rmse_px'][i,h]) if soft_valid and keep[i].any() else None))
        rows.append(dict(sample_index=i,valid_controls=int(keep[i].sum()),winner=int(detail['winner'][i]),
                         selection_branch_weights=detail['selection_branch_weights'][i].tolist(),branches=branches))
    return dict(domain='caller source-native AND GT-target-native valid controls, intersected with finite GT and image bounds',
                units='original pixels',rows=rows,
                interpretation='zero-update training-input diagnostics; no inference branch selection or performance claim')
