"""GT-only reachability, local supervision, and offline locator diagnostics.

No GT enters the locator. Labels use CURRENT (not teacher-forced) query centers.
Quality never supplies a loss, gate, ranking score or robust-fit weight here.
"""
import torch
from torch.nn import functional as F

from .coarse import sample_support
from .deferred_refinement import sample_feature


@torch.no_grad()
def stage_targets(stage, target_field, gt_xy, gt_valid):
    """Bilinear local-lattice likelihood targets with complete support.

    GT must lie inside the actual closed query square, have native/feature
    support, and every nonzero bilinear stencil vertex must have been queried
    validly. Mere nonempty window or a nearby valid peak is insufficient.
    Prediction validity/error does NOT decide this scale's supervision mask.
    """
    d = stage['diagnostics'];centers = d['query_centers'].detach()
    offset = d['offset_xy_original_px'];mask = d['sample_valid']
    side = int(round(len(offset)**.5))
    if side*side!=len(offset) or side<2:
        raise ValueError('Square local lattice required')
    low = offset.amin(0);high = offset.amax(0)
    spacing = (high-low)/(side-1)
    if not (spacing>0).all():
        raise ValueError('Positive local lattice spacing required')
    finite = torch.isfinite(gt_xy).all(-1)
    safe_gt = torch.where((gt_valid & finite)[...,None],gt_xy.detach(),0.)
    delta = safe_gt[:,:,None]-centers
    inside = ((delta>=low)&(delta<=high)).all(-1)
    index = ((delta-low)/spacing).clamp(0,side-1)
    lo = index.floor().long();hi = (lo+1).clamp_max(side-1);fraction = index-lo
    target = torch.zeros_like(d['probability'])
    for x,wx in [(lo[...,0],1-fraction[...,0]),(hi[...,0],fraction[...,0])]:
        for y,wy in [(lo[...,1],1-fraction[...,1]),(hi[...,1],fraction[...,1])]:
            target.scatter_add_(-1,(y*side+x)[...,None],(wx*wy)[...,None])
    lattice_support = (target*mask).sum(-1)>=1-1e-6
    _,feature_support = sample_feature(target_field['feature'].detach(),safe_gt,target_field['geometry'],target_field['valid'])
    native_support = sample_support(target_field['native_support'],safe_gt,target_field['geometry'].image_hw)
    base = d['input_valid'] & gt_valid[...,None] & finite[...,None]
    gt_support = (feature_support & native_support)[...,None]
    reachable = base & inside & gt_support & lattice_support
    target = torch.where(reachable[...,None],target,0.)
    return dict(reachable=reachable,inside_window=inside,gt_supported=gt_support.expand_as(base),
        lattice_supported=lattice_support,target_probability=target,
        delta_target=torch.where(base[...,None],delta,0.),centers=centers,
        eligible=base,unreachable_window=base & ~inside,
        unreachable_support=base & inside & ~(gt_support & lattice_support))


def pair_mean(values, keep):
    """Equal average per supervised image pair; all its positive slots count.

    Empty pairs are excluded. Empty batches yield differentiable finite zero.
    """
    counts = keep.flatten(1).sum(-1)
    per_pair = torch.where(keep,values,0.).flatten(1).sum(-1)/counts.clamp_min(1)
    return per_pair[counts>0].mean() if (counts>0).any() else values.sum()*0.


def supervised_loss(output, gt_xy, gt_valid, config):
    if gt_xy.shape!=(*output['xy128'].shape[:2],2) or gt_valid.shape!=gt_xy.shape[:2] or gt_valid.dtype!=torch.bool:
        raise ValueError('Expected gt_xy[B,N,2] and boolean gt_valid[B,N]')
    if not torch.isfinite(gt_xy[gt_valid]).all():
        raise ValueError('Nonfinite supervised GT')
    safe_gt = torch.where(gt_valid[...,None],gt_xy.detach(),0.)
    labels = {};terms = {};stage_loss = []
    for stage in ['128','256']:
        state = output['stage'+stage]
        label = stage_targets(state,output['stage_features'][stage]['sar'],safe_gt,gt_valid)
        labels[stage] = label;keep = label['reachable']
        evidence=state['diagnostics'];allowed=evidence['sample_valid']
        logits=evidence['clean_cost']/evidence['temperature']
        safe=torch.where(allowed.any(-1,keepdim=True),logits.masked_fill(~allowed,-torch.inf),0.)
        log_probability=torch.log_softmax(safe,dim=-1)
        ce=-(label['target_probability']*torch.where(allowed,log_probability,0.)).sum(-1)
        # Include the transferred residual at 256. Mask by reachability of the
        # QUERY, not correctness/validity of this head's proposed coordinate.
        proposed = (output['final']['diagnostics']['predicted_xy_unmasked'] if stage=='256'
                    else state['diagnostics']['predicted_xy_unmasked'])
        coordinate = F.smooth_l1_loss(proposed,safe_gt[:,:,None].expand_as(proposed),
            reduction='none',beta=float(config['smooth_l1_beta_px'])).sum(-1)
        terms['likelihood'+stage] = pair_mean(ce,keep)
        terms['coordinate'+stage] = pair_mean(coordinate,keep)
        stage_loss.append(float(config['likelihood_weight'])*terms['likelihood'+stage]+
                          float(config['coordinate_weight'])*terms['coordinate'+stage])
    loss = sum(stage_loss)
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite local adaptation loss')
    # 128 is frozen in both first-version modes. Count actual supervised
    # trainable 256 queries, not the frozen128 diagnostic, for skip/update.
    supervised = int(labels['256']['reachable'].sum())
    return loss,dict(labels=labels,loss_components={k:float(v.detach()) for k,v in terms.items()},
        skip_update=supervised==0,trainable_supervised_candidates=supervised,
        stage128_frozen=True,quality_loss=None,quality_policy='diagnostic_only')


def _ratio(num,den):
    return num/den if den else None


def _distribution(value,mask):
    data=value[mask].float()
    if not data.numel():return dict(count=0,median=None,p95=None,mean=None)
    return dict(count=int(data.numel()),median=float(data.median()),
        p95=float(torch.quantile(data,.95)),mean=float(data.mean()))


@torch.no_grad()
def candidate_diagnostics(output, candidate_xy, candidate_valid, gt_xy, gt_valid,
                          detail, positive_radius_px=8., unchanged_tolerance_px=1e-4):
    """Return denominators and multi-positive masks; never select/reject by GT."""
    safe_gt=torch.where(gt_valid[...,None],gt_xy,0.)
    base=candidate_valid & gt_valid[...,None]
    errors=dict(coarse=(torch.where(candidate_valid[...,None],candidate_xy,0.)-safe_gt[:,:,None]).norm(dim=-1),
        stage128=(output['xy128']-safe_gt[:,:,None]).norm(dim=-1),
        stage256=(output['refined_xy']-safe_gt[:,:,None]).norm(dim=-1))
    positive=base & (errors['coarse']<=positive_radius_px)
    result=dict(supervised_sources=int(gt_valid.sum()),candidate_opportunities=int(base.sum()),
        positive_candidate_count=int(positive.sum()),multi_positive_sources=int((positive.sum(-1)>1).sum()),
        quality_policy='diagnostic_only; no learned gate or loss',stages={})
    for stage,after,before,valid in [('128','stage128','coarse',output['stage128']['refined_valid']),
                                   ('256','stage256','stage128',output['refined_valid'])]:
        label=detail['labels'][stage];reachable=label['reachable']
        opportunities=label['eligible'];usable=base & valid
        # Improvements are paired only where a coordinate exists both before
        # and after. Invalid outputs are counted separately, never as 0px.
        comparison=usable & (candidate_valid if stage=='128' else output['stage128']['refined_valid'])
        difference=errors[after]-errors[before]
        den=int(comparison.sum());reachden=int(opportunities.sum())
        result['stages'][stage]=dict(candidate_opportunities=reachden,reachable=int(reachable.sum()),
            reachable_rate=_ratio(int(reachable.sum()),reachden),
            outside_window=int(label['unreachable_window'].sum()),invalid_gt_or_lattice_support=int(label['unreachable_support'].sum()),
            reachable_source_count=int(reachable.any(-1).sum()),
            reachable_source_coverage=_ratio(int(reachable.any(-1).sum()),int(gt_valid.sum())),
            valid_after=int(usable.sum()),invalid_after=int((base&~valid).sum()),
            error_all_valid=_distribution(errors[after],usable),error_reachable_valid=_distribution(errors[after],usable&reachable),
            paired_count=den,improved=int((comparison&(difference < -unchanged_tolerance_px)).sum()),
            worsened=int((comparison&(difference > unchanged_tolerance_px)).sum()),
            unchanged=int((comparison&(difference.abs()<=unchanged_tolerance_px)).sum()),
            improved_rate=_ratio(int((comparison&(difference < -unchanged_tolerance_px)).sum()),den),
            worsened_rate=_ratio(int((comparison&(difference > unchanged_tolerance_px)).sum()),den))
    quality=output['local_quality'];mask=base & output['refined_valid']
    # Saved joint counts allow inspecting quality/error/reachability without a
    # threshold entering inference. Frozen local quality can be uncalibrated.
    result['quality_error_bins']=[]
    for lo,hi in [(0.,.25),(.25,.5),(.5,.75),(.75,1.000001)]:
        keep=mask & (quality>=lo)&(quality<hi)
        result['quality_error_bins'].append(dict(low=lo,high=hi,count=int(keep.sum()),
            error=_distribution(errors['stage256'],keep),reachable256=int((keep&detail['labels']['256']['reachable']).sum())))
    return dict(summary=result,positive_candidate=positive,errors=errors,
                reachable128=detail['labels']['128']['reachable'],reachable256=detail['labels']['256']['reachable'])
