"""Offline local-response diagnostics. GT never enters inference decisions."""
import torch

from .deferred_locator_training import stage_targets


@torch.no_grad()
def response_diagnostics(stage,target_field,gt_xy,gt_valid,radius_px=3.,tie_atol=1e-6):
    d=stage['diagnostics'];labels=stage_targets(stage,target_field,gt_xy,gt_valid)
    centers=d['query_centers'];positions=centers[...,None,:]+d['offset_xy_original_px']
    valid=d['sample_valid'];score=d['clean_cost'];prob=d['probability']
    available=valid.any(-1)
    safe_score=score.masked_fill(~valid,-torch.inf)
    index=safe_score.argmax(-1);peak=positions.gather(-2,index[...,None,None].expand(*index.shape,1,2)).squeeze(-2)
    maximum=safe_score.amax(-1)
    ties=valid&(score>=maximum[...,None]-tie_atol)
    distance=(positions-gt_xy[:,:,None,None]).norm(dim=-1)
    neighbor=valid&(distance<=radius_px)&gt_valid[:,:,None,None]
    has_neighbor=neighbor.any(-1)
    gtmax=score.masked_fill(~neighbor,-torch.inf).amax(-1)
    gt_mass=(prob*neighbor).sum(-1)
    # Bilinear target stencil uses the exact actually queried positions.
    stencil=labels['target_probability'];stencil_mean=(stencil*score).sum(-1)
    nan=torch.full_like(maximum,torch.nan)
    return dict(query_center=centers,predicted_before_output_mask=d['predicted_xy_unmasked'],
        window_gt_inside=labels['inside_window'],gt_native_feature_supported=labels['gt_supported'],
        gt_lattice_supported=labels['lattice_supported'],gt_reachable=labels['reachable'],
        query_input_valid=d['input_valid'],valid_sample_count=valid.sum(-1),
        peak_available=available,peak_xy=torch.where(available[...,None],peak,torch.nan),
        peak_score=torch.where(available,maximum,nan),peak_tie_count=ties.sum(-1),
        peak_gt_distance=torch.where(available,(peak-gt_xy[:,:,None]).norm(dim=-1),nan),
        nearest_tied_peak_gt_distance=torch.where(available,distance.masked_fill(~ties,torch.inf).amin(-1),nan),
        farthest_tied_peak_gt_distance=torch.where(available,distance.masked_fill(~ties,-torch.inf).amax(-1),nan),
        gt_neighborhood_available=has_neighbor,gt_neighborhood_max_score=torch.where(has_neighbor,gtmax,nan),
        gt_neighborhood_probability_mass=gt_mass,gt_stencil_mean_score=torch.where(labels['reachable'],stencil_mean,nan),
        gt_vs_max_margin=torch.where(has_neighbor&gt_valid[:,:,None],gtmax-maximum,nan))
