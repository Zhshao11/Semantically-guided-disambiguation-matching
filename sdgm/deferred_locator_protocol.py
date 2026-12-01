"""Shared frozen A inputs and inference controls for locator adaptation."""
from dataclasses import replace

import torch

from .coarse import apply_affine,sample_support,spatial_candidates
from .deferred_contracts import FeatureGeometry
from .deferred_refinement import exposed_pyramid


@torch.no_grad()
def frozen_inputs(model, batch, query_indices=None):
    """Frozen raw features and exactly the same A4 pool as prepare_matching.

    No candidate coordinate is generated from GT. GT is returned separately for
    the loss. No hypothesis sampler or model2/R/semantic weights are involved.
    """
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Encoder must be frozen and in eval mode')
    pyramid=exposed_pyramid(model,batch['optical'],batch['sar'])
    target_valid=sample_support(batch['target_support'],model.target_pixel_xy,model.image_hw)
    pool=spatial_candidates(pyramid['scores'],target_valid,model.target_pixel_xy,count=4,nms_radius_px=24.)
    source=model.source_pixel_xy
    source_valid=sample_support(batch['source_support'],source,model.image_hw)
    valid=pool['valid'] & source_valid[...,None]
    if query_indices is None:query_indices=torch.arange(len(source),device=source.device)
    source=source[query_indices][None].expand(len(batch['optical']),-1,-1)
    source_valid=source_valid[:,query_indices]
    truth=apply_affine(batch['matrix'],source[0])
    truth_finite=torch.isfinite(truth).all(-1)
    safe_truth=torch.where(truth_finite[...,None],truth,0.)
    gt_valid=source_valid & truth_finite & sample_support(batch['target_support'],safe_truth,model.image_hw)
    geometry={stage:{side:FeatureGeometry(model.image_hw,(256//stride,256//stride),
              (stride,stride),((stride-1)/2,(stride-1)/2)) for side in ['optical','sar']}
              for stage,stride in [('128',2),('256',1)]}
    args=dict(F_o128=pyramid['optical2'],F_s128=pyramid['sar2'],
        F_o256=pyramid['optical1'],F_s256=pyramid['sar1'],source_xy=source,
        candidate_xy=pool['pixel_xy'][:,query_indices],candidate_valid=valid[:,query_indices],
        feature_geometry=geometry,source_context=dict(source_valid=source_valid,
            source_support=batch['source_support'],target_support=batch['target_support']))
    return args,dict(gt_xy=truth,gt_valid=gt_valid,
        candidate_id=pool['indices'][:,query_indices],candidate_score=pool['scores'][:,query_indices])


def evidence_control(prepared, kind, seed):
    """Inference-only evidence ablation; keep images, masks, pool/IDs unchanged.

    flat: same unit-vector descriptors on each supported location on both sides.
    spatial_shuffle: independently permute supported SAR cells per image/scale.
    Neither control uses GT or modifies candidate/hypothesis coordinates.
    """
    if kind not in ('unaltered','flat','spatial_shuffle'):
        raise ValueError('Unsupported evidence control')
    if kind=='unaltered':return prepared
    generator=torch.Generator().manual_seed(seed)
    features={}
    for stage in ['128','256']:
        features[stage]={}
        for side in ['optical','sar']:
            field=prepared.stage_features[stage][side]
            value=field['feature'].clone()
            if kind=='flat':
                value.zero_();value[:,0]=1.
            elif side=='sar':
                for batch in range(len(value)):
                    indices=torch.nonzero(field['valid'][batch,0].flatten()).flatten()
                    order=torch.randperm(len(indices),generator=generator).to(indices.device)
                    value[batch].flatten(1)[:,indices]=field['feature'][batch].flatten(1)[:,indices[order]]
            features[stage][side]={**field,'feature':value}
    return replace(prepared,stage_features=features,
        metadata={**prepared.metadata,'evidence_control':kind,'evidence_control_seed':seed})


@torch.no_grad()
def compare_three_paths(prepared, pool, locator, config, numerics, estimator_config):
    """One locator and exact shared initial A/pool; caller owns evaluation policy.

    This is not a dataset-evaluation entry and cannot choose a checkpoint. The
    new adapter explicitly disables local-quality decisions for ALL three paths.
    """
    from .deferred_pipeline import run_prepared
    if config!=locator.config:
        raise ValueError('Use the actual adapter config, including diagnostic-only quality policy')
    locator.eval()
    return {mode:run_prepared(prepared,locator,mode,config,numerics,estimator_config,
                pool=pool,sampling_context=config['sampling_context'])
            for mode in ['single_candidate','multi_early','multi_late_shared']}


@torch.no_grad()
def comparison_diagnostics(prepared, results, gt_xy, gt_valid, registration_rmse_px=None):
    """Offline candidate/quality-to-fit records for a future approved evaluation.

    Registration RMSE must come from the caller's FIXED full registration
    protocol; it is not replaced by errors at the training source queries.
    All failed/rejected image pairs remain in the denominator. No GT changes a
    candidate, hypothesis, chosen correspondence or fit result here.
    """
    import math
    from .deferred_locator_training import stage_targets,candidate_diagnostics
    bank=prepared.bank;report={}
    for mode,result in results.items():
        quality=result['stage256']['diagnostics']['quality_probability']
        output=dict(stage128=result['stage128'],xy128=result['stage128']['refined_xy'],
            refined_xy=result['stage256']['refined_xy'],refined_valid=result['refined_valid'],
            local_quality=quality)
        labels={stage:stage_targets(result['stage'+stage],prepared.stage_features[stage]['sar'],gt_xy,gt_valid)
                for stage in ['128','256']}
        candidate=candidate_diagnostics(output,bank.candidate_xy_coarse,bank.effective_valid,
            gt_xy,gt_valid,dict(labels=labels))
        pairs=[]
        supplied=None if registration_rmse_px is None else registration_rmse_px[mode]
        if supplied is not None and len(supplied)!=len(bank.source_xy):raise ValueError('One registration RMSE per attempted pair required')
        for batch in range(len(bank.source_xy)):
            valid=bool(result['final_valid'][batch]);rmse=None if supplied is None else supplied[batch]
            if rmse is not None and (not math.isfinite(rmse) or rmse<0):raise ValueError('Finite nonnegative RMSE or explicit None required')
            success=None if supplied is None else bool(valid and rmse is not None and rmse<=3.)
            point=gt_valid[batch,:,None]&result['refined_valid'][batch]
            bins=[]
            for lo,hi in [(0.,.25),(.25,.5),(.5,.75),(.75,1.000001)]:
                keep=point&(quality[batch]>=lo)&(quality[batch]<hi)
                values=candidate['errors']['stage256'][batch][keep]
                bins.append(dict(low=lo,high=hi,count=int(keep.sum()),
                    coordinate_error_mean=float(values.mean()) if values.numel() else None,
                    reachable256=int((keep&labels['256']['reachable'][batch]).sum()),
                    final_fit_valid=valid,registration_success_le3px=success))
            supervised=int(gt_valid[batch].sum());fit=int((result['fit_eligible'][batch]&gt_valid[batch]).sum())
            pairs.append(dict(sample_id=bank.sample_ids[batch],final_fit_valid=valid,
                failure_reason=result['failure_reason'][batch],fit_eligible_total=int(result['fit_eligible'][batch].sum()),
                fit_eligible_supervised=fit,fit_eligible_rate_supervised=fit/supervised if supervised else None,
                registration_rmse_px=rmse,registration_success_le3px=success,quality_bins=bins,
                backend_calls_scope='see result backend_calls, all attempts included'))
        report[mode]=dict(candidate_summary=candidate['summary'],pairs=pairs,attempted_pairs=len(pairs),
            operational_failures=sum(not r['final_fit_valid'] for r in pairs),
            success_count=None if supplied is None else sum(r['registration_success_le3px'] for r in pairs),
            success_rate_all_pairs=(sum(r['registration_success_le3px'] for r in pairs)/len(pairs) if supplied is not None and pairs else None),
            total_backend_calls=result['backend_calls'],post_preparation_timings=result['timings'],
            timing_scope='shared preparation excluded; full independently encoded cost must be reported separately')
    return report
