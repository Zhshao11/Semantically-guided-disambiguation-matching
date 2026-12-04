"""Detached, optional, GT-only offline analysis. Never imported by inference."""
from pathlib import Path
import json

import numpy as np
import torch

from .cardinality_control import sha256
from .four_branch_geometry import project
from .cardinality_zero_update import single_projection_diagnostics


def array_tree(value, prefix='', result=None):
    result = {} if result is None else result
    if isinstance(value, torch.Tensor):
        result[prefix] = value.detach().cpu().numpy()
    elif isinstance(value, np.ndarray):
        result[prefix] = value
    elif isinstance(value, dict):
        for key,item in value.items():
            array_tree(item, prefix+'__'+key if prefix else key, result)
    return result


def rank(scores, valid):
    # Equal scores have equal ranks; IDs are never used as semantic inputs.
    return ((scores[...,None,:] > scores[...,:,None]) & valid[...,None,:]).sum(-1)+1


def chosen_correct(logits, correct):
    k=correct.shape[-1];choice=logits.argmax(-1)
    return (choice<k) & correct.gather(-1,choice.clamp_max(k-1)[...,None]).squeeze(-1), choice


def grid_coverage(source, keep):
    grid=(source/256*8).long().clamp(0,7)
    cells=grid[...,1]*8+grid[...,0]
    result=torch.zeros(64,dtype=torch.long,device=source.device)
    result.scatter_add_(0,cells,keep.long())
    return result


def pair_diagnostics(output, baseline, raw, active, local, terminal, meta, index,
                     gt, controls, control_valid, *, radius_px=2., enabled=True):
    """Radius is a clearly recorded offline protocol, not a training label."""
    if not enabled:
        return None, None
    i=index;k=4
    cv=raw['candidate_valid'][i] & raw['source_valid'][i,:,None]
    truth=project(gt[i:i+1,:2].double()[:,None],raw['source_xy'][i:i+1].double())[0,0]
    distance_raw=(raw['candidate_xy'][i].double()-truth[:,None]).norm(dim=-1)
    distance_active=(active['candidate_xy'][i].double()-truth[:,None]).norm(dim=-1)
    correct_raw=cv & (distance_raw<=radius_px)
    correct_active=cv & (distance_active<=radius_px)
    base_logits=baseline['final_logits'][i,0]
    initial=output['initial_logits'][i,0]
    final=output['final_logits'][i,0]
    before_scores=output['diagnostics']['scores_before_adjustment'][i,0]
    before=torch.cat([before_scores,initial[:,-1:]],-1)
    base_ok,base_choice=chosen_correct(base_logits,correct_raw)
    stages={}
    arrays=dict(source_xy=raw['source_xy'][i],candidate_xy_raw=raw['candidate_xy'][i],
        candidate_xy_active=active['candidate_xy'][i],candidate_valid_raw=cv,
        source_id=torch.as_tensor(meta['source_ids'][i],device=cv.device),candidate_id=torch.as_tensor(meta['candidate_ids'][i],device=cv.device),
        truth_xy=truth,distance_raw_px=distance_raw,distance_active_px=distance_active,
        correct_raw=correct_raw,correct_active=correct_active,
        original_retrieval_score=raw['candidate_logits'][i],baseline_choice=base_choice,
        edge_feature_mean=output['edge_features'][i].mean(-1),edge_feature_norm=output['edge_features'][i].norm(dim=-1),
        soft_affine=output['affine_soft'][i,0],hard_affine=output['affine_hard'][i,0],
        first_affine=output['diagnostics']['initial_affine_soft'][i,0],
        raw_coverage_grid8=grid_coverage(raw['source_xy'][i],correct_raw.any(-1)),
        active_coverage_grid8=grid_coverage(raw['source_xy'][i],correct_active.any(-1)))
    previous=base_ok
    first_loss=torch.full_like(base_choice,-1)
    for step,(name,logits) in enumerate([('before_support',before),('after_correction',initial),('after_feedback',final)]):
        good,choice=chosen_correct(logits,correct_active)
        keep=cv & (choice<k)[:,None]
        arrays.update({name+'_logits':logits,name+'_ranks':rank(logits[:,:4],cv),name+'_choice':choice,
                       name+'_correct_grid8':grid_coverage(raw['source_xy'][i],good)})
        first_loss=torch.where((first_loss<0)&previous&~good,step,first_loss)
        chosen_was_raw_correct=(choice<k)&correct_raw.gather(-1,choice.clamp_max(k-1)[...,None]).squeeze(-1)
        recover=(~base_ok)&good&chosen_was_raw_correct
        stages[name]=dict(correct_unique_sources=int(good.sum()),recovered_baseline_nonwinner=int(recover.sum()),
                          lost_baseline_correct=int((base_ok&~good).sum()),rejected_sources=int((choice==4).sum()),
                          changed_choice=int((choice!=base_choice).sum()))
        previous=good
    arrays['first_lost_stage_index']=first_loss
    # Preserve B1 neighbor/B2 factor identities as arrays, bound to pair metadata.
    mechanism=output['diagnostics']['mechanism']
    mechanism_arrays=array_tree(mechanism)
    for key,value in mechanism_arrays.items():
        if value.ndim and value.shape[0]==len(raw['source_xy']):
            arrays['mechanism__'+key]=value[i]
    if 'supporting_source_indices' in mechanism:
        ix=mechanism['supporting_source_indices'][i]
        arrays['support_source_ids']=arrays['source_id'][ix]
        arrays['support_source_xy']=raw['source_xy'][i][ix]
    if 'triangle_indices' in mechanism:
        ix=mechanism['triangle_indices'][i]
        arrays['triangle_source_ids']=arrays['source_id'][ix]
        slots=mechanism['best_anchor_candidate_slots'][i]  # N,T,K,3
        arrays['triangle_best_candidate_ids']=torch.as_tensor(meta['candidate_ids'][i],device=slots.device)[
            ix[:,:,None,:].expand_as(slots),slots]
    if local is not None:
        for key in ['candidate_xy_refined','refine_valid','active_from_refined','initial_centers','evidence']:
            arrays[key]=local[key][i]
        for stage in ['stage4','stage2']:
            for key in ['positions','valid','prob','active']:
                arrays[stage+'_'+key]=local[stage][key][i]
        positions=local['stage4']['positions'][i]
        arrays['gt_in_initial_window']=(truth[:,None]>=positions.amin(-2)).all(-1)&(truth[:,None]<=positions.amax(-2)).all(-1)&cv
        arrays['initial_error_bins']=torch.bucketize(distance_raw,truth.new_tensor([2.,8.,16.,32.]))
    source_count=raw['source_xy'].shape[1]
    accepted=np.zeros(source_count,bool) if terminal['selected'] is None else terminal['selected']['accepted']
    inliers=np.zeros(source_count,bool) if terminal['inliers'] is None else terminal['inliers']
    arrays.update(fit_eligible_mask=accepted,terminal_inlier_mask=inliers)
    final_transform=np.zeros((2,3))
    final_valid=bool(terminal['final'] and terminal['final']['valid'])
    if final_valid:final_transform=np.asarray(terminal['final']['matrix'])[:2]
    arrays['final_transform']=final_transform
    if terminal.get('localized') is not None:
        for key,value in terminal['localized'].items():
            if isinstance(value,(np.ndarray,torch.Tensor)):
                arrays['terminal_locator__'+key]=value
        if 'initial_xy' in terminal and terminal['initial_xy'] is not None:
            arrays['terminal_initial_query_xy']=terminal['initial_xy']
        refined=torch.as_tensor(terminal['localized']['refined'],device=truth.device,dtype=torch.float64)
        refined_valid=torch.as_tensor(terminal['localized']['valid'],device=truth.device)
        localized_correct=refined_valid & ((refined-truth).norm(dim=-1)<=radius_px)
        arrays['terminal_local_correct']=localized_correct
        arrays['terminal_correct_grid8']=grid_coverage(raw['source_xy'][i],localized_correct)
        stages['after_mature_locator']=dict(correct_unique_sources=int(localized_correct.sum()),
            qualified_correct_unique_sources=int((localized_correct&torch.as_tensor(accepted,device=truth.device)).sum()),
            inlier_correct_unique_sources=int((localized_correct&torch.as_tensor(inliers,device=truth.device)).sum()))
    arrays['control_xy']=controls[i];arrays['control_valid']=control_valid[i]
    keep=control_valid[i]
    final_error=None
    if final_valid and keep.any():
        f=torch.as_tensor(final_transform,device=truth.device,dtype=torch.float64)[None,None]
        pred=project(f,controls[i:i+1].double())[0,0]
        target=project(gt[i:i+1,:2].double()[:,None],controls[i:i+1].double())[0,0]
        final_error=float((pred[keep]-target[keep]).square().sum(-1).mean().sqrt())
    projection=single_projection_diagnostics(output,i,gt,controls,control_valid)
    row=dict(pair_id=meta['sample_ids'][i],source_count=source_count,
        candidate_diagnostic_radius_px=radius_px,diagnostic_label_status='requested 2px offline; training label protocol pending review',
        candidate_recovery_definition='selected identity was already raw-correct, baseline selected edge was not correct, active selected edge is correct',
        raw_correct_candidates=int(correct_raw.sum()),raw_correct_unique_sources=int(correct_raw.any(-1).sum()),
        active_correct_unique_sources=int(correct_active.any(-1).sum()),stages=stages,
        accepted_sources=int(accepted.sum()),terminal_inliers=int(inliers.sum()),backend_calls=terminal['backend_calls'],
        final_valid=final_valid,final_rmse_px=final_error,final_success=bool(final_error is not None and final_error<=3.),
        failure_stage=terminal['failure_stage'] if not final_valid else (None if final_error is not None and final_error<=3 else 'unknown_valid_output_error'),
        projection=projection,coarse_success=bool(projection['hard_GT_RMSE_px'] is not None and projection['hard_GT_RMSE_px']<=3),
        train_label_policy='pending review; B3 no original loss evaluated',
        correct_radius_is_not_original_8px_loss=True)
    return row,arrays


def export_pair(directory,row,arrays,metadata):
    """Array hash + exact config/identity metadata hash, always allow_pickle=False."""
    directory=Path(directory);directory.mkdir(exist_ok=True,parents=True)
    converted=array_tree(arrays)
    np.savez_compressed(directory/'candidates.npz',**converted)
    binding=dict(pair_id=row['pair_id'],arrays_sha256=sha256(directory/'candidates.npz'),**metadata)
    text=json.dumps(binding,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n'
    (directory/'metadata.json').write_text(text)
    row=dict(row,arrays=str(directory/'candidates.npz'),arrays_sha256=binding['arrays_sha256'],
             metadata_sha256=sha256(directory/'metadata.json'))
    return row
