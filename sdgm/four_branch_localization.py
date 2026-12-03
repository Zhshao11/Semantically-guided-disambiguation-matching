"""Frozen external per-slot adapter for the unchanged mature64/128 locator.

No GT, candidate generation, branch competition, optimizer or learned module.
"""
import copy
import time

import numpy as np
import torch

from .geometry import homogeneous
from .multicandidate_geometry import choose_after_refinement,robust_affine


@torch.inference_mode()
def refine_one_branch(refiner,maps,source_xy,initial_xy,input_valid,source_support,target_support,chunk):
    """Compact source rows only; original pointwise locator and windows intact."""
    n=source_xy.shape[1];ids=torch.nonzero(input_valid,as_tuple=False).flatten()
    result={key:np.zeros((n,2),dtype=np.float32) for key in ['first','refined','second_soft','residual']}
    result.update({key:np.zeros(n,dtype=bool) for key in ['valid','stage4_active','stage2_active']})
    result.update({key:np.zeros(n,dtype=np.float32) for key in ['probability','stage4_peak_probability','stage2_peak_probability']})
    result.update({key:np.zeros(n,dtype=np.int16) for key in ['stage4_window_support','stage2_window_support']})
    for begin in range(0,len(ids),chunk):
        index=ids[begin:begin+chunk]
        local=refiner(maps,source_xy[:,index],initial_xy[None,index,None],
            torch.ones((1,len(index),1),device=source_xy.device,dtype=torch.bool),source_support,target_support)
        ix=index.cpu().numpy()
        for key in ['first','refined','residual']:result[key][ix]=local[key][0,:,0].cpu().numpy()
        result['second_soft'][ix]=(local['refined']-local['residual'])[0,:,0].cpu().numpy()
        result['valid'][ix]=local['valid'][0,:,0].cpu().numpy()
        result['probability'][ix]=local['probability'][0,:,0].cpu().numpy()
        for stage in ['stage4','stage2']:
            result[stage+'_active'][ix]=local[stage]['active'][0,:,0].cpu().numpy()
            result[stage+'_window_support'][ix]=local[stage]['valid'][0,:,0].sum(-1).cpu().numpy()
            result[stage+'_peak_probability'][ix]=local[stage]['prob'][0,:,0].amax(-1).cpu().numpy()
    return result


def filter_and_fit(source,target,valid,quality,coarse,foundation):
    """Exactly the old selection/fit calls, with ONE fixed branch and K=1."""
    geometry=foundation['geometry']
    selected=choose_after_refinement(source,target[:,None],valid[:,None],quality[:,None],
        dict(matrices=[homogeneous(coarse)]),geometry,foundation['refiner']['confidence_threshold'])
    accepted=selected['accepted']
    final=robust_affine(source[accepted],target[accepted],quality[accepted],geometry,geometry['seed']+1)
    inliers=np.zeros(len(source),dtype=bool)
    if len(final.get('inliers',[])):
        assert len(final['inliers'])==int(accepted.sum())
        inliers[accepted]=np.asarray(final['inliers'],dtype=bool)
    return selected,final,inliers


@torch.inference_mode()
def localize_four(refiner,maps,source_xy,candidate_xy,coarse_transform,coarse_valid,
                  selected_candidate,selected_valid,source_valid,source_support,target_support,foundation):
    """B=1, four fixed slots. Only A_h*x is used as that branch query center.

    Original selected candidates remain diagnostic correspondences; generator
    masks/choices are never overwritten. Every final fit has <=one edge/source.
    """
    if source_xy.ndim!=3 or len(source_xy)!=1:raise ValueError('One image pair per per-branch adapter')
    n=source_xy.shape[1]
    if coarse_transform.shape!=(4,2,3) or coarse_valid.shape!=(4,) or selected_valid.shape!=(4,n):raise ValueError('Four fixed slots required')
    source=source_xy[0].cpu().numpy();cv=coarse_valid.cpu().numpy();matrices=coarse_transform.cpu().numpy()
    arrays=dict(source_xy=source.copy(),coarse_transform=matrices.copy(),coarse_valid=cv.copy(),
        generator_selected_candidate=selected_candidate.cpu().numpy().copy(),generator_selected_valid=selected_valid.cpu().numpy().copy(),
        final_transform=np.zeros((4,2,3),np.float64),final_valid=np.zeros(4,bool),
        initial_query_xy=np.zeros((4,n,2),np.float32),original_selected_xy=np.zeros((4,n,2),np.float32),
        locator_input_valid=np.zeros((4,n),bool),fit_accepted=np.zeros((4,n),bool),backend_inliers=np.zeros((4,n),bool),
        refit_before_transform=np.zeros((4,2,3),np.float64),refit_before_valid=np.zeros(4,bool))
    statuses=[]
    for h in range(4):
        # Safe placeholders for invalid branches; not a copied/coarse fallback.
        status=dict(branch=h+1,localization_status='not_run',fit_status='not_run',failure_reason=None,
            localization_completed=False,fit_eligible=False,backend_called=False,backend_fit_success=False,final_transform_valid=False,
            generated_accepted_sources=int(selected_valid[h].sum()),locator_inputs=0,localized_correspondences=0,fit_inputs=0,
            refit_before_status='not_run',refit_before_backend_called=False,localization_seconds=0.,primary_fit_seconds=0.,conditional_refit_seconds=0.)
        empty={key:np.zeros((n,2),np.float32) for key in ['first','refined','second_soft','residual']}
        empty.update({key:np.zeros(n,bool) for key in ['valid','stage4_active','stage2_active']})
        empty.update({key:np.zeros(n,np.float32) for key in ['probability','stage4_peak_probability','stage2_peak_probability']})
        empty.update({key:np.zeros(n,np.int16) for key in ['stage4_window_support','stage2_window_support']})
        local=copy.deepcopy(empty)
        if not bool(cv[h]):status['failure_reason']='coarse_invalid'
        elif not np.isfinite(matrices[h]).all():status['failure_reason']='coarse_nonfinite'
        else:
            centers=torch.einsum('ij,nj->ni',coarse_transform[h,:,:2],source_xy[0])+coarse_transform[h,:,2]
            arrays['initial_query_xy'][h]=centers.cpu().numpy()
            ids=selected_candidate[h].clamp(0,3)
            original=candidate_xy[0,torch.arange(n,device=ids.device),ids]
            arrays['original_selected_xy'][h]=original.cpu().numpy()
            active=selected_valid[h]&source_valid[0]&torch.isfinite(source_xy[0]).all(-1)&torch.isfinite(centers).all(-1)
            arrays['locator_input_valid'][h]=active.cpu().numpy();status['locator_inputs']=int(active.sum())
            if not active.any():status['failure_reason']='no_valid_branch_queries'
            else:
                local_start=time.perf_counter()
                local=refine_one_branch(refiner,maps,source_xy,centers,active,source_support,target_support,foundation['refiner']['chunk_queries'])
                status['localization_seconds']=time.perf_counter()-local_start
                status['localization_completed']=True;status['localized_correspondences']=int(local['valid'].sum())
                status['localization_status']='completed' if local['valid'].any() else 'completed_no_valid_correspondences'
                fit_start=time.perf_counter()
                selected,final,inliers=filter_and_fit(source,local['refined'],local['valid'],local['probability'],matrices[h],foundation)
                status['primary_fit_seconds']=time.perf_counter()-fit_start
                accepted=selected['accepted'];arrays['fit_accepted'][h]=accepted;arrays['backend_inliers'][h]=inliers
                status.update(selection_status=selected['reason'],fit_inputs=int(accepted.sum()),backend_called=True,
                    fit_eligible=int(accepted.sum())>=foundation['geometry']['minimum_inliers'],
                    fit_status=final['reason'],backend_fit_success=bool(final['valid']),backend_diagnostics=final)
                if final['valid']:
                    matrix=np.asarray(final['matrix'],dtype=np.float64)[:2]
                    finite=bool(np.isfinite(matrix).all())
                    arrays['final_transform'][h]=matrix;arrays['final_valid'][h]=finite
                    status['final_transform_valid']=finite
                    status['failure_reason']=None if finite else 'final_nonfinite'
                else:status['failure_reason']='fit:'+final['reason']
                # Conditional diagnostic: identical final eligibility and quality,
                # same backend seed/budget; replace only target coordinates.
                diagnostic_start=time.perf_counter()
                before=robust_affine(source[accepted],arrays['original_selected_xy'][h,accepted],local['probability'][accepted],
                    foundation['geometry'],foundation['geometry']['seed']+1)
                status['conditional_refit_seconds']=time.perf_counter()-diagnostic_start
                status['refit_before_status']=before['reason'];status['refit_before_backend_called']=True
                status['refit_before_diagnostics']=before
                if before['valid']:
                    arrays['refit_before_transform'][h]=np.asarray(before['matrix'])[:2]
                    arrays['refit_before_valid'][h]=np.isfinite(arrays['refit_before_transform'][h]).all()
        for key,value in local.items():
            field='locator_'+key
            if field not in arrays:arrays[field]=np.zeros((4,*value.shape),dtype=value.dtype)
            arrays[field][h]=value
        statuses.append(status)
    return dict(arrays=arrays,statuses=statuses,
        branch_semantics='fixed slots; original legacy64/128 per-branch local evidence; no branch selection',
        refit_before_interpretation='same final eligibility/quality weights; replace refined targets by original chosen candidate targets; conditional coordinate diagnostic, not standalone no-localization pipeline')
