"""Four independent paths: true legacy, single, early and late/shared.

No module2/R model dependency and no GT input. New paths share one prepared
encoding/candidate bank; authentic legacy is called directly and unmodified.
"""
from dataclasses import dataclass
import json
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .coarse import sample_support,spatial_candidates
from .deferred_contracts import CandidateBank,HypothesisBank
from .deferred_refinement import exposed_pyramid
from .deferred_geometry import coverage_domain,uniform_hypothesis_pool,update_support,highest_structure,select_candidates,support_tuple
from .matching_foundation import run_matching
from .multicandidate_geometry import robust_affine


@dataclass(frozen=True)
class PreparedMatching:
    bank: CandidateBank
    stage_features: dict
    images: dict
    metadata: dict


def synchronize(device):
    if device.type=='cuda':torch.cuda.synchronize(device)


@torch.no_grad()
def prepare_matching(model,locator,optical,sar,source_support,target_support,sample_ids,config):
    if config['candidate_generator']!='A_structure_only' or config['training_enabled']:raise ValueError('Review A-only,no-training contract violated')
    if not 1<=len(optical)<=config['resource_budget']['max_batch']:raise ValueError('Preparation batch resource bound')
    if len(model.source_pixel_xy)>config['resource_budget']['max_sources']:raise ValueError('Preparation source resource bound')
    if tuple(model.image_hw)!=(256,256):raise NotImplementedError('Frozen final backend area contract is native256; geometry/local functions support other sizes independently')
    model.eval();locator.eval();device=optical.device;synchronize(device);start=time.perf_counter()
    pyramid=exposed_pyramid(model,optical,sar);synchronize(device);encoding=time.perf_counter()-start
    target_valid=sample_support(target_support,model.target_pixel_xy,model.image_hw)
    candidate=spatial_candidates(pyramid['scores'],target_valid,model.target_pixel_xy,count=4,nms_radius_px=24.)
    source_valid=sample_support(source_support,model.source_pixel_xy,model.image_hw)
    valid=candidate['valid']&source_valid[...,None]
    ids=torch.where(valid,candidate['indices'],-torch.ones_like(candidate['indices']))
    bank=CandidateBank(model.source_pixel_xy[None].expand(len(optical),-1,-1),source_valid,
        candidate['pixel_xy'],candidate['scores'],valid,ids,model.image_hw,model.image_hw,
        coverage_domain(source_support,config['coverage_grid']),tuple(sample_ids)).validate()
    features=locator.project(pyramid,source_support,target_support,model.image_hw)
    synchronize(device)
    return PreparedMatching(bank,features,dict(optical=optical,sar=sar,source_support=source_support,target_support=target_support),
        dict(encoding_calls=1,encoding_seconds=encoding,preparation_total_seconds=time.perf_counter()-start,
             stage128_shape=list(pyramid['optical2'].shape),stage256_shape=list(pyramid['optical1'].shape),
             locator_status=locator.status,raw_images_are_synthetic=None))


def make_pool(prepared,config,numerics,context,replay=None):
    return uniform_hypothesis_pool(prepared.bank,config,numerics,context,replay)


def _coarse_order(bank,pool,config):
    order=[]
    for b in range(len(bank.source_xy)):
        records=[]
        mask=bank.effective_valid[b].cpu().numpy();xy=np.where(mask[...,None],bank.candidate_xy_coarse[b].cpu().numpy(),0.)
        source=np.where(bank.source_valid[b].cpu().numpy()[...,None],bank.source_xy[b].cpu().numpy(),0.)
        for h in torch.nonzero(pool.hypothesis_valid[b]).flatten().tolist():
            stats=support_tuple(pool.hypothesis_affine_coarse[b,h].cpu().numpy(),source,xy,mask,
                bank.source_image_hw,bank.coverage_cells[b].cpu().numpy(),config['coverage_grid'],config['coarse_support_radius'],int(pool.hypothesis_id[b,h]))
            records.append((h,stats['rank_key']))
        order.append([h for h,_ in sorted(records,key=lambda x:x[1])])
    return order


def _fit(bank,coordinates,valid,confidence,selected,batch,estimator_config,threshold):
    slots=selected[batch];queries=torch.arange(len(slots),device=slots.device);safe=slots.clamp_min(0)
    eligible=(slots>=0)&bank.source_valid[batch]&valid[batch,queries,safe]&(confidence[batch,queries,safe]>=threshold)
    source=bank.source_xy[batch,eligible].cpu().numpy()
    target=coordinates[batch,queries,safe][eligible].cpu().numpy()
    weights=confidence[batch,queries,safe][eligible].cpu().numpy()
    # Exact old mathematical backend/config. Each call creates its own local
    # NumPy generator from the same documented seed, not shared global state.
    result=robust_affine(source,target,weights,estimator_config,estimator_config['seed']+1)
    return result,eligible


@torch.no_grad()
def run_prepared(prepared,locator,mode,config,numerics,estimator_config,*,pool=None,sampling_context=None):
    if mode not in ['single_candidate','multi_early','multi_late_shared']:raise ValueError('Use authentic legacy_reference for old path')
    if config['refinement_mode']!='shared':raise NotImplementedError('Only shared refinement implemented')
    if config['K']!=4 or config['H_max']!=4 or not 1<=config['proposal_attempts']<=256:raise ValueError('Review K4,H4,and at most256 attempts required')
    if config['training_enabled']:raise ValueError('Training is forbidden in this review pipeline')
    bank=prepared.bank.validate();device=bank.source_xy.device;b,n,k=bank.candidate_valid.shape
    synchronize(device);start=time.perf_counter();events=[];timings={}
    def measure(name,fn):
        synchronize(device);tick=time.perf_counter();answer=fn();synchronize(device);timings[name]=time.perf_counter()-tick;events.append(name);return answer
    if mode=='single_candidate':
        pool=HypothesisBank(torch.eye(3,device=device,dtype=bank.source_xy.dtype)[:2].expand(b,4,2,3).clone(),torch.zeros(b,4,device=device,dtype=torch.bool),torch.full((b,4),-1,device=device,dtype=torch.long),tuple(dict(single_no_hypothesis_search=True) for _ in range(b)))
        chosen=highest_structure(bank);events.append('single_candidate_selection_before128')
        active=torch.zeros_like(bank.effective_valid)
        for i in range(b):
            ids=torch.nonzero(chosen[i]>=0).flatten();active[i,ids,chosen[i,ids]]=True
    else:
        pool=measure('hypothesis_pool',lambda:make_pool(prepared,config,numerics,sampling_context,replay=pool))
        active=bank.effective_valid.clone()
        chosen=None
        if mode=='multi_early':
            order=_coarse_order(bank,pool,config);winner=[r[0] if r else -1 for r in order]
            matrix=torch.stack([pool.hypothesis_affine_coarse[i,max(h,0)] for i,h in enumerate(winner)])
            chosen=select_candidates(bank,bank.candidate_xy_coarse,active,torch.zeros_like(bank.candidate_score),matrix)
            active.zero_()
            for i,h in enumerate(winner):
                if h>=0:
                    ids=torch.nonzero(chosen[i]>=0).flatten();active[i,ids,chosen[i,ids]]=True
            events.append('global_early_selection_before128')
    coarse_state=update_support(bank,pool,bank.candidate_xy_coarse,bank.effective_valid,config['coarse_support_radius'])
    features=prepared.stage_features
    first=measure('refine128',lambda:locator.refine_stage(bank.source_xy,bank.candidate_xy_coarse,active,
        features['128']['optical'],features['128']['sar'],(features['128']['optical']['geometry'],features['128']['sar']['geometry']),None,stage='128'))
    state128=update_support(bank,pool,first['refined_xy'],first['refined_valid'],config['coarse_support_radius'])
    second=measure('refine256',lambda:locator.refine_stage(bank.source_xy,first['refined_xy'],first['refined_valid'],
        features['256']['optical'],features['256']['sar'],(features['256']['optical']['geometry'],features['256']['sar']['geometry']),None,stage='256'))
    fine=measure('frozen_local_residual_quality',lambda:locator.finish(first,second,features['256']['sar']))
    second=dict(fine,diagnostics={**second['diagnostics'],**fine['diagnostics']})
    state256=update_support(bank,pool,second['refined_xy'],second['refined_valid'],config['coarse_support_radius'])
    final_matrices=torch.eye(3,device=device,dtype=bank.source_xy.dtype)[:2].expand(b,4,2,3).clone()
    final_valid=torch.zeros_like(pool.hypothesis_valid);final_scores=bank.source_xy.new_full((b,4,3),0)
    selected_hyp_id=torch.full((b,),-1,device=device,dtype=torch.long)
    final_affine=torch.eye(3,device=device,dtype=bank.source_xy.dtype)[:2].expand(b,2,3).clone()
    final_ok=torch.zeros(b,device=device,dtype=torch.bool);failure=[];records=[];selected_ids=torch.full((b,n),-1,device=device,dtype=torch.long)
    robust_available=torch.zeros(b,device=device,dtype=torch.bool);failure_stage=[]
    fit_calls=0;selected_valid=torch.zeros(b,n,device=device,dtype=torch.bool);fit_eligible=torch.zeros(b,n,device=device,dtype=torch.bool);robust_inliers=torch.zeros(b,n,device=device,dtype=torch.bool)
    synchronize(device);fit_start=time.perf_counter()
    for batch in range(b):
        candidates=[]
        if mode=='single_candidate':branches=[(-1,chosen)]
        elif mode=='multi_early':branches=[(winner[batch],chosen)] if winner[batch]>=0 else []
        else:
            branches=[]
            for h in torch.nonzero(pool.hypothesis_valid[batch]).flatten().tolist():
                matrix=pool.hypothesis_affine_coarse[:,h]
                slots=select_candidates(bank,second['refined_xy'],second['refined_valid'],second['local_score'],matrix)
                branches.append((h,slots))
            events.append('late_selection_after256')
        batch_records=[]
        for h,slots in branches:
            fit_calls+=1
            fit,eligible=_fit(bank,second['refined_xy'],second['refined_valid'],second['local_score'],slots,batch,estimator_config,config['refinement']['confidence_threshold'])
            hid=int(pool.hypothesis_id[batch,h]) if h>=0 else -1
            record=dict(hypothesis_slot=h,hypothesis_id=hid,backend_seed=estimator_config['seed']+1,
                selected_candidate_ids=torch.where(slots[batch]>=0,bank.candidate_id[batch].gather(-1,slots[batch].clamp_min(0)[:,None]).squeeze(-1),-torch.ones_like(slots[batch])).cpu().tolist(),
                fit_selected_source_mask=eligible.cpu().tolist(),backend=fit)
            compact_inliers=fit.get('inliers')
            inliers_available=(compact_inliers is not None and len(compact_inliers)==int(eligible.sum()) and len(compact_inliers)>0)
            mapped_inliers=torch.zeros(n,device=device,dtype=torch.bool)
            if inliers_available:
                mapped_inliers[eligible]=torch.as_tensor(compact_inliers,device=device,dtype=torch.bool)
            picked=(slots[batch]>=0)&bank.source_valid[batch]
            usable=picked&second['refined_valid'][batch,torch.arange(n,device=device),slots[batch].clamp_min(0)]
            record.update(fit_eligible=eligible.cpu().tolist(),robust_inlier_mask=mapped_inliers.cpu().tolist() if inliers_available else None,
                robust_inlier_available=inliers_available,selected_count=int(picked.sum()),refined_selected_count=int(usable.sum()),
                confidence_rejected_count=int((usable&~eligible).sum()),fit_correspondence_count=int(eligible.sum()),
                robust_inlier_count=int(mapped_inliers.sum()) if inliers_available else None,
                failure_stage='none' if fit['valid'] else 'final_fit',failure_reason=fit['reason'])
            if fit['valid']:
                matrix=np.asarray(fit['matrix'])[:2]
                stats=support_tuple(matrix,np.where(bank.source_valid[batch].cpu().numpy()[...,None],bank.source_xy[batch].cpu().numpy(),0.),second['refined_xy'][batch].cpu().numpy(),
                    (second['refined_valid'][batch]&bank.source_valid[batch,:,None]).cpu().numpy(),bank.source_image_hw,
                    bank.coverage_cells[batch].cpu().numpy(),config['coverage_grid'],config['final_ranking_support_radius_px'],hid)
                record['final_score']={k:v for k,v in stats.items() if k!='rank_key'}
                if h>=0:
                    final_matrices[batch,h]=torch.as_tensor(matrix,device=device,dtype=final_matrices.dtype);final_valid[batch,h]=True
                    final_scores[batch,h]=final_scores.new_tensor([stats['unique_support'],stats['source_coverage'],stats['median_residual_px']])
                candidates.append((stats['rank_key'],matrix,hid,slots[batch].clone(),eligible.clone(),mapped_inliers,inliers_available))
            batch_records.append(record)
        if candidates:
            _,matrix,hid,slots,accepted,inliers,available=min(candidates,key=lambda x:x[0])
            final_affine[batch]=torch.as_tensor(matrix,device=device,dtype=final_affine.dtype);final_ok[batch]=True;selected_hyp_id[batch]=hid
            selected_ids[batch]=torch.where(slots>=0,bank.candidate_id[batch].gather(-1,slots.clamp_min(0)[:,None]).squeeze(-1),-torch.ones_like(slots))
            selected_valid[batch]=accepted;fit_eligible[batch]=accepted
            robust_inliers[batch]=inliers;robust_available[batch]=available
            failure.append('ok');failure_stage.append('none')
        else:
            failure.append('no_valid_coarse_hypothesis' if mode!='single_candidate' and not pool.hypothesis_valid[batch].any() else 'all_final_fits_failed')
            failure_stage.append('coarse_hypothesis' if failure[-1]=='no_valid_coarse_hypothesis' else 'final_fit')
            # Single/early have an unambiguous selected branch even on failure.
            # Late has no winning branch: inspect each branch_results entry.
            if len(branches)==1:
                slots=branches[0][1][batch]
                selected_ids[batch]=torch.where(slots>=0,bank.candidate_id[batch].gather(-1,slots.clamp_min(0)[:,None]).squeeze(-1),-torch.ones_like(slots))
                selected_valid[batch]=eligible;fit_eligible[batch]=eligible
                robust_inliers[batch]=mapped_inliers;robust_available[batch]=inliers_available
        records.append(batch_records)
    synchronize(device);timings['final_fits_and_competition']=time.perf_counter()-fit_start
    events.append('final_fits_and_competition')
    registered=[];registered_valid=[]
    for batch in range(b):
        if not final_ok[batch]:registered.append(None);registered_valid.append(None);continue
        matrix=final_affine[batch].cpu().numpy()
        image=cv2.warpAffine(prepared.images['sar'][batch,0].cpu().numpy(),matrix,(256,256),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderValue=-1)
        mask=cv2.warpAffine(prepared.images['target_support'][batch,0].float().cpu().numpy(),matrix,(256,256),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderValue=0)>=1-1e-6
        mask &= prepared.images['source_support'][batch,0].cpu().numpy()
        registered.append(image);registered_valid.append(mask)
    synchronize(device);timings['post_preparation_total']=time.perf_counter()-start
    return dict(pipeline_mode=mode,candidate_bank=bank,hypothesis_bank=pool,
        hypothesis_affine_coarse=pool.hypothesis_affine_coarse,hypothesis_valid=pool.hypothesis_valid,hypothesis_id=pool.hypothesis_id,
        stage128=first,stage256=second,support_coarse=coarse_state,support128=state128,support256=state256,
        hypothesis_affine_final=final_matrices,hypothesis_final_valid=final_valid,hypothesis_final_score=final_scores,
        selected_hypothesis_id=selected_hyp_id,selected_candidate_id=selected_ids,selected_valid=selected_valid,
        refined_valid=second['refined_valid'],fit_eligible=fit_eligible,robust_inlier_mask=robust_inliers,
        robust_inlier_available=robust_available,failure_stage=failure_stage,
        counts=dict(coarse_candidates=bank.effective_valid.sum((1,2)),after128=first['refined_valid'].sum((1,2)),
            after256=second['refined_valid'].sum((1,2)),fit_correspondences=fit_eligible.sum(1),
            robust_inliers=torch.where(robust_available,robust_inliers.sum(1),-torch.ones(b,device=device,dtype=torch.long))),
        selected_valid_semantics='fit_eligible_alias;not final robust inlier mask',
        final_affine=final_affine,final_valid=final_ok,failure_reason=failure,branch_results=records,
        registered_sar=registered,registered_valid=registered_valid,backend_calls=fit_calls,
        refinement_candidates128=first['diagnostics']['sampled_candidates'],refinement_candidates256=second['diagnostics']['sampled_candidates'],
        events=events,timings=timings,locator_status=locator.status)


@torch.no_grad()
def legacy_reference(model,context,legacy_locator,projection,optical,sar,source_support,target_support,foundation_config):
    return run_matching(model,context,legacy_locator,projection,optical,sar,source_support,target_support,'A',foundation_config)


@torch.no_grad()
def run_images(model,context,legacy_locator,projection,locator,optical,sar,source_support,target_support,sample_ids,config,numerics,foundation_config,*,mode=None,replay=None):
    mode=mode or config['pipeline_mode'];synchronize(optical.device);start=time.perf_counter()
    prepared=None
    if config.get('pool_replay_path'):
        from .deferred_replay import load_verified_replay
        from .deferred_identity import build_runtime_context
        images=dict(optical=optical,sar=sar,source_support=source_support,target_support=target_support)
        expected=build_runtime_context(model,legacy_locator,locator,images,sample_ids,config,numerics,foundation_config)
        prepared,pool,receipt=load_verified_replay(config['pool_replay_path'],expected,optical.device)
        if replay is not None:raise ValueError('Supply either archive replay or explicit hypothesis bank')
        replay=pool
    if mode=='legacy_reference':
        # Archive checking does not alter the authentic old mathematical path.
        result=legacy_reference(model,context,legacy_locator,projection,optical,sar,source_support,target_support,foundation_config)
    else:
        if prepared is None:
            prepared=prepare_matching(model,locator,optical,sar,source_support,target_support,sample_ids,config)
        result=run_prepared(prepared,locator,mode,config,numerics,foundation_config['geometry'],pool=replay,sampling_context=config['sampling_context'])
        result['preparation_metadata']=prepared.metadata
    synchronize(optical.device)
    return result,dict(mode=mode,complete_wall_seconds=time.perf_counter()-start,includes_encoding_candidates_cpu_sampling_refinement_all_fits_resampling=True)
