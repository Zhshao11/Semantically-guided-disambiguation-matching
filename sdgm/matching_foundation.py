"""Common full matching pipeline. Only the candidate generator differs A vs B."""

import time

import cv2
import numpy as np
import torch

from .coarse import spatial_candidates,sample_support
from .context_descriptor_data import group_maps
from .local_refinement import frozen_pyramid
from .multicandidate_geometry import diverse_hypotheses,choose_after_refinement,robust_affine
from .semantic_supplement import supplement_from_full_grid


def generate_candidates(model,context,pyramid,projection,source_support,target_support,method,region_router=None):
    target_valid=sample_support(target_support,model.target_pixel_xy,model.image_hw)
    if method in ['R','R_fixed']:
        if region_router is None:raise ValueError('Region routing requires an explicitly supplied reviewed/trained router')
        if tuple(model.image_hw)!=region_router.image_hw or model.temperature!=.1:
            raise ValueError('Region routing scale/coordinates require the unchanged native foundation convention')
        if region_router.learn_content != (method=='R'):
            raise ValueError('Learned vs fixed-spatial region method does not match the supplied module')
        mo=sample_support(source_support,model.target_pixel_xy,model.image_hw).reshape(-1,*model.feature_hw)
        ms=target_valid.reshape(-1,*model.feature_hw)
        query_valid=sample_support(source_support,model.source_pixel_xy,model.image_hw)
        output=region_router(pyramid['optical8'],pyramid['sar8'],model.source_pixel_xy[None].expand(len(source_support),-1,-1),mo,ms,pyramid['scores'],source_query_valid=query_valid)
        return dict(indices=output['candidate_indices'],pixel_xy=output['candidate_xy'],valid=output['candidate_valid'],
            scores=output['candidate_score'],region_analysis=output)
    original=spatial_candidates(pyramid['scores'],target_valid,model.target_pixel_xy,count=4,nms_radius_px=24)
    if method=='A':return original
    if method!='B':raise ValueError('Candidate generator must be A, B, R or R_fixed')
    inputs=dict(optical_F=pyramid['optical8'],sar_F=pyramid['sar8'],
        optical_M=sample_support(source_support,model.target_pixel_xy,model.image_hw).reshape(-1,1,32,32),
        sar_M=target_valid.reshape(-1,1,32,32))
    om,sm,_,_=group_maps(inputs,projection,'structure_context')
    result=context(om,sm,model.source_pixel_xy,model.target_pixel_xy)
    return supplement_from_full_grid(original,result['scores'],target_valid,model.target_pixel_xy)


@torch.no_grad()
def run_matching(model,context,refiner,projection,optical,sar,source_support,target_support,method,config,region_router=None):
    """Single image pair. Deliberately no GT/matrix/label arguments."""
    if len(optical)!=1:raise ValueError('Pair-level inference requires batch1')
    model.eval();context.eval();refiner.eval();device=optical.device
    if region_router is not None:region_router.eval()
    def sync():
        if device.type=='cuda':torch.cuda.synchronize(device)
    timings={};sync();start=time.perf_counter();tick=start
    def mark(name):
        nonlocal tick
        sync();now=time.perf_counter();timings[name]=now-tick;tick=now
    pyramid=frozen_pyramid(model,optical,sar);mark('feature_extraction')
    if region_router is None:
        candidates=generate_candidates(model,context,pyramid,projection,source_support,target_support,method)
    else:
        candidates=generate_candidates(model,context,pyramid,projection,source_support,target_support,method,region_router=region_router)
    source=model.source_pixel_xy.cpu().numpy();centers=candidates['pixel_xy'][0].cpu().numpy()
    source_valid=sample_support(source_support,model.source_pixel_xy,(256,256))[0].cpu().numpy()
    valid=candidates['valid'][0].cpu().numpy()&source_valid[:,None];mark('candidate_generation')
    hypotheses=diverse_hypotheses(source,centers,valid,config['geometry'],config['geometry']['seed']);mark('coarse_joint_geometry')
    maps=refiner.project(pyramid);pieces=[]
    for i in range(0,len(source),config['refiner']['chunk_queries']):
        result=refiner(maps,model.source_pixel_xy[None,i:i+config['refiner']['chunk_queries']],
            candidates['pixel_xy'][:,i:i+config['refiner']['chunk_queries']],candidates['valid'][:,i:i+config['refiner']['chunk_queries']],source_support,target_support)
        pieces.append({k:result[k].cpu().numpy()[0] for k in ['refined','valid','probability','first']})
    local={k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]};mark('local_evidence_refinement')
    selected=choose_after_refinement(source,local['refined'],local['valid']&valid,local['probability'],hypotheses,config['geometry'],config['refiner']['confidence_threshold']);mark('final_selection_rejection')
    accepted=selected['accepted'];slots=selected['slots'].clip(0)
    target=local['refined'][np.arange(len(source)),slots]
    probability=local['probability'][np.arange(len(source)),slots]
    final=robust_affine(source[accepted],target[accepted],probability[accepted],config['geometry'],config['geometry']['seed']+1)
    mark('robust_geometry')
    registered=None;registered_valid=None
    if final['valid']:
        # H maps optical->SAR. To render SAR on optical pixels, directly query
        # SAR at H*x; OpenCV WARP_INVERSE_MAP prevents a second inversion.
        matrix=np.array(final['matrix'])
        registered=cv2.warpAffine(sar[0,0].cpu().numpy(),matrix[:2],(256,256),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderValue=-1)
        registered_valid=cv2.warpAffine(target_support[0,0].float().cpu().numpy(),matrix[:2],(256,256),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderValue=0)>=1-1e-6
        registered_valid &= source_support[0,0].cpu().numpy().astype(bool)
    mark('image_resampling');timings['total']=time.perf_counter()-start
    result=dict(final=final,candidates=centers,candidate_valid=valid,refined=local['refined'],refined_valid=local['valid']&valid,
        local_probability=local['probability'],selected_xy=target,selected_slots=selected['slots'],selected_valid=accepted,
        selection_reason=selected['reason'],coarse_hypotheses=[m.tolist() for m in hypotheses['matrices']],
        hypothesis_support=hypotheses['support'],coarse_proposals=hypotheses['proposals'],
        retained_hypotheses=len(hypotheses['matrices']),refined_candidates=int(valid.sum()),timings=timings,
        registered_sar=registered,registered_valid=registered_valid)
    if 'region_analysis' in candidates:result['candidate_analysis']=candidates['region_analysis']
    return result
