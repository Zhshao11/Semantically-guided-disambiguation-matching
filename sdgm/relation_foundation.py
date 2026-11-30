"""Minimal optional module2 adapter; original foundation remains byte-unchanged.

Enabled path replaces diverse_hypotheses/choose_after_refinement. It selects
one global hypothesis and one/null candidate per query BEFORE calling the
unchanged basic local locator and robust affine fit once. No per-hypothesis
backend search and no routing-only evidence supplied to module2.
"""
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .coarse import sample_support
from .local_refinement import frozen_pyramid
from .matching_foundation import generate_candidates, run_matching
from .multicandidate_geometry import robust_affine
from .semantic_routing import sample_native_map
from .candidate_relation_disambiguation import nonlearning_disambiguation


@torch.no_grad()
def frozen_relation_inputs(model, context, pyramid, projection, source_support,
                           target_support, method, sample_ids, sampling_context,
                           region_router=None):
    if method not in ['A', 'R']:
        raise ValueError('Module2 first version accepts frozen A/R candidates')
    candidates = generate_candidates(model, context, pyramid, projection, source_support,
                                     target_support, method, region_router=region_router)
    source = model.source_pixel_xy[None].expand(len(source_support), -1, -1)
    source_valid = sample_support(source_support, model.source_pixel_xy, model.image_hw)
    # Feature availability never adds validity tests: use the existing native
    # feature sampler with border extension, preserving native mask authority.
    source_feature = sample_native_map(pyramid['optical8'], source, model.image_hw).transpose(1, 2)
    flat = candidates['pixel_xy'].flatten(1, 2)
    candidate_feature = sample_native_map(pyramid['sar8'], flat, model.image_hw).transpose(1, 2)
    candidate_feature = candidate_feature.reshape(*candidates['valid'].shape, -1)
    inputs = dict(source_xy=source, candidate_xy=candidates['pixel_xy'],
                  candidate_logits=candidates['scores'],
                  source_features=F.normalize(source_feature, dim=-1),
                  candidate_features=F.normalize(candidate_feature, dim=-1),
                  source_valid=source_valid, candidate_valid=candidates['valid'],
                  source_image_hw=model.image_hw, target_image_hw=model.image_hw,
                  sample_ids=sample_ids, sampling_context=sampling_context)
    return inputs, candidates


@torch.no_grad()
def run_relation_matching(model, context, refiner, projection, optical, sar,
                          source_support, target_support, method, foundation_config,
                          module2=None, *, enabled=True, region_router=None,
                          sample_ids=None, sampling_context=None,
                          mode='learned', relation_config=None, hypothesis_replay=None):
    if not enabled:
        # Exact original code, including inference flags, NMS, selection and RNG.
        return run_matching(model, context, refiner, projection, optical, sar,
                            source_support, target_support, method, foundation_config,
                            region_router=region_router)
    if len(optical) != 1 or sample_ids is None or sampling_context is None:
        raise ValueError('Enabled pair inference needs batch1, stable ID and explicit context')
    if mode not in ['learned', 'nonlearning']:
        raise ValueError('Unknown relation mode')
    if mode == 'learned' and module2 is None:
        raise ValueError('Explicit module2 instance required')
    model.eval(); context.eval(); refiner.eval()
    if region_router is not None:
        region_router.eval()
    if module2 is not None:
        module2.eval()
    timings = {}; device = optical.device
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    sync(); start = time.perf_counter(); tick = start
    def mark(name):
        nonlocal tick
        sync(); now = time.perf_counter(); timings[name] = now-tick; tick = now
    pyramid = frozen_pyramid(model, optical, sar); mark('feature_extraction')
    inputs, candidates = frozen_relation_inputs(model, context, pyramid, projection,
        source_support, target_support, method, sample_ids, sampling_context, region_router)
    mark('candidate_generation')
    decision = (module2(**inputs, hypothesis_replay=hypothesis_replay) if mode == 'learned' else
                nonlearning_disambiguation(inputs, relation_config, hypothesis_replay))
    mark('relation_graph_hypotheses_selection')
    source = inputs['source_xy'][0].cpu().numpy()
    centers = candidates['pixel_xy'][0].cpu().numpy()
    valid = (candidates['valid'] & inputs['source_valid'][..., None])[0].cpu().numpy()
    selected_slot = decision['selected_candidate'][0]
    selected = decision['selected_valid'][0]
    n = len(source)
    # Preserve the external four-candidate tensors; only selected slots receive
    # frozen local results. No candidate coordinates are overwritten.
    refined = np.zeros_like(centers); refined_valid = np.zeros_like(valid)
    local_probability = np.zeros_like(valid, dtype=np.float32)
    target = np.zeros((n, 2), dtype=np.float32)
    accepted = np.zeros(n, dtype=bool)
    backend_calls = 0
    if int(decision['selected_hypothesis'][0]) >= 0 and selected.any():
        backend_calls = 1
        index = selected_slot.clamp_min(0)
        chosen_centers = candidates['pixel_xy'].gather(2, index[None, :, None, None].expand(1, -1, 1, 2))
        maps = refiner.project(pyramid)
        pieces = []
        chunk = foundation_config['refiner']['chunk_queries']
        for i in range(0, n, chunk):
            local = refiner(maps, inputs['source_xy'][:, i:i+chunk], chosen_centers[:, i:i+chunk],
                            selected[None, i:i+chunk, None], source_support, target_support)
            pieces.append({k:local[k][0, :, 0].cpu().numpy() for k in ['refined','valid','probability']})
        local = {k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
        slot = index.cpu().numpy(); rows = np.arange(n)
        refined[rows, slot] = local['refined']; refined_valid[rows, slot] = local['valid'] & selected.cpu().numpy()
        local_probability[rows, slot] = local['probability']
        target = local['refined']
        # Existing native support / local confidence gate retained. Conditional
        # probability, not raw logits or region scores, is the final fit weight.
        accepted = refined_valid[rows, slot] & (local['probability'] >= foundation_config['refiner']['confidence_threshold'])
        mark('local_evidence_refinement')
        weight = decision['selected_probability'][0].cpu().numpy()
        final = robust_affine(source[accepted], target[accepted], weight[accepted],
                              foundation_config['geometry'], foundation_config['geometry']['seed']+1)
        mark('robust_geometry')
    else:
        reason = decision['rejection_reason'][0]
        final = dict(valid=False, reason=reason, matrix=None, inliers=[])
        mark('pair_rejection')
    registered = registered_valid = None
    if final['valid']:
        matrix = np.array(final['matrix'])
        registered = cv2.warpAffine(sar[0, 0].cpu().numpy(), matrix[:2], (256, 256),
            flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP, borderValue=-1)
        registered_valid = cv2.warpAffine(target_support[0, 0].float().cpu().numpy(), matrix[:2], (256, 256),
            flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP, borderValue=0) >= 1-1e-6
        registered_valid &= source_support[0, 0].cpu().numpy().astype(bool)
    mark('image_resampling'); timings['total'] = time.perf_counter()-start
    return dict(final=final, candidates=centers, candidate_valid=valid,
                candidate_structural_logits=candidates['scores'][0].cpu().numpy(),
                refined=refined, refined_valid=refined_valid, local_probability=local_probability,
                selected_xy=target, selected_slots=np.where(accepted, selected_slot.cpu().numpy(), -1),
                selected_valid=accepted, selection_reason=decision['rejection_reason'][0],
                coarse_hypotheses=decision['hypothesis_affine'][0, decision['hypothesis_valid'][0]].cpu().numpy().tolist(),
                retained_hypotheses=int(decision['hypothesis_valid'][0].sum()),
                refined_candidates=int(selected.sum()) if backend_calls else 0,
                backend_calls=backend_calls, relation_output=decision,
                timings=timings, registered_sar=registered, registered_valid=registered_valid)


@torch.no_grad()
def prepared_four_way(model, context, refiner, projection, optical, sar,
                      source_support, target_support, foundation_config, module2,
                      region_router, sample_ids, sampling_context):
    """Callable comparison entry, never dispatched automatically or at import.

    One shared module2 object for A/R; original A/R selection uses untouched
    run_matching. No checkpoint selection, dataset iteration or parameter update.
    """
    results = {}
    for method in ['A','R']:
        kwargs=dict(region_router=region_router if method=='R' else None)
        args=(model,context,refiner,projection,optical,sar,source_support,target_support,method,foundation_config)
        results[method+'_original_selection']=run_relation_matching(*args,enabled=False,**kwargs)
        results[method+'_shared_module2']=run_relation_matching(*args,module2,enabled=True,
            sample_ids=sample_ids,sampling_context=sampling_context,**kwargs)
    return results
