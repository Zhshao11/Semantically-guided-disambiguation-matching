"""Review-only, mutually exclusive B2 node interventions; no runtime/optimizer.

Reference and feedback strength use the original generator/export. The selected
center path replaces one original localization center, without another query.
Support assembly and the legacy extra-query operator remain blocked. No GT API.
"""
from contextlib import contextmanager
import math

import numpy as np
import torch

from .candidate_support import joint_support
from .cardinality_ablation import prepare_inputs
from .coarse import sample_support
from .module_method_adapter import extract_for_common_fit

PATHS=('b2_reference','b2_feedback_scale','b2_support_accept','b2_selected_center_localize','b2_postselect_refine')
FLAGS=('feedback_enabled','support_enabled','refine_enabled','selected_center_enabled')


class PendingResearchDecision(RuntimeError):
    pass


def validate_config(config):
    if config['path'] not in PATHS:
        raise ValueError('Unknown B2 node path')
    flags=[config.get(k,False) for k in FLAGS]
    if any(type(x) is not bool for x in flags) or sum(flags)>1:
        raise ValueError('Three interventions are mutually exclusive')
    expected={'b2_reference':(False,False,False,False),'b2_feedback_scale':(True,False,False,False),
              'b2_support_accept':(False,True,False,False),'b2_postselect_refine':(False,False,True,False),
              'b2_selected_center_localize':(False,False,False,True)}
    if any(flags) and tuple(flags)!=expected[config['path']]:
        raise ValueError('Enabled intervention does not match path')
    scale=config.get('feedback_scale',1.)
    if type(scale) not in (int,float) or not math.isfinite(scale) or scale<0:
        raise ValueError('Finite nonnegative scalar feedback strength required')
    if not flags[0] and scale!=1.:
        raise ValueError('Inactive feedback must retain original strength')
    if any(config.get('permissions',{}).values()):
        raise PermissionError('This review has no real execution or optimizer permission')
    return config


def b2_forward(generator,inputs,config,*,capture_nodes=False,capture_support=False):
    """Original actual generator; no state copies, alternate implementation or hooks.

    Pending support/refinement operators are intentionally not auto-assembled.
    Disabling every intervention always invokes unmodified original B2.
    """
    validate_config(config)
    if generator.mechanism_config['method']!='affine_higher_order_support':
        raise ValueError('Must supply the actual B2 generator')
    if config.get('support_enabled'):
        raise PendingResearchDecision('B2 own relation training is audited; support mapping and pre-hard-fit binding still need review')
    if config.get('refine_enabled'):
        raise PendingResearchDecision('Legacy extra-query interface retired; use equal-budget selected-center path')
    scale=config['feedback_scale'] if config.get('feedback_enabled') else 1.
    capture=capture_nodes or capture_support
    kwargs={} if scale==1. and not capture else dict(feedback_scale=scale,capture_relation_input=capture)
    return generator(**inputs,**kwargs)


def reference_export(output,inputs,index,source_ids,candidate_ids,refiner,maps,source_support,target_support,foundation,*,details=None):
    """Exact deployed B2 terminal localization/native eligibility export."""
    return extract_for_common_fit('B2',output,inputs,inputs,None,index,source_ids,candidate_ids,
        refiner,maps,source_support,target_support,foundation,checkpoint_details=details)


def prepared_b2_path(generator,inputs,config,meta,index,refiner,maps,source_support,target_support,foundation,*,
                     record=False,code_version=None,checkpoint_source=None):
    """Reference/feedback/selected-center assembly from supplied features only.

    Pending support/legacy paths fail before localization. Public geometry stays
    outside this function, exactly as in the deployed export protocol.
    """
    if record and (not code_version or checkpoint_source is None):
        raise ValueError('Explicit code and checkpoint provenance required for trace')
    output=b2_forward(generator,inputs,config,capture_nodes=record)
    details={} if record else None
    if config.get('selected_center_enabled'):
        # Same B2 locator/features/two-stage sampler, exactly one original pass.
        with frozen_read(refiner):
            packet=extract_for_common_fit('B2',output,inputs,inputs,None,index,
                meta['source_ids'][index],meta['candidate_ids'][index],refiner,maps,
                source_support,target_support,foundation,checkpoint_details=details,
                localization_center='selected_candidate',capture_center_details=record)
    else:
        packet=reference_export(output,inputs,index,meta['source_ids'][index],meta['candidate_ids'][index],
            refiner,maps,source_support,target_support,foundation,details=details)
    trace=None
    if record:
        from .b2_node_checkpoints import b2_checkpoints
        trace=b2_checkpoints(config,output,inputs,meta,index,code_version=code_version,
            checkpoint_source=checkpoint_source,packet=packet,details=details,enabled=True)
    return dict(output=output,packet=packet,trace=trace)


def joint_support_observation(generator,inputs,output,*,weight_source):
    """Exact B1 FORMULA using explicitly named B2 relation weights, not B1 weights.

    Observing B2's learned compatibility is not a nonlearned B1 transfer. Only
    the existing sigmoid/max/valid-neighbor mean is returned; no invented map
    to an acceptance logit. Must opt into capture during original B2 forward.
    """
    if weight_source!='b2_existing_last_relation':
        raise PendingResearchDecision('No automatic B1 checkpoint/weight loading')
    hidden=output['diagnostics'].get('relation_input_for_joint_support')
    if hidden is None:
        raise ValueError('Original last-relation input was not captured')
    clean=prepare_inputs(**inputs,module_config=generator.config['module'])
    d=output['diagnostics'];neighbors=d['neighbor_indices'];valid=d['neighbor_valid']
    support,log=joint_support(generator.relations[-1],hidden,clean,neighbors,valid)
    return dict(value=support,normalized=support,normalization='already mean over valid independent neighbor sources; no extra scaling',
                weight_source=weight_source,formula='existing candidate_support.joint_support',log=log,
                acceptance_increment=None,mapping_status='pending_review')


def acceptance_competition(output,inputs,delta,*,synthetic_only):
    """Late selected-candidate-vs-null interface, not a modified generator.

    Identity is the retained original best-valid candidate before null. A null
    source can only compete with THAT identity, never choose a different one.
    No candidate logits/ranks, probabilities, matrices, weights or coordinates
    are mutated/re-fitted. The synthetic delta is NOT a production support map.
    """
    if synthetic_only is not True:
        raise PendingResearchDecision('Learned support provenance, mapping and newly accepted-source policy need review')
    scores=output['final_logits'];k=inputs['candidate_valid'].shape[-1]
    cv=inputs['candidate_valid']&inputs['source_valid'][...,None]
    candidate=scores[...,:k].masked_fill(~cv[:,None],-torch.inf)
    best=candidate.argmax(-1)
    exists=cv.any(-1)[:,None].expand_as(best)
    best=torch.where(exists,best,-torch.ones_like(best))
    best_score=candidate.gather(-1,best.clamp_min(0)[...,None]).squeeze(-1)
    null=scores[...,-1]
    if delta.shape!=best.shape or delta.device!=scores.device or delta.dtype!=scores.dtype or not torch.isfinite(delta).all():
        raise ValueError('A finite Bx1xN logit increment is required')
    # Zero is an EXACT original-selection fallback even in softmax tie edge cases.
    baseline=output['selected_valid']
    accept=baseline if not bool(delta.any()) else exists & ((best_score+delta)>=null)
    return dict(retained_candidate_slot=best,original_selected_slot=output['selected_candidate'],
        original_accepted=baseline,accepted=accept,original_candidate_score=best_score,
        null_score=null,auxiliary_increment=delta,margin_before=best_score-null,
        margin_after=best_score+delta-null,rank_unchanged=True,
        source='synthetic_increment_only; no production mapping',downstream='not_executed',
        original_generator_output_unchanged=True)


@contextmanager
def frozen_read(module):
    """Temporary eval/no-grad; restore modes/flags/RNG, forbid buffer changes."""
    modes=[(m,m.training) for m in module.modules()];flags=[(p,p.requires_grad) for p in module.parameters()]
    buffers={n:b.detach().clone() for n,b in module.named_buffers()}
    devices=sorted({p.device.index for p in module.parameters() if p.is_cuda})
    with torch.random.fork_rng(devices=devices),torch.no_grad():
        try:
            module.eval().requires_grad_(False)
            yield
        finally:
            for m,mode in modes:m.training=mode
            for p,flag in flags:p.requires_grad_(flag)
            if any(not torch.equal(b,buffers[n]) for n,b in module.named_buffers()):
                raise RuntimeError('Refinement updated a frozen buffer')


def refine_selected_coordinates(refiner,maps,source_xy,original_xy,selected,source_support,target_support,*,
                                chunk,enabled,coordinate_origin,synthetic_only):
    """Compact ONLY the bound selected rows; original quality is not an output.

    No candidate competition or B3 wrapper. Exact disabled/no-valid no-op. Local
    quality is observational only; caller must retain original downstream quality.
    Anchor choice is explicit and is NOT approved for real inference here.
    """
    if synthetic_only is not True:
        raise PendingResearchDecision('Production placement/anchor/query budget not approved')
    if coordinate_origin not in ('selected_raw_candidate','existing_native_endpoint'):
        raise ValueError('Explicit coordinate origin required; no silent A*x replacement')
    b,n,_=source_xy.shape
    if original_xy.shape!=(b,n,2) or selected.shape!=(b,n) or selected.dtype!=torch.bool or chunk<1:
        raise ValueError('Selected coordinate interface shape/budget mismatch')
    if not torch.isfinite(original_xy[selected]).all():
        raise ValueError('Original selected coordinates must be finite for fallback')
    final=original_xy.detach().clone();attempted=torch.zeros_like(selected);ok=torch.zeros_like(selected)
    proposed=original_xy.detach().clone();quality=original_xy.new_full((b,n),torch.nan)
    reasons=[[[] for _ in range(n)] for _ in range(b)]
    status=[['not_selected' if not selected[i,j] else 'disabled' for j in range(n)] for i in range(b)]
    if enabled and selected.any():
        with frozen_read(refiner):
            for batch in range(b):
                ids=torch.nonzero(selected[batch],as_tuple=False).flatten()
                for start in range(0,len(ids),chunk):
                    ix=ids[start:start+chunk];local_maps={k:v[batch:batch+1].detach() for k,v in maps.items()}
                    local=refiner(local_maps,source_xy[batch:batch+1,ix].detach(),original_xy[batch:batch+1,ix,None].detach(),
                        torch.ones((1,len(ix),1),dtype=torch.bool,device=selected.device),
                        source_support[batch:batch+1].detach(),target_support[batch:batch+1].detach())
                    xy=local['refined'][0,:,0];prob=local['probability'][0,:,0]
                    finite=torch.isfinite(xy).all(-1)
                    inside=((xy>=0)&(xy<=255)).all(-1)
                    support=sample_support(target_support[batch:batch+1],torch.nan_to_num(xy)[None],(256,256))[0]
                    checks=dict(finite_endpoint=finite,finite_local_probability=torch.isfinite(prob),endpoint_inside=inside,endpoint_support=support,
                        locator_valid=local['valid'][0,:,0],stage4_active=local['stage4']['active'][0,:,0],
                        stage2_active=local['stage2']['active'][0,:,0])
                    attempted[batch,ix]=True;proposed[batch,ix]=xy;quality[batch,ix]=prob
                    valid=torch.stack(list(checks.values())).all(0)
                    ok[batch,ix]=valid
                    final[batch,ix]=torch.where(valid[:,None],xy,original_xy[batch,ix])
                    for q,j in enumerate(ix.tolist()):
                        reasons[batch][j]=[name for name,value in checks.items() if not bool(value[q])]
                        status[batch][j]='refined' if valid[q] else 'fallback_original'
    return dict(target_xy=final,original_xy=original_xy.detach(),proposed_xy=proposed,attempted=attempted,
        engineering_valid=ok,status=status,fallback_reasons=reasons,observed_locator_probability=quality,
        coordinate_origin=coordinate_origin,coordinate_frame='original256_pixelcenters_xy',units='pixels',
        keep_original_selection=True,keep_original_quality=True,downstream='not_executed',
        placement_status='synthetic_node_only; real assembly requires decision')
