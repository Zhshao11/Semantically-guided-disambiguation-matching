"""Additive extension of candidate_mechanism_checkpoints.v1, GT-free and optional.

Unexecuted native/common/terminal nodes use status + null, never false. Stable
IDs always come from original input provenance; no nearest-coordinate matching.
"""
import numpy as np

from .candidate_mechanism_checkpoints import mechanism_checkpoints,_array,_value
from .module_protocol import canonical
from .b2_node_interventions import validate_config


def b2_checkpoints(config,output,inputs,meta,index=0,*,code_version,checkpoint_source,
                   support=None,acceptance=None,refinement=None,packet=None,details=None,common_estimate=None,enabled=False):
    if not enabled:return None
    validate_config(config)
    expected_scale=config['feedback_scale'] if config.get('feedback_enabled') else 1.
    if output['diagnostics']['feedback_scale']!=expected_scale:
        raise ValueError('Trace path/feedback strength differs from actual output')
    trace=mechanism_checkpoints('B2',output,inputs,inputs,None,meta,index,
        packet=packet,postselection=details,common_estimate=common_estimate,enabled=True)
    trace['b2_node_extension']=dict(schema='b2_node_interventions.v1',path=config['path'],code_version=code_version,
        config_sha256=canonical(config),checkpoint_source=checkpoint_source,
        all_real_run_permissions=False,GT_used=False,stable_identity_source='original_input_meta',
        old_fields_contract='existing identity/stage layout; unexecuted terminal placeholders upgraded to null',
        nullable_unexecuted_nodes=True)
    if packet is None:
        trace['summary']['final_eligible_correspondences']=None
    center=None if details is None else details.get('localization_center')
    trace['b2_node_extension']['localization_budget']=None if center is None else dict(
        query_count=center['query_count'],locator_forward_calls=center['locator_forward_calls'],
        policy=center['policy'],extra_localization_passes=0)
    i=index;d=output['diagnostics'];initial=_array(output['initial_logits'])[i,0];final=_array(output['final_logits'])[i,0]
    update=_array(d['feedback_candidate_update'])[i,0];null_update=_array(d['feedback_null_update'])[i,0,:,0]
    for s,record in enumerate(trace['records']):
        valid=np.asarray([c['raw_valid'] for c in record['candidates']],bool)
        candidates=record['candidates'];ids=[c['candidate_id'] for c in candidates]
        if len(set(str(ids[j]) for j in np.flatnonzero(valid)))!=int(valid.sum()):
            raise ValueError('Ambiguous valid candidate IDs; cannot infer identity from rank/coordinate')
        best=int(np.argmax(np.where(valid,final[s,:4],-np.inf))) if valid.any() else None
        if packet is None:
            record['final_correspondence']=dict(present=None,eligible=None,failure_reasons=None,status='not_executed')
        native=record['final_correspondence']
        selected_id=record['model_selected_id']
        for j,c in enumerate(candidates):
            c['feedback_pre_score']=_value(initial[s,j]);c['feedback_unscaled_increment']=_value(update[s,j])
            c['feedback_scale']=d['feedback_scale'];c['feedback_post_score']=_value(final[s,j])
            c['feedback_pre_null_margin']=_value(initial[s,j]-initial[s,4])
            c['feedback_post_null_margin']=_value(final[s,j]-final[s,4])
            c['support_observation']=dict(status='not_executed' if support is None else 'observed',
                raw=None if support is None else _value(_array(support['value'])[i,s,j]),
                normalized=None if support is None else _value(_array(support['normalized'])[i,s,j]),
                normalization=None if support is None else support['normalization'],
                weight_source=None if support is None else support['weight_source'])
        before=record['stages']['after_correction'];after=record['stages']['after_feedback']
        native_obs=dict(status='not_executed' if packet is None else 'observed',
            candidate_id=None if packet is None else native.get('candidate_id'),
            accepted=None if packet is None else native['eligible'],
            reasons=None if packet is None else native['failure_reasons'])
        common_obs=dict(status='not_executed' if common_estimate is None else 'observed',
            kept=None if common_estimate is None else native.get('common_filter_kept'),
            reason='not_executed' if common_estimate is None else 'not_exported_by_existing_backend')
        terminal_obs=dict(status='not_executed' if common_estimate is None else 'observed',
            fit_eligible=None if common_estimate is None else common_estimate.get('backend_attempted'),
            inlier=None if common_estimate is None else native.get('common_ransac_inlier'),
            geometry_success=None if common_estimate is None else common_estimate['success'],
            geometry_status=None if common_estimate is None else common_estimate['status'])
        center_obs=dict(status='not_executed', policy=None, affine_center=None,
            selected_candidate_center=None, actual_center=None, endpoint=None, quality=None,
            valid=None, query_eligible=None, native_accepted=None, units='pixels')
        if center is not None:
            center_obs=dict(status='observed', policy=center['policy'],
                candidate_id=selected_id, coordinate_frame=center['coordinate_frame'],units=center['units'],
                **{name:_value(center[key][s]) for name,key in dict(
                    affine_center='affine_centers',selected_candidate_center='selected_candidate_centers',
                    actual_center='actual_centers',endpoint='endpoint',quality='quality',valid='valid',
                    query_eligible='query_eligible',native_accepted='native_accepted',
                    stage4_active='stage4_active',stage2_active='stage2_active').items()},
                quality_source=center['quality_source'],coordinate_fallback=False,
                invalid_policy='original_locator_valid_and_native_rules; no coordinate fallback')
            if not center_obs['query_eligible']:
                center_obs['status']='not_queried'
                for key in ['actual_center','endpoint','quality','valid','stage4_active','stage2_active']:
                    center_obs[key]=None
            if selected_id is None:
                center_obs['selected_candidate_center']=None
        record['node_observations']=dict(
            selected_center_localization=center_obs,
            feedback=dict(strength=d['feedback_scale'],candidate_pre_scores=_value(initial[s,:4]),
                candidate_post_scores=_value(final[s,:4]),candidate_unscaled_increment=_value(update[s]),
                null_pre_score=_value(initial[s,4]),null_unscaled_increment=_value(null_update[s]),null_post_score=_value(final[s,4]),
                before_option_id=before['option_id'],after_option_id=after['option_id'],
                null_and_candidate_both_scaled=True),
            identity_selection=dict(pre_null_best_candidate_id=None if best is None else ids[best],
                selected_candidate_id=selected_id,rejected=selected_id is None,
                candidate_null_margin=None if best is None else _value(final[s,best]-final[s,4]),
                actual_action='original_after_feedback_selection'),
            support_acceptance=dict(status='not_executed' if acceptance is None else 'synthetic_node_only',
                auxiliary_increment=None if acceptance is None else _value(_array(acceptance['auxiliary_increment'])[i,0,s]),
                accepted=None if acceptance is None else bool(_array(acceptance['accepted'])[i,0,s]),
                retained_candidate_id=None if acceptance is None or int(_array(acceptance['retained_candidate_slot'])[i,0,s])<0
                    else ids[int(_array(acceptance['retained_candidate_slot'])[i,0,s])],
                margin_before=None if acceptance is None else _value(_array(acceptance['margin_before'])[i,0,s]),
                margin_after=None if acceptance is None else _value(_array(acceptance['margin_after'])[i,0,s]),
                production_mapping='pending_review'),
            coordinate_refinement=dict(status='not_executed' if refinement is None else refinement['status'][i][s],
                original_xy=None if refinement is None else _value(_array(refinement['original_xy'])[i,s]),
                proposed_xy=None if refinement is None else _value(_array(refinement['proposed_xy'])[i,s]),
                output_xy=None if refinement is None else _value(_array(refinement['target_xy'])[i,s]),
                attempted=None if refinement is None else bool(_array(refinement['attempted'])[i,s]),
                engineering_valid=None if refinement is None else bool(_array(refinement['engineering_valid'])[i,s]),
                displacement_px=None if refinement is None else _value(np.linalg.norm(
                    _array(refinement['target_xy'])[i,s]-_array(refinement['original_xy'])[i,s])),
                fallback_reasons=None if refinement is None else refinement['fallback_reasons'][i][s],
                coordinate_origin=None if refinement is None else refinement['coordinate_origin'],units='pixels'),
            native_acceptance=native_obs,common_filter=common_obs,terminal=terminal_obs)
    return trace


def offline_label_flows(trace,reference_affine,*,candidate_radius_px=2.):
    """Separate GT layer: report BOTH correct and incorrect promotions/losses.

    Never accepted by generator/intervention API. Does not claim causality or
    equate candidate identities to B2's actual localized final endpoints.
    """
    a=np.asarray(reference_affine,float)[:2]
    if a.shape!=(2,3) or not np.isfinite(a).all() or not np.isfinite(candidate_radius_px) or candidate_radius_px<=0:
        raise ValueError('Finite offline reference and positive diagnostic radius required')
    rows=[]
    for src in trace['records']:
        truth=np.asarray(src['source_xy'])@a[:,:2].T+a[:,2]
        good={c['candidate_id']:bool(c['raw_valid'] and np.linalg.norm(np.asarray(c['raw_xy'])-truth)<=candidate_radius_px) for c in src['candidates']}
        before=src['stages']['before_correction']['option_id'];promoted=src['stages']['after_correction']['option_id'];after=src['stages']['after_feedback']['option_id']
        event=promoted is not None and before!=promoted
        native=src['node_observations']['native_acceptance'];terminal=src['node_observations']['terminal']
        retained=None if native['status']=='not_executed' else bool(native['accepted'] and native['candidate_id']==promoted)
        inlier=None if terminal['status']=='not_executed' else bool(retained and terminal['inlier'])
        rows.append(dict(source_id=src['source_id'],raw_correct_ids=[k for k,v in good.items() if v],
            promotion_candidate_id=promoted if event else None,
            correct_promotion=bool(event and good[promoted]),incorrect_promotion=bool(event and not good[promoted]),
            correct_promotion_feedback_same_id_retained=bool(event and good[promoted] and after==promoted),
            incorrect_promotion_feedback_same_id_retained=bool(event and not good[promoted] and after==promoted),
            correct_promotion_native_retained=None if retained is None else bool(event and good[promoted] and retained),
            incorrect_promotion_native_retained=None if retained is None else bool(event and not good[promoted] and retained),
            correct_promotion_inlier_retained=None if inlier is None else bool(event and good[promoted] and inlier),
            incorrect_promotion_inlier_retained=None if inlier is None else bool(event and not good[promoted] and inlier),
            original_correct_option_lost=bool(before is not None and good[before] and (after is None or not good[after])),
            downstream=src['node_observations']['terminal']['status']))
    return dict(pair_id=trace['pair_id'],candidate_radius_px=candidate_radius_px,
        diagnostic_only=True,boundary='<=, existing candidate diagnostic; independent of strict3px matches andstrict5px SR',sources=rows)
