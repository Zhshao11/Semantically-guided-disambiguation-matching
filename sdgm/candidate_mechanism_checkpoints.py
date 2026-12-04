"""Optional GT-FREE checkpoints over existing outputs; never changes inference.

No model call, RNG, solver or GT argument. Disabled is a strict no-op. Dense
arrays are opt-in; small per-source/candidate records retain original IDs.
Correctness belongs in the separate offline diagnostic module.
"""
import json
from pathlib import Path

import numpy as np


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _value(value):
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return _value(value.item())
    if isinstance(value, (np.ndarray, list, tuple)):
        return [_value(x) for x in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def _ranks(score, valid):
    # Equal finite scores have equal rank. Invalid slots never compete.
    return np.where(valid, ((score[None, :] > score[:, None]) & valid[None, :]).sum(-1)+1, -1)


def _stage(score, null, valid, ids, *, actual_hard=False):
    scores = np.where(valid, score, -np.inf)
    option = int(np.argmax(np.r_[scores, null]))
    choice = option if option < len(valid) and valid[option] else None
    return dict(candidate_scores=_value(scores), candidate_ranks=_ranks(scores, valid).tolist(),
        null_score=_value(null), option_slot=choice, option_id=None if choice is None else ids[choice],
        option_kind='reject' if choice is None else 'candidate', actual_hard_selection=actual_hard,
        tied_top_options=int((np.r_[scores, null] == np.max(np.r_[scores, null])).sum()))


def _tree_arrays(value, prefix='', target=None):
    target = {} if target is None else target
    if hasattr(value, 'detach') or isinstance(value, np.ndarray):
        target[prefix] = _array(value).copy()
    elif isinstance(value, dict):
        for key, child in value.items():
            _tree_arrays(child, prefix+'__'+key if prefix else key, target)
    return target


def mechanism_checkpoints(method, output, raw, active, local, meta, index=0, *,
                          packet=None, postselection=None, common_estimate=None,
                          enabled=False, export_arrays=False):
    """All arguments except method are already-existing inference results.

    Before/after-correction options are diagnostic argmax, NOT earlier hard
    actions. First actual model hard selection is final-probability argmax.
    B3's unadjusted score is AFTER review; its pre-review score is explicitly
    raw retrieval provenance, not an invented pre-review learned forward.
    """
    if not enabled:
        return None
    if method not in ['B0', 'B1', 'B2', 'B3']:
        raise ValueError('Unknown method')
    i = index
    source = _array(raw['source_xy'])[i]
    raw_xy, active_xy = _array(raw['candidate_xy'])[i], _array(active['candidate_xy'])[i]
    source_valid = _array(raw['source_valid'])[i].astype(bool)
    raw_valid = _array(raw['candidate_valid'])[i].astype(bool) & source_valid[:, None]
    valid = _array(active['candidate_valid'])[i].astype(bool) & _array(active['source_valid'])[i, :, None]
    n, k = raw_valid.shape
    if k != 4:
        raise ValueError('Exactly four candidate slots required')
    source_ids, candidate_ids = meta['source_ids'][i], meta['candidate_ids'][i]
    source_ids, candidate_ids = _value(source_ids), _value(candidate_ids)
    if len(source_ids) != n or len(candidate_ids) != n or any(len(c) != k for c in candidate_ids):
        raise ValueError('Original source/candidate IDs must follow input permutations')
    if len({json.dumps(s, sort_keys=True) for s in source_ids}) != n:
        raise ValueError('Ambiguous repeated source identity; cannot claim independent source recovery')
    before = _array(output['diagnostics']['scores_before_adjustment'])[i, 0]
    initial, final = _array(output['initial_logits'])[i, 0], _array(output['final_logits'])[i, 0]
    chosen = _array(output['selected_candidate'])[i, 0]
    chosen_valid = _array(output['selected_valid'])[i, 0]
    raw_score = _array(raw['candidate_logits'])[i]
    mech = output['diagnostics']['mechanism']
    delta = _array(mech['delta'])[i] if 'delta' in mech else np.zeros((n, k))
    packet_lookup = {}
    if packet is not None:
        packet.validate()
        for row, sid in enumerate(packet.source_ids):
            if json.dumps(sid, sort_keys=True) in packet_lookup:
                raise ValueError('Repeated source identity in final packet')
            packet_lookup[json.dumps(sid, sort_keys=True)] = row
    records, changed = [], 0
    details = postselection or {}
    local_checks = {} if local is None else {key: _array(v)[i] for key, v in local['eligibility_checks'].items()}
    for s in range(n):
        stages = dict(raw_retrieval=_stage(raw_score[s], -np.inf, raw_valid[s], candidate_ids[s]),
            before_correction=_stage(before[s], initial[s, -1], valid[s], candidate_ids[s]),
            after_correction=_stage(initial[s, :k], initial[s, -1], valid[s], candidate_ids[s]),
            after_feedback=_stage(final[s, :k], final[s, -1], valid[s], candidate_ids[s], actual_hard=True))
        new_winner = stages['before_correction']['option_slot'] != stages['after_correction']['option_slot'] and stages['after_correction']['option_slot'] is not None
        changed += int(new_winner)
        candidates = []
        for c in range(k):
            failures = []
            if not raw_valid[s, c]:
                failures.append('raw_source_or_candidate_invalid')
            elif local is not None:
                failures.extend(key for key, mask in local_checks.items() if not mask[s, c])
            candidate = dict(candidate_id=candidate_ids[s][c], input_slot=c, raw_xy=_value(raw_xy[s, c]),
                active_xy=_value(active_xy[s, c]), raw_valid=bool(raw_valid[s, c]), active_valid=bool(valid[s, c]),
                raw_retrieval_score=_value(raw_score[s, c]), correction_delta=_value(delta[s, c]),
                before_rank=stages['before_correction']['candidate_ranks'][c], after_rank=stages['after_correction']['candidate_ranks'][c],
                before_score=stages['before_correction']['candidate_scores'][c], after_score=stages['after_correction']['candidate_scores'][c],
                feedback_score=stages['after_feedback']['candidate_scores'][c], review_failure_reasons=failures)
            if 'support' in mech:
                candidate['support'] = _value(_array(mech['support'])[i, s, c])
                candidate['support_usable'] = bool(valid[s, c] and (
                    int(_array(mech['valid_neighbor_count'])[i, s, c]) > 0 if 'valid_neighbor_count' in mech
                    else _array(mech['valid_combination_count'])[i, s].sum() > 0))
            for name in ['shared_anchor_conflict_count', 'shared_anchor_comparison_count']:
                if name in mech:
                    candidate[name] = int(_array(mech[name])[i, s, c])
            if local is not None:
                candidate.update(refined_xy=_value(_array(local['candidate_xy_refined'])[i, s, c]),
                    locator_probability=_value(_array(local['probability'])[i, s, c]),
                    evidence=_value(_array(local['evidence'])[i, s, c]))
            candidates.append(candidate)
        terminal = dict(present=False, eligible=False, failure_reasons=[])
        key = json.dumps(source_ids[s], sort_keys=True)
        if packet is not None and key in packet_lookup:
            p = packet_lookup[key]
            terminal = dict(present=True, source_id=packet.source_ids[p], candidate_id=packet.candidate_ids[p],
                source_xy=_value(packet.source_xy[p]), target_xy=_value(packet.target_xy[p]),
                score=_value(packet.scores[p]), eligible=bool(packet.eligible[p]), stage=packet.stage,
                coordinate_lineage='reviewed_candidate_endpoint' if method == 'B3' else 'actual_localized_endpoint_from_affine_query_center; candidate_id_is_coarse_selection_ancestor',
                failure_reasons=[])
            if not terminal['eligible']:
                terminal['failure_reasons'].append('final_native_eligibility_false')
            if common_estimate is not None:
                terminal['common_filter_kept'] = p in common_estimate.get('kept_indices', [])
                terminal['common_ransac_inlier'] = p in common_estimate.get('inlier_indices', [])
        if not source_valid[s]:
            terminal['failure_reasons'].append('source_invalid')
        if not valid[s].any():
            terminal['failure_reasons'].append('no_active_candidates')
        if not chosen_valid[s]:
            terminal['failure_reasons'].append('model_null_or_invalid_selection')
        if not bool(_array(output['hard_valid'])[i, 0]):
            terminal['failure_reasons'].append('internal_hard_affine_invalid')
        for name in ['local_valid', 'stage4_active', 'stage2_active', 'quality_pass', 'native_accepted']:
            if name in details and not bool(_array(details[name])[s]):
                terminal['failure_reasons'].append(name+'_false')
        if 'query_centers' in details:
            terminal['actual_query_center_xy'] = _value(_array(details['query_centers'])[s])
        record = dict(source_id=source_ids[s], source_xy=_value(source[s]), source_valid=bool(source_valid[s]),
            candidates=candidates, stages=stages, new_winner_after_correction=bool(new_winner),
            model_selected_slot=int(chosen[s]) if chosen_valid[s] else None,
            model_selected_id=candidate_ids[s][int(chosen[s])] if chosen_valid[s] else None,
            final_correspondence=terminal)
        if 'supporting_source_indices' in mech:
            ix = _array(mech['supporting_source_indices'])[i, s]
            record['neighbor_source_ids'] = [source_ids[int(j)] for j in ix]
            for c in range(k):
                record['candidates'][c]['valid_neighbor_count'] = int(_array(mech['valid_neighbor_count'])[i, s, c])
                record['candidates'][c]['neighbor_support'] = _value(_array(mech['neighbor_support'])[i, s, c])
                record['candidates'][c]['neighbor_vote_valid'] = _value(_array(mech['neighbor_support_valid'])[i, s, c])
        records.append(record)
    factors = []
    if 'triangle_indices' in mech:
        ix, keep = _array(mech['triangle_indices'])[i], _array(mech['triangle_valid'])[i]
        per_factor = _array(mech['support_per_factor'])[i]
        for s in range(n):
            for t in range(ix.shape[1]):
                factors.append(dict(query_source_id=source_ids[s], factor_slot=t, valid=bool(keep[s, t]),
                    anchor_source_ids=[source_ids[int(j)] for j in ix[s, t]],
                    barycentric=_value(_array(mech['barycentric'])[i, s, t]),
                    area_px2=_value(_array(mech['triangle_area_px2'])[i, s, t]),
                    condition=_value(_array(mech['triangle_condition'])[i, s, t]),
                    valid_combination_count=int(_array(mech['valid_combination_count'])[i, s, t]),
                    candidate_support=[dict(candidate_id=candidate_ids[s][c], support=_value(per_factor[s, t, c]),
                        best_anchor_candidate_ids=([candidate_ids[int(a)][int(slot)] for a, slot in zip(ix[s, t], _array(mech['best_anchor_candidate_slots'])[i, s, t, c])]
                            if int(_array(mech['valid_combination_count'])[i, s, t]) else None)) for c in range(k)]))
    arrays = None
    if export_arrays:
        arrays = _tree_arrays(dict(raw=raw, active=active, mechanism=mech,
            initial_logits=output['initial_logits'], final_logits=output['final_logits'], local=local))
    result = dict(schema='candidate_mechanism_checkpoints.v1', method=method, pair_id=meta['sample_ids'][i],
        coordinate_frame='original256pixelcenters_xy', candidate_ID_contract='provided_input_identity; slots_are_not_identity',
        score_context='B3 before_correction is AFTER local review; raw_retrieval is pre-review frozen provenance',
        prior_options_are_diagnostic_not_actions=True, first_actual_hard_selection='after_feedback',
        internal_geometry={name:dict(valid=bool(_array(output[valid_name])[i, 0]), matrix=_value(_array(value)[i, 0]))
            for name, value, valid_name in [('first_soft', output['diagnostics']['initial_affine_soft'], 'soft_valid'),
                ('final_soft', output['affine_soft'], 'soft_valid'), ('hard_selected', output['affine_hard'], 'hard_valid')]},
        records=records, B2_factors=factors,
        queries=None if local is None else {key:local[key] for key in ['requested_valid_candidate_queries','actual_candidate_queries','dense_candidate_slots_evaluated','complete_locator_passes']},
        local_evidence_names=None if local is None else list(local['evidence_names']),
        summary=dict(new_winner_after_correction_sources=changed, correctness='not_evaluated_in_GT_free_trace',
            model_selected_sources=int(chosen_valid.sum()), final_eligible_correspondences=0 if packet is None else int(np.asarray(packet.eligible).sum())),
        native_selection_status=details.get('native_selection_status', 'not_observed'),
        common_geometry=None if common_estimate is None else dict(success=common_estimate['success'], status=common_estimate['status']),
        arrays=arrays, arrays_exported=bool(export_arrays))
    # Correct the FIRST fit mask: it can differ from final soft validity.
    result['internal_geometry']['first_soft']['valid'] = bool(_array(output['diagnostics']['initial_soft_valid'])[i, 0])
    result['internal_geometry']['soft_hard_gap'] = dict(
        valid=bool(_array(output['diagnostics']['soft_hard_valid'])[i, 0]),
        rmse_px=_value(_array(output['diagnostics']['soft_hard_rmse_px'])[i, 0]),
        grid='native_internal_control_grid; not_public_evaluation_grid')
    for stage, name in [('first_soft', 'initial_fit'), ('final_soft', 'soft_fit'), ('hard_selected', 'hard_fit')]:
        result['internal_geometry'][stage]['fit_status'] = dict(output['diagnostics'][name][i][0])
    if result['queries'] is not None:
        result['queries'].update(counts_scope='batch_aggregate', pair_requested_valid_queries=int(raw_valid.sum()))
    return result


def export_checkpoints(directory, trace):
    """Explicit export only; no dense npz exists unless arrays were requested."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    summary = {k:v for k,v in trace.items() if k != 'arrays'}
    (directory/'checkpoints.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    if trace['arrays'] is not None:
        np.savez_compressed(directory/'arrays.npz', **trace['arrays'])
