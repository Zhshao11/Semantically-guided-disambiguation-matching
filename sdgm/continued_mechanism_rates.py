"""Predeclared numerator/denominator summaries from existing saved checkpoints.

No forwards, solvers, thresholds or extra effect investigation. Uses <=2px labels
already saved by the original epoch-end validation and existing spatial helper.
"""
from collections import Counter
import gzip
import json

from scripts.analyze_module_val_mechanism_offline import spatial


def rate(n, d):
    return dict(numerator=int(n), denominator=int(d), fraction=float(n/d) if d else None)


def mechanism_rates(path):
    counts=Counter();spatial_sums=Counter();n_pairs=0;method=None
    with gzip.open(path,'rt') as f:
        for line in f:
            row=json.loads(line);trace=row['trace'];method=trace['method'];n_pairs+=1
            stage_points={key:[] for key in ['raw_pool','active_pool','selected','native','filtered','inlier']}
            stage_correct={key:[] for key in stage_points}
            for src,d in zip(trace['records'],row['offline_diagnostic']['sources']):
                assert src['source_id']==d['source_id']
                cs=src['candidates'];before=src['stages']['before_correction']['option_slot'];fc=src['final_correspondence']
                winner_delta=0. if before is None else cs[before]['correction_delta']
                for c in cs:
                    if not c['active_valid'] or c['input_slot']==before:continue
                    counts['nonwinner_candidates']+=1
                    positive=c['correction_delta']-winner_delta>0
                    counts['nonwinner_favorable']+=positive
                    if c['candidate_id'] in d['active_correct_ids']:
                        counts['correct_nonwinner_candidates']+=1;counts['correct_nonwinner_favorable']+=positive
                if d['promoted_existing_correct_identity']:
                    counts['correct_promotions']+=1
                    counts['correct_promotion_feedback_retained']+=not d['feedback_cancels_correct_promotion']
                    identity=src['stages']['after_correction']['option_id']
                    retained=fc['present'] and fc['eligible'] and fc['candidate_id']==identity
                    counts['correct_promotion_native_retained']+=retained
                    counts['correct_promotion_filtered_retained']+=retained and fc.get('common_filter_kept',False)
                    counts['correct_promotion_inlier_retained']+=retained and fc.get('common_ransac_inlier',False)
                masks=dict(raw_pool=any(c['raw_valid'] for c in cs),active_pool=any(c['active_valid'] for c in cs),
                    selected=src['model_selected_slot'] is not None,native=fc['eligible'],
                    filtered=fc.get('common_filter_kept',False),inlier=fc.get('common_ransac_inlier',False))
                good=dict(raw_pool=d['raw_pool_has_correct'],active_pool=d['active_pool_has_correct'],
                    selected=d['selected_active_candidate_correct'],native=bool(d['final_eligible_endpoint_correct']),
                    filtered=bool(d['final_eligible_endpoint_correct'] and masks['filtered']),
                    inlier=bool(d['final_eligible_endpoint_correct'] and masks['inlier']))
                for k,available in masks.items():
                    counts[k+'_sources']+=available;counts[k+'_correct_sources']+=good[k]
                    if available:stage_points[k].append(src['source_xy'])
                    if good[k]:stage_correct[k].append(src['source_xy'])
            for k in stage_points:
                spatial_sums[k+'_occupied']+=spatial(stage_points[k])['occupied_16x16_cells']
                spatial_sums[k+'_correct_occupied']+=spatial(stage_correct[k])['occupied_16x16_cells']
    assert n_pairs==176
    return dict(method=method,pairs=n_pairs,candidate_correctness='saved <=2px diagnostic; not training8/12 or SR3/5',
        own_candidate_pools=True,
        B1_nonwinner_favorable=rate(counts['nonwinner_favorable'],counts['nonwinner_candidates']),
        B1_correct_nonwinner_favorable=rate(counts['correct_nonwinner_favorable'],counts['correct_nonwinner_candidates']),
        B2_correct_promotion_feedback_retained=rate(counts['correct_promotion_feedback_retained'],counts['correct_promotions']),
        B2_correct_promotion_native_retained=rate(counts['correct_promotion_native_retained'],counts['correct_promotions']),
        B2_correct_promotion_filtered_retained=rate(counts['correct_promotion_filtered_retained'],counts['correct_promotions']),
        B2_correct_promotion_inlier_retained=rate(counts['correct_promotion_inlier_retained'],counts['correct_promotions']),
        B3_stages={k:dict(correct_sources=rate(counts[k+'_correct_sources'],counts[k+'_sources']),
            source_grid_coverage=rate(spatial_sums[k+'_occupied'],n_pairs*256),
            correct_source_grid_coverage=rate(spatial_sums[k+'_correct_occupied'],n_pairs*256)) for k in stage_points},
        counts=dict(counts),space_contract='16x16 descriptive cells; no new filtering; fractions aggregate per-pair occupied cells /176*256')
