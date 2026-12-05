"""Tests for arithmetic/report semantics only; no model or real data fixtures."""
import copy
import numpy as np
import pytest

from scripts.analyze_module_val_mechanism_offline import (
    b1_candidates, b3_chain, geometry_probes, guard, spatial, stats,
)


A=np.array([[1.,0.,0.],[0.,1.,0.]])


def source(*, winner=0, good_slot=1, delta=.1, null=-2.):
    cs=[]
    for i in range(4):
        score=1. if i==0 else .5-i*.1
        xy=[30.,30.] if i==good_slot else [70.+i,70.]
        d=delta if i==good_slot else 0.
        cs.append(dict(candidate_id=100+i,input_slot=i,raw_xy=xy,active_xy=xy,
            raw_valid=True,active_valid=True,before_score=score,after_score=score+d,
            correction_delta=d,before_rank=i+1,after_rank=i+1,support=.6 if i==good_slot else .4,
            support_usable=True,valid_neighbor_count=8,review_failure_reasons=[],locator_probability=.9))
    after=max(range(4),key=lambda i:cs[i]['after_score'])
    if cs[after]['after_score']<null:after=None
    return dict(source_id=7,source_xy=[30.,30.],source_valid=True,candidates=cs,
        stages=dict(before_correction=dict(option_slot=winner,option_id=None if winner is None else 100+winner,null_score=null),
                    after_correction=dict(option_slot=after,null_score=null)),
        model_selected_slot=after,model_selected_id=None if after is None else 100+after)


def test_positive_support_can_still_have_insufficient_score_gain():
    r=[e for e in b1_candidates(source(),A) if e['correct_nonwinner']][0]
    assert r['relative_support']>0 and r['relative_score_gain']>0
    assert not r['promoted'] and r['category']=='positive_gain_insufficient_for_top_option'
    assert r['score_gap_before']==pytest.approx(.6)
    assert r['deficit_vs_original_winner_after']==pytest.approx(.5)


def test_negative_relative_score_is_separate_from_support_discrimination():
    r=[e for e in b1_candidates(source(delta=-.1),A) if e['correct_nonwinner']][0]
    assert r['relative_support']>0 and r['relative_score_gain']<0
    assert r['category']=='no_positive_relative_score_gain'


def test_null_competitor_has_no_support_not_zero_support():
    r=[e for e in b1_candidates(source(winner=None,null=2.),A) if e['correct_nonwinner']][0]
    assert r['winner_support'] is None and r['relative_support'] is None
    assert r['before_winner_delta']==0
    assert r['relative_support_vs_best_other_candidate']>0


def test_absent_or_invalid_correct_candidate_not_called_recovery():
    s=source();s['candidates'][1]['active_valid']=False
    assert not any(e['correct_nonwinner'] for e in b1_candidates(s,A))
    s=source(good_slot=99)
    assert not any(e['correct_nonwinner'] for e in b1_candidates(s,A))


def test_diagnostic_boundary_remains_inclusive2px():
    s=source();s['candidates'][1]['active_xy']=[32.,30.]
    assert any(e['correct_nonwinner'] for e in b1_candidates(s,A))
    s['candidates'][1]['active_xy']=[32.000001,30.]
    assert not any(e['correct_nonwinner'] for e in b1_candidates(s,A))


def test_known_translation_uses_same_reference_probes():
    a=A.copy();a[:,2]=[3.,-2.]
    _,_,p,q=geometry_probes(a)
    assert len(p)>0 and np.allclose(q-p,[3.,-2.])


def test_empty_spatial_and_stats_remain_null():
    assert stats([])['median'] is None
    assert spatial([])['bbox_area_fraction'] is None
    assert spatial([[1.,1.],[2.,2.]])['rank']==1


def test_b3_masks_counts_quality_and_filter_are_separate(monkeypatch):
    import cv2
    monkeypatch.setattr(cv2,'estimateAffine2D',lambda *a,**k:pytest.fail('No solver replay'))
    monkeypatch.setattr(cv2,'imread',lambda *a,**k:pytest.fail('No image read'))
    sources=[]
    for j in range(3):
        s=source();s['source_id']=j;s['model_selected_slot']=1;s['model_selected_id']=101
        s['final_correspondence']=dict(present=True,source_xy=s['source_xy'],target_xy=[30.,30.],score=.9,
            eligible=j!=0,common_filter_kept=j!=0,common_ransac_inlier=j==2,
            failure_reasons=['quality_pass_false'] if j==0 else [])
        sources.append(s)
    tr=dict(trace=dict(pair_id='synthetic',records=sources))
    row=dict(parent_group='group',failure_detail='fewer_than_six_inliers',registration_rmse=None,matches=2,inliers=1)
    r,s,c=b3_chain(tr,row,A)
    assert r['raw_candidates']==r['active_candidates']==12
    assert r['selected_sources']==3 and r['native_eligible_sources']==2
    assert r['common_filtered_sources']==2 and r['terminal_inliers_sources']==1
    assert r['selected_quality_fail']==1
    assert s[0]['first_observed_loss']=='native_quality_failure'
    assert s[1]['first_observed_loss']=='public_ransac_outlier'


def test_guard_blocks_images_and_weight_load_but_not_json():
    for path in ['foo.png','foo.pt','foo.tif']:
        with pytest.raises(PermissionError):guard('open',(path,'rb'))
    guard('open',('saved_trace.jsonl','r'))
    with pytest.raises(PermissionError):guard('import',('torch',))
