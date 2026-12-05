"""Synthetic metric definitions; no image IO, model weights, or optimizer."""
import numpy as np
import pytest
from sdgm.eight_metric_reporting import matching_record, summarize_matching, registration_columns, common_filtered_correspondences, parameter_inventory


def pair(name='p', empty=False):
    a=np.array([[20.,20.],[40.,40.],[60.,60.],[20.,20.]])
    b=a+np.array([[0.,0.],[3.,0.],[5.,0.],[0.,0.]])
    final_a=a[:3] if not empty else a[:0]
    final_b=b[:3] if not empty else b[:0]
    return matching_record(name,a,b,np.ones(4,bool),final_a,final_b,np.eye(3))


def test_strict3_5_and_initial_target_dedup():
    r=pair()
    assert r['NIM3_target_unique']==1 and r['NCM3']==1 and r['NCM5']==2
    assert r['Precision3_pct']==pytest.approx(100/3) and r['Precision5_pct']==pytest.approx(200/3)
    assert r['Recall3_pct']==100


def test_empty_prediction_and_zero_nim_undefined_not_fabricated():
    r=pair(empty=True)
    assert r['NCM3']==r['Precision3_pct']==r['Recall3_pct']==0
    z=np.empty((0,2));r=matching_record('z',z,z,np.empty(0,bool),z,z,np.eye(3))
    assert r['Recall3_pct'] is None and r['recall_status']=='undefined_zero_NIM'


def test_new_refinement_can_exceed_initial_nim_no_clip():
    a=np.array([[20.,20.],[40.,40.]])
    r=matching_record('p',a,a+[[0,0],[8,0]],np.ones(2,bool),a,a,np.eye(3))
    assert r['NIM3_target_unique']==1 and r['NCM3']==2 and r['Recall3_pct']==200 and r['recall_above_100']


def test_dedup_is_target_not_source_and_only_correct_initial_entries():
    a=np.array([[20.,20.],[21.,20.],[22.,20.],[50.,50.]])
    b=np.array([[20.,20.],[20.,20.],[20.,20.],[50.,50.]])
    mask=np.array([1,1,1,0],bool)
    r=matching_record('p',a,b,mask,a[:0],b[:0],np.eye(3))
    assert r['NIM3_target_unique']==1
    r=matching_record('p',a,b,mask,a[:0],b[:0],[[1,0,50],[0,1,0]])
    assert r['NIM3_target_unique']==0


def test_aggregation_macro_micro_missing_and_defined_count():
    a,b=pair('a'),pair('b',empty=True)
    z=np.empty((0,2));c=matching_record('c',z,z,np.empty(0,bool),z,z,np.eye(3))
    s=summarize_matching([a,b,c],['a','b','c'])
    assert s['NCM3']==pytest.approx(1/3) and s['Recall3_pct']==50 and s['Recall_defined_pairs']==2
    assert s['Precision3_pct']==pytest.approx(100/9) and s['micro']['Precision3_pct']==pytest.approx(100/3)
    with pytest.raises(ValueError):summarize_matching([a,b],['a','b','c'])
    with pytest.raises(ValueError):summarize_matching([a,a],['a','b'])


def test_registration_full_denominator_strict5_mean_includes_large_errors():
    rows=[dict(pair_id=str(i),solved=e is not None,rmse_px=e) for i,e in enumerate([0.,3.,5.,20.,None])]
    s=registration_columns(rows,[str(i) for i in range(5)])
    assert s['SR_pct']==40 and s['RMSE_pixel']==7 and s['valid_pairs']==4 and s['N']==5
    assert s['RMSE_median_pixel']==4
    with pytest.raises(ValueError):registration_columns(rows[:-1],[str(i) for i in range(5)])
    with pytest.raises(ValueError):registration_columns([dict(pair_id='p',solved=False,rmse_px=0.)],['p'])


def test_common_filter_gt_free_does_not_filter_by_reference_error():
    mask=np.ones((256,256),bool)
    a=np.array([[20.,20.],[40,40],[60,60],[80,80],[100,100.]])
    b=np.array([[200.,200.],[np.nan,40],[256,60],[80,80],[100,100.]])
    score=np.array([1.,1.,1.,-1.,.5])
    before=(a.copy(),b.copy(),score.copy())
    s,t,q,ix=common_filtered_correspondences(a,b,score,mask,mask)
    assert ix.tolist()==[0,4] and t[0,0]==200
    np.testing.assert_array_equal(a,before[0]);np.testing.assert_array_equal(b,before[1]);np.testing.assert_array_equal(score,before[2])


def test_params_include_frozen_and_shared_count_once():
    import torch
    m=torch.nn.Module();m.a=torch.nn.Linear(2,3);m.b=m.a;m.teacher=torch.nn.Linear(3,1).requires_grad_(False)
    m.register_buffer('not_parameter',torch.ones(100))
    r=parameter_inventory(m)
    assert r['total']==13 and r['trainable']==9 and r['frozen']==4


def test_checkpoint_bridge_uses_actual_terminal_and_requires_filter_outcome():
    from sdgm.eight_metric_reporting import matching_from_checkpoint
    row=dict(source_xy=[20.,20.],source_valid=True,candidates=[dict(raw_xy=[20.,20.],raw_valid=True)],
        final_correspondence=dict(present=True,eligible=True,source_xy=[20.,20.],target_xy=[22.9,20.],common_filter_kept=True))
    tr=dict(pair_id='p',records=[row]);r=matching_from_checkpoint(tr,np.eye(3))
    assert r['NIM3_target_unique']==r['NCM3']==1
    row['final_correspondence']['target_xy']=[23.,20.]
    assert matching_from_checkpoint(tr,np.eye(3))['NCM3']==0
    del row['final_correspondence']['common_filter_kept']
    with pytest.raises(ValueError):matching_from_checkpoint(tr,np.eye(3))


def test_empty_or_entirely_filtered_matches_do_not_call_empty_remap():
    mask=np.ones((256,256),bool);z=np.empty((0,2))
    s,t,q,ix=common_filtered_correspondences(z,z,np.empty(0),mask,mask)
    assert s.shape==t.shape==(0,2) and len(q)==len(ix)==0
    s,t,q,ix=common_filtered_correspondences(np.array([[20.,20.]]),np.array([[256.,20.]]),np.array([1.]),mask,mask)
    assert s.shape==t.shape==(0,2) and len(q)==0


def test_saved_correspondences_independent_recompute_and_tamper_detection(tmp_path):
    import json
    from scripts.report_eight_metrics import recompute
    a=np.array([[20.,20.],[40.,40.],[60.,60.]])
    b=a+[[0,0],[3,0],[5,0]]
    row=matching_record('p',a,b,np.ones(3,bool),a,b,np.eye(3))
    (tmp_path/'expected_pair_ids.json').write_text(json.dumps(['p']))
    (tmp_path/'matching_records.jsonl').write_text(json.dumps(row)+'\n')
    (tmp_path/'matching_summary.json').write_text(json.dumps(summarize_matching([row],['p'])))
    (tmp_path/'correspondences').mkdir()
    def save(target):
        np.savez_compressed(tmp_path/'correspondences/0000.npz',initial_source=a,initial_target=b,
            initial_valid=np.ones(3,bool),final_source=a,final_target=target,A_forward=np.eye(3),pair_id=np.asarray('p'))
    save(b)
    assert recompute(tmp_path)['NCM3']==1
    save(a)
    with pytest.raises(ValueError,match='summary differs'):recompute(tmp_path)
