"""Synthetic-only module-v3 contracts. No dataset image or learned weight load."""
import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from sdgm.module_protocol import (Permissions, ProtocolBundle, RoleAccess, ParentStream, canonical,
    draw_training_affine, digest, require_real_execution, validate_role_metadata, verify_files)
from sdgm.module_evaluation import (Correspondences, estimate_common, evaluate_pair, summarize, paired_change,
    convert_scores, restore_correspondences, restore_transform, feature_centers, bootstrap_values, mask_at)
from sdgm.module_lifecycle import (SelectionState, AccumulationLedger, REQUIRED_RESUME, make_resume_snapshot, validate_resume)
from sdgm.module_data_adapter import generate_inputs, AuthorizedPairs
from sdgm.os8044_reference.geomcore.geometry import affine_from_parameters, transform_points, resize_affine
from sdgm.os8044_reference.geomcore.evaluation import fixed_synthetic_probes


@pytest.fixture(autouse=True)
def forbid_optimizer_and_image_io(monkeypatch):
    monkeypatch.setattr(torch.optim.Optimizer, '__init__', lambda *a, **k: pytest.fail('optimizer construction forbidden'))
    monkeypatch.setattr(torch, 'load', lambda *a, **k: pytest.fail('weight/state loading forbidden in module synthetic tests'))
    monkeypatch.setattr(cv2, 'imread', lambda *a, **k: pytest.fail('dataset decoder forbidden'))


def record(i, role):
    return dict(pair_id=f'pair/{i}', split='train', optical_path=f'{role}/opt{i}.png', sar_path=f'{role}/sar{i}.png', optical_sha256=f'o{i}', sar_sha256=f's{i}')


def roles():
    return {r: [record(i, r)] for r, i in zip(['module_train', 'module_val', 'module_test'], [1, 2, 3])}


def test_role_whitelist_side_hashes_groups_and_unused_paths(tmp_path):
    r = roles(); groups = {row['pair_id']: f'g{i}' for i, row in enumerate([r[k][0] for k in r])}
    assert validate_role_metadata(r, groups)['module_val']['pairs'] == 1
    access = RoleAccess(tmp_path, r, [r['module_train'][0]], Permissions(training=True, module_val=True, engineering_zero=True, calibration=True))
    assert access.paths('training', 'pair/1')[0] == tmp_path/'module_train/opt1.png'
    for action, pid in [('training', 'pair/2'), ('module_val', 'pair/1'), ('training', 'pair/unused'), ('training', 'official/train/4'), ('engineering_zero', 'pair/2'), ('calibration', 'pair/2')]:
        with pytest.raises(PermissionError): access.paths(action, pid)
    with pytest.raises(PermissionError): access.check_path('training', 'pair/1', tmp_path/'module_val/opt2.png')
    with pytest.raises(PermissionError): RoleAccess(tmp_path, r, []).paths('training', 'pair/1')
    for key in ['optical_sha256', 'sar_sha256']:
        bad = copy.deepcopy(r); bad['module_val'][0][key] = r['module_train'][0][key]
        with pytest.raises(ValueError, match='overlap'): validate_role_metadata(bad, groups)
    badg = dict(groups); badg['pair/2'] = groups['pair/1']
    with pytest.raises(ValueError, match='overlap'): validate_role_metadata(r, badg)
    bad = copy.deepcopy(r); bad['module_train'][0]['optical_path'] = '../escape.png'
    with pytest.raises(PermissionError): RoleAccess(tmp_path, bad, [], Permissions(training=True)).paths('training', 'pair/1')


def test_frozen_digest_and_matrix_tampering_denied(tmp_path):
    p = tmp_path/'matrix.json'; p.write_text('[[1,0,0],[0,1,0]]')
    checksum = digest(p); verify_files(tmp_path, {'matrix.json': checksum})
    p.write_text('[[1,0,1],[0,1,0]]')
    with pytest.raises(ValueError, match='changed'): verify_files(tmp_path, {'matrix.json': checksum})
    with pytest.raises(ValueError): verify_files(tmp_path, {'absent.json': checksum})
    with pytest.raises(ValueError): verify_files(tmp_path, {'image.png': checksum})


def test_parent8044_filter_tokens_microbatch_and_resume_no_duplicates():
    parent = [dict(pair_id=f'p/{i}') for i in range(8044)]
    train = {f'p/{i}' for i in range(0, 3000, 2)}
    stream = ParentStream(parent, train)
    public = torch.random.get_rng_state().clone()
    expected = []
    for epoch in [0, 1]:
        order = torch.randperm(8044, generator=torch.Generator().manual_seed(20261204+epoch)).tolist()
        expected += [(parent[ix]['pair_id'], epoch*8044+pos) for pos, ix in enumerate(order) if parent[ix]['pair_id'] in train]
    seen = []
    for epoch in [0, 1]:
        while stream.position < 8044:
            batch = stream.next_microbatch(2)
            for item in batch: seen.append((item['pair_id'], item['presentation_token']))
            if len(seen) in [10, 1500, 1510]:
                restored = ParentStream(parent, train); restored.load_state_dict(stream.state_dict()); stream = restored
        stream.finish_epoch()
    assert seen == expected and len(seen) == 3000 and len(set(seen)) == 3000
    assert torch.equal(public, torch.random.get_rng_state())
    assert stream.next_microbatch() == []
    bad = stream.state_dict(); bad['filtered_presentations'] -= 1
    with pytest.raises(ValueError): ParentStream(parent, train).load_state_dict(bad)
    assert any(token != i for i, (_, token) in enumerate(seen[:1500]))


def test_parent_online_local_rng_draw_order_and_no_public_rng_use():
    pair, token = 'synthetic/p', 8051
    before = torch.random.get_rng_state().clone()
    matrix = draw_training_affine(pair, token)
    import hashlib
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f'20261204/{pair}/{token}/OS8044-online-v1'.encode()).digest()[:8], 'little'))
    angle, scale = rng.uniform(-10, 10), rng.uniform(.9, 1.1)
    shift, shear = rng.uniform(-16, 16, 2), np.tan(np.deg2rad(rng.uniform(-5, 5, 2)))
    np.testing.assert_array_equal(matrix, affine_from_parameters(256, 256, angle, (scale, scale), shear, shift))
    np.testing.assert_array_equal(matrix, draw_training_affine(pair, token))
    assert not np.array_equal(matrix, draw_training_affine(pair, token+1))
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize('matrix', [
    affine_from_parameters(256,256,translation=(7,-3)), affine_from_parameters(256,256,angle_deg=8),
    affine_from_parameters(256,256,scale=(.93,.93)), affine_from_parameters(256,256,shear=(.05,-.03))])
def test_coordinate_restore_independent_grid_and_warp(matrix):
    source, target = fixed_synthetic_probes(matrix)
    assert 0 < len(source) <= 256
    ps = resize_affine((256,256),(128,128)); pt = np.array([[1.,0.,-11.],[0.,1.,9.]])
    input_matrix = (np.vstack([pt,[0,0,1]])@np.vstack([matrix,[0,0,1]])@np.linalg.inv(np.vstack([ps,[0,0,1]])))[:2]
    np.testing.assert_allclose(restore_transform(input_matrix, ps, pt), matrix, atol=1e-12)
    pack = Correspondences(transform_points(source,ps), transform_points(target,pt), np.ones(len(source)),np.ones(len(source),bool),list(range(len(source))),list(range(len(source))),'B0','synthetic')
    restored = restore_correspondences(pack,ps,pt)
    np.testing.assert_allclose(restored.source_xy,source,atol=1e-12);np.testing.assert_allclose(restored.target_xy,target,atol=1e-12)
    mask = np.ones((256,256),bool)
    row = evaluate_pair('p','g',dict(success=True,matrix=matrix),matrix,mask,mask)
    assert row['registration_rmse'] < 1e-11
    synthetic = np.arange(256*256,dtype=np.uint8).reshape(256,256)
    generated = generate_inputs(synthetic,synthetic,matrix)
    expected = cv2.warpAffine(synthetic,matrix,(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    np.testing.assert_array_equal(generated['sar_aug_unit'],expected.astype(np.float32)/255.)
    support = cv2.warpAffine(np.ones((256,256),np.float32),matrix,(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0) > .999
    np.testing.assert_array_equal(generated['valid1'],support)
    centers = feature_centers([[0,0],[1,2]],(8,8),(3.5,3.5))
    np.testing.assert_array_equal(centers,[[3.5,3.5],[11.5,19.5]])


@pytest.mark.parametrize('offset,SR3,SR5', [(3.,False,True),(5.,False,False)])
def test_strict_boundaries_and_predicted_out_of_bounds_not_dropped(offset,SR3,SR5):
    matrix = np.array([[1.,0.,offset],[0.,1.,0.]])
    mask = np.ones((256,256),bool)
    r = evaluate_pair('p','g',dict(success=True,matrix=matrix),np.eye(3)[:2],mask,mask)
    assert r['registration_rmse'] == offset and r['SR3'] == SR3 and r['SR5'] == SR5
    matrix[0,2]=500
    r=evaluate_pair('p','g',dict(success=True,matrix=matrix),np.eye(3)[:2],mask,mask)
    assert r['num_evaluation_points']==256 and r['registration_rmse']==500


def packet(source, target=None, scores=None):
    source=np.asarray(source,np.float64).reshape(-1,2);n=len(source)
    return Correspondences(source,source.copy() if target is None else np.asarray(target,np.float64),
        np.ones(n) if scores is None else np.asarray(scores),np.ones(n,bool),list(range(n)),list(range(n)),'B0','synthetic')


def test_common_backend_locked_parameters_float32_rng_reset_and_minimum_inliers(monkeypatch):
    mask=np.ones((256,256),bool);xy=np.array([[10,10],[30,10],[10,30],[50,50],[70,20],[90,90]],float)
    resets=[];calls=[]
    monkeypatch.setattr(cv2,'setRNGSeed',lambda seed:resets.append(seed))
    def fit(a,b,**kw):
        assert a.dtype==b.dtype==np.float32;calls.append(kw)
        return np.eye(3)[:2],np.ones((len(a),1),np.uint8)
    monkeypatch.setattr(cv2,'estimateAffine2D',fit)
    for _ in range(2):assert estimate_common(packet(xy),mask,mask)['success']
    assert resets==[20261125,20261125]
    assert calls[0]==dict(method=cv2.RANSAC,ransacReprojThreshold=3.,maxIters=5000,confidence=.999,refineIters=10)
    assert estimate_common(packet(xy[:3]),mask,mask)['status']=='fewer_than_six_inliers'
    assert not estimate_common(packet(xy[:2]),mask,mask)['backend_attempted']
    np.testing.assert_allclose(convert_scores([-2.,0.,2.],3,'registered_logit_sigmoid'),1/(1+np.exp([2.,0.,-2.])))
    np.testing.assert_array_equal(convert_scores(None,3,'constant_one_missing'),np.ones(3))
    no_scores=packet(xy);no_scores.scores=None;no_scores.score_conversion='constant_one_missing'
    assert estimate_common(no_scores,mask,mask)['success']
    with pytest.raises(ValueError): convert_scores([-1.],1,'probability_identity')


def test_failures_missing_no_probes_nonfinite_degenerate_keep_planned_denominator():
    mask=np.ones((256,256),bool);gt=np.eye(3)[:2]
    sources=[np.empty((0,2)),np.array([[1,1],[2,2],[3,3]],float),np.full((6,2),np.nan)]
    estimates=[estimate_common(packet(x),mask,mask) for x in sources]
    assert [x['status'] for x in estimates]==['empty_correspondences','degenerate_source_rank','insufficient_filtered_correspondences']
    expected={f'p/{i}':f'g/{i}' for i in range(8)}
    records=[evaluate_pair(f'p/{i}',f'g/{i}',e,gt,mask,mask) for i,e in enumerate(estimates)]
    records += [evaluate_pair('p/3','g/3',None,gt,mask,mask),evaluate_pair('p/4','g/4',dict(success=True,matrix=gt),gt,np.zeros_like(mask),mask),
                evaluate_pair('p/5','g/5',dict(success=True,matrix=np.full((2,3),np.nan)),gt,mask,mask),
                evaluate_pair('p/6','g/6',None,gt,mask,mask,inference_success=False)]
    summary=summarize(records,expected)
    assert summary['N']==8 and summary['valid_count']==0 and summary['rmse_median'] is None and summary['rmse_P90'] is None
    assert summary['SR5']==summary['SR3']==0 and sum(summary['failure_counts'].values())==8 and not summary['complete']
    assert summary['SR5_CI95']==[0.,0.]
    assert all(r['registration_rmse'] is None for r in records)
    broken=copy.deepcopy(records);broken[0]['failure_stage']=None
    with pytest.raises(ValueError,match='failure category'):summarize(broken,expected)


def test_common_filter_boundaries_support_finite_duplicates_no_topk():
    mask=np.ones((256,256),bool);xy=np.array([[0,0],[255,0],[0,255],[255,255],[80,80],[90,40],[80,80],[-.01,10],[np.nan,0]],float)
    p=packet(xy);est=estimate_common(p,mask,mask)
    assert est['success'] and est['filtered_matches']==7 and len(est['kept_indices'])==7
    mask[80,80]=False
    assert estimate_common(p,mask,mask)['filtered_matches']==5
    assert mask_at(np.array([[0.,0.],[255.,255.]]),np.ones((256,256),bool)).all()


def test_two_epoch_val_selection_tie_earlier_test_freeze_authorization_once():
    s=SelectionState()
    with pytest.raises(PermissionError):s.freeze(method_sha='m',thresholds_sha='t',budget_sha='b',deployment_sha='d')
    s.observe_epoch(1,'checkpoint1',.5,pairs=176,complete=True)
    with pytest.raises(ValueError):s.observe_epoch(2,'checkpoint2',.6,pairs=175,complete=True)
    s.observe_epoch(2,'checkpoint2',.5,pairs=176,complete=True)
    assert s.best['checkpoint_sha']=='checkpoint1'
    frozen=s.freeze(method_sha='m',thresholds_sha='t',budget_sha='b',deployment_sha='d')
    with pytest.raises(PermissionError):s.consume_test(frozen)
    with pytest.raises(PermissionError):s.consume_test(dict(frozen,deployment_sha='altered'),Permissions(module_test=True))
    s.consume_test(frozen,Permissions(module_test=True))
    with pytest.raises(PermissionError):s.consume_test(frozen,Permissions(module_test=True))
    with pytest.raises(ValueError):s.observe_epoch(3,'more',1.,pairs=176,complete=True)


def test_independent_recompute_unequal_groups_bootstrap_and_paired_samples():
    # Unbalanced parents8/2/1: denominator MUST vary with resampled groups.
    errors=[0.,3.,5.,12.,None,1.,2.,8.,None,4.,6.]
    group=['big']*8+['middle']*2+['small']
    mask=np.ones((256,256),bool);gt=np.eye(3)[:2];records=[];baseline=[]
    for i,(e,g) in enumerate(zip(errors,group)):
        mat=None if e is None else np.array([[1.,0.,e],[0.,1.,0.]])
        records.append(evaluate_pair(str(i),g,None if mat is None else dict(success=True,matrix=mat),gt,mask,mask))
        b=0. if i%2 else 7.
        baseline.append(evaluate_pair(str(i),g,dict(success=True,matrix=np.array([[1.,0.,b],[0.,1.,0.]])),gt,mask,mask))
    expected={str(i):g for i,g in enumerate(group)}
    summary=summarize(records,expected,3);paired=paired_change(records,baseline,expected)
    finite=[e for e in errors if e is not None]
    assert summary['SR5']==sum(e is not None and e<5 for e in errors)/11
    assert summary['SR3']==sum(e is not None and e<3 for e in errors)/11
    assert summary['rmse_P90']==np.quantile(finite,.9,method='linear') and summary['valid_count']==9
    gids=sorted(set(group));rng=np.random.default_rng(20261204);a=[];d=[]
    for _ in range(2000):
        chosen=rng.integers(0,len(gids),size=len(gids));indices=[]
        for ix in chosen:indices += [i for i,g in enumerate(group) if g==gids[ix]]
        aa=sum(errors[i] is not None and errors[i]<5 for i in indices)/len(indices)
        bb=sum(i%2==1 for i in indices)/len(indices);a.append(aa);d.append(aa-bb)
    np.testing.assert_array_equal(summary['SR5_CI95'],np.quantile(a,[.025,.975],method='linear'))
    np.testing.assert_array_equal(paired['delta_SR5_CI95'],np.quantile(d,[.025,.975],method='linear'))
    assert summary['resources']=='not_measured'


def test_accumulation_presentation_budget_not_750_hard_target_and_resume_contract():
    ledger=AccumulationLedger();parent=[dict(pair_id=f'p{i}') for i in range(12)];stream=ParentStream(parent,{'p1','p2','p3','p4'})
    stream.next_microbatch(2)
    assert ledger.observe(2,True) is None
    identity=dict(code='c',config='f',plan='p',groups='g',init='i',matrices='a',deployment='d')
    parts={k:None for k in REQUIRED_RESUME};parts.update(identity=identity,parent_stream=stream.state_dict(),filtered_presentations=2,
        accumulation_position=1,supervised_microbatches_in_window=1,actual_updates=0,natural_skipped_windows=0,microbatches_seen=1,accumulated_gradients={'p':[.1]})
    snap=make_resume_snapshot(parts,identity,stream,ledger)
    recovered_stream=ParentStream(parent,{'p1','p2','p3','p4'});recovered_ledger=AccumulationLedger()
    validate_resume(snap,identity,recovered_stream,recovered_ledger)
    assert recovered_stream.next_microbatch(2)==stream.next_microbatch(2)
    assert recovered_ledger.observe(2,False)=='update' # one supervised microbatch suffices, no topup.
    assert recovered_ledger.observe(2,False) is None and recovered_ledger.observe(2,False)=='natural_skip'
    assert recovered_ledger.actual_updates==1 and recovered_ledger.natural_skipped_windows==1
    with pytest.raises(FloatingPointError):recovered_ledger.observe(2,True,finite_gradients=False)
    with pytest.raises(ValueError):validate_resume(dict(snap,identity={}),identity,recovered_stream,recovered_ledger)
    with pytest.raises(ValueError):make_resume_snapshot(dict(parts,accumulated_gradients=None),identity,stream,ledger)


def test_all_real_permissions_fail_before_any_decoding_or_model_call():
    config=dict(track='strict_module_holdout',configuration_locked=False,strict_initialization_admitted=False,permissions={})
    for action in ['engineering_zero','training','optimizer','module_val','module_test','timing','formal_training']:
        with pytest.raises(PermissionError):require_real_execution(config,action)
    from sdgm.module_method_adapter import ModuleMethodAdapter
    adapter=object.__new__(ModuleMethodAdapter)
    with pytest.raises(PermissionError):adapter.predict_tensors(None,None,None,None,[],execution_config=config)
    class Bundle:
        roles=roles();engineering=[]
    with pytest.raises(PermissionError):AuthorizedPairs(Bundle(),'/does/not/exist').sample('training','pair/1')


def test_b3_active_export_coordinates_eligibility_identity_and_mismatch():
    from sdgm.module_method_adapter import predicted_endpoint_export, validate_b3_contract
    n=6;source=np.array([[10,10],[30,10],[10,30],[50,50],[70,20],[90,90]],float)[None]
    xy=np.repeat(source[:,:,None,:],4,axis=2);xy[:,:,1,:]+=[2.,1.]
    cv=np.ones((1,n,4),bool);cv[:,:,0]=False
    active=dict(source_xy=source,candidate_xy=xy,candidate_valid=cv,source_valid=np.ones((1,n),bool))
    local=dict(candidate_xy_active=xy.copy(),candidate_valid_active=cv.copy(),probability=np.full((1,n,4),.9))
    prob=np.zeros((1,1,n,5));prob[:,:,:,1]=1.
    out=dict(hard_valid=np.ones((1,1),bool),selected_candidate=np.ones((1,1,n),int),selected_valid=np.ones((1,1,n),bool),final_prob=prob,
        diagnostics=dict(active_candidate_contract='b3_active_candidates_8_12_v1',candidate_valid=cv.copy(),candidate_valid_active=cv.copy(),candidate_xy_active=xy.copy()))
    p=predicted_endpoint_export('B3',out,active,active,local,0,list(range(n)),np.arange(n*4).reshape(n,4),native_accepted=np.ones(n,bool))
    np.testing.assert_array_equal(p.target_xy,xy[0,:,1]);assert p.eligible.all() and p.candidate_ids==list(range(1,n*4,4))
    with pytest.raises(ValueError):validate_b3_contract(out,dict(active,candidate_xy=xy+1),local)
    changed=copy.deepcopy(out);changed['diagnostics']['candidate_valid_active']=~cv
    with pytest.raises(ValueError):validate_b3_contract(changed,active,local)
    changed=copy.deepcopy(out);changed['final_prob'][...,0]=.1
    with pytest.raises(ValueError):validate_b3_contract(changed,active,local)
    # Null qualification remains rejected even if raw-coordinate fallback is correct.
    changed=copy.deepcopy(out);changed['selected_candidate'][:]=0
    p=predicted_endpoint_export('B3',changed,active,active,local,0,list(range(n)),np.arange(n*4).reshape(n,4),native_accepted=np.ones(n,bool))
    assert not p.eligible.any()


@pytest.mark.parametrize('method',['B0','B1','B2'])
def test_public_adapter_regression_uses_actual_localized_endpoints_no_virtual_points(method):
    from sdgm.module_method_adapter import predicted_endpoint_export
    xy=np.array([[10,10],[30,10],[10,30],[50,50],[70,20],[90,90]],float)[None];n=6
    raw=dict(source_xy=xy,source_valid=np.ones((1,n),bool));out=dict(hard_valid=np.ones((1,1),bool),selected_candidate=np.zeros((1,1,n),int),selected_valid=np.ones((1,1,n),bool))
    localized=dict(refined=xy[0]+[3,7],probability=np.ones(n)*.8,valid=np.ones(n,bool))
    p=predicted_endpoint_export(method,out,raw,raw,None,0,list(range(n)),np.arange(n*4).reshape(n,4),localized=localized,native_accepted=np.ones(n,bool))
    np.testing.assert_array_equal(p.target_xy,localized['refined']);assert len(p.source_xy)==n
    with pytest.raises(ValueError,match='Actual mature'):predicted_endpoint_export(method,out,raw,raw,None,0,list(range(n)),np.arange(n*4).reshape(n,4),native_accepted=np.ones(n,bool))
    out['hard_valid'][:]=False
    assert len(predicted_endpoint_export(method,out,raw,raw,None,0,list(range(n)),np.arange(n*4).reshape(n,4)).source_xy)==0


def test_reference_changes_only_evaluation_not_inference_geometry():
    mask=np.ones((256,256),bool);xy=np.array([[10,10],[30,10],[10,30],[50,50],[70,20],[90,90]],float)
    estimate=estimate_common(packet(xy,xy+[2,3]),mask,mask)
    frozen=canonical(estimate)
    gt=np.array([[1.,0.,2.],[0.,1.,3.]])
    a=evaluate_pair('p','g',estimate,gt,mask,mask)
    b=evaluate_pair('p','g',estimate,np.eye(3)[:2],mask,mask)
    assert a['registration_rmse']<1e-6 and b['registration_rmse']>3 and canonical(estimate)==frozen


@pytest.mark.parametrize('method', ['B0', 'B1', 'B2', 'B3'])
def test_extract_chain_omits_native_backend_preserves_eligibility_and_B3_no_second_query(method, monkeypatch):
    from sdgm.module_method_adapter import extract_for_common_fit
    import sdgm.four_branch_localization as locator_module
    import sdgm.multicandidate_geometry as geometry_module
    source=torch.tensor([[[10.,10.],[30.,10.],[10.,30.],[50.,50.],[70.,20.],[90.,90.]]]);n=6
    target=source+source.new_tensor([3.,7.])
    cv=torch.ones(1,n,4,dtype=torch.bool)
    x=dict(source_xy=source,candidate_xy=target[:,:,None].expand(-1,-1,4,-1).clone(),candidate_valid=cv,source_valid=torch.ones(1,n,dtype=torch.bool))
    prob=torch.zeros(1,1,n,5);prob[...,0]=1.
    out=dict(hard_valid=torch.ones(1,1,dtype=torch.bool),affine_hard=torch.eye(3)[:2][None,None],selected_candidate=torch.zeros(1,1,n,dtype=torch.long),
        selected_valid=torch.ones(1,1,n,dtype=torch.bool),final_prob=prob,
        diagnostics=dict(active_candidate_contract='b3_active_candidates_8_12_v1',candidate_valid=cv,candidate_valid_active=cv,candidate_xy_active=x['candidate_xy']))
    local=dict(candidate_xy_active=x['candidate_xy'],candidate_valid_active=cv,probability=torch.ones(1,n,4)*.8)
    queries=[]
    def refine(*a,**kw):
        queries.append(1)
        return dict(refined=target[0].numpy(),valid=np.ones(n,bool),probability=np.ones(n)*.8)
    monkeypatch.setattr(locator_module,'refine_one_branch',refine)
    def choose(source,target,valid,quality,hypotheses,geometry,threshold):
        assert threshold==.5 and geometry=={'unchanged':True}
        keep=valid[:,0].copy();keep[0]=False
        return dict(accepted=keep)
    monkeypatch.setattr(geometry_module,'choose_after_refinement',choose)
    monkeypatch.setattr(locator_module,'robust_affine',lambda *a,**k:pytest.fail('native final backend forbidden in common track'))
    mask=torch.ones(1,1,256,256,dtype=torch.bool)
    packet=extract_for_common_fit(method,out,x,x,local if method=='B3' else None,0,list(range(n)),np.arange(24).reshape(n,4),
        None,{},mask,mask,dict(geometry={'unchanged':True},refiner={'confidence_threshold':.5,'chunk_queries':48}))
    np.testing.assert_array_equal(packet.target_xy,target[0].numpy())
    assert packet.eligible.tolist()==[False,True,True,True,True,True]
    assert len(queries)==(0 if method=='B3' else 1)


def test_common_rejects_nonfinite_rank_deficient_fitted_outputs(monkeypatch):
    mask=np.ones((256,256),bool);xy=np.array([[10,10],[30,10],[10,30],[50,50],[70,20],[90,90]],float)
    for matrix in [np.full((2,3),np.inf),np.zeros((2,3)),None]:
        monkeypatch.setattr(cv2,'estimateAffine2D',lambda *a,**kw:(matrix,np.ones((6,1),np.uint8)))
        assert estimate_common(packet(xy),mask,mask)['status']=='invalid_or_rank_deficient_affine'


def test_registered_main_table_blocks_native_seen_base_and_unpaired_budgets():
    from sdgm.module_evaluation import registered_summary, registered_paired_change
    class Bundle:
        hashes={'subsets/evaluation_instances.json':'saved', 'OSdataset_256模块验证配置_v3.json':'p'}
        roles={'module_val':[dict(pair_id=str(i)) for i in range(176)]}
        groups={str(i):f'g{i//4:02d}' for i in range(176)}
        config={'common_geometry': {'synthetic':True}}
    ctx=dict(role='module_val',track='strict_module_holdout',initialization_admitted=True,
        geometry_track='predicted_correspondences_then_common_full_affine',evaluation_instances_sha256='saved',
        protocol_sha256='p',budget_sha256='b',shared_initialization_sha256='i',training_seed=20261204,common_geometry_sha256=canonical(Bundle.config['common_geometry']),method_id='B1')
    # Missing176 outputs still produce full failure denominator in pure synthetic test.
    assert registered_summary([],Bundle(), 'module_val',ctx)['N']==176
    base=dict(ctx,method_id='B0')
    assert registered_paired_change([],[],Bundle(),'module_val',ctx,base)['delta_SR5']==0
    for bad in [dict(ctx,geometry_track='native_system'),dict(ctx,evaluation_instances_sha256='changed')]:
        with pytest.raises(ValueError):registered_summary([],Bundle(),'module_val',bad)
    with pytest.raises(PermissionError):registered_summary([],Bundle(),'module_val',dict(ctx,track='seen_base_module_diagnostic'))
    with pytest.raises(ValueError):registered_paired_change([],[],Bundle(),'module_val',ctx,dict(base,budget_sha256='other'))
    with pytest.raises(ValueError):registered_summary([],Bundle(),'module_val',dict(ctx,protocol_sha256='legacy'))
    from sdgm.module_evaluation import bind_pair_record
    bound=bind_pair_record({'pair_id':'p'},experiment_id='e',method_id='B1',code_version='c',checkpoint_hash='w',input_hash='i',reference_hash='a',module_role='module_val',subset_hash='s')
    assert bound['resources']=='not_measured' and bound['optional_match_count'] is None


def test_saved_matrix_hash_is_consumed_without_redraw_and_index_cannot_be_replaced(tmp_path):
    from sdgm.module_protocol import PACKAGE_INDEX_SHA
    p=tmp_path/'files.sha256.json';p.write_text('{}')
    with pytest.raises(ValueError,match='changed'):ProtocolBundle(tmp_path)
    assert len(PACKAGE_INDEX_SHA)==64


def test_initialization_admission_requires_every_inherited_dependency_and_shared_state():
    from sdgm.module_lifecycle import validate_shared_initialization
    names=['encoder','descriptors','candidate_generator','K4H1','SAR_adapter','locator','teacher','prototypes_and_normalization','calibration']
    comp=dict(strict_admitted=True,lineage_complete=True,unknowns=[],exposures={r:dict(direct=0,inherited=0,statistics=0,calibration=0,selection=0) for r in ['module_val','module_test']})
    manifests={m:dict(common_state_sha256='same',components={n:copy.deepcopy(comp) for n in names}) for m in ['B0','B1','B2','B3']}
    assert validate_shared_initialization(manifests)['weights_loaded'] is False
    bad=copy.deepcopy(manifests);bad['B3']['components']['teacher']['unknowns']=['corpus unknown']
    with pytest.raises(PermissionError):validate_shared_initialization(bad)
    bad=copy.deepcopy(manifests);bad['B0']['components']['encoder']['exposures']['module_val']['inherited']=1
    with pytest.raises(PermissionError):validate_shared_initialization(bad)
    bad=copy.deepcopy(manifests);bad['B1']['common_state_sha256']='other'
    with pytest.raises(ValueError):validate_shared_initialization(bad)
    from sdgm.module_method_adapter import ModuleMethodAdapter
    adapter=object.__new__(ModuleMethodAdapter)
    with pytest.raises(PermissionError):adapter.training_loss(None,None,None,None,[],None,execution_config=dict(track='strict_module_holdout'))
