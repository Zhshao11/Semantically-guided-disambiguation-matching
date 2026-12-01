import copy
from dataclasses import replace
import inspect

import numpy as np
import pytest
import torch

import sdgm.deferred_pipeline as pipeline
from sdgm.deferred_geometry import update_support
from sdgm.deferred_refinement import exposed_pyramid
from sdgm.deferred_replay import save_replay,load_replay,save_trace
from sdgm.coarse import StructuralRetriever,spatial_candidates
from sdgm.context_descriptors import ContextDescriptorHead,orthogonal_projection
from sdgm.local_refinement import LocalEvidenceRefiner
from sdgm.matching_foundation import run_matching
from deferred_test_helpers import CONFIG,FOUNDATION,NUMERICS,locator,analytic_prepared,runtime_fixture


def test_single_and_early_select_before128_late_only_selects_after256():
    prepared,pool=analytic_prepared();m,c=locator()
    results={}
    for mode in ['single_candidate','multi_early','multi_late_shared']:
        r=pipeline.run_prepared(prepared,m,mode,c,NUMERICS,FOUNDATION['geometry'],pool=pool,sampling_context={'case':1})
        results[mode]=r
        assert r['stage128']['refined_xy'].shape==(1,16,4,2)
        assert r['support128']['candidate_support'].shape==(1,16,4,4)
        assert r['support256']['candidate_support'].shape==(1,16,4,4)
        torch.testing.assert_close(r['hypothesis_affine_coarse'],pool.hypothesis_affine_coarse if mode!='single_candidate' else torch.eye(3)[:2].expand(1,4,2,3))
        assert r['backend_calls']<=({'single_candidate':1,'multi_early':1,'multi_late_shared':4}[mode])
    assert results['single_candidate']['refinement_candidates128']==16
    assert results['multi_early']['refinement_candidates128']==16
    assert results['multi_late_shared']['refinement_candidates128']==64
    assert results['multi_late_shared']['refinement_candidates256']<=64
    early=results['multi_early']['events'];late=results['multi_late_shared']['events']
    assert early.index('global_early_selection_before128')<early.index('refine128')
    assert late.index('late_selection_after256')>late.index('refine256')
    assert results['multi_early']['backend_calls']==1 and results['multi_late_shared']['backend_calls']==2


def test_wrong_coarse_order_late_retains_analytic_opportunity_without_claiming_universal_gain():
    prepared,pool=analytic_prepared(shift=(4.,0.),random_field=True);m,c=locator()
    # Nonperiodic translated descriptor field: wrong+28px wins coarse tie by
    # stable ID, but true local evidence is at+4px. Both initial explanations
    # remain available through shared128/256 in the late path.
    early=pipeline.run_prepared(prepared,m,'multi_early',c,NUMERICS,FOUNDATION['geometry'],pool=pool,sampling_context={})
    late=pipeline.run_prepared(prepared,m,'multi_late_shared',c,NUMERICS,FOUNDATION['geometry'],pool=pool,sampling_context={})
    assert early['branch_results'][0][0]['hypothesis_id']==10
    assert not early['stage128']['refined_valid'][0,:,1].any()
    assert late['stage128']['refined_valid'][0,:,1].all() and late['stage256']['refined_valid'][0,:,1].all()
    truth=prepared.bank.source_xy+torch.tensor([4.,0.])
    correct_error=(late['stage256']['refined_xy'][0,:,1]-truth[0]).norm(dim=-1)
    assert correct_error.median()<.2
    assert {r['hypothesis_id'] for r in late['branch_results'][0]}=={10,20}
    assert late['final_valid'].all() and late['selected_hypothesis_id'].item()==20
    projected=prepared.bank.source_xy[0]@late['final_affine'][0,:,:2].T+late['final_affine'][0,:,2]
    assert (projected-truth[0]).norm(dim=-1).median()<.2
    early_projected=prepared.bank.source_xy[0]@early['final_affine'][0,:,:2].T+early['final_affine'][0,:,2]
    assert (early_projected-truth[0]).norm(dim=-1).median()>10
    assert late['branch_results'][0][1]['final_score']['unique_support']>late['branch_results'][0][0]['final_score']['unique_support']


def test_late_refinement_count_independent_of_number_of_supported_hypotheses():
    prepared,pool=analytic_prepared();m,c=locator()
    one=replace(pool,hypothesis_valid=torch.tensor([[True,False,False,False]]))
    four=replace(pool,hypothesis_valid=torch.ones_like(pool.hypothesis_valid),hypothesis_id=torch.tensor([[10,20,30,40]]))
    a=pipeline.run_prepared(prepared,m,'multi_late_shared',c,NUMERICS,FOUNDATION['geometry'],pool=one,sampling_context={})
    b=pipeline.run_prepared(prepared,m,'multi_late_shared',c,NUMERICS,FOUNDATION['geometry'],pool=four,sampling_context={})
    assert a['refinement_candidates128']==b['refinement_candidates128']==64
    assert a['refinement_candidates256']==b['refinement_candidates256']
    assert a['backend_calls']==1 and b['backend_calls']==4
    for stage in ['stage128','stage256']:
        for key in ['refined_xy','delta_xy','local_score','refined_valid']:torch.testing.assert_close(a[stage][key],b[stage][key],atol=0,rtol=0)


def test_absent_coarse_support_never_silently_removes_late_branch():
    prepared,pool=analytic_prepared();m,c=locator();affine=pool.hypothesis_affine_coarse.clone();affine[:,0,0,2]=100.
    replay=replace(pool,hypothesis_affine_coarse=affine)
    r=pipeline.run_prepared(prepared,m,'multi_late_shared',c,NUMERICS,FOUNDATION['geometry'],pool=replay,sampling_context={})
    assert r['support_coarse']['unique_source_support'][0,0]==0
    assert r['hypothesis_valid'][0,0] and any(branch['hypothesis_id']==10 for branch in r['branch_results'][0])
    assert r['backend_calls']==2
    torch.testing.assert_close(r['hypothesis_affine_coarse'],affine,atol=0,rtol=0)


def test_no_hypothesis_and_all_wrong_correspondences_fail_explicitly():
    prepared,pool=analytic_prepared();m,c=locator();empty=replace(pool,hypothesis_valid=torch.zeros_like(pool.hypothesis_valid))
    for mode in ['multi_early','multi_late_shared']:
        r=pipeline.run_prepared(prepared,m,mode,c,NUMERICS,FOUNDATION['geometry'],pool=empty,sampling_context={})
        assert not r['final_valid'].any() and r['backend_calls']==0
        assert r['failure_reason']==['no_valid_coarse_hypothesis']
    # No sampler or algorithm can recognize a coherently wrong affine without
    # evidence. Test identifiable failure: incoherent, insufficient usable set.
    valid=prepared.bank.candidate_valid.clone();valid[:]=False;valid[:,:2,0]=True
    small=replace(prepared,bank=replace(prepared.bank,candidate_valid=valid))
    r=pipeline.run_prepared(small,m,'multi_late_shared',c,NUMERICS,FOUNDATION['geometry'],pool=pool,sampling_context={})
    assert not r['final_valid'].any() and r['failure_reason']==['all_final_fits_failed']
    assert not r['hypothesis_final_valid'].any()


def test_candidate_reordering_identity_final_geometry_and_chunking():
    prepared,pool=analytic_prepared();m,c=locator(chunk=1)
    r=pipeline.run_prepared(prepared,m,'multi_late_shared',c,NUMERICS,FOUNDATION['geometry'],pool=pool,sampling_context={})
    p=torch.tensor([3,1,0,2]);bank=prepared.bank
    changed=replace(prepared,bank=replace(bank,candidate_xy_coarse=bank.candidate_xy_coarse[:,:,p],candidate_score=bank.candidate_score[:,:,p],candidate_valid=bank.candidate_valid[:,:,p],candidate_id=bank.candidate_id[:,:,p]))
    m2,c2=locator(chunk=48);m2.load_state_dict(m.state_dict())
    s=pipeline.run_prepared(changed,m2,'multi_late_shared',c2,NUMERICS,FOUNDATION['geometry'],pool=pool,sampling_context={})
    torch.testing.assert_close(r['selected_candidate_id'],s['selected_candidate_id'])
    torch.testing.assert_close(r['final_affine'],s['final_affine'],atol=2e-5,rtol=2e-6)
    torch.testing.assert_close(r['hypothesis_final_valid'],s['hypothesis_final_valid'])


def test_zero_valid_slots_not_sampled_scored_or_fitted_and_invalid_padding_stays_empty():
    prepared,pool=analytic_prepared();m,c=locator();bank=prepared.bank
    empty=replace(bank,candidate_valid=torch.zeros_like(bank.candidate_valid),candidate_xy_coarse=torch.full_like(bank.candidate_xy_coarse,float('nan')))
    r=pipeline.run_prepared(replace(prepared,bank=empty),m,'single_candidate',c,NUMERICS,FOUNDATION['geometry'],sampling_context={})
    assert not r['final_valid'].any() and r['refinement_candidates128']==r['refinement_candidates256']==0
    assert r['selected_candidate_id'].eq(-1).all() and torch.isfinite(r['stage256']['refined_xy']).all()
    assert not r['stage256']['local_score'].any()


def test_pickle_free_replay_roundtrip_full_state_does_not_resample_or_resort(tmp_path):
    prepared,pool=analytic_prepared();m,c=locator();weights={'synthetic':'not_trained'}
    path=tmp_path/'fixed_pool.npz';meta=save_replay(path,prepared,pool,c,weights,{'version':1})
    loaded,lp,lmeta=load_replay(path,expected_config=c,expected_weights=weights)
    a=pipeline.run_prepared(prepared,m,'multi_late_shared',c,NUMERICS,FOUNDATION['geometry'],pool=pool,sampling_context={})
    b=pipeline.run_prepared(loaded,m,'multi_late_shared',c,NUMERICS,FOUNDATION['geometry'],pool=lp,sampling_context={'different_context':True})
    for key in ['final_affine','final_valid','selected_hypothesis_id','selected_candidate_id']:torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
    assert meta['content_sha256']==lmeta['content_sha256']
    save_trace(tmp_path/'trace.npz',a)
    with np.load(tmp_path/'trace.npz',allow_pickle=False) as z:
        assert z['128_refined_xy'].shape==(1,16,4,2) and z['256_candidate_support'].shape==(1,16,4,4)
    with pytest.raises(ValueError,match='weight'):load_replay(path,expected_weights={'different':1})
    with path.open('ab') as f:f.write(b'corruption')
    with pytest.raises(ValueError,match='hash'):load_replay(path)


def test_old_legacy_reference_exact_real_modules_irregular_masks():
    torch.manual_seed(23)
    model=StructuralRetriever(image_hw=(256,256)).requires_grad_(False).eval()
    context=ContextDescriptorHead().eval();legacy=LocalEvidenceRefiner(FOUNDATION['refiner']).eval();projection=orthogonal_projection(3)
    optical=torch.randn(1,1,256,256);sar=torch.randn_like(optical)
    ss=torch.ones(1,1,256,256,dtype=torch.bool);ts=ss.clone();ss[:,:,50:80,60:90]=False;ts[:,:,120:155,80:110]=False
    ss[:,:,:7,100:180]=False;ts[:,:,-6:,120:200]=False
    a=run_matching(model,context,legacy,projection,optical,sar,ss,ts,'A',FOUNDATION)
    b=pipeline.legacy_reference(model,context,legacy,projection,optical,sar,ss,ts,FOUNDATION)
    for key in ['candidates','candidate_valid','refined','refined_valid','selected_xy','selected_slots','selected_valid']:
        np.testing.assert_array_equal(a[key],b[key])
    assert a['final']==b['final'] and a['selection_reason']==b['selection_reason']


def test_one_encoding_for_new_paths_no_gt_inference_and_no_optimizer(monkeypatch):
    torch.manual_seed(11);model=StructuralRetriever(image_hw=(256,256)).requires_grad_(False).eval();m,c=locator()
    before={k:v.clone() for k,v in model.state_dict().items()};new_before={k:v.clone() for k,v in m.state_dict().items()}
    calls=[];original=pipeline.exposed_pyramid
    def encoder(*args):calls.append(1);return original(*args)
    monkeypatch.setattr(pipeline,'exposed_pyramid',encoder)
    monkeypatch.setattr(torch.optim,'AdamW',lambda *a,**k:pytest.fail('No optimizer permitted'))
    optical=torch.randn(1,1,256,256);support=torch.ones_like(optical,dtype=torch.bool)
    p=pipeline.prepare_matching(model,m,optical,optical,support,support,['one'],c)
    pool=pipeline.make_pool(p,c,NUMERICS,{})
    for mode in ['single_candidate','multi_early','multi_late_shared']:
        r=pipeline.run_prepared(p,m,mode,c,NUMERICS,FOUNDATION['geometry'],pool=pool,sampling_context={})
    assert len(calls)==1
    for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k],atol=0,rtol=0)
    for k,v in m.state_dict().items():torch.testing.assert_close(v,new_before[k],atol=0,rtol=0)
    for function in [pipeline.prepare_matching,pipeline.run_prepared,pipeline.run_images]:
        assert not {'gt','matrix','teacher','labels','gt_affine'}&set(inspect.signature(function).parameters)


def test_fewer_than_four_spatially_separate_targets_leave_invalid_unique_slots():
    torch.manual_seed(16);model=StructuralRetriever(image_hw=(256,256)).requires_grad_(False).eval();m,c=locator()
    image=torch.randn(1,1,256,256);ss=torch.ones_like(image,dtype=torch.bool);ts=torch.zeros_like(ss)
    ts[:,:,100:105,100:105]=True
    prepared=pipeline.prepare_matching(model,m,image,image,ss,ts,['tiny'],c)
    valid=prepared.bank.effective_valid
    assert (valid.sum(-1)<=1).all()
    assert (prepared.bank.candidate_id[~valid]==-1).all()
    assert (prepared.bank.candidate_id[valid]>=0).all()


def test_configured_archive_replay_checks_identity_and_skips_encoding(tmp_path,monkeypatch):
    prepared,pool=analytic_prepared();m,c=locator();path=tmp_path/'full.npz'
    model,legacy,expected=runtime_fixture(prepared,m,c)
    save_replay(path,prepared,pool,c,expected['weights'],c['sampling_context'],runtime_context=expected)
    replay_config=copy.deepcopy(c);replay_config['pool_replay_path']=str(path)
    monkeypatch.setattr(pipeline,'exposed_pyramid',lambda *a:pytest.fail('No re-encoding during exact replay'))
    im=prepared.images
    def call(ids):
        return pipeline.run_images(model,None,legacy,None,m,im['optical'],im['sar'],im['source_support'],im['target_support'],ids,replay_config,NUMERICS,FOUNDATION,mode='multi_late_shared')
    r,t=call(['analytic']);assert r['final_valid'].any()
    with pytest.raises(ValueError,match='context.sample_ids'):call(['wrong'])


def test_modified_diagnostic_gt_cannot_change_inference_or_saved_states():
    from sdgm.continuation_diagnostics import state_digest
    from sdgm.deferred_replay import diagnose_result
    prepared,pool=analytic_prepared(shift=(4.,0.),random_field=True);m,c=locator()
    r=pipeline.run_prepared(prepared,m,'multi_late_shared',c,NUMERICS,FOUNDATION['geometry'],pool=pool,sampling_context={})
    keys=['final_affine','final_valid','selected_candidate_id','hypothesis_affine_coarse','hypothesis_affine_final']
    before=state_digest({k:r[k] for k in keys})
    first=diagnose_result(r,torch.tensor([[1.,0.,4.],[0.,1.,0.]]))
    second=diagnose_result(r,torch.tensor([[1.,0.,40.],[0.,1.,0.]]))
    assert first['mapping_rmse_px'][0]<.2 and second['mapping_rmse_px'][0]>30
    assert before==state_digest({k:r[k] for k in keys})


def test_legacy_regression_with_valid_identity_estimate(monkeypatch):
    import sdgm.matching_foundation as old
    from torch import nn
    class LocalIdentity(nn.Module):
        def project(self,p):return p
        def forward(self,maps,source,centers,valid,source_support,target_support):
            return dict(refined=centers,valid=valid,probability=valid.float()*.99,first=centers)
    model=StructuralRetriever(image_hw=(256,256)).requires_grad_(False).eval()
    coordinates=model.source_feature_xy[:,1]*32+model.source_feature_xy[:,0]
    scores=torch.full((1,len(coordinates),1024),-5.)
    scores[0,torch.arange(len(coordinates)),coordinates]=5.
    monkeypatch.setattr(old,'frozen_pyramid',lambda *a:dict(scores=scores))
    image=torch.zeros(1,1,256,256);ss=torch.ones_like(image,dtype=torch.bool);ts=ss.clone()
    ss[:,:,65:85,65:85]=False;ts[:,:,160:180,120:140]=False;ss[:,:,:4,70:120]=False;ts[:,:,-4:,30:70]=False
    a=old.run_matching(model,nn.Identity(),LocalIdentity(),None,image,image,ss,ts,'A',FOUNDATION)
    b=pipeline.legacy_reference(model,nn.Identity(),LocalIdentity(),None,image,image,ss,ts,FOUNDATION)
    assert a['final']['valid'] and b['final']['valid']
    assert a['final']==b['final']
    for key in ['candidate_valid','selected_valid','selected_xy','registered_sar','registered_valid']:np.testing.assert_array_equal(a[key],b[key])


@pytest.mark.parametrize('mode',['single_candidate','multi_early','multi_late_shared'])
def test_zero_source_queries_explicit_failure_not_identity_success(mode):
    p,h=analytic_prepared(n=0);m,c=locator()
    r=pipeline.run_prepared(p,m,mode,c,NUMERICS,FOUNDATION['geometry'],sampling_context={})
    assert not r['final_valid'].any() and r['selected_valid'].shape==(1,0)
    assert not r['hypothesis_final_valid'].any()


def test_archive_legacy_replay_calls_true_old_path_with_saved_images(tmp_path,monkeypatch):
    from sdgm.deferred_replay import replay_path
    prepared,pool=analytic_prepared();m,c=locator();model,legacy,expected=runtime_fixture(prepared,m,c)
    path=tmp_path/'four.npz';save_replay(path,prepared,pool,c,expected['weights'],c['sampling_context'],runtime_context=expected);calls=[]
    def original(*args):calls.append(args);return {'authentic_old_path':True}
    monkeypatch.setattr(pipeline,'legacy_reference',original)
    r=replay_path(path,model,None,legacy,None,m,c,NUMERICS,FOUNDATION,'legacy_reference',current_images=prepared.images,sample_ids=prepared.bank.sample_ids)
    assert r['authentic_old_path'] and len(calls)==1
    torch.testing.assert_close(calls[0][4],prepared.images['optical'],atol=0,rtol=0)
    torch.testing.assert_close(calls[0][6],prepared.images['source_support'],atol=0,rtol=0)


def test_output_distinguishes_fit_eligibility_and_robust_inliers():
    prepared,pool=analytic_prepared(shift=(4.,0.),random_field=True);m,c=locator()
    result=pipeline.run_prepared(prepared,m,'multi_late_shared',c,NUMERICS,FOUNDATION['geometry'],pool=pool,sampling_context={})
    assert result['fit_eligible'].shape==result['selected_valid'].shape==result['robust_inlier_mask'].shape
    assert torch.equal(result['fit_eligible'],result['selected_valid'])
    assert (result['robust_inlier_mask']<=result['fit_eligible']).all()
    assert result['selected_valid_semantics'].startswith('fit_eligible')


def test_winner_backend_inliers_not_last_branch_and_failed_selection_diagnostics(monkeypatch):
    prepared,pool=analytic_prepared();m,c=locator();seen=[]
    def controlled_fit(bank,coordinates,valid,confidence,selected,batch,estimator_config,threshold):
        eligible=torch.ones(16,dtype=torch.bool);inlier=np.zeros(16,bool)
        # First/true +4 wins with zero residual and its own distinct inlier mask.
        true=len(seen)==0;inlier[:8 if true else 12]=True
        seen.append(1)
        matrix=[[1.,0.,4. if true else 120.],[0.,1.,0.]]
        return dict(valid=True,reason='ok',matrix=matrix,inliers=inlier.tolist()),eligible
    monkeypatch.setattr(pipeline,'_fit',controlled_fit)
    r=pipeline.run_prepared(prepared,m,'multi_late_shared',c,NUMERICS,FOUNDATION['geometry'],pool=pool)
    assert r['selected_hypothesis_id'].item()==10
    assert r['robust_inlier_available'].item() and r['robust_inlier_mask'].sum()==8
    def failed(*args,**kwargs):
        return dict(valid=False,reason='controlled_failure',matrix=None,inliers=[]),torch.ones(16,dtype=torch.bool)
    monkeypatch.setattr(pipeline,'_fit',failed)
    r=pipeline.run_prepared(prepared,m,'single_candidate',c,NUMERICS,FOUNDATION['geometry'])
    assert not r['final_valid'].any() and r['selected_candidate_id'].ge(0).all()
    assert r['fit_eligible'].all() and not r['robust_inlier_available'].any()
    assert r['branch_results'][0][0]['failure_reason']=='controlled_failure'


def test_controlled_locator_preserves_explanations_until256_and_can_change_competition():
    # A workflow counterexample only, not evidence about real images/weights.
    prepared,pool=analytic_prepared();m,c=locator();calls=[]
    class Controlled:
        status='CONTROLLED_TEST_DOUBLE_NOT_IMAGE_EVIDENCE'
        def refine_stage(self,source,centers,valid,*args,stage,**kwargs):
            calls.append((stage,int(valid.sum())))
            xy=centers.clone();delta=torch.zeros_like(xy)
            if stage=='128':delta[:,:,1,0]=4.
            else:
                index=torch.arange(centers.shape[1],dtype=centers.dtype)
                delta[0,:,0,0]=torch.sin(index*1.7)*1.5
                delta[0,:,0,1]=torch.cos(index*2.1)*1.5
            delta=torch.where(valid[...,None],delta,0.);xy=xy+delta
            return dict(refined_xy=xy,delta_xy=delta,refined_valid=valid.clone(),local_score=valid.float()*.99,
                diagnostics=dict(sampled_candidates=int(valid.sum()),query_centers=centers.clone()))
        def finish(self,first,second,target):return second
    r=pipeline.run_prepared(prepared,Controlled(),'multi_early',c,NUMERICS,FOUNDATION['geometry'],pool=pool)
    assert calls==[('128',16),('256',16)] and r['selected_hypothesis_id'].item()==10
    calls.clear()
    r=pipeline.run_prepared(prepared,Controlled(),'multi_late_shared',c,NUMERICS,FOUNDATION['geometry'],pool=pool)
    assert calls==[('128',64),('256',64)] and r['selected_hypothesis_id'].item()==20
    assert r['events'].index('late_selection_after256')>r['events'].index('refine256')
    assert r['hypothesis_valid'].equal(pool.hypothesis_valid)


@pytest.mark.parametrize('key,value',[('K',3),('H_max',5),('proposal_attempts',257)])
def test_resource_limits_fail_without_truncation(key,value):
    prepared,pool=analytic_prepared();m,c=locator();c[key]=value
    with pytest.raises(ValueError,match='K4,H4'):pipeline.make_pool(prepared,c,NUMERICS,{})
    with pytest.raises(ValueError,match='K4,H4'):pipeline.run_prepared(prepared,m,'multi_late_shared',c,NUMERICS,FOUNDATION['geometry'])


def test_run_images_legacy_replay_cannot_bypass_current_context_validation(tmp_path,monkeypatch):
    prepared,pool=analytic_prepared();m,c=locator();model,legacy,expected=runtime_fixture(prepared,m,c)
    path=tmp_path/'legacy_context.npz';save_replay(path,prepared,pool,c,expected['weights'],c['sampling_context'],runtime_context=expected)
    c['pool_replay_path']=str(path);calls=[]
    def original(*args):calls.append(1);return dict(authentic=True)
    monkeypatch.setattr(pipeline,'legacy_reference',original)
    im=prepared.images
    def call(ids):return pipeline.run_images(model,None,legacy,None,m,im['optical'],im['sar'],im['source_support'],im['target_support'],ids,c,NUMERICS,FOUNDATION,mode='legacy_reference')
    assert call(['analytic'])[0]['authentic']
    with pytest.raises(ValueError,match='sample_ids'):call(['wrong'])
    assert calls==[1]
