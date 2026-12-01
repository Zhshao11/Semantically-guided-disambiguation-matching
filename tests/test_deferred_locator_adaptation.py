"""Synthetic forward/backward only. Never constructs or steps an optimizer."""
import copy
from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from sdgm.coarse import StructuralRetriever
from sdgm.continuation_diagnostics import state_digest
from sdgm.deferred_contracts import FeatureGeometry
from sdgm.deferred_locator_adaptation import AdaptableSharedLocator,MODES,paired_locators
from sdgm.deferred_locator_training import stage_targets,supervised_loss,candidate_diagnostics,pair_mean
from sdgm.deferred_locator_protocol import frozen_inputs,evidence_control,compare_three_paths
from sdgm.deferred_pipeline import PreparedMatching,prepare_matching,make_pool,run_prepared
from sdgm.deferred_refinement import SharedTwoScaleLocator
from sdgm.local_refinement import LocalEvidenceRefiner,offsets
from deferred_test_helpers import CONFIG,FOUNDATION,NUMERICS,analytic_prepared,analytic_field,field,locator

TRAIN_CONFIG=json.loads((Path(__file__).parents[1]/'configs/deferred_locator_training.json').read_text())


def legacy_fixture():
    torch.manual_seed(77)
    m=LocalEvidenceRefiner(FOUNDATION['refiner']).requires_grad_(False).eval()
    with torch.no_grad():
        m.residual[-1].weight.zero_();m.residual[-1].bias.zero_()
        m.quality[-1].weight.zero_();m.quality[-1].bias.fill_(-8.)
    return m


def inputs(n=4,shift=(2.25,-1.5),random=False):
    source=torch.tensor([[[80.3,95.7],[122.1,136.9],[165.7,108.1],[135.3,175.3]]])[:,:n]
    xy=source[:,:,None]+torch.tensor([[[[0.,0.],[5.,0.],[28.,0.],[-24.,-24.]]]])
    mask=torch.ones(1,1,256,256,dtype=torch.bool)
    args=dict(source_xy=source,candidate_xy=xy,candidate_valid=torch.ones(1,n,4,dtype=torch.bool),
        source_context=dict(source_support=mask,target_support=mask.clone(),source_valid=torch.ones(1,n,dtype=torch.bool)),feature_geometry={})
    for stage,stride,channels in [('128',2,32),('256',1,16)]:
        g=FeatureGeometry((256,256),(256//stride,256//stride),(stride,stride),((stride-1)/2,(stride-1)/2))
        args['feature_geometry'][stage]=dict(optical=g,sar=g)
        for side in ['o','s']:
            delta=shift if side=='s' else (0.,0.)
            value=analytic_field(g.feature_hw,stride,(stride-1)/2,delta)[:,:channels]
            if random:value=torch.randn(1,channels,*g.feature_hw,generator=torch.Generator().manual_seed(37+stride+(side=='s')))
            args['F_'+side+stage]=value
    return args,source+torch.tensor(shift),torch.ones(1,n,dtype=torch.bool)


def identity_fixture(mode=MODES[0]):
    m=AdaptableSharedLocator(legacy_fixture(),CONFIG,mode)
    with torch.no_grad():
        for stage in ['128','256']:
            for head in getattr(m,'projection'+stage).values():
                head.weight.zero_();head.bias.zero_()
                for c in range(head.in_channels):head.weight[c,c,0,0]=1.
    return m


@pytest.mark.parametrize('mode',MODES)
def test_explicit_trainable_sets_and_paired_initial_values(mode):
    legacy=legacy_fixture();before=state_digest(legacy.state_dict());models=paired_locators(legacy,CONFIG)
    a,b=models.values();assert state_digest(a.state_dict())==state_digest(b.state_dict())
    for key in a.state_dict():assert a.state_dict()[key].data_ptr()!=b.state_dict()[key].data_ptr()
    m=models[mode];m.train();contract=m.parameter_contract()
    assert contract['trainable_names']
    assert all(n.startswith('projection256.') or (mode==MODES[1] and n.startswith('residual.')) for n in contract['trainable_names'])
    assert not m.quality.training and not m.projection128.training
    assert contract['trainable_count']==(1088 if mode==MODES[0] else 1088+5378)
    assert state_digest(legacy.state_dict())==before


@pytest.mark.parametrize('mode',MODES)
def test_finite_backward_correct_branches_no_parameter_or_statistics_updates(mode):
    args,gt,valid=inputs(random=True);legacy=legacy_fixture();m=AdaptableSharedLocator(legacy,CONFIG,mode)
    before=state_digest(m.state_dict());external=state_digest(legacy.state_dict())
    for key in ['F_o128','F_s128','F_o256','F_s256']:args[key].requires_grad_(True)
    out=m(**args);loss,detail=supervised_loss(out,gt,valid,TRAIN_CONFIG['loss'])
    assert not detail['skip_update'] and loss.requires_grad
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.trainable_parameters())
    assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
    assert all(args[k].grad is None for k in ['F_o128','F_s128','F_o256','F_s256'])
    assert sum(float(p.grad.abs().sum()) for p in m.projection256.parameters())>0
    if mode==MODES[1]:assert m.residual[-1].weight.grad.abs().sum()>0
    assert before==state_digest(m.state_dict()) and external==state_digest(legacy.state_dict())
    assert not out['local_quality'].requires_grad


def test_real_scales_centers_accumulation_local_error_and_evidence_response():
    args,gt,valid=inputs(n=1);m=identity_fixture();out=m(**args)
    keep=out['refined_valid']
    assert keep.all()
    torch.testing.assert_close(out['xy128'],args['candidate_xy']+out['delta128'])
    torch.testing.assert_close(out['refined_xy'],out['xy128']+out['delta256'])
    torch.testing.assert_close(out['local_evidence']['256']['query_centers'],out['xy128'])
    assert out['local_evidence']['128']['source_geometry']['feature_hw']==[128,128]
    assert out['local_evidence']['256']['source_geometry']['feature_hw']==[256,256]
    assert (out['refined_xy'][0,0,0]-gt[0,0]).norm()<2.
    changed=dict(args);changed['F_s256']=torch.roll(args['F_s256'],shifts=3,dims=-1)
    different=m(**changed)
    assert not torch.allclose(out['refined_xy'],different['refined_xy'])
    torch.testing.assert_close(out['xy128'],different['xy128'])


def fake_stage(center,stage='128',sample_valid=None,predicted_valid=True):
    radius,spacing=(16.,4.) if stage=='128' else (4.,1.)
    centers=torch.tensor(center,dtype=torch.float32).reshape(1,1,-1,2)
    valid=torch.ones(centers.shape[:-1],dtype=torch.bool)
    sample=valid[...,None].expand(*valid.shape,81).clone() if sample_valid is None else sample_valid
    probability=sample.float()/sample.sum(-1,keepdim=True).clamp_min(1)
    return dict(refined_valid=valid&predicted_valid,diagnostics=dict(query_centers=centers,
        offset_xy_original_px=offsets(radius,spacing),sample_valid=sample,probability=probability,input_valid=valid))


def test_reachability_exact_square_boundary_and_multiple_positive_candidates():
    g=FeatureGeometry((256,256),(128,128),(2,2),(.5,.5));f=field(torch.ones(1,32,128,128),g)
    # GT can be reachable at multiple slots. The square corner is inside the
    # actual query window despite exceeding a 16px Euclidean capture radius.
    state=fake_stage([[100.,100.],[116.,116.],[116.01,116.]])
    labels=stage_targets(state,f,torch.tensor([[[100.,100.]]]),torch.ones(1,1,dtype=torch.bool))
    assert labels['reachable'].tolist()==[[[True,True,False]]]
    assert labels['target_probability'][0,0,1,0]==1.
    assert torch.equal(labels['reachable'],stage_targets({**state,'refined_valid':torch.zeros_like(state['refined_valid'])},f,torch.tensor([[[100.,100.]]]),torch.ones(1,1,dtype=torch.bool))['reachable'])


def test_gt_support_and_query_stencil_holes_cannot_be_replaced_by_nonempty_window():
    g=FeatureGeometry((256,256),(128,128),(2,2),(.5,.5));f=field(torch.ones(1,32,128,128),g)
    state=fake_stage([[100.,100.]])
    gt=torch.tensor([[[101.,101.]]]);valid=torch.ones(1,1,dtype=torch.bool)
    labels=stage_targets(state,f,gt,valid);assert labels['reachable'].all()
    state['diagnostics']['sample_valid'][...,50]=False  # (x=5,y=5), nonzero GT stencil
    assert not stage_targets(state,f,gt,valid)['reachable'].any()
    state=fake_stage([[100.,100.]])
    mask=f['native_support'].clone();mask[:,:,101,101]=False
    broken=field(f['feature'],g,mask)
    assert not stage_targets(state,broken,gt,valid)['reachable'].any()


def test_each_scale_independent_reachability_and_unreachable_is_not_permanent_error():
    args,gt,valid=inputs(n=1);m=identity_fixture();out=m(**args)
    labels=stage_targets(out['stage128'],out['stage_features']['128']['sar'],gt,valid)
    assert labels['unreachable_window'][0,0,2]
    assert out['refined_valid'][0,0,2]  # not deleted by the GT diagnosis
    # Construct a GT initially 17px away: 128 query cannot cover it, but after
    # a legitimate <=16px move a 256 query can. There is no capture128 AND gate.
    gt=torch.tensor([[[117.,100.]]])
    s128=fake_stage([[100.,100.]]);s256=fake_stage([[114.,100.]],stage='256')
    assert not stage_targets(s128,out['stage_features']['128']['sar'],gt,valid)['reachable'].any()
    assert stage_targets(s256,out['stage_features']['256']['sar'],gt,valid)['reachable'].all()


def test_invalid_source_masks_and_nan_padding_zero_supervision_safe_skip():
    args,gt,valid=inputs(n=1);m=identity_fixture(MODES[1])
    args['candidate_valid'].zero_();args['candidate_xy'].fill_(float('nan'))
    gt.fill_(float('nan'));valid.zero_();out=m(**args)
    loss,detail=supervised_loss(out,gt,valid,TRAIN_CONFIG['loss'])
    assert float(loss)==0 and detail['skip_update']
    assert not out['refined_valid'].any() and torch.isfinite(out['refined_xy']).all()
    args,gt,valid=inputs(n=1);args['source_context']['source_support'][:,:,90:105,70:90]=False
    out=m(**args)
    assert not out['refined_valid'].any()
    loss,detail=supervised_loss(out,gt,valid,TRAIN_CONFIG['loss']);assert detail['skip_update']


def test_no_trainable_supervision_means_skip_even_with_frozen128_targets():
    args,gt,valid=inputs(n=1);m=identity_fixture();out=m(**args)
    # Move label 10px off actual128 update:128 may cover,256 cannot.
    shifted=out['xy128'][:,:,0].detach()+torch.tensor([0.,10.])
    args['candidate_valid'][...,1:]=False
    out=m(**args);loss,detail=supervised_loss(out,shifted,valid,TRAIN_CONFIG['loss'])
    assert detail['labels']['128']['reachable'].any()
    assert detail['skip_update'] and detail['trainable_supervised_candidates']==0


def test_pair_reduction_matches_independent_and_empty_pair_no_weight():
    value=torch.tensor([[[2.,4.,10.]],[[5.,100.,100.]],[[9.,9.,9.]]],requires_grad=True)
    mask=torch.tensor([[[True,True,False]],[[True,False,False]],[[False,False,False]]])
    assert pair_mean(value,mask)==4.
    zero=pair_mean(value,torch.zeros_like(mask));assert zero==0;zero.backward()
    assert torch.isfinite(value.grad).all() and value.grad.eq(0).all()


def test_chunk_slot_permutation_and_single_active_candidate_same_values_gradients():
    args,gt,valid=inputs(n=2,random=True);m=identity_fixture(MODES[1]);other=identity_fixture(MODES[1]);other.config['refinement']['chunk_candidates']=1
    other.load_state_dict(m.state_dict());a=m(**args);b=other(**args)
    for name in ['delta128','xy128','delta256','refined_xy','refined_valid']:
        torch.testing.assert_close(a[name],b[name],atol=2e-5,rtol=2e-6)
    p=torch.tensor([3,1,0,2]);permuted={**args,'candidate_xy':args['candidate_xy'][:,:,p],'candidate_valid':args['candidate_valid'][:,:,p]}
    c=m(**permuted);torch.testing.assert_close(a['refined_xy'][:,:,p],c['refined_xy'],atol=2e-5,rtol=2e-6)
    only=args['candidate_valid'].clone();only[:]=False;only[:,:,1]=True
    single=m(**{**args,'candidate_valid':only})
    torch.testing.assert_close(a['refined_xy'][:,:,1],single['refined_xy'][:,:,1],atol=2e-5,rtol=2e-6)
    l1,d1=supervised_loss(a,gt,valid,TRAIN_CONFIG['loss']);l2,d2=supervised_loss(b,gt,valid,TRAIN_CONFIG['loss'])
    l1.backward();l2.backward()
    for p,q in zip(m.trainable_parameters(),other.trainable_parameters()):torch.testing.assert_close(p.grad,q.grad,atol=1e-4,rtol=1e-4)


def test_existing_baseline_math_unchanged_except_diagnostic_only_quality_contract():
    args,gt,valid=inputs(n=1);legacy=legacy_fixture();m=AdaptableSharedLocator(legacy,CONFIG,MODES[0]);old=SharedTwoScaleLocator(legacy,CONFIG)
    old.load_state_dict(m.state_dict());out=m(**args);features=out['stage_features']
    first=old.refine_stage(args['source_xy'],args['candidate_xy'],args['candidate_valid'],features['128']['optical'],features['128']['sar'],(args['feature_geometry']['128']['optical'],args['feature_geometry']['128']['sar']),stage='128')
    second=old.refine_stage(args['source_xy'],first['refined_xy'],first['refined_valid'],features['256']['optical'],features['256']['sar'],(args['feature_geometry']['256']['optical'],args['feature_geometry']['256']['sar']),stage='256')
    final=old.finish(first,second,features['256']['sar'])
    torch.testing.assert_close(final['refined_xy'],out['refined_xy'],atol=0,rtol=0)
    torch.testing.assert_close(final['refined_valid'],out['refined_valid'])
    assert out['local_quality'].max()<.5 and out['final']['local_score'][out['refined_valid']].eq(1).all()


def test_gt_is_only_in_loss_context_cannot_carry_hypotheses_or_labels():
    args,gt,valid=inputs(n=1);m=identity_fixture();a=m(**args);before=state_digest(m.state_dict())
    supervised_loss(a,gt,valid,TRAIN_CONFIG['loss']);supervised_loss(a,gt+30,valid,TRAIN_CONFIG['loss'])
    b=m(**args);torch.testing.assert_close(a['refined_xy'],b['refined_xy'],atol=0,rtol=0)
    assert state_digest(m.state_dict())==before
    bad={**args,'source_context':{**args['source_context'],'gt':gt}}
    with pytest.raises(ValueError,match='no GT'):m(**bad)
    with pytest.raises(ValueError,match='without H'):m(**{**args,'candidate_valid':args['candidate_valid'][...,None]})


def test_training_candidates_bit_identical_to_existing_A_preparation():
    torch.manual_seed(8);model=StructuralRetriever(.1,image_hw=(256,256)).requires_grad_(False).eval()
    legacy=legacy_fixture();m=AdaptableSharedLocator(legacy,CONFIG,MODES[0])
    image=torch.randn(1,1,256,256);mask=torch.ones_like(image,dtype=torch.bool);mask[:,:,80:90,100:110]=False
    batch=dict(optical=image,sar=image.clone(),source_support=mask,target_support=mask.clone(),matrix=torch.eye(3)[None])
    args,truth=frozen_inputs(model,batch)
    p=prepare_matching(model,m,image,image,mask,mask,['synthetic'],m.config)
    torch.testing.assert_close(args['candidate_xy'],p.bank.candidate_xy_coarse,atol=0,rtol=0)
    torch.testing.assert_close(args['candidate_valid'],p.bank.candidate_valid)
    torch.testing.assert_close(truth['candidate_score'],p.bank.candidate_score,atol=0,rtol=0)
    assert not args['F_o256'].requires_grad
    assert args['candidate_xy'].shape==(1,144,4,2)


def test_three_paths_same_locator_neutral_quality_and_exact_initial_pool():
    p,h=analytic_prepared(shift=(4.,0.),random_field=True);m=identity_fixture();before=state_digest(m.state_dict())
    results=compare_three_paths(p,h,m,m.config,NUMERICS,FOUNDATION['geometry'])
    early=results['multi_early'];late=results['multi_late_shared']
    assert early['hypothesis_bank'] is h and late['hypothesis_bank'] is h
    assert all(r['candidate_bank'] is p.bank for r in results.values())
    assert late['backend_calls']==2 and late['refinement_candidates128']==64
    assert late['stage256']['diagnostics']['quality_probability'].max()<.5
    assert late['fit_eligible'].sum()>0  # no quality gate despite diagnostic <.5
    assert before==state_digest(m.state_dict())


def test_evidence_controls_preserve_pool_masks_ids_and_use_supported_cells_only():
    p,h=analytic_prepared();before=state_digest(dict(features={k:{s:v['feature'] for s,v in sides.items()} for k,sides in p.stage_features.items()}))
    flat=evidence_control(p,'flat',7);shuffled=evidence_control(p,'spatial_shuffle',7)
    again=evidence_control(p,'spatial_shuffle',7)
    assert flat.bank is p.bank and shuffled.bank is p.bank and flat.images is p.images
    for stage in ['128','256']:
        original=p.stage_features[stage]['sar']['feature'];changed=shuffled.stage_features[stage]['sar']['feature']
        assert not torch.equal(original,changed);torch.testing.assert_close(changed,again.stage_features[stage]['sar']['feature'],atol=0,rtol=0)
        torch.testing.assert_close(original.sort(-1).values.flatten().sort().values,changed.flatten().sort().values)
        assert flat.stage_features[stage]['sar']['feature'][:,0].eq(1).all()
    assert before==state_digest(dict(features={k:{s:v['feature'] for s,v in sides.items()} for k,sides in p.stage_features.items()}))


def test_diagnostics_preserve_positive_set_and_denominators_not_quality_subset():
    args,gt,valid=inputs(n=1);m=identity_fixture();out=m(**args);loss,detail=supervised_loss(out,gt,valid,TRAIN_CONFIG['loss'])
    d=candidate_diagnostics(out,args['candidate_xy'],args['candidate_valid'],gt,valid,detail)
    assert d['positive_candidate'].sum()==2
    assert d['summary']['multi_positive_sources']==1
    assert d['summary']['candidate_opportunities']==4
    assert d['summary']['stages']['128']['outside_window']==2
    assert d['summary']['quality_error_bins'][0]['count']==4
    # Low diagnostic quality does not remove any training positive.
    assert not detail['skip_update'] and detail['labels']['256']['reachable'].any()


def test_unauthorized_training_fails_before_runtime_and_optimizer(monkeypatch,tmp_path):
    import scripts.train_deferred_locator as entry
    cfg=copy.deepcopy(TRAIN_CONFIG);cfg['training']['output']=str(tmp_path/'never_created')
    entry.validate_config(cfg)
    monkeypatch.setattr(entry,'runtime',lambda *a:pytest.fail('No dataset/checkpoint load before training authorization'))
    with pytest.raises(RuntimeError,match='not authorized'):entry.train(cfg,'cpu')
    assert not Path(cfg['training']['output']).exists()


def test_schedule_save_reload_same_batches_queries_private_rng_no_training():
    from scripts.train_deferred_locator import Schedule
    before=torch.get_rng_state().clone();schedule=Schedule(13,2,24,77)
    for _ in range(4):schedule.next()
    saved=copy.deepcopy(schedule.state_dict());other=Schedule(13,2,24,77);other.load_state_dict(saved)
    for _ in range(10):
        a=schedule.next();b=other.next();assert a[:2]==b[:2];assert torch.equal(a[2],b[2])
    assert torch.equal(before,torch.get_rng_state())


def test_model_state_reload_forward_backward_exact_without_optimizer(tmp_path):
    args,gt,valid=inputs(n=2,random=True);m=identity_fixture(MODES[1]);before=state_digest(m.state_dict())
    path=tmp_path/'synthetic_state.pt';torch.save(m.state_dict(),path)
    other=AdaptableSharedLocator(legacy_fixture(),CONFIG,MODES[1]);other.load_state_dict(torch.load(path,weights_only=True))
    first=m(**args);second=other(**args)
    torch.testing.assert_close(first['refined_xy'],second['refined_xy'],atol=0,rtol=0)
    a,_=supervised_loss(first,gt,valid,TRAIN_CONFIG['loss']);b,_=supervised_loss(second,gt,valid,TRAIN_CONFIG['loss'])
    a.backward();b.backward()
    for p,q in zip(m.trainable_parameters(),other.trainable_parameters()):torch.testing.assert_close(p.grad,q.grad,atol=0,rtol=0)
    assert before==state_digest(m.state_dict())


def test_replay_identity_binds_diagnostic_only_policy_even_when_weights_match():
    from sdgm.deferred_identity import build_runtime_context
    from deferred_test_helpers import runtime_fixture
    p,h=analytic_prepared();legacy=legacy_fixture();m=AdaptableSharedLocator(legacy,CONFIG,MODES[0])
    model,old,context=runtime_fixture(p,m,m.config)
    with pytest.raises(ValueError,match='runtime.locator_adaptation'):
        build_runtime_context(model,old,m,p.images,p.bank.sample_ids,CONFIG,NUMERICS,FOUNDATION)
    assert context['effective_config']['pipeline']['locator_adaptation']['quality_policy']=='diagnostic_only_neutral_fit_weight'


def test_quality_fit_report_is_offline_all_pairs_denominator_and_no_fake_registration_metric():
    from sdgm.deferred_locator_protocol import comparison_diagnostics
    p,h=analytic_prepared(shift=(4.,0.),random_field=True);m=identity_fixture()
    results=compare_three_paths(p,h,m,m.config,NUMERICS,FOUNDATION['geometry'])
    gt=p.bank.source_xy+torch.tensor([4.,0.]);valid=p.bank.source_valid
    before=state_digest({mode:r['final_affine'] for mode,r in results.items()})
    summary=comparison_diagnostics(p,results,gt,valid)
    assert all(s['success_rate_all_pairs'] is None for s in summary.values())
    rmse={mode:[2.] for mode in results}
    measured=comparison_diagnostics(p,results,gt,valid,rmse)
    assert all(s['attempted_pairs']==1 for s in measured.values())
    assert all(s['success_rate_all_pairs']==float(results[k]['final_valid'][0]) for k,s in measured.items())
    assert before==state_digest({mode:r['final_affine'] for mode,r in results.items()})


def test_likelihood_uses_stable_log_softmax_not_clamped_small_probability():
    args,gt,valid=inputs(n=1);m=identity_fixture();out=m(**args)
    # A valid GT lattice vertex gets a very low score. Its CE still has a
    # gradient and must not saturate at -log(1e-8).
    state=out['stage256'];centers=state['diagnostics']['query_centers']
    gt=centers[:,:,0].detach()  # zero-offset lattice vertex index40
    logits=torch.zeros_like(state['diagnostics']['clean_cost'],requires_grad=True)
    with torch.no_grad():logits[...,40]=-10.
    state['diagnostics']['clean_cost']=logits;state['diagnostics']['temperature']=.1
    loss,detail=supervised_loss(out,gt,valid,TRAIN_CONFIG['loss'])
    assert detail['loss_components']['likelihood256']>90
    loss.backward();assert logits.grad[...,40].abs().sum()>0


def test_flat_and_shuffled_evidence_changes_supported_local_coordinates():
    p,h=analytic_prepared(shift=(4.,0.),random_field=True);m=identity_fixture()
    baseline=run_prepared(p,m,'multi_late_shared',m.config,NUMERICS,FOUNDATION['geometry'],pool=h)
    for kind in ['flat','spatial_shuffle']:
        altered=evidence_control(p,kind,7)
        r=run_prepared(altered,m,'multi_late_shared',m.config,NUMERICS,FOUNDATION['geometry'],pool=h)
        common=baseline['refined_valid'] & r['refined_valid']
        assert common.any()
        difference=(baseline['stage256']['refined_xy']-r['stage256']['refined_xy']).norm(dim=-1)
        assert (difference[common]>1e-4).any()
        assert r['hypothesis_bank'] is h and r['candidate_bank'] is p.bank


def test_shape_geometry_and_context_contract_rejects_fake_inputs():
    args,gt,valid=inputs(n=1);m=identity_fixture()
    with pytest.raises(ValueError,match='K=4'):m(**{**args,'candidate_valid':args['candidate_valid'][:,:,:3]})
    wrong={**args['feature_geometry'],'256':dict(args['feature_geometry']['256'])}
    wrong['256']['sar']=FeatureGeometry((256,256),(128,128),(2,2),(.5,.5))
    with pytest.raises(ValueError,match='Actual128/256 geometry'):m(**{**args,'feature_geometry':wrong})
    with pytest.raises(ValueError,match='channel/size'):m(**{**args,'F_s256':args['F_s256'][:,:,:128,:128]})
    bad={**args,'candidate_valid':args['candidate_valid'].clone(),'candidate_xy':args['candidate_xy'].clone()}
    bad['candidate_xy'][0,0,0]=float('nan')
    with pytest.raises(ValueError,match='Nonfinite valid'):m(**bad)


def test_loss_does_not_force_unreachable_candidate_or_use_unlabeled_nan_gt():
    args,gt,valid=inputs(n=2,random=True);m=identity_fixture(MODES[1]);out=m(**args)
    loss,detail=supervised_loss(out,gt,valid,TRAIN_CONFIG['loss'])
    for stage in ['128','256']:
        targets=detail['labels'][stage]
        assert targets['target_probability'][~targets['reachable']].eq(0).all()
    # The same candidate locations can all be out of range without being
    # deleted or trained toward a distant GT.
    distant=gt+torch.tensor([60.,0.]);empty,d=supervised_loss(out,distant,valid,TRAIN_CONFIG['loss'])
    assert d['skip_update'] and empty==0
    valid[0,1]=False;gt[0,1]=float('nan')
    loss,detail=supervised_loss(out,gt,valid,TRAIN_CONFIG['loss'])
    assert torch.isfinite(loss) and not detail['labels']['128']['reachable'][0,1].any()


def test_invalid_prediction_keeps_reachable_coordinate_gradient():
    args,gt,valid=inputs(n=1);m=identity_fixture();out=m(**args)
    first=out['stage128'];second=dict(out['stage256'])
    second['diagnostics']=dict(second['diagnostics'])
    predicted=out['stage256']['diagnostics']['predicted_xy_unmasked'].detach().clone().requires_grad_(True)
    second['diagnostics']['predicted_xy_unmasked']=predicted
    second['refined_valid']=torch.zeros_like(second['refined_valid'])
    second['refined_xy']=torch.zeros_like(second['refined_xy'])
    finished=m.finish(first,second,out['stage_features']['256']['sar'])
    revised={**out,'stage256':second,'final':finished,'refined_xy':finished['refined_xy'],'refined_valid':finished['refined_valid']}
    loss,detail=supervised_loss(revised,gt,valid,TRAIN_CONFIG['loss'])
    assert detail['labels']['256']['reachable'].any() and not detail['skip_update']
    loss.backward()
    assert predicted.grad is not None and predicted.grad.abs().sum()>0
    assert not finished['refined_valid'].any()


def test_two_batch_different_gt_and_support_no_cross_batch_target_mixing():
    args,gt,valid=inputs(n=1);m=identity_fixture()
    for key in ['F_o128','F_s128','F_o256','F_s256','source_xy','candidate_xy','candidate_valid']:
        args[key]=args[key].repeat(2,*([1]*(args[key].ndim-1)))
    args['source_context']={k:v.repeat(2,*([1]*(v.ndim-1))) for k,v in args['source_context'].items()}
    args['source_context']['target_support'][1,:,70:130,60:130]=False
    gt=gt.repeat(2,1,1);valid=valid.repeat(2,1)
    out=m(**args);loss,detail=supervised_loss(out,gt,valid,TRAIN_CONFIG['loss'])
    assert detail['labels']['128']['reachable'][0].any() and not detail['labels']['128']['reachable'][1].any()
    assert detail['labels']['256']['reachable'][0].any() and not detail['labels']['256']['reachable'][1].any()
    # The fourth candidate lies outside this image's hole and may stay
    # physically queryable despite having no reachable GT. Do not delete it.
    assert not out['refined_valid'][1,:,:3].any()
    loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.trainable_parameters())


def test_zero_queries_returns_finite_empty_outputs_and_skips():
    args,gt,valid=inputs(n=0);m=identity_fixture()
    out=m(**args);loss,detail=supervised_loss(out,gt,valid,TRAIN_CONFIG['loss'])
    assert out['refined_xy'].shape==(1,0,4,2)
    assert not out['refined_valid'].any() and loss==0 and detail['skip_update']
