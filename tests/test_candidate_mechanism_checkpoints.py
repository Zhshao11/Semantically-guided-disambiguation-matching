"""Controlled synthetic circuit/trace tests, no optimizer or real images/weights."""
import copy
import io
import json
import subprocess

import numpy as np
import pytest
import torch

from sdgm.candidate_mechanisms import MechanismAffine, mechanism_forward, mechanism_loss, B3_LABEL_POLICY
from sdgm.candidate_support import joint_support, affine_support, source_triangles
from sdgm.candidate_mechanism_checkpoints import mechanism_checkpoints, export_checkpoints
from sdgm.candidate_mechanism_diagnostics import checkpoint_correctness
from sdgm.four_branch_geometry import control_grid
from sdgm.four_branch_smoke_audit import object_digest
from sdgm.module_evaluation import Correspondences, estimate_common, evaluate_pair
from sdgm.module_method_adapter import extract_for_common_fit
from test_candidate_mechanisms import settings, permute
from test_cardinality_4x1 import case
from test_four_branch_localization import case as locator_case

EVIDENCE = {}
CHECKPOINT_EXAMPLES = {}
BASE = '00a3b28b3e38942d7d838478ae11d6c849da96bd'


@pytest.fixture(autouse=True)
def synthetic_scope(monkeypatch):
    old = torch.get_num_threads();torch.set_num_threads(1)
    monkeypatch.setattr(torch.optim.Optimizer, '__init__', lambda *a, **k:pytest.fail('Optimizer forbidden'))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026120503)
        yield
    torch.set_num_threads(old)


def circuit(method, monkeypatch):
    cfg,x,gt,correct=case();cfg['semantics']['enabled']=False
    cfg['module']['preference_strength']=0.
    cfg['loss'].update(positive_radius_px=8.,negative_radius_px=12.,selection_epsilon=.1)
    n=x['source_xy'].shape[1]
    gen=torch.Generator().manual_seed(993)
    x['candidate_xy']=torch.rand(1,n,4,2,generator=gen)*210+20
    truth=x['source_xy']+torch.tensor([8.,-7.])
    x['candidate_xy'][0,torch.arange(n),correct]=truth[0]
    # Correct option ranks LAST by local score, with different correct slot/source.
    base=torch.tensor([.03,.02,.01,0.])[None,None].expand(1,n,-1).clone()
    for s in range(n):
        base[0,s]=base[0,s].roll(int(correct[s])+1)
    assert (base.argmax(-1)[0]!=correct).all() and (base[0,torch.arange(n),correct]==0).all()
    x['candidate_logits']=base.clone()
    m=MechanismAffine(cfg,settings(method))
    monkeypatch.setattr(m.score,'forward',lambda z:base[:,None])
    monkeypatch.setattr(m.reject,'forward',lambda z:z.new_full((*z.shape[:-1],1),-10.))
    monkeypatch.setattr(m.feedback,'forward',lambda z:z.new_zeros((*z.shape[:-1],1)))
    monkeypatch.setattr(m.feedback_reject,'forward',lambda z:z.new_zeros((*z.shape[:-1],1)))
    if method!='baseline_continue':
        # Preset fixed circuit weights, BEFORE snapshots/forward; never learned.
        index=cfg['module']['hidden_dim']
        with torch.no_grad():
            for p in m.correction.parameters():p.zero_()
            m.correction.network[0].weight[0,index]=1.
            m.correction.network[2].weight[0,0]=1.
    if method=='candidate_joint_support':
        layer=m.relations[-1]
        with torch.no_grad():
            layer.left.weight.zero_();layer.left.bias.zero_();layer.right.weight.zero_()
            layer.relative.weight.zero_()
            # Four GELUs encode ±(dx-dy)x/y: a fixed identity-linear compatibility.
            for row,coeff in enumerate([[1,0,-1,0],[-1,0,1,0],[0,1,0,-1],[0,-1,0,1]]):
                layer.relative.weight[row]=torch.tensor(coeff)*20
            layer.support_score.weight.zero_();layer.support_score.weight[0,:4]=-8
            layer.support_score.bias.fill_(4.)
    meta=dict(sample_ids=['synthetic_mixed_slots'],source_ids=[[f'source-{i}' for i in range(n)]],
        candidate_ids=[[[f'source-{i}/original-{c}' for c in range(4)] for i in range(n)]])
    return cfg,x,gt,correct,m,meta


def trace_for(method, out, x, meta, active=None, local=None, **kw):
    return mechanism_checkpoints(method,out,x,x if active is None else active,local,meta,enabled=True,**kw)


@pytest.mark.parametrize('method,tag',[('candidate_joint_support','B1'),('affine_higher_order_support','B2')])
def test_nonwinner_evidence_reaches_mixed_correct_slots_and_changes_actual_scores(method,tag,monkeypatch):
    cfg,x,gt,correct,m,meta=circuit(method,monkeypatch)
    frozen=object_digest(m.state_dict());out=m(**x)
    trace=trace_for(tag,out,x,meta)
    diag=checkpoint_correctness(trace,gt[0].numpy())
    support=out['diagnostics']['mechanism']['support'][0]
    correct_support=support[torch.arange(16),correct]
    wrong_support=support.gather(-1,x['candidate_logits'][0].argmax(-1)[:,None])[:,0]
    assert correct.unique().numel()==4
    assert (correct_support>wrong_support).any()
    assert diag['counts']['promoted_existing_correct_identity']>0
    assert diag['counts']['nonwinner_becomes_winner']>=diag['counts']['promoted_existing_correct_identity']
    torch.testing.assert_close(out['initial_logits'][...,:4],out['diagnostics']['scores_before_adjustment']+out['diagnostics']['mechanism']['delta'][:,None])
    assert object_digest(m.state_dict())==frozen
    if tag=='B2':
        assert trace['B2_factors'] and all(f['valid_combination_count']<=64 for f in trace['B2_factors'])
        before=affine_support(x,m.mechanism_config['affine'])[2]
        changed=dict(x,candidate_logits=-x['candidate_logits']*100)
        after=affine_support(changed,m.mechanism_config['affine'])[2]
        assert torch.equal(before['triangle_indices'],after['triangle_indices'])
        assert torch.equal(before['best_anchor_candidate_slots'],after['best_anchor_candidate_slots'])
    EVIDENCE[tag+'_nonwinner_circuit']=dict(controlled_fixed_weights=True,trained_weights=False,
        sources=16,correct_slots=correct.tolist(),promotion_counts=diag['counts'],correct_support_mean=float(correct_support.mean().detach()),wrong_support_mean=float(wrong_support.mean().detach()))
    CHECKPOINT_EXAMPLES[tag] = dict(trace=trace, offline_correctness=diag)


@pytest.mark.parametrize('method,tag',[('baseline_continue','B0'),('candidate_joint_support','B1'),('affine_higher_order_support','B2')])
def test_trace_off_on_no_rng_state_changes_dense_export_off_and_gt_isolated(method,tag,monkeypatch,tmp_path):
    _,x,gt,_,m,meta=circuit(method,monkeypatch);out=m(**x)
    snapshot=object_digest(dict(output=out,model=m.state_dict(),rng=torch.get_rng_state()))
    assert mechanism_checkpoints(None,None,None,None,None,None,enabled=False) is None
    assert mechanism_checkpoints(None,None,None,None,None,None) is None
    trace=trace_for(tag,out,x,meta)
    assert trace['arrays'] is None and not trace['arrays_exported']
    export_checkpoints(tmp_path/'small',trace)
    assert not (tmp_path/'small/arrays.npz').exists()
    full=trace_for(tag,out,x,meta,export_arrays=True)
    export_checkpoints(tmp_path/'full',full)
    assert (tmp_path/'full/arrays.npz').exists()
    first=checkpoint_correctness(trace,gt[0].numpy())
    other=gt[0].numpy().copy();other[:,2]+=100
    second=checkpoint_correctness(trace,other)
    assert first!=second
    assert object_digest(dict(output=out,model=m.state_dict(),rng=torch.get_rng_state()))==snapshot
    assert trace['first_actual_hard_selection']=='after_feedback'
    assert not trace['records'][0]['stages']['after_correction']['actual_hard_selection']
    EVIDENCE[tag+'_observer']=dict(output_state_RNG_unchanged=True,dense_default_off=True,GT_only_offline=True)


def test_identity_survives_source_and_per_source_candidate_reordering(monkeypatch):
    _,x,_,_,m,meta=circuit('affine_higher_order_support',monkeypatch)
    # Use genuine learned score function here so the controlled-slot stub is not permuted incorrectly.
    monkeypatch.setattr(m.score,'forward',torch.nn.Sequential.forward.__get__(m.score))
    out=m(**x);original=trace_for('B2',out,x,meta)
    so=torch.arange(16).flip(0);co=torch.stack([torch.arange(4).roll(i%4) for i in range(16)])
    z=permute(x,so,co)
    perm_meta=dict(sample_ids=meta['sample_ids'],source_ids=[[meta['source_ids'][0][int(j)] for j in so]],
        candidate_ids=[[[meta['candidate_ids'][0][int(so[s])][int(c)] for c in co[s]] for s in range(16)]])
    changed=trace_for('B2',m(**z),z,perm_meta)
    a={r['source_id']:{c['candidate_id']:c['correction_delta'] for c in r['candidates']} for r in original['records']}
    b={r['source_id']:{c['candidate_id']:c['correction_delta'] for c in r['candidates']} for r in changed['records']}
    for sid in a:
        for cid in a[sid]:assert a[sid][cid]==pytest.approx(b[sid][cid],abs=1e-6)
    bad=copy.deepcopy(meta);bad['source_ids'][0][1]=bad['source_ids'][0][0]
    with pytest.raises(ValueError,match='Repeated|repeated'):trace_for('B2',out,x,bad)
    EVIDENCE['identity']=dict(per_source_slot_permutations=True,stable_original_ID=True,ambiguous_duplicate_source_ID_rejected_by_trace=True)


def test_missing_correct_pool_and_newly_refined_correct_are_not_existing_recovery(monkeypatch):
    _,x,gt,correct,m,meta=circuit('candidate_joint_support',monkeypatch)
    x['candidate_xy'][0,torch.arange(16),correct]+=torch.tensor([15.,12.])
    out=m(**x);trace=trace_for('B1',out,x,meta)
    d=checkpoint_correctness(trace,gt[0].numpy())
    assert d['counts']['raw_pool_has_correct']==0 and d['counts']['promoted_existing_correct_identity']==0
    # Construct only the OFFLINE trace's active-coordinate case; no inference rerun or GT feedback.
    tr=copy.deepcopy(trace);s=tr['records'][0];slot=0 if s['stages']['before_correction']['option_slot']!=0 else 1
    s['candidates'][slot]['active_xy']=(np.asarray(s['source_xy'])+gt[0,:,2].numpy()).tolist()
    s['stages']['after_correction']['option_slot']=slot
    d=checkpoint_correctness(tr,gt[0].numpy())
    assert d['counts']['promoted_existing_correct_identity']==0 and d['counts']['promoted_newly_refined_correct_identity']>=1


def test_B1_candidate_duplicates_one_source_vote_and_invalid_poison_no_effect(monkeypatch):
    _,x,_,_,m,_=circuit('candidate_joint_support',monkeypatch)
    layer=m.relations[-1];d=m.config['module']['hidden_dim'];hidden=torch.ones(1,16,4,d)
    with torch.no_grad():layer.support_score.weight.zero_();layer.support_score.bias.zero_()
    ix=torch.arange(16).roll(1)[None,:,None];nv=torch.ones_like(ix,dtype=torch.bool)
    one=copy.deepcopy(x);one['candidate_valid'][:,:,1:]=False
    several=copy.deepcopy(x);several['candidate_xy'][:]=several['candidate_xy'][:,:,:1]
    from sdgm.cardinality_ablation import prepare_inputs
    one=prepare_inputs(**one,module_config=m.config['module']);several=prepare_inputs(**several,module_config=m.config['module'])
    a,la=joint_support(layer,hidden,one,ix,nv);b,lb=joint_support(layer,hidden,several,ix,nv)
    torch.testing.assert_close(a[:,:,0],b[:,:,0],atol=0,rtol=0)
    assert la['valid_neighbor_count'][:,:,0].eq(1).all() and lb['valid_neighbor_count'].eq(1).all()
    clean=copy.deepcopy(x);clean['candidate_valid'][:,:,3]=False
    poisoned=copy.deepcopy(clean);poisoned['candidate_xy'][:,:,3]=float('nan');poisoned['candidate_logits'][:,:,3]=float('inf');poisoned['candidate_features'][:,:,3]=float('nan')
    a,b=m(**clean),m(**poisoned)
    for k in ['initial_logits','final_logits','final_prob','affine_soft','affine_hard']:torch.testing.assert_close(a[k],b[k],atol=0,rtol=0)


def test_B2_duplicate_anchors_near_collinear_and_factor_participants(monkeypatch):
    _,x,_,_,m,meta=circuit('affine_higher_order_support',monkeypatch)
    x['source_xy'][:,1]=x['source_xy'][:,0]
    factors=source_triangles(x['source_xy'],x['source_valid'],m.mechanism_config['affine'])
    for q in range(16):
        for ids in factors['triangle_indices'][0,q][factors['triangle_valid'][0,q]]:
            assert 0 not in ids.tolist() and 1 not in ids.tolist() and len(set(ids.tolist()))==3 and q not in ids.tolist()
    near=copy.deepcopy(x);near['source_xy'][0,:,0]=torch.arange(16)*10+20;near['source_xy'][0,:,1]=100+torch.arange(16)*1e-7
    stats,valid,log=affine_support(near,m.mechanism_config['affine'])
    assert not valid.any() and not log['triangle_valid'].any() and stats.eq(0).all()


@pytest.mark.parametrize('method,tag',[('baseline_continue','B0'),('candidate_joint_support','B1'),('affine_higher_order_support','B2')])
@pytest.mark.parametrize('kind',['empty_sources','all_invalid','insufficient','all_reject','nonfinite_valid'])
def test_boundary_inputs_explicit_behaviour(method,tag,kind,monkeypatch):
    _,x,_,_,m,meta=circuit(method,monkeypatch)
    if kind=='empty_sources':
        for key in ['source_xy','source_features','source_valid','candidate_xy','candidate_logits','candidate_features','candidate_valid']:x[key]=x[key][:,:0]
        # Controlled score stub also needs the genuine empty shape.
        monkeypatch.setattr(m.score,'forward',lambda z:z.new_empty((*z.shape[:-1],1)).squeeze(-1))
        meta['source_ids']=[[]];meta['candidate_ids']=[[]]
    elif kind=='all_invalid':x['candidate_valid'].zero_()
    elif kind=='insufficient':x['source_valid'][:,3:]=False
    elif kind=='all_reject':monkeypatch.setattr(m.reject,'forward',lambda z:z.new_full((*z.shape[:-1],1),100.))
    elif kind=='nonfinite_valid':
        x['candidate_xy'][0,0,0]=float('nan')
        with pytest.raises(ValueError,match='Nonfinite'):m(**x)
        return
    out=m(**x)
    assert not out['hard_valid'].any() and out['affine_hard'].eq(0).all()
    trace=trace_for(tag,out,x,meta)
    assert not trace['internal_geometry']['hard_selected']['valid']
    assert trace['internal_geometry']['hard_selected']['fit_status']['reason']!='ok'
    if kind=='empty_sources':assert trace['records']==[]


def local_feature_case():
    args=locator_case();head=args['refiner']
    with torch.no_grad():
        for p in head.residual.parameters():p.zero_()
    return args


def test_B3_actual_synthetic_feature_queries_nonwinners_evidence_rescores_and_reuses(monkeypatch):
    cfg,x,gt,correct,m,meta=circuit('refine_before_select',monkeypatch)
    args=local_feature_case();maps={}
    truth=x['source_xy']+gt[:,:2,2][:,None]
    for side,points in [('optical',x['source_xy'][0]),('sar',truth[0])]:
        for stride in [4,2]:
            image=torch.zeros(1,32,256//stride,256//stride)
            for s,xy in enumerate(points):
                cell=((xy-(stride-1)/2)/stride).round().long()
                image[0,s,cell[1],cell[0]]=1.
            maps[side+str(stride)]=image
    args['maps']=maps
    seen=[];actual=args['refiner'].local_cost
    def cost(maps,source,centers,*a,**kw):seen.append(centers.clone());return actual(maps,source,centers,*a,**kw)
    monkeypatch.setattr(args['refiner'],'local_cost',cost)
    before=object_digest(args['refiner'].state_dict());model_before=object_digest(m.state_dict())
    out,active,local=mechanism_forward(m,x,refiner=args['refiner'],maps=maps,pyramid={'sar8':torch.randn(1,128,32,32)},
        source_support=args['source_support'],target_support=args['target_support'],chunk=32)
    assert len(seen)==2 and seen[0].shape==(1,16,4,2)
    torch.testing.assert_close(seen[0],x['candidate_xy'],atol=0,rtol=0)
    assert local['actual_candidate_queries']==64
    trace=trace_for('B3',out,x,meta,active,local)
    diag=checkpoint_correctness(trace,gt[0].numpy())
    assert out['diagnostics']['mechanism']['delta'].abs().max()>0
    # Fixed readout consumes ACTUAL stage4 peak evidence, not slot/GT/selected winner.
    peak=local['evidence'][0,:,:,0]
    assert (peak[torch.arange(16),correct]>peak.gather(-1,x['candidate_logits'][0].argmax(-1)[:,None])[:,0]).any()
    assert diag['counts']['nonwinner_becomes_winner']>0
    queried=len(seen)
    details={}
    packet=extract_for_common_fit('B3',out,x,active,local,0,meta['source_ids'][0],meta['candidate_ids'][0],
        args['refiner'],maps,args['source_support'],args['target_support'],args['foundation'],checkpoint_details=details)
    assert len(seen)==queried and object_digest(args['refiner'].state_dict())==before
    terminal_trace=trace_for('B3',out,x,meta,active,local,packet=packet,postselection=details)
    CHECKPOINT_EXAMPLES['B3']=dict(trace=terminal_trace,offline_correctness=checkpoint_correctness(terminal_trace,gt[0].numpy()))
    controls=control_grid((256,256),x['source_xy'],cfg['module']['control_grid'])
    total,detail=mechanism_loss(out,active,gt,x['source_valid'],controls,torch.ones(controls.shape[:2],dtype=torch.bool),cfg['loss'],method='refine_before_select',label_policy=B3_LABEL_POLICY)
    total.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    assert m.correction.network[0].weight.grad.norm()>0 and m.correction.network[2].weight.grad.norm()>0
    assert all(not p.requires_grad and p.grad is None for p in args['refiner'].parameters())
    assert object_digest(m.state_dict())==model_before
    EVIDENCE['B3_gradients']=dict(native_five_loss_active8_12_backward=True,correction_gradients={n:None if p.grad is None else float(p.grad.norm()) for n,p in m.correction.named_parameters()},frozen_locator_gradients_none=True,model_and_locator_unchanged=True,optimizer_updates=0)
    m.zero_grad(set_to_none=True)
    EVIDENCE['B3_local_observation']=dict(real_local_cost_on_synthetic_maps=True,all64_valid_candidates_queried=True,
        nonwinner_promotions=diag['counts']['nonwinner_becomes_winner'],readout_uses_peak4=True,second_locator_calls=0,
        frozen_parameters_unchanged=True,actual_recovered_correct=diag['counts']['promoted_existing_correct_identity'])


@pytest.mark.parametrize('method,tag',[('candidate_joint_support','B1'),('affine_higher_order_support','B2')])
def test_real_native_loss_backward_no_updates_and_support_readout_gradients(method,tag,monkeypatch):
    cfg,x,gt,_,m,meta=circuit(method,monkeypatch)
    state=object_digest(m.state_dict());out=m(**x)
    controls=control_grid((256,256),x['source_xy'],cfg['module']['control_grid'])
    total,detail=mechanism_loss(out,x,gt,x['source_valid'],controls,torch.ones(controls.shape[:2],dtype=torch.bool),cfg['loss'],method=method)
    total.backward()
    grad={name:float(p.grad.norm()) if p.grad is not None else None for name,p in m.named_parameters()}
    assert m.correction.network[0].weight.grad.norm()>0 and m.correction.network[2].weight.grad.norm()>0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    assert object_digest(m.state_dict())==state
    m.zero_grad(set_to_none=True)
    EVIDENCE[tag+'_gradients']=dict(native_five_loss_backward=True,gradients=grad,all_finite=True,parameters_buffers_unchanged=True,optimizer_updates=0)


def load_previous_adapter():
    text=subprocess.check_output(['git','show',BASE+':sdgm/module_method_adapter.py'],text=True)
    ns={'__name__':'sdgm._checkpoint_previous_adapter','__package__':'sdgm'}
    exec(compile(text,BASE+'/module_method_adapter.py','exec'),ns)
    return ns


def test_B0_previous_core_and_adapter_exact_output_rng_and_memory_save_reload(monkeypatch):
    cfg,x,gt,_,m,meta=circuit('baseline_continue',monkeypatch)
    # Compare the actual prior core text with the same fixed synthetic state.
    ns={'__name__':'sdgm._checkpoint_previous_core','__package__':'sdgm'}
    exec(compile(subprocess.check_output(['git','show',BASE+':sdgm/cardinality_ablation.py'],text=True),'prior_core','exec'),ns)
    previous_mechanism=subprocess.check_output(['git','show',BASE+':sdgm/candidate_mechanisms.py'],text=True)
    previous_mechanism=previous_mechanism.replace('from .cardinality_ablation import CardinalityAffine, prepare_inputs','')
    exec(compile(previous_mechanism,'prior_mechanism','exec'),ns)
    old=ns['MechanismAffine'](cfg,settings('baseline_continue'));old.load_state_dict(m.state_dict())
    for name in ['score','reject','feedback','feedback_reject']:setattr(old,name,getattr(m,name))
    before=torch.get_rng_state().clone();a=old(**x);b=m(**x)
    assert object_digest(a)==object_digest(b) and torch.equal(before,torch.get_rng_state())
    original=object_digest(m.state_dict());stream=io.BytesIO();torch.save({'model':m.state_dict()},stream);stream.seek(0)
    reloaded=MechanismAffine(cfg,settings('baseline_continue'));reloaded.load_state_dict(torch.load(stream,weights_only=True)['model'])
    for name in ['score','reject','feedback','feedback_reject']:setattr(reloaded,name,getattr(m,name))
    assert object_digest(reloaded(**x))==object_digest(b) and object_digest(m.state_dict())==original
    previous=load_previous_adapter()
    from sdgm.module_method_adapter import predicted_endpoint_export
    chosen=b['selected_candidate'][0,0].clamp_min(0);target=x['candidate_xy'][0,torch.arange(16),chosen].numpy()
    loc=dict(refined=target,probability=np.ones(16)*.9,valid=np.ones(16,bool))
    kw=dict(localized=loc,native_accepted=np.ones(16,bool))
    args=('B0',b,x,x,None,0,meta['source_ids'][0],meta['candidate_ids'][0])
    assert object_digest(vars(previous['predicted_endpoint_export'](*args,**kw)))==object_digest(vars(predicted_endpoint_export(*args,**kw)))
    EVIDENCE['B0_regression']=dict(previous_full_commit=BASE,core_output_bitwise_exact=True,adapter_packet_exact=True,
        RNG_unchanged=True,synthetic_memory_save_reload_exact=True,optimizer_constructed=False)


def test_candidate_choice_and_registration_success_separate(monkeypatch):
    _,x,gt,_,m,meta=circuit('affine_higher_order_support',monkeypatch)
    trace=trace_for('B2',m(**x),x,meta)
    a=checkpoint_correctness(trace,gt[0].numpy(),registration_result={'evaluation_success':True,'registration_rmse':5.})
    assert a['counts']['selected_active_candidate_correct']>0
    assert not a['registration_success_SR5'] and not a['registration_success_SR3']
    b=checkpoint_correctness(trace,gt[0].numpy())
    assert b['registration_success_SR5'] is None and not b['registration_observed']


@pytest.mark.parametrize('tag,method', [('B0','baseline_continue'), ('B1','candidate_joint_support'), ('B2','affine_higher_order_support')])
def test_actual_extraction_previous_version_and_optional_predict_sink_exact(tag,method,monkeypatch):
    from sdgm.module_method_adapter import ModuleMethodAdapter
    _,x,_,_,m,meta=circuit(method,monkeypatch);out=m(**x)
    args=local_feature_case();previous=load_previous_adapter()
    call=(tag,out,x,x,None,0,meta['source_ids'][0],meta['candidate_ids'][0],args['refiner'],args['maps'],
          args['source_support'],args['target_support'],args['foundation'])
    before=torch.get_rng_state().clone();state=object_digest(args['refiner'].state_dict())
    a=previous['extract_for_common_fit'](*call)
    b=extract_for_common_fit(*call)
    details={};c=extract_for_common_fit(*call,checkpoint_details=details)
    assert object_digest(vars(a))==object_digest(vars(b))==object_digest(vars(c))
    assert torch.equal(before,torch.get_rng_state()) and state==object_digest(args['refiner'].state_dict())
    # Exercise the actual optional predict loop, injecting already-computed
    # synthetic features at its boundary; real-execution guard is not changed.
    obj=ModuleMethodAdapter.__new__(ModuleMethodAdapter)
    obj.method=tag;obj.locator=args['refiner'];obj.foundation=args['foundation']
    ids=dict(source_ids=np.asarray(meta['source_ids']),candidate_ids=np.asarray(meta['candidate_ids']))
    item=dict(output=out,raw=x,active=x,local=None,ids=ids,maps=args['maps'],
              source_support=args['source_support'],target_support=args['target_support'])
    monkeypatch.setattr(obj,'_forward_tensors',lambda *a,**kw:item)
    sink=[]
    a=obj.predict_tensors(None,None,None,None,meta['sample_ids'],execution_config={})
    b=obj.predict_tensors(None,None,None,None,meta['sample_ids'],execution_config={},checkpoint_sink=sink)
    assert object_digest([vars(p) for p in a])==object_digest([vars(p) for p in b])
    assert len(sink)==1 and sink[0]['arrays'] is None
    assert torch.equal(before,torch.get_rng_state()) and state==object_digest(args['refiner'].state_dict())
    for record in sink[0]['records']:
        final=record['final_correspondence']
        if final['present']:
            assert final['candidate_id']==record['model_selected_id']
            assert 'coarse_selection_ancestor' in final['coordinate_lineage']
            np.testing.assert_array_equal(final['actual_query_center_xy'],details['query_centers'][meta['source_ids'][0].index(record['source_id'])])
    EVIDENCE[tag+'_full_adapter_regression']=dict(previous_extraction_packet_exact=True,
        optional_predict_sink_packet_RNG_state_exact=True,synthetic_forward_boundary_injected=True,
        real_image_adapter_executed=False)
    if tag=='B0':
        CHECKPOINT_EXAMPLES[tag]=dict(trace=sink[0],offline_correctness=None)


def test_final_candidate_identity_actual_endpoint_and_common_filter_inlier_trace(monkeypatch):
    _,x,gt,correct,m,meta=circuit('affine_higher_order_support',monkeypatch);out=m(**x)
    from sdgm.module_method_adapter import predicted_endpoint_export
    source=x['source_xy'][0].numpy();truth=source+gt[0,:,2].numpy()
    # Synthetic localization displaces the chosen raw center by .25 pixels;
    # these actual endpoints, NOT an affine-generated substitute, are exported.
    target=truth+np.array([.25,0.]);valid=np.ones(16,bool);valid[0]=False
    packet=predicted_endpoint_export('B2',out,x,x,None,0,meta['source_ids'][0],meta['candidate_ids'][0],
        localized=dict(refined=target,probability=np.ones(16)*.9,valid=valid),native_accepted=np.ones(16,bool))
    calls=[]
    import cv2
    original=cv2.estimateAffine2D
    def fit(*a,**kw):calls.append(kw);return original(*a,**kw)
    monkeypatch.setattr(cv2,'estimateAffine2D',fit)
    mask=np.ones((256,256),bool);estimate=estimate_common(packet,mask,mask)
    trace=trace_for('B2',out,x,meta,packet=packet,common_estimate=estimate)
    assert estimate['success'] and len(calls)==1
    for s,r in enumerate(trace['records']):
        f=r['final_correspondence']
        assert f['candidate_id']==meta['candidate_ids'][0][s][int(correct[s])]
        np.testing.assert_array_equal(f['target_xy'],target[s])
        assert f['common_filter_kept']==(s!=0) and f['common_ransac_inlier']==(s!=0)
    diag=checkpoint_correctness(trace,gt[0].numpy(),registration_result=evaluate_pair('p','g',estimate,gt[0].numpy(),mask,mask))
    assert diag['final_endpoint_observed_sources']==16
    assert diag['counts']['recovered_identity_reaches_final']==15
    assert diag['registration_success_SR5']
    CHECKPOINT_EXAMPLES['B2']=dict(trace=trace,offline_correctness=diag)
    EVIDENCE['terminal_identity']=dict(original_candidate_identity_retained=True,
        actual_localized_endpoint_distinguished_from_raw=True,common_filter_and_inlier_indices_retained=True,
        common_backend_calls=1)


@pytest.mark.parametrize('all_failed',[False,True])
def test_B3_trace_review_failure_reasons_active_coordinates_and_off_on(monkeypatch,all_failed):
    from test_b3_active_eligibility import make_case
    mask=torch.ones(1,16,4,dtype=torch.bool);mask[:,:,0]=False
    if all_failed:mask.zero_()
    _,x,gt,_,_,m,args,kwargs=make_case(monkeypatch,active=mask)
    out,active,local=mechanism_forward(m,x,**kwargs)
    meta=dict(sample_ids=['synthetic_failure'],source_ids=[list(range(16))],
              candidate_ids=[torch.arange(64).reshape(16,4).tolist()])
    state=object_digest(dict(output=out,active=active,locator=args['refiner'].state_dict(),rng=torch.get_rng_state()))
    detail={}
    packet=extract_for_common_fit('B3',out,x,active,local,0,meta['source_ids'][0],meta['candidate_ids'][0],
        args['refiner'],args['maps'],args['source_support'],args['target_support'],args['foundation'],checkpoint_details=detail)
    trace=trace_for('B3',out,x,meta,active,local,packet=packet,postselection=detail)
    for r in trace['records']:
        assert not r['candidates'][0]['active_valid']
        assert 'locator_valid' in r['candidates'][0]['review_failure_reasons']
        assert r['candidates'][0]['raw_xy']==r['candidates'][0]['active_xy']
        if all_failed:
            assert 'no_active_candidates' in r['final_correspondence']['failure_reasons']
            assert not r['final_correspondence']['present']
    a=checkpoint_correctness(trace,gt[0].numpy());other=gt[0].numpy().copy();other[:,2]+=100
    assert a!=checkpoint_correctness(trace,other)
    assert state==object_digest(dict(output=out,active=active,locator=args['refiner'].state_dict(),rng=torch.get_rng_state()))
    EVIDENCE['B3_failed_review_'+str(all_failed)]=dict(trace_reasons_and_fallback_consistent=True,
        observer_GT_RNG_state_isolated=True,all_active_invalid=all_failed)


def test_B2_masked_nonfinite_candidates_do_not_change_scores_or_geometry(monkeypatch):
    _,x,_,_,m,_=circuit('affine_higher_order_support',monkeypatch)
    x['candidate_valid'][:,:,3]=False;poisoned=copy.deepcopy(x)
    for name in ['candidate_xy','candidate_logits','candidate_features']:poisoned[name][:,:,3]=float('nan')
    a,b=m(**x),m(**poisoned)
    for name in ['initial_logits','final_logits','affine_soft','affine_hard']:
        torch.testing.assert_close(a[name],b[name],atol=0,rtol=0)
