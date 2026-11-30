import copy
import inspect
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sdgm.candidate_relation_disambiguation import CandidateRelationDisambiguation, nonlearning_disambiguation, source_knn
from sdgm.candidate_relation_loss import relation_loss

CFG=json.loads((Path(__file__).parents[1]/'configs/candidate_relation_disambiguation.json').read_text())


def fixture(batch=1,n=12,seed=33):
    generator=torch.Generator().manual_seed(seed)
    y,x=torch.meshgrid(torch.tensor([30.,90.,150.]),torch.tensor([25.,75.,125.,175.]),indexing='ij')
    source=torch.stack([x,y],-1).reshape(-1,2)[:n][None].expand(batch,-1,-1).clone()
    candidates=source[:,:,None].expand(-1,-1,4,-1).clone()
    candidates[:,:,1,0]+=32
    candidates[:,:,2,1]+=25
    candidates[:,:,3]+=torch.tensor([12.,17.])
    x=dict(source_xy=source,candidate_xy=candidates,candidate_logits=torch.randn(batch,n,4,generator=generator),
        source_features=torch.randn(batch,n,128,generator=generator),candidate_features=torch.randn(batch,n,4,128,generator=generator),
        source_valid=torch.ones(batch,n,dtype=torch.bool),candidate_valid=torch.ones(batch,n,4,dtype=torch.bool),
        source_image_hw=(256,256),target_image_hw=(256,256),sample_ids=['x'+str(i) for i in range(batch)],sampling_context={'phase':'synthetic'})
    matrix=torch.zeros(batch,4,2,3);matrix[:,:,0,0]=1;matrix[:,:,1,1]=1;matrix[:,1,0,2]=32
    hv=torch.tensor([[True,True,False,False]]).expand(batch,-1).clone()
    replay=dict(affine=matrix,valid=hv)
    return x,replay


def model(config=None):
    torch.manual_seed(21)
    return CandidateRelationDisambiguation(copy.deepcopy(config or CFG))


def loss_for(out,x,gt=None,supervised=None):
    b,n=x['source_valid'].shape
    return relation_loss(out,x,torch.eye(3)[None].repeat(b,1,1) if gt is None else gt,
        torch.ones(b,n,dtype=torch.bool) if supervised is None else supervised,
        torch.tensor([[[0.,0.],[255.,0.],[0.,255.],[255.,255.],[127.,127.]]]).expand(b,-1,-1),
        torch.ones(b,5,dtype=torch.bool),CFG['loss'])


@pytest.mark.parametrize('n',[0,1,2,12])
def test_shapes_empty_inputs_and_no_nan_loss(n):
    x,_=fixture(n=n);m=model();out=m(**x)
    assert out['relation_features'].shape==(1,n,4,128)
    assert out['conditional_logits'].shape==(1,n,4,5)
    assert out['hypothesis_affine'].shape==(1,4,2,3)
    assert torch.isfinite(out['relation_features']).all()
    loss,status=loss_for(out,x);assert torch.isfinite(loss);loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    if n<3:assert not out['hypothesis_valid'].any()


def test_empty_batch_supported():
    x,_=fixture(batch=0)
    out=model()(**x)
    assert out['selected_hypothesis'].shape==(0,) and out['conditional_logits'].shape==(0,12,4,5)
    loss,status=loss_for(out,x);assert status['skip_update'] and loss.item()==0
    loss.backward()


@pytest.mark.parametrize('all_invalid',[False,True])
def test_irregular_masks_and_arbitrary_invalid_placeholders_do_not_change_valid_outputs(all_invalid):
    x,_=fixture();x['source_valid'][:,3]=False;x['candidate_valid'][:,[0,5],:2]=False
    if all_invalid:x['candidate_valid'].zero_()
    a=model();first=a(**x)
    z=copy.deepcopy(x);invalid=~(z['candidate_valid']&z['source_valid'][...,None])
    z['candidate_xy'][invalid]=float('nan');z['candidate_logits'][invalid]=float('nan');z['candidate_features'][invalid]=float('nan')
    z['source_xy'][~z['source_valid']]=float('nan');z['source_features'][~z['source_valid']]=float('nan')
    second=a(**z)
    for k in ['relation_features','initial_logits','conditional_logits','hypothesis_affine','hypothesis_valid','selected_valid']:
        torch.testing.assert_close(first[k],second[k],atol=0,rtol=0)
    assert not second['selected_valid'][:,3].any()
    assert torch.isneginf(second['initial_logits'][...,:4][invalid]).all()
    assert torch.isfinite(second['initial_logits'][...,-1]).all()
    loss,status=loss_for(second,z);assert torch.isfinite(loss);loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in a.parameters())


def test_no_neighbors_does_not_change_source_eligibility_or_read_other_points():
    c=copy.deepcopy(CFG);c['module']['neighbor_graph']=False
    m=model(c);x,replay=fixture();a=m(**x,hypothesis_replay=replay)
    z=copy.deepcopy(x);z['candidate_features'][:,1:]+=100
    b=m(**z,hypothesis_replay=replay)
    torch.testing.assert_close(a['relation_features'][:,0],b['relation_features'][:,0],atol=0,rtol=0)
    assert a['diagnostics']['neighbor_indices'].shape[-1]==0
    torch.testing.assert_close(a['diagnostics']['source_valid'],x['source_valid'])


def test_candidate_equivariance_hypothesis_invariance_fixed_physical_pool():
    x,replay=fixture();m=model();a=m(**x,hypothesis_replay=replay)
    p=torch.tensor([2,0,3,1]);z=copy.deepcopy(x)
    for name in ['candidate_xy','candidate_logits','candidate_features','candidate_valid']:z[name]=z[name][:,:,p]
    b=m(**z,hypothesis_replay=replay)
    torch.testing.assert_close(a['relation_features'][:,:,p],b['relation_features'],atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(a['initial_logits'][:,:,:4][:,:,p],b['initial_logits'][:,:,:4],atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(a['initial_logits'][...,-1],b['initial_logits'][...,-1],atol=2e-6,rtol=2e-6)
    torch.testing.assert_close(a['conditional_logits'][...,:4][...,p],b['conditional_logits'][...,:4],atol=2e-6,rtol=2e-6)
    for name in ['hypothesis_rank_logits','hypothesis_quality_logits']:
        torch.testing.assert_close(a[name],b[name],atol=2e-6,rtol=2e-6)


def test_hypothesis_permutation_equivariance():
    x,replay=fixture();m=model();a=m(**x,hypothesis_replay=replay);p=torch.tensor([1,3,0,2])
    b=m(**x,hypothesis_replay={k:v[:,p] for k,v in replay.items()})
    torch.testing.assert_close(a['conditional_logits'][:,:,p],b['conditional_logits'],atol=0,rtol=0)
    for name in ['hypothesis_rank_logits','hypothesis_quality_logits']:
        torch.testing.assert_close(a[name][:,p],b[name],atol=0,rtol=0)


def test_batch_isolation_and_state_reload_context_replay():
    x,replay=fixture(batch=2);m=model();a=m(**x,hypothesis_replay=replay)
    for i in [1,0]:
        one={k:(v[i:i+1] if isinstance(v,torch.Tensor) else [v[i]] if k=='sample_ids' else v) for k,v in x.items()}
        b=m(**one,hypothesis_replay={k:v[i:i+1] for k,v in replay.items()})
        for name in ['initial_logits','conditional_logits','hypothesis_rank_logits','hypothesis_quality_logits']:
            torch.testing.assert_close(a[name][i:i+1],b[name],atol=2e-6,rtol=2e-6)
    f=io.BytesIO();torch.save(dict(module=m.state_dict(),sampling_context=x['sampling_context']),f);f.seek(0)
    loaded=torch.load(f,weights_only=False);new=model();new.load_state_dict(loaded['module'])
    x['sampling_context']=loaded['sampling_context'];b=new(**x,hypothesis_replay=replay)
    torch.testing.assert_close(a['initial_logits'],b['initial_logits'],atol=0,rtol=0)


def test_shared_heads_no_gt_inference_and_frozen_inputs_have_no_gradients():
    x,replay=fixture();m=model()
    for k in ['source_xy','candidate_xy','candidate_logits','source_features','candidate_features']:x[k].requires_grad_(True)
    clones={k:v.detach().clone() for k,v in x.items() if isinstance(v,torch.Tensor)}
    out=m(**x,hypothesis_replay=replay);loss,status=loss_for(out,x);loss.backward()
    for name in ['source_projection','target_projection','node_encoder','graph','initial_candidate','initial_null','condition_encoder','condition_candidate','condition_null','hypothesis_encoder','hypothesis_rank','hypothesis_quality']:
        grads=[p.grad for p in getattr(m,name).parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads),name
        assert sum(float(g.abs().sum()) for g in grads)>0,name
    for k in ['source_xy','candidate_xy','candidate_logits','source_features','candidate_features']:assert x[k].grad is None
    for k,v in clones.items():torch.testing.assert_close(x[k].detach(),v,atol=0,rtol=0)
    assert not out['hypothesis_affine'].requires_grad
    names=inspect.signature(m.forward).parameters
    assert not {'gt','gt_affine','matrix','teacher','candidate_origin','region_analysis'}&set(names)
    assert not any(isinstance(layer,torch.nn.modules.batchnorm._BatchNorm) for layer in m.modules())


def test_multi_positive_set_null_targets_and_invalid_gt_queries():
    x,replay=fixture();x['candidate_xy'][:,:,2]=x['source_xy']+torch.tensor([3.,0.])
    x['candidate_xy'][:,0]+=torch.tensor([40.,40.])
    m=model();out=m(**x)  # no replay after modifying support
    supervised=torch.ones(1,12,dtype=torch.bool);supervised[:,1]=False
    loss,status=loss_for(out,x,supervised=supervised)
    assert status['positive'][0,2].tolist()==[True,False,True,False]
    assert status['null_target'][0,0] and not status['null_target'][0,2]
    logp=torch.log_softmax(out['initial_logits'],dim=-1)
    expected=[]
    for i in range(12):
        if i==1:continue
        pos=status['positive'][0,i]
        expected.append(-torch.logsumexp(logp[0,i,:4][pos],0) if pos.any() else -logp[0,i,4])
    torch.testing.assert_close(status['initial'],torch.stack(expected).mean())
    # Correct candidate set is unchanged for the incompatible +32px affine.
    assert status['positive'][0,3,0]
    loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())


def test_no_hypothesis_initial_loss_still_trains_and_no_supervision_safe_zero():
    x,_=fixture();x['candidate_valid'][:,:,1:]=False;x['source_valid'][:,2:]=False
    m=model();out=m(**x);loss,status=loss_for(out,x)
    assert not out['hypothesis_valid'].any() and status['conditional'].item()==0
    assert not status['skip_update'];loss.backward();assert m.initial_candidate.weight.grad.abs().sum()>0
    m.zero_grad(set_to_none=True);out=m(**x)
    loss,status=relation_loss(out,x,torch.eye(3)[None],torch.zeros(1,12,dtype=torch.bool),x['source_xy'],torch.zeros(1,12,dtype=torch.bool),CFG['loss'])
    assert status['skip_update'] and loss.item()==0;loss.backward()
    assert all(p.grad is None or p.grad.count_nonzero()==0 for p in m.parameters())


def test_all_bad_hypotheses_quality_targets_negative_and_one_hypothesis_skips_rank():
    x,replay=fixture();m=model();out=m(**x,hypothesis_replay=replay)
    gt=torch.tensor([[[1.,0.,60.],[0.,1.,0.]]])
    _,status=loss_for(out,x,gt=gt)
    assert not status['hypothesis_quality_target'][out['hypothesis_valid']].any()
    replay['valid'][:,1]=False;one=m(**x,hypothesis_replay=replay);_,status=loss_for(one,x)
    assert status['rank_samples']==0 and status['quality_samples']==1
    assert status['rank'].item()==0 and status['quality'].requires_grad


def test_all_quality_bad_pair_rejects_not_identity_success():
    x,replay=fixture();m=model()
    with torch.no_grad():m.hypothesis_quality.weight.zero_();m.hypothesis_quality.bias.fill_(-20)
    out=m(**x,hypothesis_replay=replay)
    assert out['hypothesis_valid'].any() and (out['selected_hypothesis']==-1).all()
    assert not out['selected_valid'].any() and (out['selected_candidate']==-1).all()
    assert out['rejection_reason']==['all_hypotheses_failed_quality']


def test_single_global_hypothesis_selection_and_native_masks_authoritative():
    x,replay=fixture();m=model()
    with torch.no_grad():m.hypothesis_quality.weight.zero_();m.hypothesis_quality.bias.fill_(20)
    out=m(**x,hypothesis_replay=replay)
    h=int(out['selected_hypothesis'][0]);assert h in [0,1]
    slot=out['conditional_logits'][0,:,h].argmax(-1)
    expected=torch.where(slot<4,slot,-torch.ones_like(slot))
    torch.testing.assert_close(out['selected_candidate'][0],expected)


def test_nonlearning_uses_same_fixed_pool_and_no_network():
    x,replay=fixture();out=nonlearning_disambiguation(x,CFG,replay)
    torch.testing.assert_close(out['hypothesis_affine'][out['hypothesis_valid']],replay['affine'][replay['valid']])
    assert (out['selected_candidate']<4).all() and out['hypothesis_pool']['diagnostics'][0]['attempts']==0


def test_resource_limits_and_sparse_source_knn():
    x,_=fixture();idx,valid=source_knn(x['source_xy'],x['source_valid'],8,3)
    assert idx.shape==(1,12,8) and not (idx==torch.arange(12)[None,:,None]).any()
    c=copy.deepcopy(CFG);c['module']['max_sources']=3
    with pytest.raises(ValueError,match='resource'):model(c)(**x)
    c=copy.deepcopy(CFG);c['module']['geometry_conditioning']=False
    out=model(c)(**x)
    for h in torch.nonzero(out['hypothesis_valid'][0]).flatten():
        torch.testing.assert_close(out['conditional_logits'][0,:,h],out['initial_logits'][0],atol=0,rtol=0)


def test_full_sampler_model_single_vs_batch_order_without_fixed_pool():
    x,_=fixture(batch=2);m=model();a=m(**x)
    perm=torch.tensor([1,0]);z={k:(v[perm] if isinstance(v,torch.Tensor) else list(reversed(v)) if k=='sample_ids' else v) for k,v in x.items()}
    b=m(**z)
    for name in ['hypothesis_affine','hypothesis_valid']:
        torch.testing.assert_close(a[name][:,],b[name][perm],atol=0,rtol=0)
    for name in ['sampled_source_indices','sampled_candidate_indices']:
        torch.testing.assert_close(a['hypothesis_pool'][name],b['hypothesis_pool'][name][perm],atol=0,rtol=0)
    one={k:(v[:1] if isinstance(v,torch.Tensor) else v[:1] if k=='sample_ids' else v) for k,v in x.items()}
    c=m(**one)
    for name in ['hypothesis_affine','hypothesis_valid']:
        torch.testing.assert_close(a[name][:1],c[name],atol=0,rtol=0)


def test_losses_reduce_queries_then_hypotheses_then_samples_independently():
    x,replay=fixture(batch=2);replay['valid'][1,1]=False;m=model();o=m(**x,hypothesis_replay=replay)
    supervised=torch.ones(2,12,dtype=torch.bool);supervised[1,3:]=False
    _,d=loss_for(o,x,supervised=supervised)
    initial=[];conditioned=[]
    for b in range(2):
        active=supervised[b]
        positive=d['positive'][b]
        initial_terms=[]
        for i in torch.nonzero(active).flatten():
            p=torch.softmax(o['initial_logits'][b,i],-1)
            initial_terms.append(-torch.log(p[:4][positive[i]].sum() if positive[i].any() else p[4]))
        initial.append(torch.stack(initial_terms).mean())
        hypotheses=[]
        for h in torch.nonzero(o['hypothesis_valid'][b]).flatten():
            terms=[]
            for i in torch.nonzero(active).flatten():
                p=torch.softmax(o['conditional_logits'][b,i,h],-1)
                terms.append(-torch.log(p[:4][positive[i]].sum() if positive[i].any() else p[4]))
            hypotheses.append(torch.stack(terms).mean())
        conditioned.append(torch.stack(hypotheses).mean())
    torch.testing.assert_close(d['initial'],torch.stack(initial).mean())
    torch.testing.assert_close(d['conditional'],torch.stack(conditioned).mean())


def test_geometric_control_rmse_uses_task_domain_not_minimal_samples():
    x,replay=fixture();m=model();o=m(**x,hypothesis_replay=replay)
    _,d=loss_for(o,x)
    torch.testing.assert_close(d['hypothesis_rmse_px'][0,:2],torch.tensor([0.,32.]))
    # All GT-outside queries are ignored, never turned into null labels.
    gt=torch.tensor([[[1.,0.,500.],[0.,1.,500.]]])
    loss,status=loss_for(o,x,gt=gt)
    assert status['supervised_queries']==0 and status['skip_update'] and loss.item()==0


def test_condition_loss_reaches_initial_logits_and_graph_but_rank_cannot_train_sampler():
    x,replay=fixture();m=model();o=m(**x,hypothesis_replay=replay)
    o['initial_logits'].retain_grad();o['relation_features'].retain_grad()
    _,detail=loss_for(o,x)
    detail['conditional'].backward(retain_graph=True)
    assert o['relation_features'].grad is not None and o['relation_features'].grad.abs().sum()>0
    # The initial logit tensors enter conditioned heads through their graph;
    # initial_candidate weights must receive conditional-only gradients.
    assert m.initial_candidate.weight.grad.abs().sum()>0
    assert o['hypothesis_affine'].grad_fn is None
    assert o['hypothesis_pool']['sampled_source_indices'].grad_fn is None
