import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sdgm.affine_hypothesis_pool import (
    AffineHypothesisPool, anchors, project, projection_distance, solve_three,
    stable_seed, support_statistics,
)

CFG = json.loads((Path(__file__).parents[1]/'configs/candidate_relation_disambiguation.json').read_text())['hypotheses']


def fixture(batch=1):
    y,x=np.meshgrid([30.,80.,130.,180.],[25.,75.,125.,175.],indexing='ij')
    source=np.stack([x,y],-1).reshape(-1,2)
    # Two coherent affines, with correct candidate slot varying by source.
    first=np.array([[1.01,.04,3.],[-.03,.98,5.]])
    second=first.copy();second[0,2]+=35
    rng=np.random.default_rng(42)
    target=rng.uniform(10,220,(16,4,2))
    for i in range(16):
        target[i,i%4]=project(first,source[i:i+1])[0]
        target[i,(i+1)%4]=project(second,source[i:i+1])[0]
    source=torch.tensor(source,dtype=torch.float32)[None].repeat(batch,1,1)
    target=torch.tensor(target,dtype=torch.float32)[None].repeat(batch,1,1,1)
    return dict(source_xy=source,candidate_xy=target,initial_logits=torch.zeros(batch,16,5),
                source_valid=torch.ones(batch,16,dtype=torch.bool),candidate_valid=torch.ones(batch,16,4,dtype=torch.bool),
                source_image_hw=(256,256),target_image_hw=(256,256),
                sample_ids=['sample'+str(i) for i in range(batch)],sampling_context={'phase':'test'}),first,second


@pytest.mark.parametrize('matrix',[
    [[1,0,13],[0,1,-7]], [[0,-1,240],[1,0,3]], [[1.4,0,5],[0,.7,8]],
    [[1,.3,7],[-.2,1,9]], [[.97,.22,4],[-.15,1.06,13]],
])
@pytest.mark.parametrize('source_hw,target_hw',[((256,256),(256,256)),((120,320),(640,200))])
def test_normalized_solve_independent_formulas_and_original_pixel_direction(matrix,source_hw,target_hw):
    p=np.array([[10.,12.],[80.,20.],[40.,75.]])
    a=np.array(matrix,dtype=float)
    q=p@a[:,:2].T+a[:,2]
    result,reason=solve_three(p,q,source_hw,target_hw,CFG)
    assert reason=='ok'
    np.testing.assert_allclose(result,a,atol=1e-11)
    probe=np.array([[31.2,45.6],[90.,5.]])
    np.testing.assert_allclose(project(result,probe),probe@a[:,:2].T+a[:,2],atol=1e-11)


@pytest.mark.parametrize('case',['source_collinear','target_collinear','duplicate_source','duplicate_target','near_singular','ill_conditioned','nonfinite'])
def test_degenerate_triples_rejected(case):
    p=np.array([[0.,0.],[80.,0.],[0.,80.]])
    q=p.copy()
    if case=='source_collinear':p[2]=[160,0]
    if case=='target_collinear':q[2]=[160,0]
    if case=='duplicate_source':p[2]=p[0]
    if case=='duplicate_target':q[2]=q[0]
    if case=='near_singular':q[:,1]*=1e-8
    if case=='ill_conditioned':p[2]=[1e-9,1e-8]
    if case=='nonfinite':q[0,0]=np.nan
    result,reason=solve_three(p,q,(256,256),(256,256),CFG)
    assert result is None and reason!='ok'


def test_support_unique_votes_coverage_and_capped_balance_match_independent_counts():
    source=np.array([[10.,10.],[20.,20.],[140.,10.],[140.,140.]])
    candidates=np.repeat(source[:,None],4,axis=1)
    sv=np.ones(4,bool);cv=np.ones((4,4),bool);identity=np.array([[1.,0,0],[0,1,0]])
    actual=support_statistics(identity,source,candidates,sv,cv,(256,256),(256,256),CFG)
    # Three available source and target bins: counts2,1,1, cap4.
    assert actual['count']==4 and actual['source_coverage']==actual['target_coverage']==1
    assert actual['balanced']==pytest.approx((.5+.25+.25)/3)
    assert actual['nearest_residual'].tolist()==[0]*4
    cv[:,1:]=False
    one=support_statistics(identity,source,candidates,sv,cv,(256,256),(256,256),CFG)
    np.testing.assert_array_equal(actual['stats'],one['stats'])
    moved=candidates.copy();moved[3]+=20
    changed=support_statistics(identity,source,moved,sv,np.ones_like(cv),(256,256),(256,256),CFG)
    expected=np.linalg.norm(moved-source[:,None],axis=-1).min(-1)
    np.testing.assert_allclose(changed['nearest_residual'],expected)
    assert changed['count']==3 and changed['source_coverage']==pytest.approx(2/3)


def test_dedup_distance_is_rms_fixed_original_source_anchors():
    a=np.array([[1.,.2,3.],[0,1,5.]])
    b=np.array([[.98,.1,6.],[.1,1.05,0.]])
    values=[]
    for y in [0,127.5,255]:
        for x in [0,127.5,255]:
            delta=a@np.array([x,y,1.])-b@np.array([x,y,1.]);values.append(float(delta@delta))
    assert projection_distance(a,b,(256,256))==pytest.approx(np.sqrt(np.mean(values)))


def test_pool_finds_mixed_slot_explanations_is_bounded_and_distinct():
    x,first,second=fixture();out=AffineHypothesisPool(CFG)(**x)
    valid=out['valid'][0];matrices=out['affine'][0,valid].numpy()
    assert 2<=len(matrices)<=4
    assert any(projection_distance(m,first,(256,256))<1e-3 for m in matrices)
    assert any(projection_distance(m,second,(256,256))<1e-3 for m in matrices)
    assert out['diagnostics'][0]['attempts']==256
    assert len({tuple(r) for r in out['sampled_source_indices'][0].tolist()})>1
    for i,a in enumerate(matrices):
        for b in matrices[i+1:]:assert projection_distance(a,b,(256,256))>=2
    assert not out['affine'].requires_grad and not out['sampled_candidate_indices'].requires_grad


def test_one_transform_deduplicated_without_filling_slots_and_bad_draws_consume_budget():
    x,first,_=fixture()
    prediction=project(first,x['source_xy'][0].numpy())
    x['candidate_xy']=torch.tensor(prediction,dtype=torch.float32)[None,:,None].expand(-1,-1,4,-1).clone()
    out=AffineHypothesisPool(CFG)(**x)
    assert out['valid'].sum()==1
    assert out['diagnostics'][0]['attempts']==256
    assert out['diagnostics'][0]['rejected'].get('source_near_collinear',0)>0
    assert (out['support_count'][out['valid']]==16).all()


@pytest.mark.parametrize('n',[0,1,2])
def test_small_inputs_empty_pool(n):
    x,_,_=fixture()
    for key in ['source_xy','candidate_xy','initial_logits','source_valid','candidate_valid']:x[key]=x[key][:,:n]
    out=AffineHypothesisPool(CFG)(**x)
    assert not out['valid'].any() and out['diagnostics'][0]['attempts']==0
    assert torch.isfinite(out['affine']).all()


def test_local_seed_and_batch_identity_invariance_and_serialized_context():
    x,_,_=fixture(batch=2)
    np.random.seed(123);before=copy.deepcopy(np.random.get_state());torch_before=torch.get_rng_state().clone()
    batch=AffineHypothesisPool(CFG)(**x)
    after=np.random.get_state();assert all(np.array_equal(a,b) for a,b in zip(before,after))
    assert torch.equal(torch_before,torch.get_rng_state())
    for i in [1,0]:
        one={k:(v[i:i+1] if isinstance(v,torch.Tensor) else [v[i]] if k=='sample_ids' else v) for k,v in x.items()}
        one['sampling_context']=json.loads(json.dumps(x['sampling_context']))
        out=AffineHypothesisPool(CFG)(**one)
        for key in ['affine','valid','sampled_source_indices','sampled_candidate_indices']:
            torch.testing.assert_close(batch[key][i:i+1],out[key],rtol=0,atol=0)
    assert stable_seed(1,'a',{'x':2,'y':3})==stable_seed(1,'a',{'y':3,'x':2})
    assert stable_seed(1,'a',0)!=stable_seed(1,'a',1)


def test_fixed_pool_replay_preserves_slot_order_and_recomputes_statistics():
    x,_,_=fixture();pool=AffineHypothesisPool(CFG);a=pool(**x)
    order=torch.tensor([2,0,3,1]);replay=dict(affine=a['affine'][:,order],valid=a['valid'][:,order])
    b=pool(**x,replay=replay)
    torch.testing.assert_close(b['affine'][b['valid']],replay['affine'][b['valid']],atol=0,rtol=0)
    torch.testing.assert_close(b['statistics'],a['statistics'][:,order],atol=0,rtol=0)
    assert b['diagnostics'][0]['attempts']==0
