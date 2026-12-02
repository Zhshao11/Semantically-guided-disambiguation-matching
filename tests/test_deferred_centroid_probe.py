import numpy as np
import torch

from sdgm.support_centroid_probe import response_statistics, probe_coordinates, outside_support_hull, Cached128Readout
from sdgm.deferred_pipeline import run_prepared
from deferred_test_helpers import analytic_prepared, NUMERICS, FOUNDATION, CONFIG


def offsets():
    y,x=np.meshgrid(np.arange(-4,5)*4.,np.arange(-4,5)*4.,indexing='ij')
    return np.stack([x,y],-1).reshape(81,2).astype(np.float32)


def test_uniform_support_component_and_actual_logit_span():
    off=offsets();valid=np.stack([np.ones(81,bool),off[:,0]>=0,np.zeros(81,bool)])
    p=np.divide(valid,valid.sum(-1,keepdims=True),out=np.zeros((3,81)),where=valid.sum(-1,keepdims=True)>0).astype(np.float32)
    delta=(p[...,None]*off).sum(-2).astype(np.float32)
    score=np.tile(np.linspace(-1,1,81,dtype=np.float32),(3,1));score[1,~valid[1]]=999.
    st=response_statistics(score,p,valid,off,.2,delta)
    np.testing.assert_allclose(st['centroid_delta64'][:2],[[0,0],[8,0]])
    np.testing.assert_allclose(st['corrected_delta32'][:2],0,atol=1e-5)
    np.testing.assert_allclose(st['total_variation_uniform'][:2],0,atol=1e-7)
    np.testing.assert_allclose(st['decomposition_error_px'][:2],0,atol=1e-12)
    assert not st['response_available'][2] and np.isnan(st['raw_correlation_span'][2])
    expected=np.ptp((score[1]/np.float32(.2))[valid[1]].astype(float))
    assert st['actual_logit_span'][1]==expected


def test_correct_peak_can_be_harmed_and_probe_can_leave_support_hull():
    off=offsets();valid=(off[:,0]>=0)[None]
    p=np.zeros((1,81),np.float32);p[0,np.flatnonzero((off==[0,0]).all(-1))[0]]=1.
    st=response_statistics(np.zeros_like(p),p,valid,off,.1,np.zeros((1,2),np.float32))
    np.testing.assert_array_equal(st['corrected_delta32'],[[-8,0]])
    assert outside_support_hull(st['corrected_delta32'],valid,off).all()
    np.testing.assert_allclose(st['kl_probability_uniform'],np.log(valid.sum(-1)))
    assert st['total_variation_uniform'][0]>.97


def test_complete_and_validity_are_bitwise_unchanged_without_clipping():
    off=offsets();valid=np.ones((1,4,81),bool);valid[0,0]&=off[:,0]>=0
    p=(valid/valid.sum(-1,keepdims=True)).astype(np.float32)
    delta=(p[...,None]*off).sum(-2).astype(np.float32)
    coarse=np.array([[[3.,8.],[20.,30.],[40.,50.],[0.,0.]]],np.float32)
    geo=np.array([[True,True,True,False]])
    mask=np.array([[True,True,False,False]])
    cache=dict(candidate_valid=geo,source_valid=np.array([True]),normal_valid128=mask,
        fallback_valid128=mask.copy(),incomplete128=valid.sum(-1)<81,
        response128_valid_sample_count=valid.sum(-1),normal_xy128=coarse+delta,
        normal_delta128=delta,candidate_xy_coarse=coarse)
    st=response_statistics(np.zeros_like(p),p,valid,off,.1,delta)
    out=probe_coordinates(cache,st)
    np.testing.assert_array_equal(out['corrected_xy128'][0,1:],cache['normal_xy128'][0,1:])
    np.testing.assert_array_equal(out['corrected_valid128'],mask)
    np.testing.assert_allclose(out['corrected_xy128'][0,0],coarse[0,0],atol=1e-5)


def test_cached_adapter_runs_same_backend_without_reading_any_features():
    prepared,h=analytic_prepared(n=4)
    bank=prepared.bank
    off=offsets();coarse=bank.candidate_xy_coarse[0].numpy()
    mask=bank.effective_valid[0].numpy();shape=mask.shape
    cache=dict(source_xy=bank.source_xy[0].numpy(),source_valid=bank.source_valid[0].numpy(),
        candidate_xy_coarse=coarse,candidate_valid=mask,normal_valid128=mask,
        normal_xy128=coarse,normal_delta128=np.zeros_like(coarse),
        fallback_xy128=coarse,fallback_applied_delta128=np.zeros_like(coarse),
        normal_score128=np.zeros((*shape,81),np.float32),normal_probability128=np.full((*shape,81),1/81,np.float32),
        normal_sample_valid128=np.ones((*shape,81),bool),offset_xy=off,temperature=np.array(.1))
    coords=dict(corrected_xy128=coarse.copy(),corrected_applied_delta128=np.zeros_like(coarse))
    from dataclasses import replace
    prepared=replace(prepared,stage_features={s:{side:{'geometry':None} for side in ['optical','sar']} for s in ['128','256']})
    results=[]
    for kind in ['original','zero','decentered']:
        adapter=Cached128Readout(cache,coords,CONFIG,kind)
        r=run_prepared(prepared,adapter,'multi_late_shared',CONFIG,NUMERICS,FOUNDATION['geometry'],pool=h)
        assert r['candidate_bank'] is bank and r['hypothesis_bank'] is h
        assert r['refinement_candidates128']==r['refinement_candidates256']==0
        results.append(r)
    for r in results[1:]:
        assert torch.equal(r['final_affine'],results[0]['final_affine'])
        assert torch.equal(r['fit_eligible'],results[0]['fit_eligible'])
