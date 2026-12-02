import numpy as np
import pytest

from sdgm.support_centroid_probe import response_statistics, outside_support_hull
from scripts.summarize_support_centroid import dist


def test_per_slot_distribution_includes_tails_and_rejects_unmasked_nan():
    d=dist(np.arange(101))
    assert d['count']==101 and d['median']==50 and d['p95']==95 and d['p99']==99
    assert d['min']==0 and d['max']==100
    assert dist([])['median'] is None
    with pytest.raises(ValueError):dist([0,np.nan])


def test_same_response_inference_never_renormalizes_cached_probability():
    offset=np.zeros((81,2),np.float32);offset[0]=[-2,0];offset[1]=[2,0]
    mask=np.zeros((1,81),bool);mask[0,:2]=True
    p=np.zeros((1,81),np.float32);p[0,:2]=[.2,.7]
    delta=(p[...,None]*offset).sum(-2).astype(np.float32)
    s=np.zeros_like(p)
    r=response_statistics(s,p,mask,offset,.1,delta)
    np.testing.assert_array_equal(r['corrected_delta32'],delta)
    np.testing.assert_allclose(r['probability_mass'],.9,atol=1e-7)
    np.testing.assert_allclose(r['decomposition_error_px'],0,atol=1e-14)
    assert r['probability_mass_error'][0]<0
    assert np.all(p[0,:2]==[np.float32(.2),np.float32(.7)])


def test_hull_diagnostic_handles_segment_singleton_empty_and_does_not_clip():
    offset=np.array([[0.,0.],[2.,0.],[0.,2.]])
    mask=np.array([[1,1,0],[1,0,0],[0,0,0],[1,1,1]],bool)
    points=np.array([[1,1],[0,0],[0,0],[1,1]],float)
    before=points.copy()
    np.testing.assert_array_equal(outside_support_hull(points,mask,offset),[True,False,True,False])
    np.testing.assert_array_equal(points,before)
