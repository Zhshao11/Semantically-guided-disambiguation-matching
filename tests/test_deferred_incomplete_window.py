import copy
import numpy as np
import torch

from sdgm.incomplete_window_diagnostic import freeze_incomplete, response_probes, cached_readout, IncompleteWindowIntervention
from sdgm.deferred_pipeline import run_prepared
from deferred_test_helpers import analytic_prepared, locator, NUMERICS, FOUNDATION


def test_incomplete_intervention_uses_no_gt_and_preserves_complete_and_original_valid():
    xy = torch.tensor([[[[5., 6.], [30., 40.], [50., 60.], [0., 0.]]]])
    valid = torch.tensor([[[True, True, True, False]]])
    sample = torch.ones(1, 1, 4, 81, dtype=torch.bool)
    sample[..., 0, 0] = False
    sample[..., 2:, :] = False
    normal = dict(refined_xy=xy + 2, delta_xy=torch.full_like(xy, 2),
        refined_valid=torch.tensor([[[True, True, False, False]]]), local_score=torch.ones(1, 1, 4),
        diagnostics=dict(sample_valid=sample, input_valid=valid, clean_cost=torch.randn(1,1,4,81)))
    before = copy.deepcopy(normal)
    out = freeze_incomplete(normal, xy, valid)
    assert torch.equal(out['refined_xy'][..., 0, :], xy[..., 0, :])
    assert torch.equal(out['refined_xy'][..., 1, :], normal['refined_xy'][..., 1, :])
    assert out['refined_valid'].tolist() == [[[True, True, True, False]]]
    assert out['delta_xy'][..., [0,2], :].eq(0).all()
    assert torch.equal(normal['refined_xy'], before['refined_xy'])
    assert out['diagnostics']['sample_valid'] is normal['diagnostics']['sample_valid']
    assert out['diagnostics']['clean_cost'] is normal['diagnostics']['clean_cost']
    normal['refined_valid'][..., 1] = False
    out = freeze_incomplete(normal, xy, valid)
    assert not out['refined_valid'][..., 1].any()  # Never restore complete-slot support.


def test_mirror_occlusion_flat_centroid_and_same_cached_logits():
    yy, xx = np.meshgrid(np.arange(-4,5)*4., np.arange(-4,5)*4., indexing='ij')
    offset = np.stack([xx, yy], -1).reshape(81,2)
    score = np.zeros((2,81)); valid = np.ones_like(score, dtype=bool)
    valid[1] = offset[:,0] >= 0
    p = response_probes(score, valid, offset, .1)
    np.testing.assert_allclose(p['flat_centroid_delta'], [[0,0],[8,0]], atol=1e-14)
    np.testing.assert_allclose(p['left_delta'][0], [-8,0], atol=1e-14)
    np.testing.assert_allclose(p['right_delta'][0], [8,0], atol=1e-14)
    assert p['complete_window'].tolist() == [True,False]
    valid[:] = False
    p = response_probes(score, valid, offset, .1)
    assert not p['available'].any() and not p['actual_readout_delta'].any()


def test_cached_readout_preserves_logits_masks_and_uses_actual_temperature():
    offset = np.array([[-4.,0.],[0.,0.],[4.,0.]])
    score = np.array([[1.,2.,9999.],[0.,1.,2.]])
    valid = np.array([[True,True,False],[True,True,True]])
    before = score.copy(); support = valid.copy()
    actual, ok = cached_readout(score, valid, offset, .5)
    expected = (-4*np.exp(2))/(np.exp(2)+np.exp(4))
    np.testing.assert_allclose(actual[0], [expected,0.])
    score[0,2] = -9999.
    np.testing.assert_array_equal(cached_readout(score,valid,offset,.5)[0],actual)
    score[:] = before
    p = response_probes(score,valid,offset,.5)
    assert p['left_delta'][1,0] < actual[1,0] < p['right_delta'][1,0]
    np.testing.assert_array_equal(score,before)
    np.testing.assert_array_equal(valid,support)
    assert ok.all()


def test_fallback_never_calls256_and_keeps_pool_and_candidate_identity():
    p,h = analytic_prepared()
    model,cfg = locator()
    original = model.refine_stage
    def guarded(*args, **kwargs):
        assert kwargs['stage'] == '128'
        result = original(*args, **kwargs)
        # Review test helper uses the legacy base class; the actual U adapter
        # already exposes input_valid in its normal128 diagnostics.
        result['diagnostics']['input_valid'] = args[2]
        return result
    model.refine_stage = guarded
    wrapper = IncompleteWindowIntervention(model)
    r = run_prepared(p, wrapper, 'multi_late_shared', cfg, NUMERICS, FOUNDATION['geometry'], pool=h)
    assert r['candidate_bank'] is p.bank and r['hypothesis_bank'] is h
    assert r['refinement_candidates256'] == 0
    assert torch.equal(r['stage256']['refined_xy'], r['stage128']['refined_xy'])
    assert torch.equal(r['refined_valid'], r['stage128']['refined_valid'])
