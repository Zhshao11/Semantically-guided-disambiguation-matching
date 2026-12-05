import numpy as np
import pytest
from scripts.module_test_paired_bootstrap import compare,success_from_error


def test_strict5_and_failed_outputs():
    assert success_from_error(4.999999,True)
    assert not success_from_error(5.,True)
    assert not success_from_error(None,False)
    with pytest.raises(ValueError):success_from_error(None,True)


def test_unequal_group_sizes_match_literal_resampled_pairs():
    gi=np.array([0,1,1,1]);success=np.array([[1,0,0,0],[0,1,1,0]],bool)
    b=compare(success,gi,group_count=2,repeats=40)
    for i,draw in enumerate(b['draws']):
        rows=np.concatenate([np.flatnonzero(gi==g) for g in draw])
        assert b['denominators'][i]==len(rows)
        np.testing.assert_allclose(b['bootstrap_sr'][:,i],success[:,rows].mean(axis=1),rtol=0,atol=0)
    assert len(set(b['denominators'].tolist()))>1


def test_identical_methods_have_exact_zero_paired_difference_and_seed_replay():
    gi=np.repeat(np.arange(3),[2,3,4]);row=np.array([1,0,1,0,1,1,0,0,0],bool)
    a=compare(np.stack([row,row,row,row]),gi,group_count=3)
    b=compare(np.stack([row,row,row,row]),gi,group_count=3)
    np.testing.assert_array_equal(a['draws'],b['draws'])
    assert np.count_nonzero(a['bootstrap_delta'])==0 and np.count_nonzero(a['ci95'])==0
