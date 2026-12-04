"""Offline paired-summary protocol checks; no model, fitting or updates."""
import numpy as np
import pytest

from scripts.summarize_cardinality_4x1 import paired_summary
from scripts.summarize_four_branch_localization import paired_bootstrap
from scripts.audit_cardinality_4x1_formal import error_and_status,paired_errors


def pair(sid,group,success,error=None,valid=True):
    return dict(sample_id=sid,source_group_id=group,domain_fingerprint='domain-'+sid,
                coarse_success=success,final_success=success,coarse_valid=valid,final_valid=valid,
                coarse_error=error,final_error=error,coarse_transform=[[1.,0.,0.],[0.,1.,0.]],
                final_transform=[[1.,0.,0.],[0.,1.,0.]],valid_controls=10)


def test_paired_added_lost_counts_and_denominator_are_not_filtered_by_validity():
    old=[pair('a','g1',False,5),pair('b','g1',True,1),pair('c','g2',False,None,False),pair('d','g2',True,2)]
    new=[pair('a','g1',True,2),pair('b','g1',False,5),pair('c','g2',False,None,False),pair('d','g2',True,1)]
    s=paired_summary(old,new)['final']
    assert s['pairs']==4 and s['reference1x1_success']==s['new4x1_success']==2
    assert s['failure_to_success']==s['success_to_failure']==s['success_to_success']==s['failure_to_failure']==1
    assert s['net_success']==0 and s['paired_group_bootstrap']['families']==2
    e=error_and_status(new,'final')
    assert e['pairs']==4 and e['invalid']==1 and e['success_rate']==.5 and e['error_px']['overall_mean']=='+inf'
    assert paired_errors(old,new,'final')['both_valid_pairs']==3


def test_identity_and_domain_mismatch_are_blocking():
    old=[pair('a','g',True,1)];new=[pair('a','g',True,1)]
    new[0]['domain_fingerprint']='other'
    with pytest.raises(ValueError):paired_summary(old,new)


def test_group_bootstrap_preserves_all_rows_of_each_drawn_group_and_is_deterministic():
    old=np.zeros((5,1),bool);new=np.array([[1],[1],[0],[0],[0]],bool)
    groups=['small','small','large','large','large'];seed=51;replicates=2000
    result=paired_bootstrap(old,new,groups,seed,replicates)
    families=sorted(set(groups));draw=np.random.default_rng(seed).integers(0,2,size=(replicates,2))
    denominators=np.array([3,2]);delta=np.array([0,2])
    values=100*delta[draw].sum(1)/denominators[draw].sum(1)
    expected=np.percentile(values,[2.5,97.5])
    np.testing.assert_array_equal(result['interval95_pp'][0],expected)
    assert result==paired_bootstrap(old,new,groups,seed,replicates)
