"""New read-only summaries only; no repeat of accepted model tests or replay."""
import numpy as np

from scripts.summarize_four_branch_localization import paired_bootstrap,transitions,rmse


def test_paired_transitions_keep_invalid_failures_and_signed_net():
    old=np.array([True,True,False,False]);new=np.array([True,False,True,False])
    assert transitions(old,new)==dict(success_to_success=1,failure_to_success=1,success_to_failure=1,failure_to_failure=1,net_success=0)


def test_cluster_resampling_keeps_complete_families_and_same_draws_for_slots():
    old=np.zeros((8,2),bool);new=np.array([[1,1]]*4+[[0,0]]*4,bool)
    a=paired_bootstrap(old,new,['a']*4+['b']*4,4,2000)
    b=paired_bootstrap(old,new,['a']*4+['b']*4,4,2000)
    assert a==b and a['interval95_pp']==[[0.,100.],[0.,100.]] and a['families']==2


def test_projection_error_uses_same_fixed_domain_and_invalid_is_unavailable():
    m=np.tile(np.eye(3)[:2],(4,1,1));m[0,:,2]=[3,4];valid=np.array([1,0,1,1],bool)
    m[2,0,0]=np.nan;xy=np.array([[0.,0.],[255.,255.]])
    assert rmse(m,valid,xy,np.ones(2,bool),np.eye(3))==[5.,None,None,0.]
    assert rmse(m,valid,xy,np.zeros(2,bool),np.eye(3))==[None]*4
