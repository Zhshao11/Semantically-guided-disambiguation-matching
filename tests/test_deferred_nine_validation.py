import copy
import json
from pathlib import Path

import numpy as np
import pytest

from sdgm.locator_validation_metrics import (validate_split_isolation,candidate_comparison,
    fixed_route_stage,paired_family_difference,registration_rmse)


def record(sid,family,split):
    return dict(sample_id=sid,family_id=family,split=split,joint_pixel_sha256=sid,
        optical_path=sid+'/o',sar_path=sid+'/s')


@pytest.mark.parametrize('kind',['sample','family','joint_pixels','paths'])
def test_disjointness_rejects_each_underlying_overlap(kind):
    train=[record('t','tf','train')];val=[record('v','vf','val')]
    if kind=='sample':val[0]['sample_id']='t'
    if kind=='family':val[0]['family_id']='tf'
    if kind=='joint_pixels':val[0]['joint_pixel_sha256']='t'
    if kind=='paths':val[0]['optical_path']='t/o';val[0]['sar_path']='t/s'
    with pytest.raises(ValueError,match='overlap'):validate_split_isolation(train,val)


def test_fixed_universe_error_reporting_exposes_dropped_hard_candidate():
    old=np.array([1.,100.]);new=np.array([.5,0.])
    r=candidate_comparison(old,new,np.array([True,True]),np.array([True,False]),np.array([True,True]))
    assert r['universe']==2 and r['both_valid']==1 and r['old_only_valid']==1
    assert r['fixed_universe_coverage']['3.0']==dict(old_hits=1,new_hits=1,denominator=2)
    assert r['new_common_error']['mean']==.5
    x=fixed_route_stage(new,np.array([True,False]),np.array([True,True]))
    assert x['invalid_after']==1 and x['fixed_universe_coverage']['3.0']['denominator']==2


def test_paired_validity_transitions_and_tie_tolerance():
    a=np.array([1.,2.,0.,0.]);b=np.array([1.00001,0.,.4,0.])
    r=candidate_comparison(a,b,np.array([1,1,0,0],bool),np.array([1,0,1,0],bool),np.ones(4,bool))
    assert (r['both_valid'],r['old_only_valid'],r['new_only_valid'],r['both_invalid'])==(1,1,1,1)
    assert r['unchanged']==1 and r['improved']==r['worsened']==0


def test_family_bootstrap_keeps_failure_pairs_and_detects_wrong_pairing():
    old=[dict(sample_id=str(i),family_id=str(i//2),success_le3px=i<2) for i in range(4)]
    new=copy.deepcopy(old);new[2]['success_le3px']=True
    r=paired_family_difference(old,new,17,100)
    assert r['pairs']==4 and r['families']==2 and r['added_successes']==1 and r['lost_successes']==0
    assert r['difference_pp']==25. and r['old_success']==2 and r['new_success']==3
    with pytest.raises(ValueError,match='retain every'):paired_family_difference(old,new[:-1],17,100)
    new[0]['family_id']='wrong'
    with pytest.raises(ValueError,match='family'):paired_family_difference(old,new,17,100)


def test_invalid_identity_transform_is_not_pseudo_success_and_rmse_exact():
    identity=np.eye(3);estimate=np.array([[1.,0.,3.],[0.,1.,0.]])
    probes=np.array([[0.,0.],[20.,50.],[255.,255.]])
    assert registration_rmse(identity,False,identity,probes,np.ones(3,bool)) is None
    assert registration_rmse(estimate,True,identity,probes,np.ones(3,bool))==3.
    assert registration_rmse(identity,True,identity,probes,np.zeros(3,bool)) is None


def test_preregistered_nine_routes_fifteen_comparisons_no_training():
    p=Path(__file__).parents[1]/'configs/shared_locator_nine_validation.json';cfg=json.loads(p.read_text())
    assert cfg['evaluation_authorized'] and not cfg['training_authorized']
    assert len(cfg['states'])*len(cfg['modes'])==9
    assert len(cfg['primary_comparisons'])==15
    assert len({(r['new'],r['old']) for r in cfg['primary_comparisons']})==15
    assert cfg['success_rmse_px']==3. and cfg['expected_validation_pairs']==952
    assert cfg['quality_policy']=='diagnostic_only_neutral_fit_weight'
