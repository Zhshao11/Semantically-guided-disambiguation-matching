"""Formal authorization and fairness validation; no forward or optimizer updates."""
import copy
import json
from pathlib import Path

import pytest

from sdgm.cardinality_formal_audit import validate_formal


def configs():
    read=lambda name:json.loads(Path('configs',name).read_text())
    return read('cardinality_4x1_formal_20261204.json'),read('cardinality_4x1_20261203.json'),read('cardinality_1x1_20261203.json')


def test_only_authorization_output_and_status_metadata_can_change():
    cfg,prepared,single=configs();assert validate_formal(cfg,prepared,single)==prepared


@pytest.mark.parametrize('key',['training_authorized','development_evaluation_authorized'])
def test_deny_missing_authorization(key):
    c,p,s=configs();c[key]=False
    with pytest.raises(PermissionError):validate_formal(c,p,s)


@pytest.mark.parametrize('key,value',[('max_loops',7501),('target_actual_updates',5100),('sampler_seed',123),('gradient_accumulation',2)])
def test_reject_training_protocol_drift(key,value):
    c,p,s=configs();c['training'][key]=value
    with pytest.raises(ValueError):validate_formal(c,p,s)


def test_reject_criterion_or_preference_drift():
    c,p,s=configs();c['evaluation']['success_rmse_px']=3.1
    with pytest.raises(ValueError):validate_formal(c,p,s)
    c,p,s=configs();c['ablation']['retained_preference']=[.1,.6,.3]
    with pytest.raises(ValueError):validate_formal(c,p,s)
