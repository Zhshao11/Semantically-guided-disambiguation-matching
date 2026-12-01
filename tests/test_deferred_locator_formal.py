"""Formal protocol checks only; this test file never creates an optimizer."""
import copy
import json
from pathlib import Path

import pytest
import torch

from scripts.train_deferred_locator import configure_execution,validate_config,_rng_state,_restore_rng

ROOT=Path(__file__).parents[1]
CONFIG=json.loads((ROOT/'configs/deferred_locator_formal_20261201.json').read_text())


def test_fixed_formal_budget_data_and_implementation():
    validate_config(CONFIG)
    assert CONFIG['training_authorized'] is True
    assert CONFIG['training']['budget']==dict(unit='optimizer_updates',target=5000,max_iterations=7500)
    assert CONFIG['data_policy']['expected_train_pairs']==7912
    assert CONFIG['data_policy']['expected_train_families']==1976
    assert CONFIG['data_policy']['smoke_subset'] is False
    assert CONFIG['execution']['device']=='cuda:6'
    assert CONFIG['execution']['optimizer_foreach'] is False and CONFIG['execution']['optimizer_fused'] is False
    assert CONFIG['execution']['gpu_backward_or_resume_bitwise_claim'] is False
    assert CONFIG['initialization']['preserve_untrained_initial_locators']
    assert CONFIG['comparison']['evaluation_authorized'] is False
    historical=json.loads((ROOT/'configs/deferred_locator_training.json').read_text())
    assert historical['training_authorized'] is False


@pytest.mark.parametrize('field,value',[
    ('device','cpu'),('dtype','float16'),('amp',True),('optimizer_foreach',True),
    ('gpu_backward_or_resume_bitwise_claim',True)])
def test_invalid_locked_execution_fails_before_gpu_use(field,value):
    cfg=copy.deepcopy(CONFIG);cfg['execution'][field]=value
    with pytest.raises(ValueError):configure_execution(cfg,'cuda:6')


def test_cpu_rng_capture_does_not_touch_other_gpus(monkeypatch):
    monkeypatch.setattr(torch.cuda,'get_rng_state_all',lambda:pytest.fail('No unrelated GPU contexts'))
    before=torch.get_rng_state().clone();saved=_rng_state(torch.device('cpu'))
    assert saved['cuda']==[]
    torch.rand(3);_restore_rng(saved)
    assert torch.equal(before,torch.get_rng_state())
