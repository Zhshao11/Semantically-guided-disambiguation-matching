"""Synthetic adapter and consumption-gate checks, no real image/weight access."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

KIT=Path('artifacts/k4h1_independent_metrics_20261205/provided_toolkit').resolve()
sys.path.insert(0,str(KIT))
from registration_metrics import InferencePair
from scripts.module_test_eight_metrics_adapter import prepare_inputs,forward_fn,export_native
from scripts.run_module_test_eight_metrics import claim_once
from sdgm.no_teacher_mechanism_scratch import NoTeacherMechanismScratch
from sdgm.module_data_adapter import generate_inputs
from sdgm.module_protocol import ProtocolBundle


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    threads=torch.get_num_threads();torch.set_num_threads(1)
    monkeypatch.setattr(torch.optim.Optimizer,'__init__',lambda *a,**k:pytest.fail('No optimizer'))
    with torch.random.fork_rng(devices=[]):yield
    torch.set_num_threads(threads)


def pair():
    image=np.random.default_rng(3).integers(0,256,(256,256),dtype=np.uint8)
    return InferencePair('synthetic/pair',image,image.copy(),np.ones((256,256),bool),np.ones((256,256),bool))


def test_preprocessing_matches_original_pipeline_and_contains_no_GT():
    p=pair();inputs=prepare_inputs(p,'cpu')
    old=generate_inputs(p.image0,p.image1,np.array([[1.,0.,0.],[0.,1.,0.]]))
    assert set(inputs)=={'image0','image1','valid0','valid1','pair_names'}
    np.testing.assert_array_equal(inputs['image0'][0,0].numpy(),old['optical_unit'])
    np.testing.assert_array_equal(inputs['image1'][0,0].numpy(),old['sar_aug_unit'])
    assert inputs['valid0'].shape==(1,256,256)


@pytest.mark.parametrize('method',['B0','B1','B2','B3'])
def test_adapter_preserves_original_native_packet_and_state(method):
    c=json.loads(Path(f'artifacts/no_teacher_four_group_20261205/{method}.json').read_text())
    model=NoTeacherMechanismScratch(c).eval();inputs=prepare_inputs(pair(),'cpu')
    before={k:v.clone() for k,v in model.state_dict().items()}
    rng=torch.get_rng_state().clone()
    with torch.inference_mode():packet=export_native(model,inputs)
    got=forward_fn(model,inputs);mask=np.asarray(packet.eligible,bool)
    for value,expected in zip(got,[packet.source_xy[mask],packet.target_xy[mask],packet.scores[mask]]):
        np.testing.assert_array_equal(value,expected)
    assert torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(before[k],v) for k,v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    assert not any(m.training for m in model.modules())


def test_ineligible_rows_are_not_misrepresented_as_public_matches(monkeypatch):
    from scripts import module_test_eight_metrics_adapter as a
    packet=SimpleNamespace(eligible=np.array([True,False]),source_xy=np.array([[1.,2.],[3.,4.]]),
       target_xy=np.array([[2.,3.],[99.,99.]]),scores=np.array([.8,.9]))
    monkeypatch.setattr(a,'export_native',lambda *args:packet)
    got=forward_fn(None,prepare_inputs(pair(),'cpu'))
    assert got[0].shape==(1,2) and got[2].tolist()==[.8]
    with pytest.raises(ValueError):forward_fn(None,dict(prepare_inputs(pair(),'cpu'),A_forward=np.eye(3)))


def test_consumption_is_exclusive_even_if_attempt_did_not_complete(tmp_path):
    p=tmp_path/'stable/checkpoint.json';claim_once(p,{'status':'consumed_before_test'})
    with pytest.raises(FileExistsError):claim_once(p,{'status':'retry'})
    assert json.loads(p.read_text())['status']=='consumed_before_test'


def test_resources_only_frozen_module_val_and_exact_matrices():
    b=ProtocolBundle('artifacts/candidate_module_v3_20261204/frozen')
    f=json.loads(Path('artifacts/module_test_e4_eight_metrics_20261205/fixed24_module_val.json').read_text())
    assert len(f['samples'])==24 and f['positions_zero_based']==np.linspace(0,175,24,dtype=int).tolist()
    assert set(f['pair_ids']).isdisjoint({r['pair_id'] for r in b.roles['module_test']})
    for p in f['samples']:assert p['A_forward']==b.saved_instance('module_val',p['pair_id'])['A_forward']
    plan=json.loads(Path('artifacts/module_test_e4_eight_metrics_20261205/module_test_plan.json').read_text())
    assert plan['module_test']==b.instances['module_test'] and len(plan['module_test'])==316


def test_user_FPS_opt_out_never_calls_timer_or_exclusive_gate(tmp_path,monkeypatch):
    import registration_metrics as core
    from scripts import run_module_test_eight_metrics as runner
    monkeypatch.setattr(core,'benchmark_speed',lambda *a,**k:pytest.fail('FPS disabled'))
    monkeypatch.setattr(core,'gpu_exclusive',lambda *a,**k:pytest.fail('No exclusivity needed for arithmetic'))
    monkeypatch.setattr(core,'gpu_metadata',lambda *a,**k:'synthetic metadata only')
    monkeypatch.setattr(core,'measure_flops',lambda *a,**k:dict(GFLOPs=1.,synthetic_stub=True))
    monkeypatch.setattr(torch,'set_num_interop_threads',lambda *a:None)
    monkeypatch.setattr(runner.adapter,'build',lambda *a:dict(model=torch.nn.Linear(1,1),samples=[pair()],
        prepare_inputs=prepare_inputs,forward_fn=forward_fn,opaque_specs=(),opaque_ops_present=False,metadata={'synthetic_stub':True}))
    monkeypatch.setattr(runner.adapter,'state_audit',lambda *a:None)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','synthetic-no-device')
    runner.run_resources({'method':'B0'},tmp_path/'resources')
    r=json.loads((tmp_path/'resources/resources.json').read_text())
    assert r['speed'] is None and r['Speed']=='not_measured_user_disabled'
    assert not r['settings']['FPS_enabled']
