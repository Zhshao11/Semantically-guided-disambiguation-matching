import copy
import hashlib
from pathlib import Path

import pytest
import torch

from sdgm.cardinality_zero_update import (TrainOnlyAccess,single_projection_diagnostics,strict_state_load,validate_check,verify_sources)


def config():
    return dict(training_authorized=False,optimizer_updates=0,sample_policy=dict(split='train',families=8,pairs_per_family=1,batch_size=2))


def test_scope_rejects_training_updates_and_extra_samples():
    c=config();validate_check(c)
    for key,value in [('training_authorized',True),('optimizer_updates',1)]:
        changed=copy.deepcopy(c);changed[key]=value
        with pytest.raises(ValueError):validate_check(changed)
    for key,value in [('split','val'),('families',9),('pairs_per_family',2),('batch_size',4)]:
        changed=copy.deepcopy(c);changed['sample_policy'][key]=value
        with pytest.raises(ValueError):validate_check(changed)


def test_missing_or_wrong_weight_stops_without_substitution(tmp_path):
    path=tmp_path/'fixed.pt';path.write_bytes(b'pinned')
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert verify_sources({str(path):digest})=={str(path):digest}
    with pytest.raises(FileNotFoundError):verify_sources({str(path):digest,str(tmp_path/'missing.pt'):digest})
    with pytest.raises(ValueError):verify_sources({str(path):'0'*64})


def test_reader_accepts_only_allowlisted_train_images(tmp_path):
    root=tmp_path/'family';access=TrainOnlyAccess(root)
    train=tmp_path/'train.png';access.allowed_images={str(train.resolve())}
    access.check(train);access.check(root/'native256_train.jsonl');access.check(root/'freeze_receipt.json')
    for path in [root/'native256_val.jsonl',root/'native256_test.jsonl',tmp_path/'other.png',root/'families.jsonl']:
        with pytest.raises(RuntimeError):access.check(path)
    assert access.opened_images=={str(train.resolve())} and len(access.denied)==4


def test_strict_load_checks_all_tensor_keys_and_values():
    module=torch.nn.BatchNorm1d(2);reference=copy.deepcopy(module.state_dict())
    strict_state_load(module,reference)
    assert all(torch.equal(v,reference[k]) for k,v in module.state_dict().items())
    missing=copy.deepcopy(reference);missing.pop('running_mean')
    with pytest.raises(RuntimeError):strict_state_load(module,missing)
    extra=copy.deepcopy(reference);extra['unexpected']=torch.zeros(1)
    with pytest.raises(RuntimeError):strict_state_load(module,extra)


def test_single_common_domain_soft_hard_gap_and_invalid_not_zero_error():
    identity=torch.tensor([[[[1.,0.,0.],[0.,1.,0.]]]])
    out=dict(affine_soft=identity.clone(),affine_hard=identity.clone(),soft_valid=torch.tensor([[True]]),hard_valid=torch.tensor([[True]]))
    out['affine_soft'][0,0,0,2]=2
    controls=torch.tensor([[[0.,0.],[100.,100.],[255.,255.]]]);valid=torch.tensor([[True,True,False]])
    r=single_projection_diagnostics(out,0,torch.eye(3)[None],controls,valid)
    assert r['valid_controls']==2 and r['soft_hard_RMSE_px']==2 and r['hard_GT_RMSE_px']==0
    out['hard_valid'].zero_();r=single_projection_diagnostics(out,0,torch.eye(3)[None],controls,valid)
    assert r['hard_GT_RMSE_px'] is None and r['soft_hard_RMSE_px'] is None
