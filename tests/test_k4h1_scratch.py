"""Scratch construction/training boundaries and pinned common evaluator."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from sdgm.os8044_reference.data import draw_affine
from sdgm.os8044_reference.geomcore.evaluation import evaluate_transform,fixed_synthetic_probes,estimate_from_correspondences
from sdgm.os8044_reference.metrics import summarize
from sdgm.four_branch_smoke_audit import object_digest


class FakeTeacher(nn.Module):
    def forward(self,x):
        return torch.nn.functional.adaptive_avg_pool2d(x.mean(1,keepdim=True),(18,18)).expand(-1,384,-1,-1)/255


def test_all_active_project_gradients_no_updates_and_teacher_frozen(monkeypatch):
    import sdgm.k4h1_scratch as module
    from sdgm.four_branch_semantics import SemanticProvider
    monkeypatch.setattr(module,'SemanticProvider',lambda c:SemanticProvider(c,FakeTeacher(),synthetic_teacher_for_tests=True))
    monkeypatch.setattr(torch.optim.Optimizer,'__init__',lambda *a,**kw:pytest.fail('No optimizer in synthetic check'))
    threads=torch.get_num_threads();torch.set_num_threads(1)
    cfg=json.loads(Path('configs/k4h1_scratch_module_20261204.json').read_text())
    torch.manual_seed(20261204);model=module.ScratchK4H1(cfg)
    before=object_digest(model.state_dict())
    batch=dict(image0=torch.rand(2,1,256,256),image1=torch.rand(2,1,256,256),
               valid0=torch.ones(2,256,256,dtype=torch.bool),valid1=torch.ones(2,256,256,dtype=torch.bool),
               A=torch.eye(3)[:2][None].repeat(2,1,1),pair_names=['osdataset/256/train/1','osdataset/256/train/2'])
    loss,detail=model.loss(batch,0);loss.backward()
    for group in [model.structure,model.router,model.locator,model.generator,model.semantics.sar_adapter]:
        grad=[p.grad for p in group.parameters() if p.grad is not None]
        assert grad and all(torch.isfinite(g).all() for g in grad) and sum(float(g.norm()) for g in grad)>0
    assert not model.semantics.teacher.training and all(p.grad is None for p in model.semantics.teacher.parameters())
    assert before==object_digest(model.state_dict())
    model.zero_grad(set_to_none=True);model.eval()
    out=model.predict_tensors(batch['image0'],batch['image1'],batch['valid0'],batch['valid1'],batch['pair_names'])
    assert out['candidate_xy'].shape==(2,144,4,2) and out['coarse'].shape==(2,2,3)
    assert before==object_digest(model.state_dict())
    torch.set_num_threads(threads)


def test_pinned_geometry_exact_and_strict_threshold_denominator():
    matrix=np.array([[1.,.1,3.],[.05,1.,-2.]])
    a,b=fixed_synthetic_probes(matrix)
    assert len(a)<=256
    assert evaluate_transform(matrix,a,b,thresholds=(3,5))['rmse_px']<1e-12
    bad=matrix.copy();bad[:,2]+=[3.,0.]
    metric=evaluate_transform(bad,a,b,thresholds=(3,5))
    assert not metric['success']['3'] and metric['success']['5']
    rows=[dict(pair_id=str(i),parent_group=str(i//2),inference_success=True,solved=e is not None,rmse_px=e) for i,e in enumerate([0.,3.,5.,None])]
    summary=summarize(rows)
    assert summary['SR3']==.25 and summary['SR5']==.5 and summary['valid_pairs']==3
    assert summary['AUC_RMSE_at_10']==pytest.approx(.55)
    cfg=dict(minimum_match_score=0.,ransac_threshold_px=3.,ransac_max_iterations=5000,ransac_confidence=.999,ransac_min_inliers=6)
    assert not estimate_from_correspondences(np.empty((0,2)),np.empty((0,2)),np.empty(0),cfg)['success']


def test_full_and_module_independent_initialization_and_budgets():
    full=json.loads(Path('configs/k4h1_scratch_full_20261204.json').read_text())
    module=json.loads(Path('configs/k4h1_scratch_module_20261204.json').read_text())
    assert full['epochs']==30 and module['epochs']==2
    for cfg in [full,module]:
        assert cfg['generator']['module']['candidate_count']==4 and cfg['generator']['module']['hypothesis_count']==1
        assert cfg['generator']['semantics']['optical_input_range']=='zero_to_255'
        assert 'checkpoints' not in cfg
    assert full['output']!=module['output'] and full['reference_hashes']['plan.json']==module['reference_hashes']['plan.json']
    aug=full['data']['augmentation'];m1=draw_affine(20261204,'osdataset/256/train/1',8045,aug)
    m2=draw_affine(20261204,'osdataset/256/train/1',8045,aug)
    np.testing.assert_array_equal(m1,m2)


def test_empty_prediction_is_geometry_failure_without_remap():
    from scripts.run_k4h1_scratch import fit_prediction
    cfg=json.loads(Path('configs/k4h1_scratch_module_20261204.json').read_text())
    sample=dict(valid0=np.ones((256,256),bool),valid1=np.ones((256,256),bool))
    result=fit_prediction(np.empty((0,2)),np.empty((0,2)),np.empty(0),sample,cfg)
    assert result['status']=='empty_matches' and not result['success']
