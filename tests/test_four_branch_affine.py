"""Synthetic implementation review only: NO optimizer creation or updates."""
import copy
import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from sdgm.deferred_contracts import FeatureGeometry
from sdgm.four_branch_affine import FourBranchAffine, SparseRelationLayer
from sdgm.four_branch_entry import FrozenFourBranchMatching
from sdgm.four_branch_evaluation import branch_agreement, branch_gradient_norms, evaluate_four_branches, four_branch_diagnostics
from sdgm.four_branch_geometry import control_grid, project, weighted_affine
from sdgm.four_branch_loss import candidate_labels, four_branch_loss, semantic_distillation
from sdgm.four_branch_semantics import FrozenDinoTeacher, SemanticProvider, optical_teacher_input, sample_context

ROOT = Path(__file__).parents[1]
CONFIG = json.loads((ROOT/'configs/four_branch_affine.json').read_text())


@pytest.fixture(autouse=True)
def synthetic_only(monkeypatch):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    # Any accidental new/existing optimizer construction fails this suite.
    monkeypatch.setattr(torch.optim.Optimizer, '__init__', lambda *a, **k: pytest.fail('Optimizer forbidden'))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3403)
        yield
    torch.set_num_threads(previous_threads)


def fixture(batch=2, n=16, semantics=False):
    c = copy.deepcopy(CONFIG)
    c['module'].update(hidden_dim=32, projection_dim=8)
    c['semantics'].update(enabled=semantics, dimension=12, adapter_hidden=16)
    axis = torch.linspace(40, 190, 4)
    y, x = torch.meshgrid(axis, axis, indexing='ij')
    source = torch.stack([x, y], -1).reshape(1, 16, 2).expand(batch, -1, -1).clone()[:, :n]
    target = source[:, :, None].expand(-1, -1, 4, -1).clone()
    target += torch.tensor([[24., 0.], [0., 24.], [-20., -12.], [8., -7.]])[None, None]
    features = F.normalize(torch.randn(batch, n, 128), dim=-1)
    candidates = -features[:, :, None].expand(-1, -1, 4, -1).clone()
    logits = torch.full((batch, n, 4), -8.)
    correct = (torch.arange(n)*3+1)%4
    for i in range(n):
        target[:, i, correct[i]] = source[:, i]+torch.tensor([8., -7.])
        candidates[:, i, correct[i]] = features[:, i]
        logits[:, i, correct[i]] = 8.
    # Vary correct candidate IDs across source points, no branch-ID coupling.
    inputs = dict(source_xy=source, candidate_xy=target, candidate_logits=logits,
        source_features=features, candidate_features=candidates,
        source_valid=torch.ones(batch, n, dtype=torch.bool), candidate_valid=torch.ones(batch, n, 4, dtype=torch.bool),
        source_image_hw=(256, 256), target_image_hw=(256, 256))
    gt = torch.tensor([[1., 0., 8.], [0., 1., -7.]])[None].expand(batch, -1, -1).clone()
    return c, inputs, gt, correct


def loss_for(out, inputs, gt, config, fields=None, trusted=None):
    controls = control_grid((256, 256), inputs['source_xy'], (5, 5))
    return four_branch_loss(out, inputs, gt, inputs['source_valid'], controls,
        torch.ones(controls.shape[:2], dtype=torch.bool), config['loss'], semantic_fields=fields, trusted_correspondence=trusted)


def structure_only_model(config):
    c = copy.deepcopy(config)
    c['module'].update(neighbors=0, preference_strength=30.)
    m = FourBranchAffine(c)
    with torch.no_grad():
        for group in [m.score, m.reject, m.feedback, m.feedback_reject]:
            for p in group.parameters():
                p.zero_()
        m.reject[-1].bias.fill_(-8.)
    return m


@pytest.mark.parametrize('matrix', [
    [[1.,0.,8.],[0.,1.,-7.]],
    [[.955,-.296,34.],[.296,.955,-15.]],
    [[.82,0.,10.],[0.,1.08,-12.]],
    [[1.,.2,-18.],[-.1,1.,14.]],
])
def test_affine_recovery_translation_rotation_scale_shear_shuffled_true_slots(matrix):
    c, x, _, correct = fixture()
    gt = torch.tensor(matrix)[None].expand(2, -1, -1)
    truth = project(gt[:, None], x['source_xy'])[:, 0]
    for i in range(len(correct)):
        x['candidate_xy'][:, i, correct[i]] = truth[:, i]
    weights = F.one_hot(correct, 4).float()[None, None].expand(2, 4, -1, -1)
    affine, valid, logs = weighted_affine(x['source_xy'], x['candidate_xy'], weights, (256,256), (256,256), c['fit'])
    assert valid.all()
    torch.testing.assert_close(affine, gt[:, None].expand_as(affine), atol=3e-5, rtol=1e-5)
    assert all(log['design_rank'] == 3 for row in logs for log in row)


def test_end_to_end_four_branches_choose_shuffled_correct_candidates():
    c, x, gt, correct = fixture()
    m = structure_only_model(c)
    out = m(**x)
    assert out['hard_valid'].all()
    assert out['selected_candidate'].shape == (2, 4, 16)
    torch.testing.assert_close(out['selected_candidate'], correct[None, None].expand(2,4,-1))
    torch.testing.assert_close(out['affine_hard'], gt[:, None].expand(-1,4,-1,-1), atol=3e-5, rtol=1e-5)
    # All branches are allowed to share ALL edges; repeated transforms survive.
    assert out['hard_valid'].sum() == 8
    assert out['final_prob'].shape == (2,4,16,5)
    torch.testing.assert_close(out['final_prob'].sum(-1), torch.ones(2,4,16))
    assert out['explicit_evidence'].min() >= 0 and out['explicit_evidence'].max() <= 1


def permute_candidates(x, order):
    z = copy.deepcopy(x)
    for key in ['candidate_xy', 'candidate_features', 'candidate_logits', 'candidate_valid']:
        index = order
        while index.ndim < z[key].ndim:
            index = index[..., None]
        z[key] = z[key].gather(2, index.expand_as(z[key]))
    return z


def test_candidate_permutation_equivariance_and_source_permutation_invariance():
    c, x, _, _ = fixture()
    m = FourBranchAffine(c).eval()
    a = m(**x)
    order = torch.rand(2,16,4).argsort(-1)
    z = permute_candidates(x, order)
    b = m(**z)
    for name in ['affine_soft', 'affine_hard', 'soft_valid', 'hard_valid']:
        torch.testing.assert_close(a[name], b[name], atol=3e-5, rtol=1e-5)
    reordered = torch.cat([order, torch.full((2,16,1),4)], -1)[:, None].expand(-1,4,-1,-1)
    torch.testing.assert_close(b['final_prob'], a['final_prob'].gather(-1,reordered), atol=1e-6, rtol=1e-5)
    permutation = torch.randperm(16)
    z = {key:value[:,permutation] if isinstance(value,torch.Tensor) else value for key,value in x.items()}
    b = m(**z)
    for name in ['affine_soft', 'affine_hard', 'hard_valid']:
        torch.testing.assert_close(a[name], b[name], atol=3e-5, rtol=1e-5)
    torch.testing.assert_close(a['final_prob'][:,:,permutation], b['final_prob'], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize('n', [0,1,2,3,16])
def test_all_invalid_and_insufficient_support_safe(n):
    c, x, gt, _ = fixture(n=n)
    x['candidate_valid'].zero_()
    x['candidate_xy'].fill_(float('nan'))
    x['candidate_features'].fill_(float('nan'))
    x['candidate_logits'].fill_(float('nan'))
    out = FourBranchAffine(c)(**x)
    assert (out['final_prob'][...,-1] == 1).all()
    assert not out['selected_valid'].any() and not out['hard_valid'].any() and not out['soft_valid'].any()
    assert (out['affine_hard'] == 0).all() and torch.isfinite(out['affine_soft']).all()
    total, _ = loss_for(out, x, gt, c)
    total.backward()
    assert torch.isfinite(total)


def test_partial_masks_batch_independence_and_input_coordinates_unchanged():
    c, x, _, _ = fixture()
    x['candidate_valid'][0,:4] = False
    x['candidate_valid'][1,:,1:] = False
    x['source_valid'][1,4:] = False
    snapshot = {k:v.clone() for k,v in x.items() if isinstance(v,torch.Tensor)}
    m = FourBranchAffine(c)
    a = m(**x)
    assert not a['selected_valid'][1,:,4:].any()
    assert (a['final_prob'][0,:,:4,-1] == 1).all()
    for i in range(2):
        one = {k:v[i:i+1] if isinstance(v,torch.Tensor) else v for k,v in x.items()}
        b = m(**one)
        for name in ['final_prob','affine_soft','affine_hard','hard_valid']:
            torch.testing.assert_close(a[name][i:i+1],b[name],atol=5e-5,rtol=1e-5)
    for k,v in snapshot.items():
        torch.testing.assert_close(x[k],v,atol=0,rtol=0)


def test_forced_reject_and_fixed_missing_slots_never_compacted():
    c, x, _, _ = fixture()
    m = FourBranchAffine(c)
    with torch.no_grad():
        m.reject[-1].weight.zero_();m.reject[-1].bias.fill_(100.)
    out = m(**x)
    assert (out['selected_candidate'] == -1).all() and not out['hard_valid'].any()
    assert (out['selected_weight'] == 0).all()
    weights = torch.ones(2,4,16,4)/4
    weights[:,1] = 0; weights[:,3] = 0
    matrix, valid, _ = weighted_affine(x['source_xy'],x['candidate_xy'],weights,(256,256),(256,256),c['fit'])
    assert valid.tolist() == [[True,False,True,False]]*2
    assert (matrix[:,1] == 0).all() and (matrix[:,3] == 0).all()
    torch.testing.assert_close(matrix[:,0],matrix[:,2])


@pytest.mark.parametrize('mode', ['collinear','near_collinear','tiny_coverage','three_sources','duplicate_sources','collapsed_output','tiny_target_coverage'])
def test_degeneracies_no_regularization_certification(mode):
    c, x, _, _ = fixture(batch=1)
    source = x['source_xy'].clone()
    if mode in ['collinear','near_collinear']:
        source[0,:,1] = source[0,:,0]+(torch.arange(16)%2)*(0.00001 if mode=='near_collinear' else 0.)
    if mode=='tiny_coverage':
        source = (source-100)*.001+100
    if mode=='duplicate_sources':
        source[:] = source[:,:1]
    target = source[:,:,None].expand(-1,-1,4,-1).clone()+1
    if mode=='collapsed_output':
        target[...,1] = 100.
    if mode=='tiny_target_coverage':
        target = (target-100)*.001+100
    weights = torch.ones(1,4,16,4)/4
    if mode=='three_sources':
        weights[:,:,3:] = 0
    affine, valid, logs = weighted_affine(source,target,weights,(256,256),(256,256),c['fit'])
    assert not valid.any() and torch.isfinite(affine).all() and (affine == 0).all()
    assert logs[0][0]['reason'] == ('output_linear_near_singular' if mode=='collapsed_output' else
        'target_coverage_too_small' if mode=='tiny_target_coverage' else
        'source_coverage_too_small' if mode=='tiny_coverage' else
        'insufficient_distinct_sources' if mode in ['three_sources','duplicate_sources'] else 'source_design_degenerate')


def test_bimodal_soft_average_exposes_large_hard_gap():
    c, x, gt, _ = fixture(batch=1)
    x['candidate_xy'] = x['source_xy'][:,:,None].expand(-1,-1,4,-1).clone()
    x['candidate_xy'][:,:,:2,0] -= 24
    x['candidate_xy'][:,:,2:,0] += 24
    weights = torch.full((1,4,16,4),.25,requires_grad=True)
    soft, sv, _ = weighted_affine(x['source_xy'],x['candidate_xy'],weights,(256,256),(256,256),c['fit'])
    hard_weights = torch.zeros_like(weights);hard_weights[:,:,:,0] = .25
    hard, hv, _ = weighted_affine(x['source_xy'],x['candidate_xy'],hard_weights,(256,256),(256,256),c['fit'])
    assert sv.all() and hv.all()
    identity = torch.eye(3)[:2][None,None].expand_as(soft)
    torch.testing.assert_close(soft,identity,atol=3e-5,rtol=1e-5)
    # Soft residual to its mean is zero, but EVERY actual candidate is 24px away.
    prediction = project(soft,x['source_xy'])
    assert ((prediction[:,:, :,None]-x['candidate_xy'][:,None]).norm(dim=-1).amin() > 23.99)
    assert (project(soft,x['source_xy'])-project(hard,x['source_xy'])).norm(dim=-1).min() > 23.99
    (soft.square().sum()).backward()
    assert weights.grad is not None and torch.isfinite(weights.grad).all()


def test_gt_only_changes_loss_and_metrics_not_forward():
    c, x, gt, _ = fixture()
    m = FourBranchAffine(c)
    a = m(**x)
    loss_a, _ = loss_for(a,x,gt,c)
    changed = gt.clone();changed[:,:,2] += 32
    loss_b, _ = loss_for(a,x,changed,c)
    assert not torch.allclose(loss_a,loss_b)
    b = m(**x)
    for key in ['initial_logits','final_prob','affine_soft','affine_hard']:
        torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
    assert 'gt' not in inspect.signature(m.forward).parameters


def test_expected_gradients_and_no_parameter_update_or_input_gradient():
    c, x, gt, _ = fixture()
    for value in x.values():
        if isinstance(value,torch.Tensor) and value.is_floating_point():
            value.requires_grad_(True)
    m = FourBranchAffine(c)
    snapshot = {k:v.clone() for k,v in m.state_dict().items()}
    out = m(**x)
    assert not out['diagnostics']['feedback_residual_px'].requires_grad
    assert out['affine_soft'].requires_grad
    total, detail = loss_for(out,x,gt,c)
    norms = branch_gradient_norms(total,out,m)
    total.backward()
    for name in ['encoder','relations','queries','score','reject','feedback','feedback_reject','auxiliary']:
        params = [p for k,p in m.named_parameters() if k.startswith(name)]
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params),name
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    for value in x.values():
        if isinstance(value,torch.Tensor):
            assert value.grad is None
    for name,value in m.state_dict().items():
        torch.testing.assert_close(value,snapshot[name],atol=0,rtol=0)
    logs = four_branch_diagnostics(out,detail,norms)
    assert len(logs['branches']) == 4 and len(logs['pairwise']) == 6
    assert len(norms['query_gradient_norm']) == 4


def test_all_invalid_recovery_and_ambiguity_band_not_null():
    c, x, gt, _ = fixture(batch=1)
    x['source_xy'][...,1] = 100 # degenerate design, still valid choices
    x['candidate_xy'] = x['source_xy'][:,:,None].expand(-1,-1,4,-1).clone()+torch.tensor([8.,-7.])
    m = FourBranchAffine(c)
    out = m(**x)
    total, detail = loss_for(out,x,gt,c)
    assert not out['soft_valid'].any() and detail['geometry'] == 0
    assert (detail['winner'] == -1).all() and detail['recovery'].all()
    assert detail['initial_selection'] > 0 and detail['final_selection'] > 0
    total.backward()
    assert m.score[-1].weight.grad.abs().sum() > 0
    x['candidate_xy'][...,0] += 10 # all candidates 10px from GT: ambiguous
    labels = candidate_labels(x,out,gt,x['source_valid'],c['loss'])
    assert labels['ambiguous'].all() and not labels['null_target'].any() and not labels['supervised'].any()
    x['candidate_xy'][...,0] += 10 # now clear negatives -> null
    labels = candidate_labels(x,out,gt,x['source_valid'],c['loss'])
    assert labels['negative'].all() and labels['null_target'].all() and labels['supervised'].all()


def test_multi_positive_and_ambiguous_candidate_ignored():
    c,x,gt,_ = fixture(batch=1)
    x['candidate_xy'] = project(gt[:,None],x['source_xy'])[:,0,:,None].expand(-1,-1,4,-1).clone()
    x['candidate_xy'][:,:,1,0] += 4
    x['candidate_xy'][:,:,2,0] += 10
    x['candidate_xy'][:,:,3,0] += 20
    out = FourBranchAffine(c)(**x)
    labels = candidate_labels(x,out,gt,x['source_valid'],c['loss'])
    assert labels['positive'][...,:2].all() and labels['ambiguous'][...,2].all() and labels['negative'][...,3].all()
    assert not labels['allowed'][...,2].any() and labels['supervised'].all()


def test_neighbor_conditional_null_prevents_four_independent_votes():
    layer = SparseRelationLayer(8)
    hidden = torch.randn(1,2,1,8).expand(-1,-1,4,-1).clone()
    source = torch.tensor([[[0.,0.],[1.,1.]]])
    target = source[:,:,None].expand(-1,-1,4,-1).clone()
    valid = torch.ones(1,2,4,dtype=torch.bool)
    neighbors = torch.tensor([[[1],[0]]]);nv = torch.ones(1,2,1,dtype=torch.bool)
    _, support, available = layer(hidden,source,target,valid,neighbors,nv)
    assert available.all() and (support >= 0).all() and (support <= 1).all()
    with torch.no_grad():
        layer.no_support.weight.zero_();layer.no_support.bias.fill_(100.)
    _, unsupported, _ = layer(hidden,source,target,valid,neighbors,nv)
    assert unsupported.max() < 1e-6


class SyntheticTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1,12,3,padding=1),nn.BatchNorm2d(12))

    def forward(self,x):
        return F.normalize(F.adaptive_avg_pool2d(self.net(x),(16,16)),dim=1)


def semantic_fixture():
    c,x,gt,_ = fixture(batch=1,semantics=True)
    provider = SemanticProvider(c['semantics'],SyntheticTeacher(),synthetic_teacher_for_tests=True)
    provider.train()
    optical = (torch.rand(1,1,256,256)*2-1).requires_grad_(True)
    structure = torch.randn(1,128,32,32,requires_grad=True)
    support = torch.ones(1,1,256,256,dtype=torch.bool)
    geometry = FeatureGeometry((256,256),(32,32),(8.,8.),(3.5,3.5))
    fields = provider(optical,structure,support,support,geometry)
    return c,x,gt,provider,optical,structure,fields


def test_semantic_provider_gradients_frozen_teacher_buffers_and_multiscale():
    c,x,gt,provider,optical,structure,fields = semantic_fixture()
    snapshot = {k:v.clone() for k,v in provider.state_dict().items()}
    m = FourBranchAffine(c)
    out = m(**x,semantic_fields=fields)
    assert out['semantic_available'].all()
    assert out['diagnostics']['semantic_sample_valid'].shape == (1,16,4,9)
    total, detail = loss_for(out,x,gt,c,fields)
    assert detail['distillation_log']['limitation'] is not None
    total.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in provider.sar_adapter.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.semantic_projection.parameters())
    assert not provider.teacher.training and all(p.grad is None for p in provider.teacher.parameters())
    assert structure.grad is None and optical.grad is None
    for name,value in provider.state_dict().items():
        torch.testing.assert_close(value,snapshot[name],atol=0,rtol=0)


def test_semantic_outside_sampling_and_trust_empty_safe():
    c,x,gt,provider,_,_,fields = semantic_fixture()
    positions = torch.tensor([[[3.5,3.5],[-1.,3.5],[256.,100.],[float('nan'),20.]]])
    values, valid = sample_context(fields['sar'],positions,[8.,16.])
    assert valid[0,0,0] and not valid[0,1:,0].any()
    assert valid[0,1,1] and valid[0,2,2] # neighborhood samples re-enter image
    assert not valid[0,3].any()
    assert torch.isfinite(values).all() and (values[~valid] == 0).all()
    trusted = torch.zeros(1,16,dtype=torch.bool)
    loss, detail = semantic_distillation(fields,x,gt,x['source_valid'],trusted)
    assert loss == 0 and detail['samples'] == 0 and detail['trusted_mask_supplied']
    loss.backward()
    assert all(p.grad is None or (p.grad == 0).all() for p in provider.sar_adapter.parameters())


def test_missing_teacher_fails_and_explicit_ablation_reports_effective_preferences():
    c = copy.deepcopy(CONFIG)
    c['semantics']['teacher']['weights_path'] = '/nonexistent/synthetic-review-not-a-real-weight.pth'
    with pytest.raises(FileNotFoundError,match='requires local DINO'):
        SemanticProvider(c['semantics'])
    c,x,_,_ = fixture()
    out = FourBranchAffine(c)(**x)
    assert not out['semantic_available'].any() and not out['diagnostics']['semantic_enabled']
    effective = out['diagnostics']['effective_preference_weights']
    assert (effective[...,1] == 0).all()
    torch.testing.assert_close(effective.sum(-1),torch.ones(2,4,16,4))


@pytest.mark.parametrize('expected', ['', '0'*64])
def test_real_teacher_rejects_missing_or_mismatched_weight_identity(tmp_path, expected):
    # Identity is checked before deserialization/model loading; arbitrary same-
    # architecture weights can no longer pass merely because shapes match.
    path = tmp_path/'untrusted.pth'
    path.write_bytes(b'untrusted weight bytes')
    teacher = dict(CONFIG['semantics']['teacher'],source_directory=str(tmp_path),
                   weights_path=str(path),weights_sha256=expected)
    with pytest.raises(ValueError,match='weights_sha256|SHA256'):
        FrozenDinoTeacher(teacher)


def test_learnable_preference_switch_initializes_fixed_start_only():
    c,x,gt,_ = fixture()
    c['module']['learnable_preferences'] = True
    m = FourBranchAffine(c)
    out = m(**x)
    torch.testing.assert_close(out['diagnostics']['preference_weights'],torch.tensor(c['module']['preferences']))
    total,_ = loss_for(out,x,gt,c);total.backward()
    assert m.preference_logits.grad is not None and torch.isfinite(m.preference_logits.grad).all()


def test_evaluation_same_denominators_invalid_failure_no_dedup_or_selection():
    c,x,gt,_ = fixture()
    out = structure_only_model(c)(**x)
    out['hard_valid'][1,1] = False
    controls = control_grid((256,256),x['source_xy'],(5,5))
    report = evaluate_four_branches(out,x,gt,controls,torch.ones(2,25,dtype=torch.bool),x['source_valid'],c['evaluation'])
    assert [r['pairs'] for r in report['branches']] == [2]*4
    assert [r['registration_success_rate'] for r in report['branches']] == [1.,.5,1.,1.]
    assert report['any_branch_success_upper_bound'] == 1.
    assert len(report['pairwise']) == 6
    assert report['branches'][1]['success_given_valid'] == 1.
    assert report['stage'] == 'hypothesis_output_before_any_refinement'
    changed = gt.clone();changed[:,:,2] += 40
    other = evaluate_four_branches(out,x,changed,controls,torch.ones(2,25,dtype=torch.bool),x['source_valid'],c['evaluation'])
    assert all(r['registration_success_rate'] == 0 for r in other['branches'])


def test_evaluation_soft_hard_gap_respects_supplied_effective_control_domain():
    c,x,gt,_ = fixture(batch=1)
    out = structure_only_model(c)(**x)
    out['affine_soft'] = out['affine_hard'].detach().clone()
    out['affine_soft'][:,:,0,0] += 1 # difference is x at each source control
    controls = torch.tensor([[[0.,100.],[255.,100.]]])
    valid = torch.tensor([[True,False]])
    report = evaluate_four_branches(out,x,gt,controls,valid,x['source_valid'],c['evaluation'])
    assert all(r['soft_hard_rmse_px']['mean'] == 0 for r in report['branches'])


def test_source_agreement_and_edge_jaccard_are_distinct_with_empty_unavailable():
    # Pair0: same10 source rows, five same edges + five different candidates.
    # Pair1: disjoint source rows. Pair2: one branch empty. Pair3: both empty.
    selected = torch.full((4,4,10),-1,dtype=torch.long)
    selected[0,0] = 0; selected[0,1,:5] = 0; selected[0,1,5:] = 1
    selected[1,0,:5] = 0; selected[1,1,5:] = 0
    selected[2,0] = 0
    output = dict(selected_candidate=selected,selected_valid=selected>=0,
                  affine_hard=torch.zeros(4,4,2,3),hard_valid=torch.zeros(4,4,dtype=torch.bool))
    controls = torch.zeros(4,1,2)
    result = branch_agreement(output,controls,torch.ones(4,1,dtype=torch.bool))[0]
    assert result['branches'] == [1,2]
    assert result['source_selection_agreement'] == [.5,0.,0.,None]
    assert result['edge_jaccard'][0] == pytest.approx(1/3)
    assert result['edge_jaccard'][1:] == [0.,0.,None]
    assert result['source_selection_agreement_available'] == [True,True,True,False]
    assert result['edge_jaccard_available'] == [True,True,True,False]
    assert result['same_edge_count'] == [5,0,0,0]
    assert result['source_union_count'] == [10,10,10,0]
    assert result['edge_union_count'] == [15,10,10,0]
    assert len(branch_agreement(output,controls,torch.ones(4,1,dtype=torch.bool))) == 6


def test_empty_batch():
    c,x,_,_ = fixture(batch=0)
    out = FourBranchAffine(c)(**x)
    assert out['final_prob'].shape == (0,4,16,5) and out['affine_hard'].shape == (0,4,2,3)


def test_duplicate_source_coordinates_still_permutation_equivariant():
    c,x,_,_ = fixture(batch=1)
    # Force identical coordinate groups with distinct associated candidate data.
    x['source_xy'][:,1:5] = x['source_xy'][:,:1]
    m = FourBranchAffine(c)
    a = m(**x)
    permutation = torch.randperm(16)
    z = {k:v[:,permutation] if isinstance(v,torch.Tensor) else v for k,v in x.items()}
    b = m(**z)
    torch.testing.assert_close(a['final_prob'][:,:,permutation],b['final_prob'],atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(a['affine_soft'],b['affine_soft'],atol=5e-5,rtol=1e-5)


def test_semantic_mode_candidate_and_source_permutation_and_unavailable_masks():
    c,x,gt,provider,_,_,fields = semantic_fixture()
    m = FourBranchAffine(c)
    a = m(**x,semantic_fields=fields)
    permutation = torch.rand(1,16,4).argsort(-1)
    b = m(**permute_candidates(x,permutation),semantic_fields=fields)
    torch.testing.assert_close(a['affine_soft'],b['affine_soft'],atol=5e-5,rtol=1e-5)
    source_order = torch.randperm(16)
    z = {k:v[:,source_order] if isinstance(v,torch.Tensor) else v for k,v in x.items()}
    b = m(**z,semantic_fields=fields)
    torch.testing.assert_close(a['final_prob'][:,:,source_order],b['final_prob'],atol=1e-6,rtol=1e-5)
    unavailable = {**fields,'sar':dict(fields['sar'])}
    unavailable['sar']['valid'] = torch.zeros_like(fields['sar']['valid'])
    unavailable['sar']['native_support'] = torch.zeros_like(fields['sar']['native_support'])
    b = m(**x,semantic_fields=unavailable)
    assert not b['semantic_available'].any()
    assert (b['diagnostics']['effective_preference_weights'][...,1] == 0).all()
    total,detail = loss_for(b,x,gt,c,unavailable)
    assert detail['distillation'] == 0 and torch.isfinite(total)


def test_semantic_sampler_stride_offset_normalization_and_bilinear_mask():
    geometry = FeatureGeometry((32,32),(4,4),(8.,8.),(3.5,3.5))
    y,x = torch.meshgrid(torch.arange(4),torch.arange(4),indexing='ij')
    values = torch.stack([8*x+3.5,8*y+3.5],0).float()[None]
    field = dict(feature=values,geometry=geometry,valid=torch.ones(1,1,4,4,dtype=torch.bool),
                 native_support=torch.ones(1,1,32,32,dtype=torch.bool))
    points = torch.tensor([[[3.5,3.5],[11.5,19.5],[7.5,7.5],[0.,0.]]])
    sampled,valid = sample_context(field,points,[])
    assert valid.tolist() == [[[True],[True],[True],[False]]]
    torch.testing.assert_close(sampled[0,:3,0],points[0,:3])
    field['valid'][0,0,1,1] = False
    _,valid = sample_context(field,points,[])
    assert not valid[0,2,0] # full bilinear support required


def test_repository_optical_normalization_is_undone_before_teacher():
    image = torch.tensor([-1.,0.,1.],requires_grad=True)
    raw = optical_teacher_input(image,'minus_one_to_one')
    torch.testing.assert_close(raw,torch.tensor([0.,127.5,255.]))
    assert not raw.requires_grad
    torch.testing.assert_close(optical_teacher_input(raw,'zero_to_255'),raw)
    with pytest.raises(ValueError,match='input range'):
        optical_teacher_input(torch.tensor([255.]),'minus_one_to_one')


def test_branch_assignment_is_best_valid_soft_affine_and_geometry_differentiable():
    c,x,gt,_ = fixture(batch=1)
    m = FourBranchAffine(c)
    out = m(**x)
    matrix = gt[:,None].expand(-1,4,-1,-1).clone().requires_grad_(True)
    with torch.no_grad():
        matrix[:,0,0,2] += 16
        matrix[:,1,0,2] += 2
        matrix[:,2,0,2] += 8
        matrix[:,3,0,2] += 1
    out['affine_soft'] = matrix
    out['soft_valid'][:] = True
    out['soft_valid'][:,3] = False # closest invalid branch must not win
    total,detail = loss_for(out,x,gt,c)
    assert detail['winner'].tolist() == [1]
    assert detail['win_counts'].tolist() == [0,1,0,0]
    detail['geometry'].backward()
    assert matrix.grad[:,1].abs().sum() > 0
    assert (matrix.grad[:,[0,2,3]] == 0).all()
    assert not detail['winner'].requires_grad


@pytest.mark.parametrize('method', ['A','R'])
def test_disabled_exact_original_and_enabled_entry_never_calls_locator(monkeypatch, method):
    # Existing fixture uses entirely synthetic encoder evidence and original backend.
    from test_relation_foundation import fixture as original_fixture, CFG as foundation_config
    import sdgm.matching_foundation as original
    import sdgm.four_branch_entry as entry
    from sdgm.structure_region_routing import StructuralRegionRouter
    args,pyramid = original_fixture(monkeypatch)
    model,context,refiner,projection,optical,sar,ss,ts = args
    monkeypatch.setattr(entry,'frozen_pyramid',lambda *a:pyramid)
    router = StructuralRegionRouter() if method=='R' else None
    expected = original.run_matching(*args,method,foundation_config,region_router=router)
    disabled = FrozenFourBranchMatching(model,context,refiner,projection,foundation_config,CONFIG,enabled=False,region_router=router)
    actual = disabled(optical,sar,ss,ts,method=method)
    for key in ['candidates','candidate_valid','refined','selected_xy','selected_slots','selected_valid','registered_sar','registered_valid']:
        np.testing.assert_array_equal(actual[key],expected[key])
    assert actual['final'] == expected['final']
    c,_,_,_ = fixture()
    wrapper = FrozenFourBranchMatching(model,context,refiner,projection,foundation_config,c,region_router=router)
    wrapper.train()
    # Test frozen modules that DO have mutable buffers, in addition to actual
    # structure/refiner: context is unused by A, but train() must still freeze it.
    wrapper.context = nn.BatchNorm2d(128)
    wrapper.train()
    snapshot = {k:v.clone() for k,v in wrapper.state_dict().items()}
    forbidden_calls = []
    def forbidden(name):
        def fail(*args, **kwargs):
            forbidden_calls.append(name)
            pytest.fail('Enabled hypothesis stage called '+name)
        return fail
    monkeypatch.setattr(wrapper.refiner,'project',forbidden('refiner.project'))
    monkeypatch.setattr(wrapper.refiner,'forward',forbidden('refiner.forward'))
    monkeypatch.setattr(entry,'run_matching',forbidden('old full pipeline'))
    monkeypatch.setattr(original,'robust_affine',forbidden('old robust backend'))
    monkeypatch.setattr(original,'choose_after_refinement',forbidden('old branch competition'))
    monkeypatch.setattr(original,'diverse_hypotheses',forbidden('old hypothesis search'))
    result = wrapper(optical,sar,ss,ts,method=method)
    gt = torch.eye(3)[:2][None]
    total,_ = loss_for(result,result['inputs'],gt,c)
    total.backward()
    assert forbidden_calls == []
    assert result['backend_calls'] == result['refinement_calls'] == 0
    np.testing.assert_array_equal(result['candidate_bank']['pixel_xy'].numpy(),expected['candidates'][None])
    for module in [wrapper.model,wrapper.context,wrapper.refiner,wrapper.region_router]:
        if module is None:
            continue
        assert not module.training and all(not p.requires_grad and p.grad is None for p in module.parameters())
    for name,value in wrapper.state_dict().items():
        torch.testing.assert_close(value,snapshot[name],atol=0,rtol=0)
