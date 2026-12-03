"""Weak all-branch selection supervision; no optimizer or parameter updates."""
import copy
import hashlib
import importlib.util
from pathlib import Path

import pytest
import torch

from test_four_branch_affine import fixture, loss_for
from sdgm.four_branch_affine import FourBranchAffine
from sdgm.four_branch_geometry import control_grid
from sdgm.four_branch_loss import four_branch_loss
from sdgm.four_branch_loss_diagnostics import common_domain_diagnostics, query_gradient_sources


BASELINE = Path(__file__).parent/'fixtures/four_branch_loss_be57bcf.py'
assert hashlib.sha256(BASELINE.read_bytes()).hexdigest() == 'cf75e363104befa8643c5d41108f41111b660a1572d478ef95780eef7cf06622'
spec = importlib.util.spec_from_file_location('sdgm._loss_be57bcf_test_reference',BASELINE)
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)


@pytest.fixture(autouse=True)
def no_updates(monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(torch.optim.Optimizer,'__init__',lambda *a,**kw:pytest.fail('Optimizer forbidden'))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3403)
        yield
    torch.set_num_threads(previous)


def force_winner_one(out,gt):
    # Keep the original branch-local geometry gradient, while forcing a unique
    # nearest branch without touching logits/queries or any parameter values.
    affine = out['affine_soft']*.001+gt[:,None]
    offsets = affine.new_zeros((1,4,2,3))
    offsets[0,:,0,2] = affine.new_tensor([1.,20.,30.,40.])
    out['affine_soft'] = affine+offsets
    out['soft_valid'] = torch.ones_like(out['soft_valid'])


def test_fixed_winner_weak_selection_reaches_other_queries_and_geometry_stays_winner_only():
    c,x,gt,_ = fixture()
    c['loss']['selection_epsilon'] = .1
    model = FourBranchAffine(c)
    snapshot = {k:v.clone() for k,v in model.state_dict().items()}
    out = model(**x);force_winner_one(out,gt)
    total,detail = loss_for(out,x,gt,c)
    assert detail['winner'].tolist() == [0,0]
    torch.testing.assert_close(detail['selection_branch_weights'],torch.tensor([[.925,.025,.025,.025]]).expand(2,-1))
    sources = query_gradient_sources(detail,model,c['loss'])
    for name in ['initial_selection','final_selection']:
        assert all(value > 0 for value in sources['components'][name]['query_row_norm'])
    for name in ['distillation','auxiliary']:
        assert sources['components'][name]['query_row_norm'] == [0.]*4
    geometry = sources['components']['geometry']['query_row_norm']
    assert geometry[0] > 0 and geometry[1:] == [0.]*3
    total.backward()
    assert torch.isfinite(model.queries.grad).all()
    assert all(value > 0 for value in model.queries.grad.norm(dim=-1))
    torch.testing.assert_close(model.queries.grad,torch.tensor(sources['summed_query_gradient']))
    for key,value in model.state_dict().items():
        torch.testing.assert_close(value,snapshot[key],atol=0,rtol=0)


@pytest.mark.parametrize('mode',['normal','partial','recovery','no_controls','no_supervised','empty_sources'])
def test_epsilon_zero_exact_loss_and_parameter_gradient_regression_against_frozen_original(mode):
    c,x,gt,_ = fixture(n=0 if mode=='empty_sources' else 16)
    c['loss']['selection_epsilon'] = 0.
    if mode=='partial':
        x['candidate_valid'][1,:8] = False
        x['source_valid'][0,:4] = False
    if mode=='recovery':
        x['source_xy'][...,1] = 100.
    models = [FourBranchAffine(c),FourBranchAffine(c)]
    models[1].load_state_dict(models[0].state_dict())
    controls = control_grid((256,256),x['source_xy'],(5,5))
    control_valid = torch.ones(controls.shape[:2],dtype=torch.bool)
    supervised = x['source_valid'].clone()
    if mode=='no_controls':control_valid.zero_()
    if mode=='no_supervised':supervised.zero_()
    totals,details = [],[]
    for model,function in zip(models,[legacy.four_branch_loss,four_branch_loss]):
        out = model(**x)
        loss,detail = function(out,x,gt,supervised,controls,control_valid,c['loss'])
        loss.backward();totals.append(loss.detach());details.append(detail)
    torch.testing.assert_close(totals[0],totals[1],atol=0,rtol=0)
    for name in ['distillation','auxiliary','initial_selection','final_selection','geometry','winner','recovery']:
        torch.testing.assert_close(details[0][name],details[1][name],atol=0,rtol=0)
    for (name,a),(_,b) in zip(models[0].named_parameters(),models[1].named_parameters()):
        assert (a.grad is None) == (b.grad is None),name
        if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=0,rtol=0,msg=name)


def test_selection_formula_normalizes_each_branch_before_weighting_with_multi_positive_and_ambiguity():
    c,x,gt,_ = fixture()
    c['loss']['selection_epsilon'] = .1
    # Two correct, one ambiguous, one negative; all branches use the same set.
    truth = x['source_xy']+torch.tensor([8.,-7.])
    x['candidate_xy'] = truth[:,:,None].expand(-1,-1,4,-1).clone()
    x['candidate_xy'][:,:,1,0] += 4
    x['candidate_xy'][:,:,2,0] += 10
    x['candidate_xy'][:,:,3,0] += 20
    x['source_valid'][1,:8] = False
    out = FourBranchAffine(c)(**x);force_winner_one(out,gt)
    _,detail = loss_for(out,x,gt,c)
    for name,key in [('initial_selection','initial_logits'),('final_selection','final_logits')]:
        sample_values = []
        for b in range(2):
            means = []
            for h in range(4):
                values = []
                for i in torch.nonzero(detail['labels']['supervised'][b]).flatten():
                    logits = out[key][b,h,i]
                    # Ambiguous slot2 excluded from numerator AND denominator.
                    values.append(torch.logsumexp(logits[[0,1,3,4]],0)-torch.logsumexp(logits[[0,1]],0))
                means.append(torch.stack(values).mean())
            sample_values.append(.9*means[0]+.025*sum(means))
        torch.testing.assert_close(detail[name],torch.stack(sample_values).mean())


def test_mixed_batch_uses_recovery_weights_only_for_the_invalid_sample():
    c,x,gt,_ = fixture()
    model = FourBranchAffine(c)
    out = model(**x);force_winner_one(out,gt)
    out['soft_valid'][1] = False
    _,detail = loss_for(out,x,gt,c)
    torch.testing.assert_close(detail['selection_branch_weights'],
        torch.tensor([[.925,.025,.025,.025],[.25,.25,.25,.25]]))
    assert detail['winner'].tolist() == [0,-1]
    assert not detail['recovery'][0].any() and detail['recovery'][1].all()
    # Independent one-sample reductions must give the same batch mean.
    separate = []
    controls = control_grid((256,256),x['source_xy'],(5,5))
    for index in range(2):
        one_x = {key:value[index:index+1] if isinstance(value,torch.Tensor) else value for key,value in x.items()}
        one_out = {key:value[index:index+1] if isinstance(value,torch.Tensor) else value for key,value in out.items()}
        one_out['diagnostics'] = {key:value[index:index+1] if isinstance(value,torch.Tensor) else value for key,value in out['diagnostics'].items()}
        _,single = four_branch_loss(one_out,one_x,gt[index:index+1],one_x['source_valid'],
            controls[index:index+1],torch.ones(1,25,dtype=torch.bool),c['loss'])
        separate.append(single)
    for name in ['initial_selection','final_selection']:
        torch.testing.assert_close(detail[name],(separate[0][name]+separate[1][name])/2)


@pytest.mark.parametrize('mode',['all_invalid','no_controls','no_labels'])
def test_recovery_not_double_weighted_and_empty_supervision_safe(mode):
    c,x,gt,_ = fixture()
    if mode=='all_invalid':x['source_xy'][...,1] = 100.
    out = FourBranchAffine(c)(**x)
    controls = control_grid((256,256),x['source_xy'],(5,5))
    valid = torch.ones(controls.shape[:2],dtype=torch.bool)
    supervised = x['source_valid'].clone()
    if mode=='no_controls':valid.zero_()
    if mode=='no_labels':valid.zero_();supervised.zero_()
    results = []
    for epsilon in [0.,.1,1.]:
        config = dict(c['loss'],selection_epsilon=epsilon)
        loss,detail = four_branch_loss(out,x,gt,supervised,controls,valid,config)
        results.append(detail)
        assert detail['geometry'] == 0 and torch.isfinite(loss)
        weights = detail['selection_branch_weights']
        torch.testing.assert_close(weights,torch.full_like(weights,0. if mode=='no_labels' else .25))
    for name in ['initial_selection','final_selection']:
        for detail in results[1:]:torch.testing.assert_close(detail[name],results[0][name])


def test_loss_configuration_does_not_change_forward_outputs_and_epsilon_only_changes_selection():
    c,x,gt,_ = fixture()
    old = copy.deepcopy(c);old['loss']['selection_epsilon'] = 0.
    model,new = FourBranchAffine(old),FourBranchAffine(c)
    new.load_state_dict(model.state_dict())
    a,b = model(**x),new(**x)
    for key in ['initial_logits','final_logits','final_prob','selected_candidate','affine_soft','affine_hard','soft_valid','hard_valid']:
        torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
    _,da = loss_for(a,x,gt,old);_,db = loss_for(b,x,gt,c)
    for key in ['distillation','auxiliary','geometry','winner']:
        torch.testing.assert_close(da[key],db[key],atol=0,rtol=0)


def test_common_domain_errors_probabilities_and_coverage_ignore_invalid_probe():
    c,x,gt,_ = fixture(batch=1)
    out = FourBranchAffine(c)(**x)
    out['affine_soft'] = gt[:,None].expand(-1,4,-1,-1).clone()
    out['affine_hard'] = out['affine_soft'].clone()
    out['affine_hard'][:,:,0,2] += 3
    controls = torch.tensor([[[20.,20.],[40.,40.],[float('nan'),100.]]])
    valid = torch.tensor([[True,True,False]])
    _,detail = four_branch_loss(out,x,gt,x['source_valid'],controls,valid,c['loss'])
    result = common_domain_diagnostics(out,x,gt,controls,valid,detail)
    assert result['rows'][0]['valid_controls'] == 2
    for branch in result['rows'][0]['branches']:
        assert branch['soft_gt']['rmse_px'] == 0
        assert branch['hard_gt']['rmse_px'] == 3
        assert branch['soft_hard']['point_distance_px']['median'] == 3
        assert branch['soft_hard']['point_distance_px']['p95'] == 3
        assert branch['max_candidate_probability']['count'] == 16
        assert branch['null_probability']['count'] == 16
        assert branch['soft_support_and_coverage']['design_rank'] == 3


def test_common_domain_empty_or_invalid_transform_is_unavailable_not_zero_error():
    c,x,gt,_ = fixture(batch=1)
    out = FourBranchAffine(c)(**x)
    controls = torch.tensor([[[20.,20.],[40.,40.]]])
    valid = torch.ones(1,2,dtype=torch.bool)
    _,detail = four_branch_loss(out,x,gt,x['source_valid'],controls,valid,c['loss'])
    out['hard_valid'][:,1] = False
    result = common_domain_diagnostics(out,x,gt,controls,valid,detail)
    assert result['rows'][0]['branches'][1]['hard_gt'] is None
    assert result['rows'][0]['branches'][1]['soft_hard'] is None
    result = common_domain_diagnostics(out,x,gt,controls,torch.zeros_like(valid),detail)
    assert all(branch['soft_gt'] is None and branch['hard_gt'] is None and branch['soft_hard'] is None
               for branch in result['rows'][0]['branches'])


@pytest.mark.parametrize('epsilon',[-.1,1.1,float('nan')])
def test_invalid_epsilon_rejected(epsilon):
    c,x,gt,_ = fixture(batch=1)
    c['loss']['selection_epsilon'] = epsilon
    with pytest.raises(ValueError,match='selection_epsilon'):
        loss_for(FourBranchAffine(c)(**x),x,gt,c)
