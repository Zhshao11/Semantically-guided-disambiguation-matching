import copy
import io
import json
from pathlib import Path
import runpy

import pytest
import torch

from sdgm.candidate_relation_disambiguation import CandidateRelationDisambiguation
from sdgm.candidate_relation_loss import relation_loss
from sdgm.relation_training_diagnostics import UpdateProgress,budget_reached,next_context,optimization_step,training_diagnostics

HELPERS=runpy.run_path(str(Path(__file__).with_name('test_candidate_relation_disambiguation.py')))
fixture=HELPERS['fixture'];model=HELPERS['model'];loss_for=HELPERS['loss_for'];CFG=HELPERS['CFG']


def test_actual_updates_skips_checkpoint_and_resume_accumulate_with_explicit_budget():
    x,replay=fixture();m=model();opt=torch.optim.AdamW(m.parameters(),lr=.001)
    progress=UpdateProgress();budget=dict(unit='optimizer_updates',target=2,max_iterations=5)
    for supervised in [False,True]:
        opt.zero_grad(set_to_none=True);out=m(**x,hypothesis_replay=replay)
        if supervised:loss,detail=loss_for(out,x)
        else:
            loss,detail=relation_loss(out,x,torch.eye(3)[None],torch.zeros(1,12,dtype=torch.bool),x['source_xy'],torch.zeros(1,12,dtype=torch.bool),CFG['loss'])
        row=optimization_step(m,opt,out,detail,loss,progress,1.,.5)
    assert row['iterations']==2 and row['optimizer_updates']==1 and row['skipped_updates']==1
    assert not budget_reached(progress,budget)
    f=io.BytesIO();torch.save(dict(module=m.state_dict(),optimizer=opt.state_dict(),**progress.state_dict()),f);f.seek(0)
    saved=torch.load(f,weights_only=False);new=model();new.load_state_dict(saved['module']);o=torch.optim.AdamW(new.parameters(),lr=.001);o.load_state_dict(saved['optimizer'])
    p=UpdateProgress.from_checkpoint(saved);assert next_context('test',1,p)['iteration']==3
    o.zero_grad(set_to_none=True);out=new(**x,hypothesis_replay=replay);loss,detail=loss_for(out,x)
    row=optimization_step(new,o,out,detail,loss,p,1.,.5)
    assert row['iterations']==3 and row['optimizer_updates']==2 and row['skipped_updates']==1
    assert budget_reached(p,budget)
    assert budget_reached(p,dict(unit='iterations',target=3,max_iterations=3))
    with pytest.raises(KeyError):UpdateProgress.from_checkpoint(dict(step=5000))
    with pytest.raises(ValueError):UpdateProgress(2,2,1).state_dict()


def test_diagnostics_rejection_denominators_and_gt_pool_quality_are_separate():
    x,replay=fixture(batch=3);replay['valid'][0]=False
    m=model()
    with torch.no_grad():m.hypothesis_quality.weight.zero_();m.hypothesis_quality.bias.fill_(-100)
    out=m(**x,hypothesis_replay=replay)
    # Third sample: quality passes and all valid sources choose null.
    out['hypothesis_quality_logits'][2,out['hypothesis_valid'][2]]=100
    out['selected_hypothesis'][2]=0;out['conditional_logits'][2,:,:,4]=100
    out['rejection_reason'][2]='all_queries_selected_null_or_invalid'
    loss,detail=loss_for(out,x)
    row=training_diagnostics(out,detail,.5)
    assert row['no_hypothesis_samples']==1 and row['no_hypothesis_fraction']==pytest.approx(1/3)
    assert row['rejection']['all_quality_failed_samples']==1
    assert row['rejection']['point_null_queries_with_selected_hypothesis']==12
    assert row['rejection']['point_null_eligible_queries']==12
    assert row['rejection']['point_null_fraction_with_selected_hypothesis']==1.
    assert row['pool_has_le3px_samples']==2 and row['pool_has_le3px_fraction_gt_supervised']==pytest.approx(2/3)
    assert row['gt_control_supervised_samples']==3
    assert set(row['loss_components'])=={'initial','conditional','rank','quality'}
    json.dumps(row,allow_nan=False)


def test_all_quality_rejected_still_updates_all_supervised_heads():
    x,replay=fixture();m=model()
    with torch.no_grad():m.hypothesis_quality.weight.zero_();m.hypothesis_quality.bias.fill_(-100)
    opt=torch.optim.AdamW(m.parameters(),lr=.001);before=m.initial_candidate.weight.detach().clone()
    out=m(**x,hypothesis_replay=replay);loss,detail=loss_for(out,x)
    assert not out['selected_valid'].any() and detail['supervised_queries']>0
    p=UpdateProgress();row=optimization_step(m,opt,out,detail,loss,p,1.,.5)
    assert p.optimizer_updates==1 and not torch.equal(before,m.initial_candidate.weight)
    assert row['rejection']['all_quality_failed_samples']==1
    for key in ['initial_candidate','graph','condition_candidate','hypothesis_rank','hypothesis_quality']:
        assert row['gradients'][key]['finite'] and row['gradients'][key]['norm']>0


def test_no_hypothesis_has_initial_gradient_and_marks_geometric_heads_unsupervised():
    x,_=fixture(n=2);m=model();opt=torch.optim.AdamW(m.parameters(),lr=.001)
    out=m(**x);loss,d=loss_for(out,x);row=optimization_step(m,opt,out,d,loss,UpdateProgress(),1.,.5)
    assert row['no_hypothesis_fraction']==1. and row['optimizer_updates']==1
    assert row['gradients']['initial_candidate']['norm']>0
    assert not row['gradients']['hypothesis_rank']['corresponding_supervision_available']
    assert not row['gradients']['condition_candidate']['corresponding_supervision_available']
    assert row['rejection']['point_null_fraction_with_selected_hypothesis'] is None
    json.dumps(row,allow_nan=False)
