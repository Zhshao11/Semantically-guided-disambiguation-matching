import torch
from sdgm.relation_quality_diagnostics import quality_records,summarize_quality


def test_quality_matrix_good_retention_and_selected_quality_are_distinct():
    # A0: good pool, pass only bad hypothesis. A1: good pool, pass both,
    # rank selects bad. R0: good pool, none pass. R1: no good, some pass.
    hv=torch.ones(4,2,dtype=torch.bool)
    out=dict(hypothesis_valid=hv,hypothesis_quality_logits=torch.tensor([[-10.,10.],[10.,10.],[-10.,-10.],[10.,-10.]]),
        selected_hypothesis=torch.tensor([1,1,-1,0]),conditional_logits=torch.zeros(4,3,2,5),
        diagnostics=dict(source_valid=torch.ones(4,3,dtype=torch.bool)),selected_valid=torch.ones(4,3,dtype=torch.bool))
    detail=dict(geometric_supervision=hv,hypothesis_quality_target=torch.tensor([[1,0],[1,0],[1,0],[0,0]]),control_supervised_samples=torch.ones(4,dtype=torch.bool))
    rows=quality_records(out,detail,.5,['A','A','R','R']);s=summarize_quality(rows)
    assert s['A']['matrix']==[[2,0],[0,0]]
    assert s['A']['retained_good_samples']==1 and s['A']['selected_good_samples']==0
    assert s['A']['retained_good_given_good_pool']==.5
    assert s['R']['matrix']==[[0,1],[1,0]]
    assert s['R']['retained_good_samples']==s['R']['selected_good_samples']==0


def test_no_gt_control_domain_excluded_from_quality_matrix_not_rejection_counts():
    hv=torch.zeros(1,4,dtype=torch.bool)
    out=dict(hypothesis_valid=hv,hypothesis_quality_logits=torch.full((1,4),-torch.inf),selected_hypothesis=torch.tensor([-1]),conditional_logits=torch.zeros(1,2,4,5),
        diagnostics=dict(source_valid=torch.ones(1,2,dtype=torch.bool)),selected_valid=torch.zeros(1,2,dtype=torch.bool))
    detail=dict(geometric_supervision=hv,hypothesis_quality_target=torch.zeros(1,4),control_supervised_samples=torch.zeros(1,dtype=torch.bool))
    row=quality_records(out,detail,.5,['A']);s=summarize_quality(row)['A']
    assert s['matrix']==[[0,0],[0,0]] and s['no_hypothesis_samples']==1
    assert s['selected_good_given_good_pool'] is None
