"""Read-only endpoint aggregation must retain invalid failures and continuous gains."""
import copy

from scripts.audit_four_branch_formal import complementarity,dist,paired,performance


def record(sid,errors,baseline):
    return dict(sample_id=sid,valid_controls=9,
        branches=[dict(hard_gt=None if e is None else dict(rmse_px=e),hard_valid=e is not None,hard_affine_finite=True) for e in errors],
        baseline_hard_rmse_px=baseline,baseline_valid=[e is not None for e in baseline],baseline_finite=[True]*4)


def test_invalid_outputs_stay_in_total_denominator_and_overall_error():
    records=[record('a',[2.,None,4.,5.],[1.]*4),record('b',[None,None,2.,6.],[4.]*4)]
    result=performance(records,'new')
    assert result[0]['pairs']==2 and result[0]['success_rate']==.5 and result[0]['invalid']==1
    assert result[0]['hard_error_px']['overall_mean']=='+inf'
    assert result[1]['hard_error_px']['overall_p95']=='+inf'
    assert dist([None])['available']==0


def test_complementary_success_and_subthreshold_continuous_gain_are_separate():
    records=[record('a',[2.,4.,5.,5.],[1.]*4),record('b',[5.,2.,6.,7.],[1.]*4),record('c',[6.,5.,7.,8.],[1.]*4)]
    result=complementarity(records)
    assert result['success_by_slot']==[1,1,0,0] and result['any_success_count']==2
    assert result['unique_success_by_slot']==[1,1,0,0] and result['set_coverage_gain_vs_branch1']==1
    assert result['positive_finite_improvement_pairs']==2
    assert result['pair_rows'][2]['improvement_px']==1. and not result['pair_rows'][2]['any_success']


def test_paired_transition_uses_original_pool_not_new_branch1():
    zero=[record('a',[9.]*4,[1.,5.,None,1.]),record('b',[9.]*4,[5.,1.,None,1.])]
    end=copy.deepcopy(zero);end[0]=record('a',[2.,9.,9.,9.],zero[0]['baseline_hard_rmse_px']);end[1]=record('b',[2.,9.,9.,9.],zero[1]['baseline_hard_rmse_px'])
    result=paired(zero,end)
    assert len(result)==16 and result[0]['both_success']==1 and result[0]['original_failure_new_success']==1
    assert result[4]['both_success']==1 and result[4]['original_failure_new_success']==1
