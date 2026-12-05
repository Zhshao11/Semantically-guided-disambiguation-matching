"""Independent arithmetic checks on supplied-tool outputs, saved endpoints only."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);args=p.parse_args()
    root=Path(args.root);rows=[json.loads(s) for s in (root/'remote_results/accuracy/per_pair.jsonl').read_text().splitlines()]
    old=[json.loads(s) for s in (root/'prior_test_records.jsonl').read_text().splitlines()]
    accuracy=json.loads((root/'remote_results/accuracy/accuracy.json').read_text());resource=json.loads((root/'remote_results/resources/resources.json').read_text())
    plan=json.loads((root/'plan.json').read_text())['test'];ids=[r['pair_id'] for r in plan]
    assert len(ids)==1696 and [r['pair_id'] for r in rows]==ids==[r['pair_id'] for r in old]
    with np.load(root/'correspondences.npz',allow_pickle=False) as z:
        source,target,offsets=z['source'],z['target'],z['offsets'];assert z['pair_ids'].tolist()==ids
    max_rmse_diff=max_matrix_diff=0.;ncm=[];recall=[];precision=[];errors=[]
    for i,(r,ref,previous) in enumerate(zip(rows,plan,old)):
        lo,hi=offsets[i:i+2];s,t=source[lo:hi],target[lo:hi]
        assert r['initial_indices_into_raw']==list(range(hi-lo))  # cache already common-filtered; nothing dropped/reordered.
        a=np.asarray(ref['A_forward']);error=np.linalg.norm(s@a[:,:2].T+a[:,2]-t,axis=1)
        keep=np.asarray(r['output_indices_into_initial'],np.int64)
        assert len(keep)==len(np.unique(keep)) and (keep>=0).all() and (keep<len(s)).all()
        b=len(np.unique(t[error<3.],axis=0));c=len(np.unique(t[keep][error[keep]<3.],axis=0));nom=len(keep)
        assert b==r['initial_correct_unique'] and c==r['NCM'] and nom==r['NOM']
        assert 0<=c<=b and c<=nom
        rc=c/b if b else 0.;pc=c/nom if nom else 0.
        assert rc==r['Recall'] and pc==r['Precision'] and 0<=rc<=1 and 0<=pc<=1
        recall.append(rc);precision.append(pc);ncm.append(c)
        assert r['solved']==previous['solved']
        if r['solved']:
            max_rmse_diff=max(max_rmse_diff,abs(r['rmse_px']-previous['rmse_px']))
            max_matrix_diff=max(max_matrix_diff,float(np.max(np.abs(np.asarray(r['estimated_matrix'])-np.asarray(previous['predicted_matrix'])))))
            errors.append(r['rmse_px'])
    # The independent implementation changes floating-point operation order in
    # the RMSE reduction. Matrices must match exactly; allow only roundoff in RMSE.
    assert max_matrix_diff==0. and max_rmse_diff<=1e-12
    summary=dict(SR_percent=100*sum(r['solved'] and r['rmse_px']<5. for r in rows)/1696,
        NCM=float(np.mean(ncm)),Recall_percent=100*float(np.mean(recall)),Precision_percent=100*float(np.mean(precision)),RMSE_pixel=float(np.mean(errors)))
    for k,v in summary.items():assert np.isclose(accuracy[k],v,rtol=0,atol=1e-12),(k,accuracy[k],v)
    speed=resource['speed'];flops=resource['flops'];records=speed['records']
    assert len(records)==360 and len(flops['records'])==24
    expected_ids=resource['sample_ids'];assert len(set(expected_ids))==24
    assert [(r['round'],r['pair_id'],r['repeat']) for r in records]==[(j,pid,k) for j in range(3) for pid in expected_ids for k in range(5)]
    assert speed['Speed_FPS']==360/speed['timed_serial_loop_seconds']
    assert speed['timed_serial_loop_seconds']>=sum(r['E2E_ms'] for r in records)/1000
    assert flops['GFLOPs']==float(np.mean([r['total_FLOPs'] for r in flops['records']])/1e9) or np.isclose(flops['GFLOPs'],np.mean([r['total_FLOPs']/1e9 for r in flops['records']]))
    assert all(r['opaque_FLOPs']==0 for r in flops['records'])
    assert resource['parameters']['Params']==23233166 and resource['parameters']['Params_M']==23.233166
    state=json.loads((root/'remote_results/resource_state_audit.json').read_text())
    assert state['parameters_buffers_unchanged'] and state['all_eval'] and state['all_gradients_none'] and not state['optimizer_constructed'] and state['input_file_count']==48
    result=dict(passed=True,full_planned_pairs=1696,cached_preRANSAC_rows=len(source),new_RANSAC_returned_rows=sum(r['NOM'] for r in rows),
        all_counts_target_deduplicated_after_strict3px=True,Recall_Precision_in_0_100=True,
        zero_correct_initial_pairs=sum(r['initial_correct_unique']==0 for r in rows),zero_denominator_scored_zero=True,
        max_RMSE_difference_vs_prior=max_rmse_diff,max_matrix_element_difference_vs_prior=max_matrix_diff,
        matrices_exactly_reproduced=True,RMSE_reproduced_within_1e_12=True,independently_recomputed_first_five=summary,
        fixed24_real_input_flop_records=24,serial_speed_records=360,speed_formula_verified=True,all_params_including_teacher=True,
        no_model_or_image_forward_in_this_audit=True,no_new_test_image_read=True)
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
