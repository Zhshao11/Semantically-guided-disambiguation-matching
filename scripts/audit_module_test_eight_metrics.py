"""Reconcile fixed test outputs without images, forwards, solvers or selection.

The unchanged supplied core generated results. This script independently checks
counts/arithmetic on saved real endpoints/matrices and combines seven metrics.
FPS stays disabled by the user's explicit instruction.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

KIT=Path(__file__).resolve().parents[1]/'artifacts/k4h1_independent_metrics_20261205/provided_toolkit'
sys.path.insert(0,str(KIT))
from registration_metrics import reference_support,filter_initial_matches,fixed_probes


def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    root=Path(a.root);out=Path(a.output);out.mkdir(exist_ok=True,parents=True)
    art=Path('artifacts/module_test_e4_eight_metrics_20261205');binding=read(art/'protocol_binding.json')
    plan=read(art/'module_test_plan.json')['module_test'];ids=[r['pair_id'] for r in plan];assert len(ids)==316
    fixed=read(art/'fixed24_module_val.json');assert len(set(fixed['pair_ids']))==24
    table=[];audits=[];detail=[]
    for method in ['B0','B1','B2','B3']:
        c=read(art/f'{method}.json');r=root/method;test=r/'test';res=read(r/'resources/resources.json')
        acc=read(test/'accuracy.json');rows=[json.loads(s) for s in (test/'per_pair.jsonl').read_text().splitlines()]
        ledger=[json.loads(s) for s in (test/'prediction_ledger.jsonl').read_text().splitlines()]
        assert [x['pair_id'] for x in rows]==ids==[x['pair_id'] for x in ledger]
        assert all(x['forward_count']==1 and x['index']==i for i,x in enumerate(ledger))
        assert acc['model_forwards']==316 and acc['checkpoint_sha256']==c['checkpoint_sha256']
        assert read(test/'test_completion.json')['status']=='completed'
        cache=test/'correspondences.npz';assert sha(cache)==acc['cache_sha256']
        with np.load(cache,allow_pickle=False) as z:
            assert z['pair_ids'].tolist()==ids
            source,target,scores,offsets=z['source'],z['target'],z['confidence'],z['offsets']
        errors=[];ncm=[];recall=[];precision=[]
        for i,(row,instance) in enumerate(zip(rows,plan)):
            lo,hi=offsets[i:i+2];mask0,mask1=reference_support(instance['A_forward'])
            s,t,_,raw_indices=filter_initial_matches(source[lo:hi],target[lo:hi],scores[lo:hi],mask0=mask0,mask1=mask1)
            assert raw_indices.tolist()==row['initial_indices_into_raw']
            assert len(s)==row['initial_matches']
            A=np.asarray(instance['A_forward']);err=np.linalg.norm(s@A[:,:2].T+A[:,2]-t,axis=1)
            indices=np.asarray(row['output_indices_into_initial'],np.int64)
            assert len(indices)==len(set(indices.tolist())) and (indices>=0).all() and (indices<len(s)).all()
            b=len(np.unique(t[err<3.],axis=0));correct=len(np.unique(t[indices][err[indices]<3.],axis=0));nom=len(indices)
            assert b==row['initial_correct_unique'] and correct==row['NCM'] and nom==row['NOM']
            assert 0<=correct<=b and correct<=nom
            rc=correct/b if b else 0.;pc=correct/nom if nom else 0.
            assert rc==row['Recall'] and pc==row['Precision']
            ncm.append(correct);recall.append(rc);precision.append(pc)
            probes,truth=fixed_probes(A,mask0=mask0,mask1=mask1);assert len(probes)==row['evaluation_points']
            if row['estimated_matrix'] is None:
                assert not row['solved'] and row['rmse_px'] is None and not row['success_at_5'] and nom==0
            else:
                estimate=np.asarray(row['estimated_matrix']);rmse=float(np.sqrt(np.mean(np.sum((probes@estimate[:,:2].T+estimate[:,2]-truth)**2,axis=-1))))
                assert abs(rmse-row['rmse_px'])<1e-12 and row['solved']
                assert row['success_at_5']==(rmse<5.) and nom>=6
                errors.append(rmse)
        first5=dict(SR_percent=100*sum(r['success_at_5'] for r in rows)/316,NCM=float(np.mean(ncm)),
            Recall_percent=100*float(np.mean(recall)),Precision_percent=100*float(np.mean(precision)),
            RMSE_pixel=float(np.mean(errors)) if errors else None)
        for name,value in first5.items():
            assert value is None and acc[name] is None or value is not None and abs(value-acc[name])<1e-12,(name,value,acc[name])
        assert res['speed'] is None and res['Speed']=='not_measured_user_disabled' and not res['settings']['FPS_enabled']
        assert res['sample_ids']==fixed['pair_ids'] and len(res['flops']['records'])==24
        assert [x['pair_id'] for x in res['flops']['records']]==fixed['pair_ids']
        assert all(x['opaque_FLOPs']==0 and x['total_FLOPs']>0 for x in res['flops']['records'])
        mean=float(np.mean([x['total_FLOPs'] for x in res['flops']['records']])/1e9)
        assert abs(mean-res['flops']['GFLOPs'])<1e-12
        for phase,path,files in [('test',test/'test_state_audit.json',632),('resources',r/'resources/resource_state_audit.json',48)]:
            state=read(path)
            assert state['model_state_digest_before']==state['model_state_digest_after']==c['model_state_digest']
            assert state['parameters_buffers_unchanged'] and state['all_eval'] and state['all_gradients_none']
            assert not state['optimizer_constructed'] and not state['training'] and not state['teacher']
            assert state['input_file_count']==files and state['checkpoint_sha256']==c['checkpoint_sha256']
        table.append({'Method':method,'Epoch':4,'SR (%)':acc['SR_percent'],'NCM':acc['NCM'],'Recall (%)':acc['Recall_percent'],
            'Precision (%)':acc['Precision_percent'],'RMSE (pixel)':acc['RMSE_pixel'],
            'Params (M)':res['parameters']['Params_M'],'GFLOPs':res['flops']['GFLOPs'],'Speed (FPS)':'not_measured_user_disabled'})
        audits.append(dict(method=method,passed=True,test_forward_calls=316,complete_denominator=316,full_role_and_order=True,
            counts_and_rmse_recomputed=True,no_forward_or_solver_in_audit=True,parameters_buffers_unchanged=True,
            source_checkpoint_sha256=c['checkpoint_sha256'],test_file_count=632,resource_file_count=48,
            real_resource_FLOPs_pairs=24,FPS_measured=False))
        detail.append(dict(method=method,successes=sum(x['success_at_5'] for x in rows),N=316,
            valid=acc['valid_estimates'],failed=acc['failed_estimates'],failure_status_counts=dict(Counter(x['filter_status'] for x in rows)),
            RMSE_median=acc['RMSE_median_pixel'],RMSE_P90=acc['RMSE_P90_pixel'],matching=acc['matching_details'],
            FLOPs_min=res['flops']['GFLOPs_min'],FLOPs_max=res['flops']['GFLOPs_max']))
    write(out/'main_table.json',table);write(out/'independent_audit.json',dict(passed=True,methods=audits,FPS_disabled_by_user=True))
    write(out/'result_details.json',detail)
    with (out/'main_table.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    print(json.dumps(dict(passed=True,methods=4,test_forwards_each=316,metric_rows=table,FPS_disabled=True),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
