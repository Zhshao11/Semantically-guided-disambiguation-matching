"""Read-only audit and paired family-bootstrap report of frozen four-slot localization."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from scripts.audit_four_branch_formal import dist


def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()]
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def rmse(m,v,xy,mask,gt):
    truth=xy@gt[:2,:2].T+gt[:2,2]
    result=[]
    for h in range(4):
        if not v[h] or not mask.any() or not np.isfinite(m[h]).all():result.append(None);continue
        target=xy@m[h,:,:2].T+m[h,:,2]
        result.append(float(np.sqrt(np.mean(np.sum((target[mask]-truth[mask])**2,axis=-1)))))
    return result


def paired_bootstrap(old,new,groups,seed,replicates):
    families=sorted(set(groups));family_index={f:i for i,f in enumerate(families)}
    n=np.zeros(len(families),int);delta=np.zeros((len(families),old.shape[1]),int)
    for i,g in enumerate(groups):
        k=family_index[g];n[k]+=1;delta[k]+=new[i].astype(int)-old[i].astype(int)
    draw=np.random.default_rng(seed).integers(0,len(families),size=(replicates,len(families)))
    differences=100*delta[draw].sum(1)/n[draw].sum(1)[:,None]
    return dict(seed=seed,replicates=replicates,unit='source_group_id',families=len(families),percentile=[2.5,97.5],
        interval95_pp=np.percentile(differences,[2.5,97.5],axis=0).T.tolist(),
        resample_index_sha256=hashlib.sha256(draw.tobytes()).hexdigest(),same_resamples_for_all_slots_and_union=True,
        interpretation='paired source-family conditional sampling interval, one model seed; no multiplicity correction or training-seed/geographic-independence claim')


def transitions(old,new):
    return dict(success_to_success=int((old&new).sum()),failure_to_success=int((~old&new).sum()),
        success_to_failure=int((old&~new).sum()),failure_to_failure=int((~old&~new).sum()),
        net_success=int(new.sum()-old.sum()))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('artifacts/four_branch_localization_20261203'))
    a=p.parse_args();root=a.root;run=root/'run';ev=run/'evaluation';out=root/'analysis';out.mkdir(exist_ok=True)
    completion=read(ev/'completion.json');cfg=read(run/'evaluate_locked_config.json');source=read(run/'evaluate_execution_source.json')
    assert completion['status']=='complete_and_stopped' and completion['pairs']==952
    assert completion['updates']==completion['backward_calls']==0 and not completion['optimizer_created']
    assert completion['frozen_before']==completion['frozen_after'] and completion['projection_unchanged'] and completion['sources_unchanged']
    assert not completion['denied'] and completion['sealed_reads']==completion['other_generator_baselines']==0
    rs=rows(ev/'pairs.jsonl');ref=rows(run/'coarse_replay/pairs.jsonl')
    assert len(rs)==len(ref)==952 and len({r['source_group_id'] for r in rs})==238
    assert sha(run/'coarse_replay/pairs.jsonl')==cfg['locked_coarse_reference']['sha256']==completion['coarse_reference_file_sha256']
    count_keys=['locator_inputs','stage64_active','stage128_active','localized_correspondences','fit_inputs','backend_inliers']
    stage_counts=[{k:0 for k in count_keys} for h in range(4)]
    coarse_errors=[];final_errors=[];conditional=[];finite_flags=[];branch_valid=[];fit_reasons=[Counter() for _ in range(4)]
    stage_errors={k:[[] for _ in range(4)] for k in ['initial','stage64','stage128','original_chosen']}
    for index,(r,reference) in enumerate(zip(rs,ref)):
        assert r['sample_id']==reference['sample_id'] and r['source_group_id']==reference['source_group_id']
        assert r['coarse_transform']==reference['coarse_transform'] and r['coarse_valid']==reference['coarse_valid']
        assert r['candidate_fingerprint']==reference['candidate_fingerprint'] and r['domain_fingerprint']==reference['domain_fingerprint']
        path=ev/r['diagnostic_arrays'];assert sha(path)==r['arrays_sha256']
        with np.load(path,allow_pickle=False) as pack:a={k:pack[k] for k in pack.files}
        assert a['coarse_transform'].shape==a['final_transform'].shape==(4,2,3)
        assert np.array_equal(a['coarse_transform'],r['coarse_transform']) and np.array_equal(a['final_transform'],r['final_transform'])
        assert np.array_equal(a['coarse_valid'],r['coarse_valid']) and np.array_equal(a['final_valid'],r['final_valid'])
        # Assert every branch actually used its locked affine and own source mask.
        predicted=np.einsum('hij,nj->hni',a['coarse_transform'][:,:,:2],a['source_xy'])+a['coarse_transform'][:,:,2][:,None]
        np.testing.assert_allclose(a['initial_query_xy'],predicted,atol=1e-5,rtol=1e-6)
        assert np.array_equal(a['locator_input_valid'],a['generator_selected_valid']&a['source_valid'][None])
        assert not (a['fit_accepted']&~a['locator_valid']).any()
        assert not (a['backend_inliers']&~a['fit_accepted']).any()
        assert not (a['fit_accepted']&(a['locator_probability']<.5)).any()
        for field,valid_field,record_field in [('coarse_transform','coarse_valid','coarse_error'),('final_transform','final_valid','final_error'),('refit_before_transform','refit_before_valid','conditional_refit_error')]:
            calculated=rmse(a[field].astype(float),a[valid_field],a['control_xy'].astype(float),a['control_valid'],a['gt_transform'].astype(float))
            for x,y in zip(calculated,r[record_field]):
                if x is None or y is None:assert x==y
                else:np.testing.assert_allclose(x,y,atol=1e-9,rtol=1e-9)
        old=[v and e is not None and e<=3 for v,e in zip(r['coarse_valid'],r['coarse_error'])]
        new=[v and e is not None and e<=3 for v,e in zip(r['final_valid'],r['final_error'])]
        assert old==r['coarse_success'] and new==r['final_success'] and old==reference['coarse_success']
        coarse_errors.append(r['coarse_error']);final_errors.append(r['final_error']);conditional.append(r['conditional_refit_error'])
        finite_flags.append(np.isfinite(a['final_transform']).all((1,2)));branch_valid.append(a['final_valid'])
        truth=a['source_xy'].astype(float)@a['gt_transform'][:2,:2].astype(float).T+a['gt_transform'][:2,2]
        # Point diagnostics use same input-valid source rows, within original GT bounds;
        # these are NOT the17x17 registration metric and not visibility-certified.
        keep=a['locator_input_valid']&np.isfinite(truth).all(-1)[None]&(truth>=0).all(-1)[None]&(truth<=255).all(-1)[None]
        for h,s in enumerate(r['stages']):
            assert s['branch']==h+1 and s['locator_inputs']==int(a['locator_input_valid'][h].sum())
            assert s['localized_correspondences']==int(a['locator_valid'][h].sum()) and s['fit_inputs']==int(a['fit_accepted'][h].sum())
            assert s['backend_fit_success']==bool(a['final_valid'][h])
            stage_counts[h]['locator_inputs']+=s['locator_inputs'];stage_counts[h]['stage64_active']+=int(a['locator_stage4_active'][h].sum())
            stage_counts[h]['stage128_active']+=int(a['locator_stage2_active'][h].sum());stage_counts[h]['localized_correspondences']+=s['localized_correspondences']
            stage_counts[h]['fit_inputs']+=s['fit_inputs'];stage_counts[h]['backend_inliers']+=int(a['backend_inliers'][h].sum())
            fit_reasons[h][s['fit_status']]+=1
            common=keep[h]&a['locator_valid'][h]
            for label,key in [('initial','initial_query_xy'),('stage64','locator_first'),('stage128','locator_refined'),('original_chosen','original_selected_xy')]:
                stage_errors[label][h].extend(np.linalg.norm(a[key][h,common]-truth[common],axis=-1).tolist())
    old=np.array([r['coarse_success'] for r in rs],bool);new=np.array([r['final_success'] for r in rs],bool)
    assert old.sum(0).tolist()==[337,536,500,445] and int(old.any(1).sum())==601
    boot=paired_bootstrap(np.c_[old,old.any(1)],np.c_[new,new.any(1)],[r['source_group_id'] for r in rs],cfg['bootstrap']['seed'],cfg['bootstrap']['replicates'])
    table=[];branch_valid=np.array(branch_valid);finite_flags=np.array(finite_flags)
    for h in range(4):
        both=[i for i,r in enumerate(rs) if r['coarse_valid'][h] and r['final_valid'][h] and r['coarse_error'][h] is not None and r['final_error'][h] is not None]
        changes=[rs[i]['final_error'][h]-rs[i]['coarse_error'][h] for i in both]
        statuses=[r['stages'][h] for r in rs]
        row=dict(branch=h+1,pairs=952,coarse_success=int(old[:,h].sum()),coarse_success_rate=float(old[:,h].mean()),
            final_success=int(new[:,h].sum()),final_success_rate=float(new[:,h].mean()),**transitions(old[:,h],new[:,h]),
            final_valid_count=int(branch_valid[:,h].sum()),final_valid_rate=float(branch_valid[:,h].mean()),
            success_change_pp=100*float(new[:,h].mean()-old[:,h].mean()),success_change_interval95_pp=boot['interval95_pp'][h],
            coarse_error_px=dist([r['coarse_error'][h] for r in rs]),final_error_px=dist([r['final_error'][h] for r in rs]),
            paired_both_valid_count=len(both),paired_final_minus_coarse_error_px=dist(changes),
            paired_improved=sum(x< -1e-4 for x in changes),paired_worsened=sum(x>1e-4 for x in changes),paired_unchanged=sum(abs(x)<=1e-4 for x in changes),
            invalid_final_count=int((~branch_valid[:,h]).sum()),nonfinite_final_count=int((~finite_flags[:,h]).sum()),
            localization_completed_pairs=sum(s['localization_completed'] for s in statuses),
            localization_no_valid_correspondences_pairs=sum(s['localized_correspondences']==0 for s in statuses),
            fit_eligible_pairs=sum(s['fit_eligible'] for s in statuses),backend_called_pairs=sum(s['backend_called'] for s in statuses),
            backend_success_pairs=sum(s['backend_fit_success'] for s in statuses),fit_reason_counts=dict(fit_reasons[h]),
            failure_reason_counts=dict(Counter(r['failure_reason'][h] or 'success' for r in rs)),stage_correspondence_counts=stage_counts[h],
            point_diagnostics_common_count=len(stage_errors['initial'][h]),
            point_diagnostics={k:dist(v[h]) for k,v in stage_errors.items()},
            conditional_refit_success=sum(r['conditional_refit_valid'][h] and r['conditional_refit_error'][h] is not None and r['conditional_refit_error'][h]<=3 for r in rs),
            conditional_refit_error_px=dist([r['conditional_refit_error'][h] for r in rs]))
        table.append(row)
    union=dict(pairs=952,coarse_success=int(old.any(1).sum()),final_success=int(new.any(1).sum()),**transitions(old.any(1),new.any(1)),
        success_change_pp=100*float(new.any(1).mean()-old.any(1).mean()),success_change_interval95_pp=boot['interval95_pp'][4],offline_set_upper_bound=True)
    times=[r['timing'] for i,r in enumerate(rs) if i%cfg['batch_size']==0]
    timing=dict(full_four_branch_seconds_per_pair_amortized=dist([t['four_branch_primary_seconds_per_pair_amortized'] for t in times]),
        primary_total_seconds=sum(t['full_batch_primary_seconds'] for t in times),
        conditional_refit_total_seconds=sum(t['conditional_refit_seconds'] for t in times),
        reference_check_total_seconds=sum(t['reference_check_seconds'] for t in times),
        peak_cuda_allocated_bytes=max(t['peak_cuda_allocated_bytes'] for t in times),batches=len(times),pairs=952,warmup_pairs=2,
        shared_encoding=True,serial_branches=True,batch_size=2,scope=cfg['timing'])
    assert completion['primary_backend_calls']==sum(r['backend_called_pairs'] for r in table)
    summary=dict(status='readonly_audit_passed',execution_commit=source['execution_commit'],reference=cfg['locked_coarse_reference'],
        branches=table,union=union,bootstrap=boot,timing=timing,coarse_locked_reference_exact=True,stored_metric_recomputed=True,
        parameters_and_buffers_unchanged=True,optimizer_created=False,updates=0,backward_calls=0,all952_array_hashes_verified=True,
        source_groups=238,completion_sha256=sha(ev/'completion.json'),pairs_sha256=sha(ev/'pairs.jsonl'),
        historical_coarse_matrix_elementwise_equivalence_unverifiable=True,
        point_diagnostics_domain='same generator-accepted source rows with GT within256 bounds AND final local validity; no target native support certification; not17x17 registration metric')
    write(out/'summary.json',summary)
    with (out/'transitions.jsonl').open('w') as f:
        for r in rs:
            item={k:r[k] for k in ['sample_id','source_group_id','coarse_error','final_error','coarse_valid','final_valid','coarse_success','final_success','failure_reason','conditional_refit_error']}
            item['transition']=['success_to_success' if o and n else 'success_to_failure' if o else 'failure_to_success' if n else 'failure_to_failure' for o,n in zip(r['coarse_success'],r['final_success'])]
            item['diagnostic_arrays']=r['diagnostic_arrays'];f.write(json.dumps(item,allow_nan=False)+'\n')
    print(json.dumps(dict(status=summary['status'],coarse_success=old.sum(0).tolist(),final_success=new.sum(0).tolist(),union=union,
        final_valid=branch_valid.sum(0).tolist(),timing_ms=timing['full_four_branch_seconds_per_pair_amortized']['mean']*1000)))


if __name__=='__main__':main()
