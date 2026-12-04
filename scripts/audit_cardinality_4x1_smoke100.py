"""Read cached smoke evidence; no images, model forward, fit, or update."""
import json
from pathlib import Path

import numpy as np
import torch

from sdgm.cardinality_control import sha256
from sdgm.four_branch_smoke_audit import object_digest,compare_states

ROOT=Path('artifacts/cardinality_4x1_smoke100_20261204')

def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(v) for v in Path(p).read_text().splitlines()]
def load(p):return torch.load(p,map_location='cpu',weights_only=False)


def main():
    root=ROOT;run=root/'run';receipt=read(root/'recovery/completion.json');cfg=read(run/'locked_config.json')
    assert receipt['status']=='complete_and_stopped_for_review'
    assert receipt['main_progress']==dict(loops=100,actual_updates=100,natural_skips=0)
    counts=receipt['counts'];assert counts['main_step_hooks']==100
    assert counts['replay_actual_updates']==counts['replay_step_hooks']==2
    assert counts['manual_probe_updates']==counts['replay_skips']==counts['amp_overflow_skips']==0
    assert counts['other_failures']==1 and receipt['post100_audit_exception_preserved']
    assert counts['manual_probe_loops']==counts['manual_probe_skips']==1
    assert receipt['total_real_optimizer_updates']==102 and not receipt['formal_training_started']
    assert receipt['frozen_before']==receipt['frozen_after'] and receipt['frozen_eval_no_grad'] and receipt['all_gradients_cleared']
    assert receipt['development_or_sealed_images_read']==0 and len(receipt['opened_training_images'])==16 and not receipt['denied_reads']
    assert receipt['calls']['stage256_calls']==0
    loads=read(run/'frozen_tensor_load_audit.json');assert loads['all_exact'] and len(loads['tensors'])==264
    assert all(t['exact'] and t['reference_sha256']==t['loaded_sha256'] for t in loads['tensors'])
    for name,entry in read(root/'result_hashes.json').items():
        assert sha256(root/name)==entry['sha256'] and (root/name).stat().st_size==entry['bytes'],name
    archive=rows('artifacts/cardinality_4x1_real_zero_20261204/run/batches.jsonl')
    candidate_hashes=[r['input_candidate_fingerprint'] for r in archive]
    main_rows=rows(run/'main.jsonl');assert len(main_rows)==100
    for index,row in enumerate(main_rows):
        assert row['loops']==row['actual_updates']==row['step_hooks']==row['scheduler_last_epoch']==index+1
        assert row['natural_skips']==0 and not row['skipped'] and row['batch_index']==index%4
        assert row['candidate_fingerprint']==row['full_candidate_fingerprint']==candidate_hashes[index%4]
        assert row['lr']==.001 and np.isfinite(row['loss'])
        assert all(g['finite'] and np.isfinite(g['norm']) for g in row['gradient_groups'].values())
    group_delta=read(root/'recovery/module_parameter_changes.json');assert all(d>0 for d in group_delta.values())
    assert all(any(r['gradient_groups'][name]['norm']>0 for r in main_rows) for name in group_delta)
    initial=load(run/'initial.pt');endpoint=load(run/'endpoint_100.pt');final=load(root/'recovery/final_main.pt')
    reference=load('artifacts/cardinality_4x1_20261203/initial.pt')
    assert object_digest(initial['model'])==object_digest(reference['model'])
    assert initial['progress']['actual_updates']==0 and not initial['optimizer']['state']
    for k in ['model','optimizer','scheduler','rng','progress','data_schedule']:
        assert object_digest(endpoint[k])==object_digest(final[k]),k
    for n in [25,50,52,75,100]:
        p=load(run/('main_%03d.pt'%n));assert p['progress']['actual_updates']==n and p['scheduler']['last_epoch']==n
        assert p['data_schedule']['next_batch_index']==p['progress']['loops']%4
        assert p['data_schedule']['candidate_hashes']==candidate_hashes
        assert all(0<int(s['step'])<=n for s in p['optimizer']['state'].values())
        assert p['frozen_state_hashes']==receipt['frozen_before'] and p['amp'] is False and p['scaler'] is None
    changes=read(run/'parameter_changes.json');assert changes['queries_row_delta_l2'][0]>0
    for part in initial['model']:
        for name,value in initial['model'][part].items():
            key=part+'.'+name
            if key not in changes['parameters']:continue
            delta=endpoint['model'][part][name].double()-value.double()
            np.testing.assert_allclose(float(delta.norm()),changes['parameters'][key]['l2'],atol=1e-12,rtol=1e-12)
    probe=read(run/'unsupervised_probe.json');assert probe['passed'] and probe['optimizer_has_warmed_momentum']
    assert probe['model_before']==probe['model_after'] and probe['optimizer_before']==probe['optimizer_after']
    assert probe['optimizer_step_hook_delta']==0 and probe['all_components_zero'] and probe['scheduler_unchanged']
    assert probe['separate_probe_progress']==dict(loops=1,actual_updates=0,natural_skips=1)
    continuous=load(run/'main_052.pt');replay=load(root/'recovery/replay_052.pt');tol=cfg['smoke']['replay_comparison']
    comparisons={k:compare_states(continuous[k],replay[k],tol['atol'],tol['rtol']) for k in ['model','optimizer','scheduler']}
    for k in ['progress','data_schedule','rng']:assert object_digest(continuous[k])==object_digest(replay[k]),k
    replays=rows(root/'recovery/replay.jsonl');assert len(replays)==2
    for expected,actual in zip(main_rows[50:52],replays):
        for k in ['sample_ids','candidate_methods','candidate_fingerprint','batch_index']:assert expected[k]==actual[k]
        np.testing.assert_allclose(expected['loss'],actual['loss'],atol=tol['loss_atol'],rtol=tol['loss_rtol'])
    summaries=[];pair_rows={}
    for update in [0,100]:
        directory=run/('monitor_%03d'%update);records=rows(directory/'pairs.jsonl');assert len(records)==8
        for p in records:
            path=directory/p['arrays'];assert sha256(path)==p['arrays_sha256']
            with np.load(path,allow_pickle=False) as f:a={k:f[k] for k in f.files}
            control=a['control_xy'][a['control_valid']].astype(float);gt=a['gt_transform'].astype(float)
            truth=control@gt[:2,:2].T+gt[:2,2]
            projected={name:control@a[name+'_transform'][:,:2].astype(float).T+a[name+'_transform'][:,2] for name in ['soft','coarse','final']}
            for stage,error_key,valid_key in [('soft','soft_GT_RMSE_px','soft_valid'),('coarse','hard_GT_RMSE_px','coarse_valid'),('final','final_GT_RMSE_px','final_valid')]:
                if p[valid_key]:
                    error=float(np.sqrt(np.mean(np.sum((projected[stage]-truth)**2,axis=-1))))
                    np.testing.assert_allclose(error,p[error_key],atol=1e-6,rtol=1e-6)
                else:assert p[error_key] is None
            if p['coarse_valid'] and p['soft_valid']:
                gap=float(np.sqrt(np.mean(np.sum((projected['soft']-projected['coarse'])**2,axis=-1))))
                np.testing.assert_allclose(gap,p['soft_hard_RMSE_px'],atol=1e-6,rtol=1e-6)
            choice=a['probability'].argmax(-1);accepted=a['selected_valid']
            assert np.all(choice[accepted]<4) and np.all(a['selected_candidate'][~accepted]==-1)
            assert np.all(a['candidate_valid'][np.where(accepted)[0],choice[accepted]])
            assert p['accepted_coarse_sources']==int(accepted.sum())
            assert p['fit_inputs']==int(a['fit_accepted'].sum()) and p['backend_inliers']==int(a['backend_inliers'].sum())
            assert not (a['backend_inliers']&~a['fit_accepted']).any()
            assert p['coarse_success']==bool(p['coarse_valid'] and p['hard_GT_RMSE_px'] is not None and p['hard_GT_RMSE_px']<=3)
            assert p['final_success']==bool(p['final_valid'] and p['final_GT_RMSE_px'] is not None and p['final_GT_RMSE_px']<=3)
        pair_rows[update]=records
        summaries.append(dict(update=update,pairs=8,coarse_valid=sum(p['coarse_valid'] for p in records),final_valid=sum(p['final_valid'] for p in records),
            coarse_success=sum(p['coarse_success'] for p in records),final_success=sum(p['final_success'] for p in records)))
    for p,q in zip(pair_rows[0],pair_rows[100]):
        assert p['sample_id']==q['sample_id'] and p['source_group_id']==q['source_group_id']
        with np.load(run/'monitor_000'/p['arrays']) as a,np.load(run/'monitor_100'/q['arrays']) as b:
            for k in ['source_xy','candidate_xy','candidate_valid','gt_transform','control_xy','control_valid']:np.testing.assert_array_equal(a[k],b[k])
    result=dict(passed=True,main_updates=100,replay_updates=2,manual_probe_updates=0,unit_test_updates=0,
        source_images_read=0,additional_forward_or_fit_or_update=0,frozen_exact_states=264,gradient_module_groups=len(group_delta),
        module_parameter_changes=group_delta,query_delta_l2=changes['queries_row_delta_l2'],resume=comparisons,
        main_endpoint_exactly_restored_after_probe=True,monitor=summaries)
    (root/'tests/independent_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
