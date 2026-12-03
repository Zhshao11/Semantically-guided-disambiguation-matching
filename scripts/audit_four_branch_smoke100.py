"""Read-only audit of completed smoke checkpoints/logs. Never builds an optimizer."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from sdgm.four_branch_smoke_audit import compare_states, object_digest


def read(path):return json.loads(Path(path).read_text())


def distribution(values):
    a=np.asarray(values,dtype=float)
    assert np.isfinite(a).all()
    if not len(a):return dict(count=0,mean=None,median=None,p90=None,p95=None)
    return dict(count=len(a),mean=float(a.mean()),median=float(np.quantile(a,.5)),p90=float(np.quantile(a,.9)),p95=float(np.quantile(a,.95)))


def monitor_summary(monitor,threshold):
    branches=[];flat=[]
    for batch in monitor['batches']:
        for sid,pair in zip(batch['sample_ids'],batch['common_gt_domain']['rows']):
            for branch in pair['branches']:
                flat.append(dict(sample_id=sid,update=monitor['update'],valid_controls=pair['valid_controls'],winner=pair['winner']+1,**branch))
    for h in range(4):
        records=[row for row in flat if row['branch']==h+1]
        values={}
        for mode in ['soft','hard']:
            errors=[row[mode+'_gt']['rmse_px'] for row in records if row[mode+'_gt'] is not None]
            values[mode]=dict(valid_count=sum(row[mode+'_valid'] for row in records),pair_denominator=8,
                success_count=sum(row[mode+'_gt'] is not None and row[mode+'_gt']['rmse_px']<=threshold for row in records),
                success_rate=sum(row[mode+'_gt'] is not None and row[mode+'_gt']['rmse_px']<=threshold for row in records)/8,
                error_rmse_px=distribution(errors))
        weights=[batch['branches'][h]['source_denominator'] for batch in monitor['batches']]
        rejection=sum(batch['branches'][h]['reject_fraction']*weight for batch,weight in zip(monitor['batches'],weights))/sum(weights)
        branches.append(dict(branch=h+1,**values,reject_fraction=rejection,
            soft_hard_rmse_px=distribution([row['soft_hard']['rmse_px'] for row in records if row['soft_hard']]),
            max_candidate_probability_mean=float(np.mean([row['max_candidate_probability']['mean'] for row in records])),
            null_probability_mean=float(np.mean([row['null_probability']['mean'] for row in records])),
            soft_support=distribution([row['soft_support_and_coverage']['accepted_sources'] for row in records]),
            hard_support=distribution([row['hard_support_and_coverage']['accepted_sources'] for row in records]),
            soft_source_coverage=distribution([row['soft_support_and_coverage']['source_coverage'] for row in records]),
            hard_source_coverage=distribution([row['hard_support_and_coverage']['source_coverage'] for row in records]),
            soft_target_coverage=distribution([row['soft_support_and_coverage']['target_coverage'] for row in records]),
            hard_target_coverage=distribution([row['hard_support_and_coverage']['target_coverage'] for row in records]),
            wins=sum(batch['branches'][h]['wins'] for batch in monitor['batches']),
            query_gradient_norms=[batch['query_gradients']['query_gradient_norm'][h] for batch in monitor['batches']]))
    pairs=[]
    for index in range(6):
        rows=[batch['pairwise_common_domain'][index] for batch in monitor['batches']]
        pairs.append(dict(branches=rows[0]['branches'],source_selection_agreement=distribution([v for row in rows for v in row['source_selection_agreement'] if v is not None]),
            edge_jaccard=distribution([v for row in rows for v in row['edge_jaccard'] if v is not None]),
            transform_rmse_px=distribution([v for row in rows for v,valid in zip(row['transform_rmse_px'],row['transform_available']) if valid])))
    return dict(update=monitor['update'],branches=branches,pairwise=pairs,loss_mean=float(np.mean([batch['loss'] for batch in monitor['batches']])),
        loss_components_mean={name:float(np.mean([batch['losses'][name] for batch in monitor['batches']])) for name in monitor['batches'][0]['losses']},
        parameter_changes=monitor['parameter_changes']),flat


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='artifacts/four_branch_smoke100_20261203')
    args=parser.parse_args();root=Path(args.root);run=root/'run'
    def forbid_optimizer(*args,**kw):raise RuntimeError('Read-only audit cannot construct an optimizer')
    torch.optim.Optimizer.__init__=forbid_optimizer
    remote=read(root/'remote_output_hashes.json')
    for name,expected in remote.items():
        path=run/name
        assert path.stat().st_size==expected['bytes']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected['sha256'],name
    completion=read(run/'completion.json');start=read(run/'start_receipt.json');cfg=read(run/'locked_config.json')
    assert completion['status']=='complete' and completion['main_progress']==dict(loops=100,actual_updates=100,natural_skips=0)
    assert completion['counters']['main_optimizer_step_hooks']==100
    assert completion['counters']['replay_actual_updates']==completion['counters']['replay_optimizer_step_hooks']==2
    assert completion['counters']['manual_probe_loops']==1 and completion['counters']['manual_probe_updates']==0
    rows=[json.loads(line) for line in (run/'main.jsonl').read_text().splitlines()]
    assert len(rows)==100
    for index,row in enumerate(rows):
        assert row['loops']==row['actual_updates']==row['optimizer_step_hooks']==index+1
        assert row['natural_skips']==0 and not row['skipped']
        assert row['batch_index']==index%4
        assert row['candidate_fingerprint']==completion['candidate_fingerprints'][str(index%4)]
        assert np.isfinite(row['loss'])
        assert all(np.isfinite(v) for v in row['query_gradients']['query_gradient_norm'])
    progress=dict(loops=100,actual_updates=100,natural_skips=0)
    initial=torch.load(run/'initial.pt',map_location='cpu',weights_only=False)
    final=torch.load(run/'final_main.pt',map_location='cpu',weights_only=False)
    at100=torch.load(run/'main_100.pt',map_location='cpu',weights_only=False)
    assert initial['progress']==dict(loops=0,actual_updates=0,natural_skips=0)
    assert not initial['optimizer']['state']
    assert final['progress']==at100['progress']==progress
    assert object_digest(final['model'])==object_digest(at100['model'])
    assert object_digest(final['optimizer'])==object_digest(at100['optimizer'])
    assert object_digest(initial['model'])==start['initial_model_digest']
    assert initial['config']==final['config']==cfg
    assert initial['sources']==final['sources']==start['sources']
    for update in [25,50,75,100]:
        checkpoint=torch.load(run/('main_%03d.pt'%update),map_location='cpu',weights_only=False)
        assert checkpoint['progress']==dict(loops=update,actual_updates=update,natural_skips=0)
        assert all(int(value['step'])==update for value in checkpoint['optimizer']['state'].values())
    optimizer_steps=[int(value['step']) for value in final['optimizer']['state'].values()]
    assert optimizer_steps and min(optimizer_steps)==max(optimizer_steps)==100
    query_delta=(final['model']['generator']['queries'].double()-initial['model']['generator']['queries'].double()).norm(dim=-1)
    assert (query_delta>0).all()
    np.testing.assert_allclose(query_delta.numpy(),completion['queries_parameter_delta_l2'],rtol=1e-12,atol=1e-12)
    changes=read(run/'parameter_changes.json')
    for name,record in changes['parameters'].items():
        part,key=name.split('.',1)
        delta=final['model'][part][key].double()-initial['model'][part][key].double()
        np.testing.assert_allclose(float(delta.norm()),record['l2'],rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(float(delta.abs().max()),record['max_abs'],rtol=1e-12,atol=1e-12)
    assert torch.equal(final['model']['generator']['fixed_preferences'],initial['model']['generator']['fixed_preferences'])
    assert completion['frozen_before']==completion['frozen_after']==initial['frozen_state_hashes']==final['frozen_state_hashes']
    assert not completion['access']['denied'] and len(completion['access']['opened'])==18
    assert completion['access']['validation_or_sealed_reads']==0 and not completion['full_training_started']
    probe=read(run/'unsupervised_probe.json')
    assert probe['optimizer_has_warmed_momentum'] and probe['optimizer_step_hook_delta']==0
    assert probe['model_digest_before']==probe['model_digest_after']
    assert probe['optimizer_digest_before']==probe['optimizer_digest_after']
    assert all(value==0 for value in probe['all_losses'].values())
    continuous=torch.load(run/'continuous_after_resume_steps.pt',map_location='cpu',weights_only=False)
    replay=torch.load(run/'replay_after_resume_steps.pt',map_location='cpu',weights_only=False)
    tolerance=cfg['smoke']['replay_comparison']
    restored=dict(model=compare_states(continuous['model'],replay['model'],tolerance['atol'],tolerance['rtol']),
        optimizer=compare_states(continuous['optimizer'],replay['optimizer'],tolerance['atol'],tolerance['rtol']))
    assert continuous['progress']==replay['progress']==dict(loops=52,actual_updates=52,natural_skips=0)
    assert continuous['data_schedule']==replay['data_schedule']
    assert object_digest(continuous['rng'])==object_digest(replay['rng'])
    monitors={};all_flat=[]
    for update in [0,100]:
        monitors[str(update)],flat=monitor_summary(read(run/('monitor_%03d.json'%update)),start['generator_config']['evaluation']['success_rmse_px'])
        all_flat.extend(flat)
    raw_monitors=[read(run/('monitor_%03d.json'%update)) for update in [0,100]]
    for first,second in zip(raw_monitors[0]['batches'],raw_monitors[1]['batches']):
        for key in ['batch_index','sample_ids','candidate_methods','candidate_fingerprint','control_valid']:
            assert first[key]==second[key],key
    with (root/'monitor_pairwise.csv').open('w',newline='') as file:
        columns=['update','sample_id','branch','winner','valid_controls','soft_valid','hard_valid','soft_gt_rmse_px','hard_gt_rmse_px','soft_hard_rmse_px','max_candidate_probability_mean','null_probability_mean','soft_support','hard_support','soft_source_coverage','hard_source_coverage','soft_target_coverage','hard_target_coverage']
        writer=csv.DictWriter(file,fieldnames=columns,lineterminator='\n');writer.writeheader()
        for row in all_flat:
            writer.writerow(dict(update=row['update'],sample_id=row['sample_id'],branch=row['branch'],winner=row['winner'],valid_controls=row['valid_controls'],
                soft_valid=row['soft_valid'],hard_valid=row['hard_valid'],soft_gt_rmse_px=None if row['soft_gt'] is None else row['soft_gt']['rmse_px'],
                hard_gt_rmse_px=None if row['hard_gt'] is None else row['hard_gt']['rmse_px'],soft_hard_rmse_px=None if row['soft_hard'] is None else row['soft_hard']['rmse_px'],
                max_candidate_probability_mean=row['max_candidate_probability']['mean'],null_probability_mean=row['null_probability']['mean'],
                soft_support=row['soft_support_and_coverage']['accepted_sources'],hard_support=row['hard_support_and_coverage']['accepted_sources'],
                soft_source_coverage=row['soft_support_and_coverage']['source_coverage'],hard_source_coverage=row['hard_support_and_coverage']['source_coverage'],
                soft_target_coverage=row['soft_support_and_coverage']['target_coverage'],hard_target_coverage=row['hard_support_and_coverage']['target_coverage']))
    groups={}
    for name in rows[0]['gradient_groups']:
        values=[row['gradient_groups'][name]['norm'] for row in rows]
        group_delta=[]
        prefix='sar_adapter.' if name=='sar_adapter' else 'generator.'+name
        for key,value in read(run/'parameter_changes.json')['parameters'].items():
            if key==prefix or key.startswith(prefix+'.'):group_delta.append(value['l2'])
        # sar_adapter prefix already includes its trailing dot.
        if name=='sar_adapter':group_delta=[v['l2'] for k,v in read(run/'parameter_changes.json')['parameters'].items() if k.startswith('sar_adapter.')]
        groups[name]=dict(nonzero_gradient_updates=sum(value>0 for value in values),gradient_norm=distribution(values),
            actual_parameter_delta_l2=sum(value**2 for value in group_delta)**.5)
        assert groups[name]['actual_parameter_delta_l2']>0,name
    synthetic=[json.loads(line) for line in (root/'synthetic_test_updates.jsonl').read_text().splitlines()]
    assert len(synthetic)==3
    summary=dict(status='verified_complete',main=completion['main_progress'],counters=completion['counters'],
        real_GPU_optimizer_updates=dict(main=100,restoration_replay=2,artificial_unsupervised=0,total=102),
        synthetic_CPU_unit_test_updates=3,main_optimizer_state_steps=distribution(optimizer_steps),
        query_delta_l2=query_delta.tolist(),queries_with_nonzero_gradient_updates=[sum(row['query_gradients']['query_gradient_norm'][h]>0 for row in rows) for h in range(4)],
        main_cumulative_wins=[sum(row['branches'][h]['wins'] for row in rows) for h in range(4)],
        major_modules=groups,restore_comparison=restored,monitors=monitors,
        frozen_unchanged=True,unsupervised_probe_verified=True,remote_output_hashes_match=True,
        update_logs_and_checkpoints_verified=True,validation_or_sealed_reads=0,
        seconds=completion['seconds'],peak_cuda_allocated_bytes=completion['peak_cuda_allocated_bytes'],
        interpretation='fixed8 training pairs repeatedly presented; engineering smoke only, not generalization or diversity evidence')
    (root/'audit_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(status='verified_complete',main_updates=100,replay_updates=2,synthetic_test_updates=3,
        cumulative_wins=summary['main_cumulative_wins'],query_delta_l2=summary['query_delta_l2']),ensure_ascii=False))


if __name__=='__main__':main()
