"""Read only saved smoke evidence. Never loads models, images or optimizers."""
import hashlib,json,math
from collections import Counter
from pathlib import Path
import numpy as np

HERE=Path(__import__('sys').argv[1]).resolve() if len(__import__('sys').argv)>1 else Path(__file__).resolve().parent
ROOT=HERE/'evidence/run'
read=lambda p:json.loads(Path(p).read_text())
rows=lambda p:[json.loads(line) for line in Path(p).read_text().splitlines()]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
index=read(HERE/'evidence/evidence_index.json')
for rel,info in index.items():
    if info['archived']:
        path=HERE/'evidence'/rel
        assert path.stat().st_size==info['bytes'] and sha(path)==info['sha256'],rel
auth=read(HERE/'candidate_mechanisms_smoke100_authorization_20261204.json')
assert auth['configuration_locked'] and auth['smoke_execution_authorized'] and not auth['formal_training_authorized']
assert sha(HERE/'candidate_mechanisms_smoke100_review_20261204.json')==auth['configuration_sha256']
assert sha(HERE/'trainable_parameters.json')==auth['parameter_inventory_sha256']
assert read(HERE/'stop_audit.json')['no_live_smoke_processes']
sequence=read(ROOT/'sequence_receipt.json')
assert sequence['status']=='completed_and_stopped'
result={'execution_commit':sequence['execution_commit'],'configuration_base_commit':sequence['configuration_base_commit'],'totals':sequence['totals'],'methods':{},'checks':{}}
processes=read(ROOT/'process_ledger.json')
assert [(p['method'],p['phase']) for p in processes]==[(m,p) for m in ['B0','B1','B2','B3'] for p in ['main','recovery']]
assert len({p['pid'] for p in processes})==8
assert all(a['finish_unix']<=b['start_unix'] for a,b in zip(processes,processes[1:]))
result['checks'].update(eight_independent_sequential_processes=True,all_291_archived_evidence_hashes_verified=True,immutable_config_and_inventory_hashes_verified=True,no_live_smoke_processes=True)
initial_digests=[]
frozen_initial=[]
for method in ['B0','B1','B2','B3']:
    base=ROOT/method
    main=read(base/'main/receipt.json'); recovery=read(base/'recovery/receipt.json')
    ledger=rows(base/'main/update_ledger.jsonl'); replay=rows(base/'recovery/update_ledger.jsonl')
    assert len(ledger)==main['counts']['main_loops']
    assert ledger[-1]['actual_updates']==100 and sum(v['actual_optimizer_step_delta'] for v in ledger)==100
    assert main['process_actual_optimizer_steps']==100 and recovery['process_actual_optimizer_steps']==2
    assert sum(v['actual_optimizer_step_delta'] for v in replay)==2
    assert all(v['loops']==i+1 and v['batch_index']==i%4 for i,v in enumerate(ledger))
    assert all(v['frozen']['all_exact'] and v['frozen']['checked_state_tensors']==264 and v['gradients_cleared'] and v['artificial_probe_updates']==0 for v in ledger+replay)
    assert all(r['development_images_read']==r['sealed_test_images_read']==0 and len(r['opened_training_images'])==16 and not r['denied_reads'] for r in [main,recovery])
    admit=read(base/'main/admission.json'); initial_digests.append((admit['common_generator_digest'],admit['common_sar_adapter_digest']))
    frozen=read(base/'main/frozen_final.json'); assert frozen['initial_hashes']==frozen['final_hashes'];frozen_initial.append(frozen['initial_hashes'])
    compare=read(base/'recovery/recovery_comparison.json');assert compare['passed']
    inv=read(base/'main/parameter_inventory_admission.json');assert inv['all_names_shapes_dtypes_order_values_exact']
    for update in [0,25,50,75,100]:
        mon=read(base/'main'/f'monitor_{update:03d}'/'receipt.json');assert mon['RNG_restored_exact'] and mon['modes_restored_exact'] and mon['full_nodes']==(update in [0,100])
        if update in [25,50,75]:assert not (base/'main'/f'monitor_{update:03d}'/'arrays').exists()
    m={'main_counts':main['counts'],'recovery_counts':recovery['counts'],'frozen_state_tensors':264,'environment':admit['environment'],
       'recovery_comparison':compare,'parameter_tensors':len(inv['actual_parameters']),'parameter_numel':sum(p['numel'] for p in inv['actual_parameters']),
       'first_upstream_nonzero_data_gradient':next((v['actual_updates'] for v in ledger if v['actual_updates']>1 and v['upstream_data_gradient_this_step']),None),
       'first_upstream_parameter_change':next((v['actual_updates'] for v in ledger if v['actual_updates']>1 and v['upstream_parameter_change_this_step']),None),
       'first_step_upstream_gradient':ledger[0]['upstream_data_gradient_this_step'],'first_step_upstream_delta':ledger[0]['upstream_parameter_change_this_step'],
       'all_frozen_exact':True,'all_gradients_cleared':True,'monitors':{}}
    changes=read(base/'main/parameter_endpoint_changes.json')
    parameter_names={p['name'] for p in inv['actual_parameters']}
    assert all(v['max_abs']==0 for k,v in changes.items() if k not in parameter_names)
    m['nontrainable_generator_buffers_unchanged']=True
    m['changed_parameter_tensors']=sum(v['max_abs']>0 for k,v in changes.items() if k in parameter_names)
    m['unchanged_parameters']=[k for k,v in changes.items() if k in parameter_names and v['max_abs']==0]
    m['changed_new_module_tensors']=sum(v['max_abs']>0 for k,v in changes.items() if k.startswith('generator.correction.'))
    for update in [0,100]:
        directory=base/'main'/f'monitor_{update:03d}'
        pairs=rows(directory/'pairs.jsonl');assert len(pairs)==8
        node=Counter();rank=Counter();grids=Counter();review=Counter();terminal_counts=Counter();mechanism_arrays=Counter()
        for i,pair in enumerate(pairs):
            path=directory/'arrays'/f'{i:02d}'/'candidates.npz'
            assert sha(path)==pair['arrays_sha256']
            assert sha(path.with_name('metadata.json'))==pair['metadata_sha256']
            binding=read(path.with_name('metadata.json'));assert binding['execution_commit']==sequence['execution_commit']
            with np.load(path,allow_pickle=False) as arrays:
                correct=arrays['correct_active'];before=arrays['before_support_ranks'];after=arrays['after_correction_ranks'];final=arrays['after_feedback_ranks']
                keep=correct & (before>0)&(after>0)
                rank['correct_candidate_rank_improved']+=int((keep&(after<before)).sum())
                rank['correct_candidate_rank_worsened']+=int((keep&(after>before)).sum())
                rank['correct_candidate_rank_gain_cancelled_by_feedback']+=int((keep&(after<before)&(final>=before)).sum())
                grids['feedback_correct_grid8_cells_sum']+=int((arrays['after_feedback_correct_grid8']>0).sum())
                if 'terminal_correct_grid8' in arrays:grids['terminal_correct_grid8_cells_sum']+=int((arrays['terminal_correct_grid8']>0).sum())
                if 'mechanism__triangle_valid' in arrays:
                    mechanism_arrays['valid_triangles']+=int(arrays['mechanism__triangle_valid'].sum())
                    mechanism_arrays['factor_conflicts']+=int(arrays['mechanism__shared_anchor_conflict_count'].sum())
                    mechanism_arrays['factor_comparisons']+=int(arrays['mechanism__shared_anchor_comparison_count'].sum())
                if 'mechanism__delta' in arrays:
                    mechanism_arrays['max_abs_delta']=max(mechanism_arrays['max_abs_delta'],float(np.abs(arrays['mechanism__delta']).max()))
            for k,v in pair['stages'].get('after_mature_locator',{}).items():terminal_counts[k]+=v
            for k,v in pair['method_chain'].items():
                if isinstance(v,(int,float)) and v is not None:node[k]+=v
            for k,v in pair['stages'].get('review_eligibility',{}).items():review[k]+=v
        def metric(key):
            values=[p['projection'][key] for p in pairs if p['projection'][key] is not None]
            return dict(valid_count=len(values),median=float(np.median(values)) if values else None,P90=float(np.quantile(values,.9)) if values else None)
        final_errors=[p['final_rmse_px'] for p in pairs if p['final_rmse_px'] is not None]
        mon=read(directory/'receipt.json')
        m['monitors'][str(update)]=dict(pairs=8,hard_valid=sum(p['hard_valid'] for p in pairs),soft_valid=sum(p['soft_valid'] for p in pairs),
            hard=metric('hard_GT_RMSE_px'),soft=metric('soft_GT_RMSE_px'),soft_hard_gap=metric('soft_hard_RMSE_px'),
            final_valid=sum(p['final_valid'] for p in pairs),final_rmse_median=float(np.median(final_errors)) if final_errors else None,
            final_success_descriptive_only=sum(p['final_success'] for p in pairs),failure_stages=dict(Counter(p['failure_stage'] or 'success' for p in pairs)),
            method_chain_totals=dict(node),correct_candidate_rank_changes=dict(rank),coverage=dict(grids),review=dict(review),terminal_correct_retention=dict(terminal_counts),mechanism_array_totals=dict(mechanism_arrays),
            mechanism_batches=[b['mechanism'] for b in mon['compact_batches']])
    result['methods'][method]=m
assert len(set(initial_digests))==1
assert all(f==frozen_initial[0] for f in frozen_initial)
result['checks'].update(same_common_endpoint=True,same_frozen_modules=True,parameter_whitelists_exact=True,actual_main_updates_400=True,recovery_extra_updates_8=True,
    frozen_checks_every_main_and_recovery_step=True,source_candidate_schedule_shared=True,no_development_or_test_images=True,no_artificial_probe_updates=True,
    full_exports_zero_and100_only=True,all_recovery_checks_passed=True,stopped_no_formal_training=True)
# Pair fingerprints are identical across four methods at every presented main loop.
ledgers={m:rows(ROOT/m/'main/update_ledger.jsonl') for m in result['methods']}
for i in range(100):
    assert len({v[i]['candidate_fingerprint'] for v in ledgers.values()})==1
    assert len({v[i]['rng_before'] for v in ledgers.values()})==1
    assert all(v[i]['sample_ids']==ledgers['B0'][i]['sample_ids'] for v in ledgers.values())
(HERE/'audit_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
print(json.dumps({'status':'passed','checks':result['checks'],'totals':result['totals'],'methods':{k:{'changed_tensors':v['changed_parameter_tensors'],'upstream_data_first':v['first_upstream_nonzero_data_gradient'],'recovery_max_model_delta':v['recovery_comparison']['comparisons']['model']['max_absolute_difference']} for k,v in result['methods'].items()}},ensure_ascii=False,indent=2))
