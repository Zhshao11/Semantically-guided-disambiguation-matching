"""Read-only fixed-endpoint training audit. Never loads validation/test data."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from sdgm.continuation_diagnostics import state_digest
from sdgm.locator_training_history import recover_training_history
from sdgm.raw_lineage import sha256_file


def summary(root,output):
    root=Path(root);out=Path(output)
    if out.exists():raise FileExistsError('New training summary required')
    completion=json.loads((root/'completion.json').read_text())
    start=json.loads((root/'start_receipt.json').read_text())
    cfg=json.loads((root/'locked_protocol.json').read_text())
    initial=torch.load(root/'initial_locators.pt',map_location='cpu',weights_only=False)
    final=torch.load(root/'last.pt',map_location='cpu',weights_only=False)
    if not completion['completed'] or final['progress']['optimizer_updates']!=5000 or completion['optimizer_updates']!=5000:
        raise RuntimeError('Requires the fixed5000 endpoint, not a selected process checkpoint')
    if cfg!=final['config'] or initial['config']!=cfg:raise ValueError('Checkpoint/protocol mismatch')
    progress=final['progress']
    history=recover_training_history(root/'training.jsonl',progress,final['schedule_sha256'],truncate=False)
    if history['discarded_bytes']:raise ValueError('Completed endpoint should have no uncommitted log tail')
    rows=[json.loads(line) for line in (root/'training.jsonl').read_text().splitlines()]
    frozen_before=json.loads((root/'frozen_before.json').read_text());frozen_after=json.loads((root/'frozen_after.json').read_text())
    if frozen_before!=frozen_after or final['frozen_before']!=frozen_before:raise ValueError('Frozen summaries mismatch')
    sources_before=json.loads((root/'sources_before.json').read_text());sources_after=json.loads((root/'sources_after.json').read_text())
    if sources_before!=sources_after or sources_before!=final['sources'] or initial['sources']!=final['sources']:raise ValueError('Frozen source manifests mismatch')
    for path,sha in sources_before.items():
        if sha256_file(path)!=sha:raise ValueError('Executed source/checkpoint changed: '+path)
    if initial['optimizer_updates']!=0 or not initial['optimizer_states_empty']:raise ValueError('Missing fresh initialization contract')
    if len(set(start['initial'].values()))!=1:raise ValueError('Paired initial values differ')
    report={}
    for name,state in final['locators'].items():
        before=initial['locators'][name]
        if state_digest(before)!=final['initial'][name] or state_digest(state)!=completion['final'][name]:raise ValueError('Actual weight identity mismatch')
        gradients={key:[] for key in state}
        for row in rows:
            for key,value in row['modes'][name].get('parameter_gradients',{}).items():
                if value['norm'] is not None:gradients[key].append(value['norm'])
        parameters={}
        for key,value in state.items():
            diff=value.double()-before[key].double()
            parameters[key]=dict(changed=value.contiguous().numpy().tobytes()!=before[key].contiguous().numpy().tobytes(),
                delta_l2=float(diff.norm()),delta_max=float(diff.abs().max()),
                gradient_records=len(gradients[key]),positive_gradient_records=sum(n>0 for n in gradients[key]),
                gradient_finite=all(__import__('math').isfinite(n) for n in gradients[key]))
        groups={}
        for prefix in ['projection256.optical','projection256.sar','residual','projection128','quality']:
            items={k:v for k,v in parameters.items() if k.startswith(prefix+'.')}
            groups[prefix]=dict(changed_tensors=sum(v['changed'] for v in items.values()),
                delta_l2=sum(v['delta_l2']**2 for v in items.values())**.5,
                positive_gradient_records=sum(v['positive_gradient_records'] for v in items.values()))
        for prefix in ['projection128','quality']+(['residual'] if name=='projection256_only' else []):
            if groups[prefix]['changed_tensors']:raise ValueError('Frozen parameter changed: '+name+'.'+prefix)
        for prefix in ['projection256.optical','projection256.sar']+(['residual'] if name=='projection256_and_residual' else []):
            if not groups[prefix]['delta_l2']>0 or not groups[prefix]['positive_gradient_records']>0:raise ValueError('No prescribed learning signal/update '+name+'.'+prefix)
        counts={key:sum(r['modes'][name]['stages']['256'][key] for r in rows) for key in ['candidate_opportunities','reachable','outside_window','invalid_gt_or_lattice_support','paired_count','improved','worsened','unchanged']}
        stage128={key:sum(r['modes'][name]['stages']['128'][key] for r in rows) for key in ['candidate_opportunities','reachable']}
        # These are training-stream summaries over DIFFERENT augmented samples,
        # not fixed monitor evaluations or evidence of better registration.
        windows={}
        for label,segment in [('first100',rows[:100]),('last100',rows[-100:])]:
            windows[label]=dict(mean_total_loss=sum(r['modes'][name]['loss'] for r in segment)/len(segment),
                mean_loss_components={key:sum(r['modes'][name]['loss_components'][key] for r in segment)/len(segment)
                                      for key in segment[0]['modes'][name]['loss_components']})
        report[name]=dict(initial_state_sha256=state_digest(before),final_state_sha256=state_digest(state),
            parameters=parameters,groups=groups,stage128_aggregate=stage128,stage256_aggregate=counts,
            stage256_reachable_rate=counts['reachable']/counts['candidate_opportunities'] if counts['candidate_opportunities'] else None,
            training_stream_windows=windows,
            applicable_residual_batches=sum(r['modes'][name]['residual_applicable_candidates']>0 and not r['skipped_update'] for r in rows),
            optimizer_state_steps={str(k):int(v['step']) for k,v in final['optimizers'][name]['state'].items()},
            actual_optimizer_parameter_groups=[{k:v for k,v in group.items() if k!='params'} for group in final['optimizers'][name]['param_groups']])
    samples=[sid for row in rows for sid in row['schedule']['sample_ids']]
    families=[sid for row in rows for sid in row['schedule']['family_ids']]
    manifest=[json.loads(line) for line in Path(cfg['family_root'],'native256_train.jsonl').read_text().splitlines()]
    known={r['sample_id'] for r in manifest}
    if any(sid not in known for sid in samples):raise ValueError('Training history contains sample outside full train manifest')
    actual=dict(progress=progress,step_hooks=completion['optimizer_step_calls_this_invocation'])
    if any(n!=5000 for n in actual['step_hooks'].values()):raise ValueError('Optimizer hook budget mismatch')
    result=dict(completed=True,code_review_base=cfg['review_base'],config_sha256=hashlib.sha256((root/'locked_protocol.json').read_bytes()).hexdigest(),
        full_train_pairs=len(manifest),full_train_families=len({r['family_id'] for r in manifest}),
        sample_presentations=len(samples),unique_samples_seen=len(set(samples)),unique_families_seen=len(set(families)),
        epochs_seen=sorted({r['schedule']['epoch'] for r in rows}),
        fresh_initialization=True,smoke_weights_or_optimizer_used=False,actual=actual,history_verified=history,
        frozen_parameters_buffers_and_sources_unchanged=True,modes=report,
        execution=start,wall_seconds=completion['wall_seconds'],peak_cuda_allocated_mib=completion['peak_cuda_allocated_mib'],
        checkpoint_sha256={p.name:sha256_file(p) for p in [root/'last.pt',root/'initial_locators.pt']},
        validation_evaluated=False,sealed_test=False,zero_update_reference_preserved=True,
        interpretation='one paired training seed,online augmented train-stream diagnostics only;no generalization/registration comparison or configuration selection;GPU backward/resume not bitwise-guaranteed')
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(completed=True,**progress,unique_train_samples=len(set(samples)),source_frozen=True,evaluation_started=False)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--output',required=True);a=p.parse_args();summary(a.run,a.output)
