"""Read-only cached-array audit/report. No models, images, forward or optimizer."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def existing_recovery(correct_raw, correct_active, baseline_choice, choice):
    rows=np.arange(len(choice))
    base_ok=(baseline_choice<4)&correct_raw[rows,baseline_choice.clip(0,3)]
    active_ok=(choice<4)&correct_active[rows,choice.clip(0,3)]
    raw_ok=(choice<4)&correct_raw[rows,choice.clip(0,3)]
    return dict(recovered_existing_nonwinner=int((~base_ok&active_ok&raw_ok).sum()),
                active_correct_but_selected_identity_not_raw_correct=int((active_ok&~raw_ok).sum()),
                lost_baseline_correct=int((base_ok&~active_ok).sum()))


def summarize(evidence):
    evidence=Path(evidence);rows=[];derived=[];common=None;fingerprints=None
    for tag in ['B0','B1','B2','B3']:
        root=evidence/'checks_v2'/tag
        receipt=read(root/'receipt.json');batch=read(root/'batches.json');resource=read(root/'resource_summary.json')
        assert receipt['status']=='passed_and_stopped' and receipt['pairs']==8
        assert receipt['frozen_before']==receipt['frozen_after'] and receipt['model_before']==receipt['model_after']
        assert receipt['development_images_read']==receipt['sealed_test_images_read']==0
        assert receipt['review_initial_sha256']==sha(root/'review_initial.pt')
        for key in ['optimizer_construction_attempts','optimizer_step_attempts','optimizer_updates','forbidden256_calls']:
            assert receipt['calls'][key]==0
        pairs=[json.loads(line) for line in (root/'per_pair.jsonl').read_text().splitlines()]
        assert len(pairs)==8 and all(p['backend_calls']<=1 for p in pairs)
        assert all(b['bypass_exact'] and b['parameters_buffers_unchanged'] and b['rng_unchanged'] and b['gradients_cleared'] for b in batch)
        if tag!='B0':assert all(b['activation_probe']['gradients']['network.0.weight']['norm']>0 for b in batch)
        if common is None:common=receipt['common_endpoint_digests']
        assert common==receipt['common_endpoint_digests']
        fps=[b['common_input_fingerprint'] for b in batch]
        if fingerprints is None:fingerprints=fps
        assert fingerprints==fps
        for i,pair in enumerate(pairs):
            directory=root/'arrays'/('%02d'%i)
            assert sha(directory/'candidates.npz')==pair['arrays_sha256']
            assert sha(directory/'metadata.json')==pair['metadata_sha256']
            metadata=read(directory/'metadata.json')
            assert metadata['pair_id']==pair['pair_id'] and metadata['arrays_sha256']==pair['arrays_sha256']
            with np.load(directory/'candidates.npz',allow_pickle=False) as arr:
                assert arr['candidate_id'].shape==arr['candidate_valid_raw'].shape
                assert arr['fit_eligible_mask'].shape==arr['terminal_inlier_mask'].shape==(144,)
                stages={}
                for stage in ['before_support','after_correction','after_feedback']:
                    stages[stage]=existing_recovery(arr['correct_raw'],arr['correct_active'],arr['baseline_choice'],arr[stage+'_choice'])
                if tag=='B2':
                    assert arr['mechanism__valid_combination_count'].max()<=64
                derived.append(dict(method=tag,pair_id=pair['pair_id'],stages=stages))
        total_query=sum(b['actual_candidate_queries'] for b in resource['batches'])
        rows.append(dict(method=tag,pairs=8,updates=0,trainable_parameters=resource['trainable_parameters'],
            forward_ms_per_pair=1000*sum(b['forward_seconds'] for b in resource['batches'])/8,
            terminal_ms_per_pair=1000*sum(b['terminal_seconds'] for b in resource['batches'])/8,
            peak_allocated_MiB=max(b['max_cuda_allocated_bytes'] for b in resource['batches'])/2**20,
            actual_valid_candidate_queries=total_query,dense_candidate_slots=sum(b['dense_candidate_slots_evaluated'] for b in resource['batches']),
            factors=sum(b['triangles'] for b in resource['batches']),
            backend_calls=receipt['calls']['terminal_backend_calls'],
            coarse_valid=sum(p['projection']['hard_GT_RMSE_px'] is not None for p in pairs),
            final_valid=sum(p['final_valid'] for p in pairs),
            correctness_claim='none; locked8 zero-update engineering only'))
    return dict(status='readonly_cache_audit_passed',common_endpoint_digests=common,same_inputs_all_four=True,
                rows=rows,derived_recovery=derived,
                correction_note='Original v2 per_pair recovered_baseline_nonwinner required raw coverage at source level. This report tightens recovery to the selected candidate identity already being raw-correct. Raw evidence is preserved. Final diagnostics code uses this identity-specific definition.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='artifacts/candidate_mechanisms_review_20261204')
    args=p.parse_args();root=Path(args.root)
    result=summarize(root/'evidence')
    (root/'cache_audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    with (root/'resource_summary.csv').open('w') as file:
        writer=csv.DictWriter(file,fieldnames=result['rows'][0]);writer.writeheader();writer.writerows(result['rows'])
    print(json.dumps(dict(status=result['status'],methods=4,pairs_per_method=8,optimizer_updates=0),ensure_ascii=False))


if __name__=='__main__':main()
