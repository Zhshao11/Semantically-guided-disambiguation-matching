"""Read-only receipt/NPZ/label audit: no image/model/optimizer/forward import."""
from pathlib import Path
import hashlib
import json
import subprocess

import numpy as np

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    evidence=ROOT/'evidence';run=evidence/'check_B3'
    index=read(evidence/'evidence_files.sha256.json')
    for name,digest in index.items():assert sha(evidence/name)==digest,name
    receipt=read(run/'receipt.json');batches=read(run/'batches.json')
    assert receipt['status']=='passed_and_stopped' and receipt['pairs']==8
    assert receipt['frozen_before']==receipt['frozen_after'] and receipt['model_before']==receipt['model_after']
    assert receipt['all_frozen_modules_eval_no_grad'] and receipt['all_gradients_cleared']
    assert receipt['optimizer_objects']==0 and not receipt['training_authorized']
    for key in ['optimizer_construction_attempts','optimizer_step_attempts','optimizer_updates','forbidden256_calls']:
        assert receipt['calls'][key]==0
    assert receipt['development_images_read']==receipt['sealed_test_images_read']==0 and not receipt['denied_reads']
    assert receipt['review_initial_sha256']==sha(run/'review_initial.pt')
    assert len(receipt['opened_training_images'])==16
    frozen=read(run/'frozen_tensor_load_audit.json');assert frozen['all_exact'] and len(frozen['tensors'])==264
    assert all(t['exact'] and t['reference_sha256']==t['loaded_sha256'] for t in frozen['tensors'])
    manifest=read(evidence/'execution_source.json');execution=manifest['execution_commit']
    for name,digest in manifest['files'].items():
        assert sha(REPO/name)==digest,name
        blob=subprocess.check_output(['git','show',execution+':'+name],cwd=REPO)
        assert hashlib.sha256(blob).hexdigest()==digest,name
    for bi,b in enumerate(batches):
        assert b['backward_kind']=='full_real_training_loss_active_8_12'
        assert b['label_protocol']=='b3_active_candidates_8_12_v1'
        assert np.isclose(sum(b['loss_components'].values()),b['loss_or_probe'],atol=1e-6)
        assert b['bypass_exact'] and b['parameters_buffers_unchanged'] and b['rng_unchanged'] and b['gradients_cleared']
        assert all(g['finite'] for g in b['gradients'].values())
        assert all(g['finite'] for g in b['sar_adapter_gradients'].values())
        assert sum(g['norm'] for g in b['sar_adapter_gradients'].values())>0
        assert b['activation_probe']['backward']=='same_real_training_loss'
        assert b['activation_probe']['gradients']['network.0.weight']['norm']>0
    rows=[json.loads(s) for s in (run/'per_pair.jsonl').read_text().splitlines()]
    assert len(rows)==8
    totals={};label_count=0
    for i,row in enumerate(rows):
        directory=run/'arrays'/('%02d'%i)
        assert sha(directory/'candidates.npz')==row['arrays_sha256']
        assert sha(directory/'metadata.json')==row['metadata_sha256']
        meta=read(directory/'metadata.json');assert meta['pair_id']==row['pair_id']
        assert meta['source_manifest_sha256']==sha(evidence/'execution_source.json')
        with np.load(directory/'candidates.npz',allow_pickle=False) as arrays,np.load(run/('batch_%02d_training_labels.npz'%(i//2)),allow_pickle=False) as labels:
            raw=arrays['candidate_valid_raw'];active=arrays['candidate_valid_active'];truth=arrays['truth_xy']
            assert np.array_equal(active,arrays['refine_valid']) and not (active&~raw).any()
            distance=np.linalg.norm(arrays['candidate_xy_active']-truth[:,None],axis=-1)
            np.testing.assert_allclose(distance,arrays['distance_active_px'],atol=1e-10,rtol=0)
            positive=active&(distance<=8);negative=active&(distance>12);ambiguous=active&~positive&~negative
            for key,value in [('positive',positive),('negative',negative),('ambiguous',ambiguous)]:
                # Forward label arithmetic is FP32; no observed boundary tie.
                assert np.array_equal(labels[key][i%2],value),(i,key)
            assert np.array_equal(labels['null_target'][i%2],~positive.any(-1)&~ambiguous.any(-1))
            label_count+=int(active.sum())
            for stage in ['before_support','after_correction','after_feedback']:
                scores=arrays[stage+'_logits'][:,:4]
                assert np.isneginf(scores[~active]).all()
                choice=arrays[stage+'_choice'];accepted=choice<4
                assert active[np.arange(len(choice))[accepted],choice[accepted]].all()
            current=active&(distance<=2)
            assert np.array_equal(arrays['correct_active'],current)
            raw_correct=raw&(arrays['distance_raw_px']<=2)
            assert np.array_equal(arrays['raw_correct_review_failed'],raw_correct&~active)
            lost=raw_correct.any(-1)&~current.any(-1)
            failed=(raw_correct&~active).any(-1)
            moved=(raw_correct&active&~current).any(-1)
            causes=np.zeros(len(lost),dtype=np.int64)
            causes[lost&failed&~moved]=1
            causes[lost&~failed&moved]=2
            causes[lost&failed&moved]=3
            assert np.array_equal(arrays['review_coverage_loss_cause'],causes)
            assert row['active_correct_unique_sources']==int(current.any(-1).sum())
            assert row['backend_calls']<=1
            assert not (arrays['terminal_inlier_mask']&~arrays['fit_eligible_mask']).any()
            for key,value in row['stages']['review_eligibility'].items():totals[key]=totals.get(key,0)+value
    assert receipt['calls']['mature_valid_candidate_queries']==4608 and receipt['calls']['mature_locator_calls']==12
    for path in REPO.glob('configs/candidate_mechanism_*_20261204.json'):
        cfg=read(path);assert not cfg['training_authorized'] and not cfg['development_evaluation_authorized'] and cfg['optimizer_updates']==0
    result=dict(status='passed_readonly_cache_audit',execution_commit=execution,
        executed_file_count=len(manifest['files']),all_execution_sources_match_git_and_delivery_worktree=True,
        hashed_evidence_files=len(index),pairs=8,batches=4,active_candidate_labels_checked=label_count,
        frozen_tensor_audit_entries_checked=264,coverage_node_totals=totals,
        note='Fixed8 has no failed review candidates; failure branches validated by synthetic cases. No efficacy inference or tuning.',
        no_model_image_optimizer_or_forward_access=True,all_four_mechanism_training_flags_false=True)
    (ROOT/'cache_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
