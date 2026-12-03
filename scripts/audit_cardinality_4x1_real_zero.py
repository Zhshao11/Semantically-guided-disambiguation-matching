"""Read-only verification of the completed8-pair receipt; no inference/fitting."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from sdgm.cardinality_control import sha256
from sdgm.four_branch_smoke_audit import object_digest


ROOT=Path('artifacts/cardinality_4x1_real_zero_20261204')
run=ROOT/'run'
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]


def main():
    receipt=read(run/'receipt.json');batches=rows(run/'batches.jsonl');pairs=rows(run/'pairs.jsonl')
    assert receipt['status']=='passed_and_stopped' and len(batches)==4 and len(pairs)==8
    assert receipt['calls']['optimizer_updates']==receipt['calls']['optimizer_construction_attempts']==receipt['calls']['optimizer_step_attempts']==receipt['calls']['stage256_calls']==0
    assert receipt['frozen_state_sha_before']==receipt['frozen_state_sha_after']
    assert receipt['all_trainable_parameters_and_buffers_unchanged'] and receipt['all_frozen_modules_eval_and_no_grad'] and receipt['all_gradients_cleared']
    assert len(receipt['opened_training_images'])==16 and len(set(receipt['opened_training_images']))==16
    assert not receipt['denied_reads'] and receipt['development_images_read']==receipt['sealed_test_images_read']==0
    reference=read('artifacts/four_branch_selection_patch_20261203/run/samples_and_transforms.json')
    assert [p['sample_id'] for p in pairs]==[p['sample_id'] for p in reference['records']]
    assert read(run/'samples_and_transforms.json')==reference
    loads=read(run/'frozen_tensor_load_audit.json')
    assert loads['all_exact'] and loads['state_sha256']==receipt['frozen_state_sha_before']
    assert all(p['exact'] and p['loaded_sha256']==p['reference_sha256'] for p in loads['tensors'])
    for name,record in read(ROOT/'result_hashes.json').items():
        assert sha256(ROOT/name)==record['sha256'] and (ROOT/name).stat().st_size==record['bytes']
    for b in batches:
        assert b['optimizer_updates']==0 and b['all_gradients_cleared'] and b['all_parameters_and_buffers_unchanged']
        assert b['preprocessing_and_native_masks_exact'] and b['teacher_input_forward_exact']
        assert b['supervised_queries']>0 and b['query_gradient_norm']>0 and np.isfinite(b['loss'])
        np.testing.assert_allclose(sum(b['components'].values()),b['loss'],atol=3e-6,rtol=1e-6)
        components=b['query_gradient_sources']
        assert all(len(c['query_row_norm'])==1 for c in components['components'].values())
        np.testing.assert_allclose(np.linalg.norm(components['summed_query_gradient']),b['query_gradient_norm'],atol=1e-7,rtol=1e-5)
        assert all(g['finite'] and g['norm']>0 for g in b['gradient_groups'].values())
    extras=[]
    for p in pairs:
        path=run/p['arrays'];assert sha256(path)==p['arrays_sha256']
        with np.load(path,allow_pickle=False) as f:a={k:f[k] for k in f.files}
        assert a['candidate_xy'].shape==(144,4,2) and a['final_probability'].shape==(144,5)
        for i in range(144):
            ids=a['candidate_ids'][i,a['candidate_valid'][i]]
            assert len(ids)==len(set(ids.tolist()))
        probability=a['final_probability'];choice=probability.argmax(-1)
        accepted=a['selected_valid'];assert np.all(a['selected_candidate'][~accepted]==-1)
        assert np.all(choice[accepted]<4)
        np.testing.assert_array_equal(a['selected_candidate'][accepted],choice[accepted])
        np.testing.assert_allclose(probability.sum(-1),1,atol=1e-6,rtol=0)
        controls=a['control_xy'][a['control_valid']].astype(float);gt=a['gt_transform'].astype(float)
        truth=controls@gt[:2,:2].T+gt[:2,2]
        projected={name:controls@a[name+'_transform'][:,:2].astype(float).T+a[name+'_transform'][:,2] for name in ['coarse','soft','final']}
        if p['coarse_valid'] and p['soft_valid']:
            gap=np.sqrt(np.mean(np.sum((projected['soft']-projected['coarse'])**2,axis=1)))
            np.testing.assert_allclose(gap,p['soft_hard_RMSE_px'],atol=1e-8,rtol=1e-8)
        final_error=float(np.sqrt(np.mean(np.sum((projected['final']-truth)**2,axis=1)))) if p['final_valid'] else None
        assert p['accepted_coarse_sources']==int(accepted.sum())
        assert p['fit_inputs']==int(a['fit_accepted'].sum()) and p['backend_inliers']==int(a['backend_inliers'].sum())
        assert not (a['backend_inliers']&~a['fit_accepted']).any()
        if p['localization_completed']:
            assert not (a['fit_accepted']&~a['local_valid']).any()
        extras.append(dict(sample_id=p['sample_id'],final_GT_RMSE_px=final_error,
            interpretation='zero-update train-only diagnostic, not a development success-rate evaluation'))
    initial=torch.load('artifacts/cardinality_4x1_20261203/initial.pt',map_location='cpu',weights_only=False)
    summary=dict(passed=True,pairs=8,batches=4,independent_numpy_coordinate_and_count_checks=True,
        frozen_state_tensors_exact=len(loads['tensors']),frozen_tensor_counts=dict(Counter(x['module'] for x in loads['tensors'])),
        frozen_state_SHA_before_after_equal=True,prepared_initial_model_digest=object_digest(initial['model']),
        trainable_after_equality_evidence='runner computes this digest and asserts equality after every batch; no after-weight checkpoint was needed or substituted',
        optimizer_updates=0,additional_model_forwards=0,additional_geometric_fits=0,
        coarse_valid=sum(p['coarse_valid'] for p in pairs),soft_valid=sum(p['soft_valid'] for p in pairs),final_valid=sum(p['final_valid'] for p in pairs),
        mean_reject_fraction=float(np.mean([p['reject_fraction'] for p in pairs])),
        soft_hard_RMSE_range_px=[min(p['soft_hard_RMSE_px'] for p in pairs),max(p['soft_hard_RMSE_px'] for p in pairs)],
        query_gradient_norm_range=[min(b['query_gradient_norm'] for b in batches),max(b['query_gradient_norm'] for b in batches)],
        per_pair_derived=extras)
    (ROOT/'tests/independent_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
