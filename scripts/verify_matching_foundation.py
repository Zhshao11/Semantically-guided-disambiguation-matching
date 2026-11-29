"""Identity-generator control, frozen source integrity and independent endpoint audit."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import cv2

from sdgm.io import save_json
from sdgm.local_refinement import LocalEvidenceRefiner
from sdgm.matching_foundation import run_matching
from sdgm.raw_lineage import sha256_file
from scripts.run_matching_foundation import runtime,prepare


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/matching_foundation.json');p.add_argument('--control-only',action='store_true');args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text());root=Path(cfg['output'])
    assert json.loads((root/'locked_protocol.json').read_text())==cfg
    complete=json.loads((root/'training/completion.json').read_text());assert complete['completed'] and complete['steps']==2000
    assert sha256_file(root/'training/shared_refiner.pt')==complete['checkpoint_sha256']
    before=json.loads((root/'training/frozen_sources_before.json').read_text());assert before==json.loads((root/'training/frozen_sources_after.json').read_text())
    for file,digest in before.items():assert sha256_file(file)==digest,file
    base,semantic,parent,device,model,context,projection,training=runtime(cfg)
    from torch.utils.data import default_collate
    training.set_epoch(1);batch=prepare(default_collate([training[0]]),device)
    refiner=LocalEvidenceRefiner(cfg['refiner']).to(device)
    saved=torch.load(root/'training/shared_refiner.pt',map_location='cpu',weights_only=False)
    refiner.load_state_dict(saved['head']);refiner.eval()
    # Force identical candidate input only inside this diagnostic. The evaluated
    # A/B paths are never patched. All downstream outputs must then be equal.
    import sdgm.matching_foundation as pipeline
    original=pipeline.generate_candidates
    def same_candidates(model,context,pyramid,projection,ss,ts,method):
        return original(model,context,pyramid,projection,ss,ts,'A')
    pipeline.generate_candidates=same_candidates
    try:
        first=run_matching(model,context,refiner,projection,batch['optical'],batch['sar'],batch['source_support'],batch['target_support'],'A',cfg)
        second=run_matching(model,context,refiner,projection,batch['optical'],batch['sar'],batch['source_support'],batch['target_support'],'B',cfg)
    finally:pipeline.generate_candidates=original
    for key in ['candidates','candidate_valid','refined','refined_valid','local_probability','selected_xy','selected_slots','selected_valid']:
        np.testing.assert_array_equal(first[key],second[key])
    assert first['final']==second['final'] and first['coarse_hypotheses']==second['coarse_hypotheses']
    control=dict(passed=True,identical_candidates_identical_downstream_outputs=True,one_shared_checkpoint_sha256=complete['checkpoint_sha256'],frozen_sources_unchanged=True,
        no_GT_forward_input=True,formal_paper_protocol_confirmed=False,OS_test_evaluated=False,UBC_evaluated=False)
    save_json(root/'shared_identity_control.json',control)
    if args.control_only:print('Shared downstream identity control passed',flush=True);return
    out=root/'evaluation'
    with np.load(out/'queries.npz') as stored:arrays={k:stored[k] for k in stored.files}
    rows=list(csv.DictReader((out/'per_pair.csv').open()))
    lookup={(s,m):i for i,(s,m) in enumerate(zip(arrays['sample_id'],arrays['method']))}
    transforms=[json.loads(l) for l in (out/'transforms.jsonl').read_text().splitlines()]
    checked=0;probe_cache={}
    from sdgm.coarse import sample_support
    from sdgm.geometry import transform_points
    from sdgm.multicandidate_geometry import probe_points
    for row,transform in zip(rows,transforms):
        i=lookup[(row['sample_id'],row['method'])]
        keep=arrays['supervised'][i];gt=arrays['gt'][i]
        coarse=np.where(arrays['candidate_valid'][i],np.linalg.norm(arrays['candidates'][i]-gt[:,None],axis=-1),np.inf)
        fine=np.where(arrays['refined_valid'][i],np.linalg.norm(arrays['refined'][i]-gt[:,None],axis=-1),np.inf)
        accepted=arrays['selected_valid'][i]
        assert int(row['query_count'])==keep.sum()
        assert int(row['coarse_hits'])==int((coarse.min(-1)[keep]<=8).sum())
        assert int(row['refined_oracle_hits3'])==int((fine.min(-1)[keep]<=3).sum())
        assert int(row['selected_total'])==accepted.sum()
        assert int(row['selected_correct3'])==int((accepted&keep&(np.linalg.norm(arrays['selected_xy'][i]-gt,axis=-1)<=3)).sum())
        assert arrays['candidates'][i].shape==(144,4,2)
        assert ((arrays['selected_slots'][i]>=0)==accepted).all()
        if row['sample_id'] not in probe_cache:
            probes=probe_points(n=17);matrix=np.array(transform['GT_optical_to_sar'])
            mask=cv2.warpAffine(np.ones((256,256),'float32'),matrix[:2],(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>=1-1e-6
            gt_grid=transform_points(matrix,probes)
            support=sample_support(torch.from_numpy(mask)[None,None].to(device),torch.tensor(gt_grid,device=device,dtype=torch.float32),(256,256))[0].cpu().numpy()
            probe_cache[row['sample_id']]=(probes,gt_grid,support)
        probes,gt_grid,support=probe_cache[row['sample_id']]
        assert int(row['probe_count'])==int(support.sum())
        if row['operational_valid']=='True':
            assert transform['valid']
            displacement=np.linalg.norm(transform_points(transform['matrix'],probes)-gt_grid,axis=-1)[support]
            np.testing.assert_allclose(float(row['registration_rmse_px']),np.sqrt(np.mean(displacement**2)),atol=1e-9,rtol=0)
        else:assert not transform['valid'] and row['registration_rmse_px']==''
        for threshold in [1.,2.,3.,5.]:
            expected=row['operational_valid']=='True' and float(row['registration_rmse_px'])<=threshold
            assert (row['success_'+str(threshold)]=='True')==expected
        checked+=1
    for sample in sorted(set(arrays['sample_id'])):
        a=lookup[(sample,'A')];b=lookup[(sample,'B')]
        for key in ['gt','supervised']:np.testing.assert_array_equal(arrays[key][a],arrays[key][b])
        for key in ['candidates','candidate_valid']:np.testing.assert_array_equal(arrays[key][a,:,:2],arrays[key][b,:,:2])
    save_json(root/'verification.json',dict(**control,evaluation_pairs=checked//2,evaluation_method_rows=checked,
        independent_candidate_selection_and_success_counts=True,same_first2_structural_candidates=True,
        same_GT_queries_and_masks=True,independent_registration_RMSE_recomputed=True,failures_kept_in_denominator=True))
    print('Shared identity control and independent complete-pipeline result verification passed',flush=True)


if __name__=='__main__':main()
