"""Replay authentic old A system on the same952 frozen validation pairs first.

Independent anchor, not a single-factor ablation. No context/region/semantic
inference occurs in method A. The unused context argument is an Identity module.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from sdgm.coarse import StructuralRetriever,sample_support
from sdgm.continuation_diagnostics import FrozenDiagnosticView,state_digest
from sdgm.geometry import transform_points
from sdgm.io import save_json
from sdgm.local_refinement import LocalEvidenceRefiner
from sdgm.matching_foundation import run_matching
from sdgm.multicandidate_geometry import probe_points
from sdgm.os_family_data import OSFamilyDataset,verify_freeze
from sdgm.raw_lineage import sha256_file


def run(config_path):
    torch.optim.Optimizer.__init__=lambda *a,**k:(_ for _ in ()).throw(RuntimeError('No optimizer in legacy anchor'))
    cfg=json.loads(Path(config_path).read_text());nine=json.loads(Path(cfg['nine_config']).read_text())
    if not cfg['diagnostic_authorized'] or cfg['training_authorized']:raise ValueError('Read-only diagnostic required')
    out=Path(cfg['output'])/'legacy_anchor'
    if out.exists():raise FileExistsError('New anchor output required')
    out.mkdir(parents=True);save_json(out/'locked_protocol.json',cfg)
    old=json.loads(Path(cfg['old_config']).read_text());history=Path(cfg['old_history_root'])
    if old!=json.loads((history/'locked_protocol.json').read_text()):raise ValueError('Old actual config differs from original locked config')
    for path,key in [(history/'evaluation/per_pair.csv','old_history_csv_sha256'),(history/'evaluation/transforms.jsonl','old_history_transforms_sha256')]:
        if sha256_file(path)!=cfg[key]:raise ValueError('Historical anchor evidence changed')
    rows=list(csv.DictReader((history/'evaluation/per_pair.csv').open()));reference={r['sample_id']:r for r in rows if r['method']=='A'}
    original_transforms={r['sample_id']:r for r in [json.loads(l) for l in (history/'evaluation/transforms.jsonl').read_text().splitlines()] if r['method']=='A'}
    if len(reference)!=952:raise ValueError('Historical anchor must include all952')
    # Reproduce original runtime numerical defaults, not the new-adapter policy.
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=False
    torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(False)
    device=torch.device('cuda:6');torch.cuda.set_device(device)
    parent=json.loads(Path(nine['parent_data_config']).read_text());pipeline=json.loads(Path(nine['pipeline_config']).read_text());weights=pipeline['weights_and_freeze_manifest']
    for path,sha in [(weights['structure_checkpoint'],weights['structure_sha256']),(weights['legacy_refiner_checkpoint'],weights['legacy_refiner_sha256'])]:
        if sha256_file(path)!=sha:raise ValueError('Old actual checkpoint changed')
    model=StructuralRetriever(parent['temperature'],image_hw=(256,256)).to(device)
    model.load_state_dict(torch.load(weights['structure_checkpoint'],map_location='cpu',weights_only=False)['model']);model.requires_grad_(False).eval()
    locator=LocalEvidenceRefiner(old['refiner']).to(device)
    saved=torch.load(weights['legacy_refiner_checkpoint'],map_location='cpu',weights_only=False)
    if saved['config']!=old:raise ValueError('Old locator checkpoint/config differs')
    locator.load_state_dict(saved['head']);locator.eval()
    context=nn.Identity().to(device).eval()
    verify_freeze(nine['family_root']);data=OSFamilyDataset(nine['family_root'],'val',parent)
    plans=[json.loads(l) for l in Path(nine['validation_plans']).read_text().splitlines()]
    if sha256_file(nine['validation_plans'])!=nine['validation_plans_sha256']:raise ValueError('Validation plan changed')
    view=FrozenDiagnosticView(data,range(len(data)),plans)
    before=dict(model=state_digest(model.state_dict()),locator=state_digest(locator.state_dict()))
    receipt=dict(actual_checkpoint_files={weights['structure_checkpoint']:sha256_file(weights['structure_checkpoint']),weights['legacy_refiner_checkpoint']:sha256_file(weights['legacy_refiner_checkpoint'])},
        actual_state_sha256=before,input_hw=[256,256],source_xy_sha256=state_digest(model.source_pixel_xy),source_count=144,
        candidates='original A4,NMS24px,all1024 targets,raw structural scores',
        feature_scales='old actual64 then128;new U path actual128 then256',
        quality_policy='old local_probability >=.5 in old selection;actual quality weights in backend',
        coarse_geometry=old['geometry'],refiner=old['refiner'],
        number_of_old_coarse_hypotheses_max=8,proposal_trials=4096,source_candidate_semantics='independent system anchor,not single-factor contrast',
        context_weights_used=False,context_reason='method A never calls context;Identity is unused eval-only argument',
        execution=dict(device=str(device),cpu_threads=4,cudnn_benchmark=False,cudnn_tf32=True,cudnn_deterministic=False,matmul_tf32=False),
        metric='same17x17 original-pixel source probes,GT target native valid,RMSE<=3px,all952 incl rejection')
    save_json(out/'preflight.json',receipt)
    files=[config_path,cfg['nine_config'],cfg['old_config'],nine['validation_plans'],weights['structure_checkpoint'],weights['legacy_refiner_checkpoint'],
        'scripts/replay_legacy_anchor.py','sdgm/matching_foundation.py','sdgm/local_refinement.py','sdgm/multicandidate_geometry.py','sdgm/coarse.py']
    sources={p:sha256_file(p) for p in files};save_json(out/'sources_before.json',sources)
    grid=probe_points(n=17);storage=[];records=[];start=time.perf_counter()
    with torch.no_grad():
        warm=view[0];warm={k:v[None].to(device) if isinstance(v,torch.Tensor) else [v] for k,v in warm.items()}
        run_matching(model,context,locator,None,warm['optical'],warm['sar'],warm['source_support'],warm['target_support'],'A',old)
        for index,batch in enumerate(DataLoader(view,batch_size=1,shuffle=False)):
            batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
            result=run_matching(model,context,locator,None,batch['optical'],batch['sar'],batch['source_support'],batch['target_support'],'A',old)
            sid=batch['id'][0];gt=batch['matrix'][0].cpu().numpy();gtpoints=transform_points(gt,grid)
            valid=sample_support(batch['target_support'],torch.tensor(gtpoints,dtype=torch.float32,device=device),(256,256))[0].cpu().numpy()
            final=result['final'];rmse=None
            if final['valid'] and valid.any():
                residual=np.linalg.norm(transform_points(final['matrix'],grid)-gtpoints,axis=-1)[valid]
                rmse=float(np.sqrt(np.square(residual).mean()))
            ref=reference[sid];old_rmse=float(ref['registration_rmse_px']) if ref['registration_rmse_px'] else None
            expected_success=old_rmse is not None and old_rmse<=3
            delta=abs(rmse-old_rmse) if rmse is not None and old_rmse is not None else None
            row=dict(pair_index=index,sample_id=sid,family_id=batch['family_id'][0],final_valid=bool(final['valid']),rmse_px=rmse,
                success_le3px=rmse is not None and rmse<=3,reference_success=expected_success,reference_rmse_px=old_rmse,
                absolute_rmse_difference=delta,operational_valid_matches=bool(final['valid'])==(ref['operational_valid']=='True'),
                success_matches=(rmse is not None and rmse<=3)==expected_success,
                reason=final['reason'],selection_reason=result['selection_reason'],fit_eligible_count=int(result['selected_valid'].sum()),
                robust_inlier_count=final.get('inlier_count'),coarse_hypotheses=result['retained_hypotheses'],timings=result['timings'],
                gt_matches_history=np.array_equal(gt,np.array(original_transforms[sid]['GT_optical_to_sar'],dtype=gt.dtype)))
            records.append(row);storage.append(dict(candidate_xy=result['candidates'],candidate_valid=result['candidate_valid'],
                refined_xy=result['refined'],refined_valid=result['refined_valid'],selected_valid=result['selected_valid'],
                selected_slots=result['selected_slots'],local_probability=result['local_probability'],
                final_affine=np.array(final['matrix'])[:2] if final['valid'] else np.eye(3)[:2],final_valid=np.asarray(final['valid'])))
            if (index+1)%50==0:print(json.dumps(dict(legacy_pairs=index+1,total=952)),flush=True)
    after=dict(model=state_digest(model.state_dict()),locator=state_digest(locator.state_dict()))
    if before!=after or sources!={p:sha256_file(p) for p in sources}:raise RuntimeError('Legacy params/buffers/sources changed')
    reproduced=sum(r['success_matches'] and r['operational_valid_matches'] and r['gt_matches_history'] for r in records)==952
    successes=sum(r['success_le3px'] for r in records)
    valid_deltas=[r['absolute_rmse_difference'] for r in records if r['absolute_rmse_difference'] is not None]
    status=dict(completed=True,reproduced=reproduced and successes==cfg['old_reference_successes'],pairs=952,successes=successes,
        success_rate=successes/952,reference_successes=379,operational_failures=sum(not r['final_valid'] for r in records),
        success_mismatches=sum(not r['success_matches'] for r in records),operational_valid_mismatches=sum(not r['operational_valid_matches'] for r in records),
        max_abs_rmse_difference=max(valid_deltas),all_gt_inputs_match_history=all(r['gt_matches_history'] for r in records),
        elapsed_seconds=time.perf_counter()-start,parameters_buffers_unchanged=before==after,
        optimizer_created=False,optimizer_updates=0,OS_final_test=False,UBCv2=False)
    save_json(out/'per_pair.json',records);save_json(out/'completion.json',status);save_json(out/'sources_after.json',sources);save_json(out/'frozen_after.json',after)
    np.savez_compressed(out/'states.npz',sample_id=np.array([r['sample_id'] for r in records]),**{k:np.stack([r[k] for r in storage]) for k in storage[0]})
    print(json.dumps(status),flush=True)
    if not status['reproduced']:raise RuntimeError('Legacy anchor not reproduced; diagnose protocol before staged run')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/u_late_stage_diagnostic.json');a=p.parse_args();run(a.config)
