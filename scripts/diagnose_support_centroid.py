"""Fixed128-response readout probe, unchanged U-late geometry, no encoder/query."""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from sdgm.coarse import sample_support
from sdgm.continuation_diagnostics import FrozenDiagnosticView
from sdgm.deferred_contracts import CandidateBank, HypothesisBank
from sdgm.deferred_pipeline import PreparedMatching, run_prepared, synchronize
from sdgm.geometry import transform_points
from sdgm.io import save_json
from sdgm.locator_validation_metrics import validate_split_isolation, registration_rmse
from sdgm.multicandidate_geometry import probe_points
from sdgm.os_family_data import OSFamilyDataset, verify_freeze
from sdgm.raw_lineage import sha256_file
from sdgm.support_centroid_probe import response_statistics, probe_coordinates, Cached128Readout, outside_support_hull
from scripts.train_deferred_locator import configure_execution


def arr(t): return t.detach().cpu().numpy()


def pack_backend(result, batch, nine):
    arrays = {k: arr(result[k][0]) for k in ['selected_candidate_id','selected_hypothesis_id','fit_eligible',
        'robust_inlier_mask','robust_inlier_available','final_affine','final_valid']}
    n = result['candidate_bank'].source_xy.shape[1]
    arrays.update(branch_selected_id=np.full((4,n),-1,dtype=np.int64),
        branch_fit_eligible=np.zeros((4,n),bool), branch_robust_inliers=np.zeros((4,n),bool),
        branch_inlier_available=np.zeros(4,bool), branch_final_valid=np.zeros(4,bool),
        branch_hypothesis_id=np.full(4,-1,dtype=np.int64))
    for branch in result['branch_results'][0]:
        h=branch['hypothesis_slot']
        arrays['branch_selected_id'][h]=branch['selected_candidate_ids']
        arrays['branch_fit_eligible'][h]=branch['fit_eligible']
        arrays['branch_final_valid'][h]=branch['backend']['valid']
        arrays['branch_hypothesis_id'][h]=branch['hypothesis_id']
        if branch['robust_inlier_available']:
            arrays['branch_robust_inliers'][h]=branch['robust_inlier_mask']
            arrays['branch_inlier_available'][h]=True
        if branch['confidence_rejected_count']:
            raise ValueError('Quality strategy changed')
    device=batch['matrix'].device;probes=probe_points(n=17);gt=arr(batch['matrix'][0]);truth=transform_points(gt,probes)
    keep=sample_support(batch['source_support'],torch.tensor(probes,dtype=torch.float32,device=device),(256,256)) & sample_support(
        batch['target_support'],torch.tensor(truth,dtype=torch.float32,device=device),(256,256))
    rmse=registration_rmse(arrays['final_affine'],bool(arrays['final_valid']),gt,probes,arr(keep[0]))
    outcome=(result['failure_stage'][0] if not arrays['final_valid'] else 'no_valid_evaluation_probes' if rmse is None
        else 'valid_transform_rmse_above3' if rmse>nine['success_rmse_px'] else 'success')
    row=dict(sample_id=batch['id'][0],family_id=batch['family_id'][0],success_le3px=bool(rmse is not None and rmse<=nine['success_rmse_px']),
        rmse_px=rmse,final_valid=bool(arrays['final_valid']),failure_stage=outcome,failure_reason=result['failure_reason'][0],
        gt_probe_count=int(keep.sum()),fit_eligible_count=int(result['fit_eligible'].sum()),
        robust_inlier_count=int(result['robust_inlier_mask'].sum()) if result['robust_inlier_available'][0] else None,
        backend_calls=result['backend_calls'],quality_decisions=False,local_queries128=0,local_queries256=0,
        branch_results=result['branch_results'][0])
    return arrays,row


@torch.no_grad()
def run(config_path, output, pilot=False):
    torch.optim.Optimizer.__init__=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('No optimizer in fixed-response probe'))
    cfg=json.loads(Path(config_path).read_text());root=Path(cfg['cache_root']);out=Path(output)
    if out.exists():raise FileExistsError('New output required')
    for name,sha in cfg['cache_sha256'].items():
        if sha256_file(root/name)!=sha:raise ValueError('Fixed cache metadata changed: '+name)
    if sha256_file(cfg['fixed_input'])!=cfg['fixed_input_sha256']:raise ValueError('Fixed A/H input archive changed')
    prior=json.loads((root/'preflight.json').read_text());nine=json.loads(Path(cfg['nine_config']).read_text())
    formal=json.loads(Path(nine['formal_config']).read_text());pipeline=json.loads(Path(nine['pipeline_config']).read_text())
    foundation=json.loads(Path(pipeline['final_estimator_config'].split(':')[0]).read_text())
    numerics=json.loads(Path(pipeline['hypothesis_numerics_from'].split(':')[0]).read_text())['hypotheses']
    if prior['common_pipeline']!=pipeline or prior['geometry_backend']!=foundation['geometry'] or prior['hypothesis_numerics']!=numerics:
        raise ValueError('Current backend/config differs from original cache')
    if prior['execution']!=formal['execution'] or prior['weights']['U']['actual_state_sha256']!=nine['states']['U']['weight_sha256']:
        raise ValueError('Numerics or original U identity changed')
    paths={k:v for k,v in pipeline['weights_and_freeze_manifest'].items() if k.endswith('_checkpoint')}
    for key,path in paths.items():
        if sha256_file(path)!=pipeline['weights_and_freeze_manifest'][key.replace('_checkpoint','_sha256')]:raise ValueError('Original weights changed')
    for name,sha in nine['checkpoint_files_sha256'].items():
        if sha256_file(Path(nine['checkpoint_root'])/name)!=sha:raise ValueError('Locator archive changed')
    configure_execution(formal,formal['execution']['device']);device=torch.device(formal['execution']['device'])
    family=Path(nine['family_root']);verify_freeze(family)
    train_path=family/'native256_train.jsonl';val_path=family/'native256_val.jsonl'
    for p,key in [(train_path,'train_manifest_sha256'),(val_path,'validation_manifest_sha256'),(Path(nine['validation_plans']),'validation_plans_sha256')]:
        if sha256_file(p)!=nine[key]:raise ValueError('Frozen sample/augmentation schedule changed')
    train=[json.loads(l) for l in train_path.read_text().splitlines()];val=[json.loads(l) for l in val_path.read_text().splitlines()]
    isolation=validate_split_isolation(train,val)
    plans=[json.loads(l) for l in Path(nine['validation_plans']).read_text().splitlines()]
    if len(val)!=952 or [r['sample_id'] for r in val]!=[p['sample_id'] for p in plans]:raise ValueError('Fixed952 schedule changed')
    parent=json.loads(Path(nine['parent_data_config']).read_text())
    data=OSFamilyDataset(family,'val',parent,training=False);view=FrozenDiagnosticView(data,range(len(data)),plans)
    with np.load(cfg['fixed_input'],allow_pickle=False) as z:fixed={k:z[k] for k in z.files}
    oldrows={(r['sample_id'],r['intervention']):r for r in json.loads((root/'per_pair.json').read_text())}
    files=json.loads((root/'pair_state_files.json').read_text())
    if len(files)!=952 or len(fixed['sample_id'])!=952:raise ValueError('Incomplete archived population')
    out.mkdir(parents=True);(out/'pair_states').mkdir();save_json(out/'locked_protocol.json',cfg)
    sources=[config_path,'scripts/diagnose_support_centroid.py','sdgm/support_centroid_probe.py','sdgm/deferred_pipeline.py',
        'sdgm/deferred_geometry.py','sdgm/multicandidate_geometry.py',nine['pipeline_config'],nine['formal_config'],cfg['nine_config']]
    hashes={p:sha256_file(p) for p in sources};save_json(out/'source_hashes.json',hashes)
    save_json(out/'preflight.json',dict(isolation=isolation,weight_identity=prior['weights']['U'],
        original_weights_content_verified=True,no_model_loaded=True,no_encoder=True,no_feature_queries=True,
        prior_cache_preflight_sha256=cfg['cache_sha256']['preflight.json'],execution=formal['execution'],
        geometry_backend=foundation['geometry'],pipeline=pipeline,OS_final_test=False,UBCv2=False))
    records=[];outputs=[];tick=time.perf_counter();cache_checks=[]
    tensor=lambda a:torch.as_tensor(a,device=device)
    for i,batch in enumerate(DataLoader(view,batch_size=1,shuffle=False)):
        if pilot and i>=2:break
        batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
        f=files[i];p=root/f['path']
        if sha256_file(p)!=f['sha256']:raise ValueError('Fixed response cache changed')
        with np.load(p,allow_pickle=False) as z:a={k:z[k] for k in z.files}
        sid=batch['id'][0]
        if sid!=f['sample_id'] or sid!=str(fixed['sample_id'][i]) or batch['family_id'][0]!=str(fixed['family_id'][i]):raise ValueError('Sample/family order changed')
        np.testing.assert_array_equal(arr(batch['matrix'][0]),fixed['gt_matrix'][i])
        for key in ['source_xy','source_valid','candidate_xy_coarse','candidate_valid','candidate_id']:
            np.testing.assert_array_equal(a[key],fixed[key][i])
        stats=response_statistics(a['normal_score128'],a['normal_probability128'],a['normal_sample_valid128'],a['offset_xy'],float(a['temperature']),a['normal_delta128'])
        if np.nanmax(stats['delta_reconstruction_error_px'])>5e-5:raise ValueError('Cached probability no longer reconstructs original delta')
        coords=probe_coordinates(a,stats)
        incomplete=coords['incomplete128'];complete=(a['candidate_valid']&a['source_valid'][:,None])&~incomplete
        np.testing.assert_array_equal(coords['corrected_xy128'][complete],a['normal_xy128'][complete])
        if not np.array_equal(coords['corrected_valid128'],a['normal_valid128']):raise ValueError('Probe changed validity')
        bank=CandidateBank(*[tensor(fixed[k][i][None]) for k in ['source_xy','source_valid','candidate_xy_coarse','candidate_score','candidate_valid','candidate_id']],
            (256,256),(256,256),tensor(fixed['coverage_cells'][i][None]),(sid,)).validate()
        pool=HypothesisBank(*[tensor(fixed[k][i][None]) for k in ['hypothesis_affine_coarse','hypothesis_valid','hypothesis_id']],
            (dict(exact_fixed_pool=True),)).validate(1)
        # No actual feature field exists: a query would fail immediately.
        # Pipeline reads only the geometry key before delegating; no feature,
        # native support or validity tensor is present to run a query.
        fields={s:{side:{'geometry':None} for side in ['optical','sar']} for s in ['128','256']}
        prepared=PreparedMatching(bank,fields,{k:batch[k] for k in ['optical','sar','source_support','target_support']},dict(encoding_calls=0,feature_queries=0))
        stored={k:a[k] for k in ['source_xy','source_valid','candidate_xy_coarse','candidate_valid','candidate_id','gt_xy','gt_valid','normal_xy128','normal_valid128','fallback_xy128']}
        stored.update(coords);stored.update({'stat_'+k:v for k,v in stats.items()})
        stored.update(hypothesis_id=fixed['hypothesis_id'][i],hypothesis_valid=fixed['hypothesis_valid'][i],
            hypothesis_affine_coarse=fixed['hypothesis_affine_coarse'][i],sample_id=np.array(sid),family_id=np.array(batch['family_id'][0]))
        outside=outside_support_hull(stats['corrected_delta32'],a['normal_sample_valid128'],a['offset_xy'],cfg['geometry_diagnostic_tolerance_px'])
        stored['probe_outside_support_hull']=outside
        stored['probe_outside_native_image']=((coords['corrected_xy128']<0)|(coords['corrected_xy128']>255)).any(-1)
        for kind in cfg['readouts']:
            adapter=Cached128Readout(a,coords,pipeline,kind);synchronize(device);start=time.perf_counter()
            result=run_prepared(prepared,adapter,'multi_late_shared',pipeline,numerics,foundation['geometry'],pool=pool)
            synchronize(device);elapsed=time.perf_counter()-start
            arrays,row=pack_backend(result,batch,nine);row.update(intervention=kind,pair_index=i,
                timing=dict(post_cache_backend_seconds=elapsed,**result['timings']))
            if result['candidate_bank'] is not bank or result['hypothesis_bank'] is not pool:raise ValueError('Fixed A/H object identity changed')
            if result['refinement_candidates128'] or result['refinement_candidates256']:raise ValueError('Unexpected query')
            if kind in ['original','zero']:
                prefix='normal_' if kind=='original' else 'fallback_'
                for key,value in arrays.items():np.testing.assert_array_equal(value,a[prefix+key])
                old=oldrows[(sid,'only128' if kind=='original' else 'incomplete128_zero')]
                for key in ['success_le3px','rmse_px','final_valid','failure_stage','fit_eligible_count','robust_inlier_count']:
                    if row[key]!=old[key]:raise ValueError('Cached baseline backend changed: '+key)
            for key,value in arrays.items():stored[kind+'_'+key]=value
            records.append(row)
        dest=out/'pair_states'/f'{i:04d}.npz';np.savez_compressed(dest,**stored)
        outputs.append(dict(pair_index=i,sample_id=sid,path=str(dest.relative_to(out)),sha256=sha256_file(dest),cache_sha256=f['sha256']))
        if (i+1)%50==0 or pilot:print(json.dumps(dict(pairs=i+1,total=952)),flush=True)
    if hashes!={p:sha256_file(p) for p in sources}:raise RuntimeError('Source changed during readout probe')
    save_json(out/'per_pair.json',records);save_json(out/'pair_state_files.json',outputs)
    save_json(out/'completion.json',dict(completed=True,phase='pilot' if pilot else 'full952',pairs=len(outputs),
        original_and_zero_backend_exactly_reproduced=True,complete_windows_bitwise_unchanged=True,
        validity_unchanged=True,no_model_loaded=True,feature_queries=0,stage256_queries=0,
        optimizer_created=False,optimizer_updates=0,training=False,OS_final_test=False,UBCv2=False,
        elapsed_seconds=time.perf_counter()-tick,corrected_outside_hull_not_clipped=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/support_centroid_probe.json');p.add_argument('--output',required=True);p.add_argument('--pilot',action='store_true')
    a=p.parse_args();run(a.config,a.output,a.pilot)
