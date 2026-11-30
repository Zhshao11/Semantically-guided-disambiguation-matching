"""Pickle-free exact input/feature/candidate/hypothesis replay with SHA256 binding."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .deferred_contracts import CandidateBank,HypothesisBank,FeatureGeometry
from .deferred_pipeline import PreparedMatching


def _digest(arrays):
    h=hashlib.sha256()
    for k in sorted(arrays):
        a=np.ascontiguousarray(arrays[k]);h.update(k.encode());h.update(str((a.dtype,a.shape)).encode());h.update(a.tobytes())
    return h.hexdigest()


def save_replay(path,prepared,pool,config,weight_manifest,sampling_context):
    path=Path(path)
    if path.exists() or path.with_suffix('.json').exists():raise FileExistsError('Never overwrite replay identities')
    arrays={};bank=prepared.bank
    for k in ['source_xy','source_valid','candidate_xy_coarse','candidate_score','candidate_valid','candidate_id','coverage_cells']:
        arrays['bank_'+k]=getattr(bank,k).detach().cpu().numpy()
    for k,v in prepared.images.items():arrays['image_'+k]=v.detach().cpu().numpy()
    geometries={}
    for stage,sides in prepared.stage_features.items():
        geometries[stage]={}
        for side,field in sides.items():
            for k in ['feature','valid']:arrays[stage+'_'+side+'_'+k]=field[k].detach().cpu().numpy()
            geometries[stage][side]=field['geometry'].manifest()
    for k in ['hypothesis_affine_coarse','hypothesis_valid','hypothesis_id']:arrays['pool_'+k]=getattr(pool,k).detach().cpu().numpy()
    metadata=dict(schema='deferred_shared_replay_v1',content_sha256=_digest(arrays),sample_ids=list(bank.sample_ids),source_image_hw=list(bank.source_image_hw),target_image_hw=list(bank.target_image_hw),
        feature_geometry=geometries,preparation_metadata=prepared.metadata,pool_diagnostics=list(pool.diagnostics),config=config,weight_manifest=weight_manifest,sampling_context=sampling_context,
        training_weight=False,contains_input_feature_evidence=True)
    path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**arrays)
    metadata['archive_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix('.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return metadata


def load_replay(path,device='cpu',expected_config=None,expected_weights=None):
    path=Path(path);metadata=json.loads(path.with_suffix('.json').read_text())
    if metadata['schema']!='deferred_shared_replay_v1' or hashlib.sha256(path.read_bytes()).hexdigest()!=metadata['archive_sha256']:
        raise ValueError('Replay archive/schema hash mismatch')
    if expected_config is not None and metadata['config']!=expected_config:raise ValueError('Replay configuration changed')
    if expected_weights is not None and metadata['weight_manifest']!=expected_weights:raise ValueError('Replay weight identities changed')
    with np.load(path,allow_pickle=False) as saved:arrays={k:saved[k] for k in saved.files}
    if _digest(arrays)!=metadata['content_sha256']:raise ValueError('Replay content changed')
    def tensor(k):return torch.as_tensor(arrays[k],device=device)
    fields={k:tensor('bank_'+k) for k in ['source_xy','source_valid','candidate_xy_coarse','candidate_score','candidate_valid','candidate_id','coverage_cells']}
    bank=CandidateBank(**fields,source_image_hw=tuple(metadata['source_image_hw']),target_image_hw=tuple(metadata['target_image_hw']),sample_ids=tuple(metadata['sample_ids'])).validate()
    images={k[6:]:tensor(k) for k in arrays if k.startswith('image_')}
    features={}
    for stage,sides in metadata['feature_geometry'].items():
        features[stage]={}
        for side,g in sides.items():
            geometry=FeatureGeometry(**{k:tuple(v) for k,v in g.items()})
            features[stage][side]=dict(feature=tensor(stage+'_'+side+'_feature'),valid=tensor(stage+'_'+side+'_valid'),geometry=geometry,
                native_support=images['source_support' if side=='optical' else 'target_support'])
    pool=HypothesisBank(**{k:tensor('pool_'+k) for k in ['hypothesis_affine_coarse','hypothesis_valid','hypothesis_id']},diagnostics=tuple(metadata['pool_diagnostics'])).validate(len(bank.source_xy))
    return PreparedMatching(bank,features,images,metadata['preparation_metadata']),pool,metadata


def save_trace(path,result):
    """Coordinates, stable IDs, deltas and KxH support at every real stage."""
    path=Path(path)
    if path.exists():raise FileExistsError('Trace exists')
    bank=result['candidate_bank'];arrays={
        'source_xy':bank.source_xy,'source_valid':bank.source_valid,'candidate_xy_coarse':bank.candidate_xy_coarse,'candidate_id':bank.candidate_id,
        'candidate_score':bank.candidate_score,'candidate_valid':bank.candidate_valid}
    for stage in ['128','256']:
        for k in ['refined_xy','delta_xy','local_score','refined_valid']:arrays[stage+'_'+k]=result['stage'+stage][k]
    for stage in ['coarse','128','256']:
        for k in ['candidate_residual','candidate_support','unique_source_support']:arrays[stage+'_'+k]=result['support_coarse' if stage=='coarse' else 'support'+stage][k]
    for k in ['hypothesis_affine_coarse','hypothesis_valid','hypothesis_id','hypothesis_affine_final','hypothesis_final_valid','hypothesis_final_score',
              'selected_hypothesis_id','selected_candidate_id','selected_valid','final_affine','final_valid']:arrays[k]=result[k]
    path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in arrays.items()})
    info=dict(pipeline_mode=result['pipeline_mode'],failure_reason=result['failure_reason'],branch_results=result['branch_results'],events=result['events'],
        backend_calls=result['backend_calls'],refinement_candidates128=result['refinement_candidates128'],refinement_candidates256=result['refinement_candidates256'],
        timings=result['timings'],locator_status=result['locator_status'],archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    path.with_suffix('.json').write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


@torch.no_grad()
def diagnose_result(result,ground_truth_affine):
    """Optional offline synthetic diagnostic; never used by inference/selection."""
    bank=result['candidate_bank'];truth=torch.as_tensor(ground_truth_affine,device=bank.source_xy.device,dtype=bank.source_xy.dtype)
    if truth.shape[-2:]==(3,3):truth=truth[...,:2,:]
    if truth.shape==(2,3):truth=truth[None].expand(len(bank.source_xy),-1,-1)
    if truth.shape!=(len(bank.source_xy),2,3):raise ValueError('Diagnostic GT shape mismatch')
    expected=torch.einsum('bij,bnj->bni',truth[...,:2],bank.source_xy)+truth[...,2][:,None]
    predicted=torch.einsum('bij,bnj->bni',result['final_affine'][...,:2],bank.source_xy)+result['final_affine'][...,2][:,None]
    mask=bank.source_valid & result['final_valid'][:,None]
    values=(expected-predicted).square().sum(-1)
    return dict(mapping_rmse_px=[float(values[i,mask[i]].mean().sqrt()) if mask[i].any() else None for i in range(len(mask))],
                scope='offline synthetic diagnostic only;does not change inference output')


@torch.no_grad()
def replay_path(path,model,context,legacy_locator,projection,locator,config,numerics,foundation_config,mode,device='cpu',expected_weights=None):
    """Replay any of four paths. Legacy reuses saved raw images/masks and its
    original fixed seed, never replaces the true old hypothesis algorithm with
    the new pool. New early/late consume the archived pool exactly.
    """
    from .deferred_pipeline import run_prepared,legacy_reference
    prepared,pool,receipt=load_replay(path,device,expected_config=config,expected_weights=expected_weights)
    if mode=='legacy_reference':
        im=prepared.images
        return legacy_reference(model,context,legacy_locator,projection,im['optical'],im['sar'],im['source_support'],im['target_support'],foundation_config)
    return run_prepared(prepared,locator,mode,config,numerics,foundation_config['geometry'],pool=pool,sampling_context=receipt['sampling_context'])
