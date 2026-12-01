"""Versioned, pickle-free replay integrity plus mandatory formal-context checks.

Low-level load_replay supports explicit inspection of an archive. Formal
run_images/replay_path use load_verified_replay and require independently
constructed current inputs/config/actual weights/geometry, never self-compare.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .deferred_contracts import CandidateBank,HypothesisBank,FeatureGeometry
from .deferred_pipeline import PreparedMatching
from .deferred_identity import (
    SCHEMA,COORDINATES,EXCLUDED_CONFIG_FIELDS,ReplayContractError,fail,require,
    canonical,digest_json,array_record,arrays_manifest,metadata_digest,compare,
    effective_config,validate_geometry,actual_weights,
)

_METADATA_FIELDS = ['schema','context_scope','context','array_manifest','content_sha256',
                    'archive_sha256','auxiliary','integrity_sha256','nonfinite_policy']
_CONTEXT_FIELDS = ['sample_ids','source_image_hw','target_image_hw','image_identity',
                   'coordinates','feature_geometry','source_xy_identity','effective_config',
                   'weights','encoder_contract','sampling_context']
_ARRAY_FIELDS = (
    ['bank_'+k for k in ['source_xy','source_valid','candidate_xy_coarse','candidate_score','candidate_valid','candidate_id','coverage_cells','source_id']]+
    ['image_'+k for k in ['optical','sar','source_support','target_support']]+
    [stage+'_'+side+'_'+k for stage in ['128','256'] for side in ['optical','sar'] for k in ['feature','valid']]+
    ['pool_'+k for k in ['hypothesis_affine_coarse','hypothesis_valid','hypothesis_id']]
)


def _digest(arrays):return digest_json(arrays_manifest(arrays))


def _metadata_digest(metadata):return metadata_digest(metadata)


def _tensor_digest(value):return array_record(value)


def _collect(prepared,pool):
    bank=prepared.bank.validate();pool.validate(len(bank.source_xy));arrays={}
    for k in ['source_xy','source_valid','candidate_xy_coarse','candidate_score','candidate_valid','candidate_id','coverage_cells']:
        arrays['bank_'+k]=getattr(bank,k).detach().cpu().numpy()
    arrays['bank_source_id']=np.broadcast_to(np.arange(bank.source_xy.shape[1],dtype=np.int64),bank.source_valid.shape).copy()
    for k in ['optical','sar','source_support','target_support']:arrays['image_'+k]=prepared.images[k].detach().cpu().numpy()
    geometries={}
    for stage in ['128','256']:
        geometries[stage]={}
        for side in ['optical','sar']:
            field=prepared.stage_features[stage][side]
            for k in ['feature','valid']:arrays[stage+'_'+side+'_'+k]=field[k].detach().cpu().numpy()
            geometries[stage][side]=field['geometry'].manifest()
    for k in ['hypothesis_affine_coarse','hypothesis_valid','hypothesis_id']:arrays['pool_'+k]=getattr(pool,k).detach().cpu().numpy()
    return arrays,geometries


def _validate_context(context):
    require(context,_CONTEXT_FIELDS,'context')
    compare(COORDINATES,context['coordinates'],'context.coordinates')
    validate_geometry(context['feature_geometry'])
    for side in ['source','target']:
        hw=context[side+'_image_hw']
        if not isinstance(hw,list) or len(hw)!=2 or any(type(v) is not int or v<2 for v in hw):
            fail('context.'+side+'_image_hw','expected two integer sizes>=2')
    if not isinstance(context['sample_ids'],list) or any(not isinstance(s,str) for s in context['sample_ids']):
        fail('context.sample_ids','expected stable string IDs')
    canonical(context) # validates finite metadata and all field types


def _validate_arrays(arrays,context):
    missing=set(_ARRAY_FIELDS)-set(arrays);extra=set(arrays)-set(_ARRAY_FIELDS)
    if missing:fail('arrays.'+sorted(missing)[0],'missing required array')
    if extra:fail('arrays','unexpected arrays '+','.join(sorted(extra)))
    b=len(context['sample_ids']);sh=tuple(context['source_image_hw']);th=tuple(context['target_image_hw'])
    for key,hw in [('optical',sh),('sar',th),('source_support',sh),('target_support',th)]:
        a=arrays['image_'+key]
        if a.shape!=(b,1,*hw):fail('arrays.image_'+key,'shape/image size mismatch')
        if 'support' in key:
            if a.dtype!=np.bool_:fail('arrays.image_'+key,'boolean mask required')
        elif not np.isfinite(a).all():fail('arrays.image_'+key,'nonfinite encoder input forbidden')
    image_id={k:array_record(arrays['image_'+k]) for k in ['optical','sar','source_support','target_support']}
    compare(context['image_identity'],image_id,'context.image_identity')
    compare(context['source_xy_identity'],array_record(arrays['bank_source_xy']),'context.source_xy_identity')
    n=arrays['bank_source_xy'].shape[1]
    expected_source_ids=np.broadcast_to(np.arange(n,dtype=np.int64),(b,n))
    if not np.array_equal(arrays['bank_source_id'],expected_source_ids):fail('arrays.bank_source_id','source order identity changed')
    for stage in ['128','256']:
        for side in ['optical','sar']:
            g=context['feature_geometry'][stage][side];key=stage+'_'+side
            expected_hw=sh if side=='optical' else th
            if tuple(g['image_hw'])!=expected_hw:fail('context.feature_geometry.'+stage+'.'+side+'.image_hw','native image size mismatch')
            value=arrays[key+'_feature'];mask=arrays[key+'_valid']
            if value.shape!=(b,32,*g['feature_hw']):fail('arrays.'+key+'_feature','shape/feature geometry mismatch')
            if mask.shape!=(b,1,*g['feature_hw']) or mask.dtype!=np.bool_:fail('arrays.'+key+'_valid','boolean feature support shape mismatch')
            if not np.isfinite(np.where(mask,value,0.)).all():fail('arrays.'+key+'_feature','nonfinite supported feature')
    return True


def save_replay(path,prepared,pool,config,weight_manifest,sampling_context,*,runtime_context=None,numerics=None,foundation_config=None):
    path=Path(path)
    if path.suffix!='.npz':fail('path','replay archive must end in.npz')
    if path.exists() or path.with_suffix('.json').exists():raise FileExistsError('Never overwrite replay identities')
    arrays,geometry=_collect(prepared,pool);bank=prepared.bank
    facts=dict(sample_ids=list(bank.sample_ids),source_image_hw=list(bank.source_image_hw),target_image_hw=list(bank.target_image_hw),
        image_identity={k:array_record(prepared.images[k]) for k in ['optical','sar','source_support','target_support']},
        coordinates=COORDINATES,feature_geometry=geometry,source_xy_identity=array_record(bank.source_xy),
        effective_config=effective_config(config,numerics,foundation_config),weights=weight_manifest,
        encoder_contract={'inspection_only':True},sampling_context=sampling_context)
    if runtime_context is not None:
        _validate_context(runtime_context)
        for key in facts:
            if key!='encoder_contract':compare(runtime_context[key],facts[key],'context.'+key)
        context=runtime_context;scope='runtime_bound'
        require(context['weights'],['encoder_state_sha256','legacy_locator_state_sha256','locator_state_sha256','projection256_state_sha256'],'context.weights')
    else:
        context=facts;scope='inspection_only_not_formal_comparison'
    _validate_context(context);_validate_arrays(arrays,context)
    manifest=arrays_manifest(arrays)
    metadata=dict(schema=SCHEMA,context_scope=scope,context=context,array_manifest=manifest,content_sha256=digest_json(manifest),
        auxiliary=dict(preparation_metadata=prepared.metadata,pool_diagnostics=list(pool.diagnostics),
                       excluded_configuration_fields=list(EXCLUDED_CONFIG_FIELDS)),
        nonfinite_policy='nonfinite JSON/geometry,encoder inputs or valid evidence forbidden;invalid floating padding preserved byte-for-byte',
        integrity_scope='corruption and accidental-mismatch detection;not malicious-tamper authentication')
    path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**arrays)
    metadata['archive_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    metadata['integrity_sha256']=metadata_digest(metadata)
    path.with_suffix('.json').write_bytes(canonical(metadata)+b'\n')
    return metadata


def load_replay(path,device='cpu',expected_config=None,expected_weights=None,*,expected_context=None,numerics=None,foundation_config=None):
    """Integrity inspection, optionally context checked. Formal callers MUST use
    load_verified_replay, which rejects inspection-only or old formats.
    """
    path=Path(path)
    try:metadata=json.loads(path.with_suffix('.json').read_text())
    except (ValueError,OSError) as exc:fail('sidecar',str(exc))
    if metadata.get('schema')!=SCHEMA:fail('schema','unsupported replay format;v1 is explicitly legacy/inspection only and cannot be silently migrated')
    require(metadata,_METADATA_FIELDS,'metadata')
    if metadata_digest(metadata)!=metadata['integrity_sha256']:fail('metadata.integrity_sha256','metadata integrity digest mismatch')
    _validate_context(metadata['context'])
    try:archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:fail('archive',str(exc))
    if archive_sha256!=metadata['archive_sha256']:fail('archive_sha256','archive hash mismatch')
    if expected_context is not None:compare(expected_context,metadata['context'],'context')
    if expected_config is not None:compare(effective_config(expected_config,numerics,foundation_config),metadata['context']['effective_config'],'context.effective_config')
    if expected_weights is not None:compare(expected_weights,metadata['context']['weights'],'context.weights')
    try:
        with np.load(path,allow_pickle=False) as stored:arrays={k:stored[k] for k in stored.files}
    except (ValueError,OSError) as exc:fail('arrays',str(exc))
    manifest=arrays_manifest(arrays)
    if digest_json(manifest)!=metadata['content_sha256']:fail('content_sha256','array content digest mismatch')
    compare(metadata['array_manifest'],manifest,'array_manifest')
    _validate_arrays(arrays,metadata['context'])
    def tensor(k):return torch.as_tensor(arrays[k],device=device)
    context=metadata['context']
    fields={k:tensor('bank_'+k) for k in ['source_xy','source_valid','candidate_xy_coarse','candidate_score','candidate_valid','candidate_id','coverage_cells']}
    bank=CandidateBank(**fields,source_image_hw=tuple(context['source_image_hw']),target_image_hw=tuple(context['target_image_hw']),sample_ids=tuple(context['sample_ids'])).validate()
    images={k[6:]:tensor(k) for k in arrays if k.startswith('image_')};features={}
    for stage,sides in context['feature_geometry'].items():
        features[stage]={}
        for side,g in sides.items():
            geometry=FeatureGeometry(**{k:tuple(v) for k,v in g.items()})
            features[stage][side]=dict(feature=tensor(stage+'_'+side+'_feature'),valid=tensor(stage+'_'+side+'_valid'),geometry=geometry,
                native_support=images['source_support' if side=='optical' else 'target_support'])
    pool=HypothesisBank(**{k:tensor('pool_'+k) for k in ['hypothesis_affine_coarse','hypothesis_valid','hypothesis_id']},
        diagnostics=tuple(metadata['auxiliary']['pool_diagnostics'])).validate(len(bank.source_xy))
    return PreparedMatching(bank,features,images,metadata['auxiliary']['preparation_metadata']),pool,metadata


def load_verified_replay(path,expected_context,device='cpu'):
    if expected_context is None:fail('expected_context','independent current runtime context is mandatory')
    _validate_context(expected_context)
    result=load_replay(path,device,expected_context=expected_context)
    if result[2]['context_scope']!='runtime_bound':fail('context_scope','inspection-only replay cannot be a formal paired-comparison input')
    require(expected_context['weights'],['encoder_state_sha256','legacy_locator_state_sha256','locator_state_sha256','projection256_state_sha256'],'expected_context.weights')
    return result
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
              'selected_hypothesis_id','selected_candidate_id','selected_valid','refined_valid','fit_eligible','robust_inlier_mask','robust_inlier_available','final_affine','final_valid']:arrays[k]=result[k]
    path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**{k:v.detach().cpu().numpy() for k,v in arrays.items()})
    info=dict(pipeline_mode=result['pipeline_mode'],failure_reason=result['failure_reason'],failure_stage=result['failure_stage'],
        counts={k:v.cpu().tolist() for k,v in result['counts'].items()},
        mask_semantics=result['selected_valid_semantics'],branch_results=result['branch_results'],events=result['events'],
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
def replay_path(path,model,context,legacy_locator,projection,locator,config,numerics,foundation_config,mode,device='cpu',*,current_images,sample_ids):
    """Formal entry builds expected context from CURRENT inputs and modules.

    No expectation is read from the archive. Legacy keeps its original
    algorithm; new paths consume exact archived coarse slots.
    """
    from .deferred_pipeline import run_prepared,legacy_reference
    from .deferred_identity import build_runtime_context
    expected=build_runtime_context(model,legacy_locator,locator,current_images,sample_ids,config,numerics,foundation_config)
    prepared,pool,receipt=load_verified_replay(path,expected,device)
    if mode=='legacy_reference':
        im=prepared.images
        return legacy_reference(model,context,legacy_locator,projection,im['optical'],im['sar'],im['source_support'],im['target_support'],foundation_config)
    return run_prepared(prepared,locator,mode,config,numerics,foundation_config['geometry'],pool=pool,sampling_context=config['sampling_context'])
