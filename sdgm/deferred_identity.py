"""Deterministic replay integrity and independent runtime identity contracts.

Detects corruption and accidental mismatch, NOT malicious-tamper authenticity.
Finite JSON floats use Python's round-trip representation, with no rounding;
negative zero is preserved. Array hashes preserve dtype/shape and raw IEEE bits,
including nonfinite INVALID padding. Valid values are checked separately.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .continuation_diagnostics import state_digest

SCHEMA = 'deferred_shared_replay_v2'
EXCLUDED_CONFIG_FIELDS = (
    'pool_replay_path', 'pipeline_mode', 'paths', 'stage', 'reference_commit',
    'weights_and_freeze_manifest', 'hypothesis_numerics_from', 'final_estimator_config',
    'output', 'output_dir', 'report_path',
)
COORDINATES = dict(direction='source_to_target', units='original_pixels',
    pixel_center='zero_based_pixel_centers',
    feature_index='(original_xy-offset_xy)/stride_xy',
    normalized_grid='2*(feature_index+0.5)/(feature_W,feature_H)-1',
    interpolation='bilinear', align_corners=False, padding='zeros',
    support='complete_native_and_feature_mask_bilinear_support')


class ReplayContractError(ValueError):
    pass


def fail(field, reason):
    raise ReplayContractError(f'Replay {field}: {reason}')


def json_value(value, path='$'):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            fail(path, 'nonfinite metadata float is forbidden')
        return value
    if isinstance(value, (list, tuple)):
        return [json_value(v, f'{path}[{i}]') for i, v in enumerate(value)]
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            fail(path, 'metadata keys must be strings')
        return {k:json_value(v, path+'.'+k) for k,v in value.items()}
    fail(path, 'unsupported metadata type '+type(value).__name__)


def canonical(value):
    return json.dumps(json_value(value),sort_keys=True,separators=(',',':'),
                      ensure_ascii=False,allow_nan=False).encode('utf8')


def digest_json(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def array_record(value):
    if isinstance(value, torch.Tensor):
        value=value.detach().cpu().contiguous().numpy()
    array=np.ascontiguousarray(value)
    if array.dtype.hasobject or array.dtype.kind not in 'biuf':
        fail('arrays','only boolean/integer/floating arrays are supported')
    return dict(dtype=array.dtype.str,shape=list(array.shape),
                sha256=hashlib.sha256(array.tobytes(order='C')).hexdigest())


def arrays_manifest(arrays):
    return {k:array_record(arrays[k]) for k in sorted(arrays)}


def metadata_digest(metadata):
    # Archive hash is included; only the digest's own field is excluded.
    return digest_json({k:v for k,v in metadata.items() if k!='integrity_sha256'})


def compare(expected, actual, field):
    """Report the first exact field-level mismatch (including dtype/type)."""
    expected=json_value(expected);actual=json_value(actual)
    if isinstance(expected,dict):
        if not isinstance(actual,dict):fail(field,'expected object')
        for key in expected:
            if key not in actual:fail(field+'.'+key,'missing required field')
            compare(expected[key],actual[key],field+'.'+key)
        extra=set(actual)-set(expected)
        if extra:fail(field,'unexpected fields '+','.join(sorted(extra)))
    elif isinstance(expected,list):
        if not isinstance(actual,list) or len(expected)!=len(actual):fail(field,'length/type mismatch')
        for i,(a,b) in enumerate(zip(expected,actual)):compare(a,b,f'{field}[{i}]')
    elif type(expected) is not type(actual) or canonical(expected)!=canonical(actual):
        fail(field,f'identity mismatch (expected {expected!r}, got {actual!r})')


def require(mapping, names, field):
    if not isinstance(mapping,dict):fail(field,'expected object')
    for name in names:
        if name not in mapping:fail(field+'.'+name,'missing required field')


def effective_config(config,numerics=None,foundation_config=None):
    """Resolve linked configs to actual values, not filenames; preserve all
    unlisted keys conservatively. Path/output exclusions are explicit above.
    """
    if numerics is None:
        path=config['hypothesis_numerics_from'].split(':')[0]
        numerics=json.loads(Path(path).read_text())['hypotheses']
    if foundation_config is None:
        path=config['final_estimator_config'].split(':')[0]
        foundation_config=json.loads(Path(path).read_text())
    return json_value(dict(
        pipeline={k:v for k,v in config.items() if k not in EXCLUDED_CONFIG_FIELDS},
        hypothesis_numerics=numerics,
        final_estimator=foundation_config['geometry'],
        structure_candidates=dict(generator='A',K=4,nms_radius_px=24.0,
            order='descending_structural_logit_then_target_grid_index',
            invalid_slot='no_duplication,valid_false,id_minus1')))


def actual_weights(model,legacy_locator,locator):
    if any(m is None for m in [model,legacy_locator,locator]):
        fail('runtime.weights','actual encoder, legacy locator and new locator are required')
    return dict(encoder_state_sha256=state_digest(model.state_dict()),
        legacy_locator_state_sha256=state_digest(legacy_locator.state_dict()),
        locator_state_sha256=state_digest(locator.state_dict()),
        projection256_state_sha256=state_digest(locator.projection256.state_dict()))


def expected_geometry(source_hw,target_hw):
    result={}
    for stage,stride in [('128',2),('256',1)]:
        result[stage]={}
        for side,hw in [('optical',source_hw),('sar',target_hw)]:
            result[stage][side]=dict(image_hw=list(hw),feature_hw=[hw[0]//stride,hw[1]//stride],
                stride_xy=[stride,stride],offset_xy=[(stride-1)/2,(stride-1)/2])
    return result


def build_runtime_context(model,legacy_locator,locator,images,sample_ids,config,numerics,foundation_config):
    """Only current caller inputs/actual parameters are read. Never reads an
    archive or uses its own declarations as the expected contract.
    """
    for key in ['refinement_mode','stage_128_window','stage_256_window','refinement']:
        compare(config[key],locator.config[key],'runtime.locator_config.'+key)
    if 'locator_adaptation' in locator.config or 'locator_adaptation' in config:
        compare(locator.config.get('locator_adaptation'),config.get('locator_adaptation'),'runtime.locator_adaptation')
    required=['optical','sar','source_support','target_support']
    require(images,required,'runtime.images')
    source_hw=tuple(images['optical'].shape[-2:]);target_hw=tuple(images['sar'].shape[-2:])
    if tuple(model.image_hw)!=source_hw:fail('runtime.source_image_hw','encoder/input size mismatch')
    b=len(images['optical']);source=model.source_pixel_xy[None].expand(b,-1,-1)
    return json_value(dict(
        sample_ids=list(sample_ids),source_image_hw=list(source_hw),target_image_hw=list(target_hw),
        image_identity={k:array_record(images[k]) for k in required},
        coordinates=COORDINATES,feature_geometry=expected_geometry(source_hw,target_hw),
        source_xy_identity=array_record(source),
        effective_config=effective_config(config,numerics,foundation_config),
        weights=actual_weights(model,legacy_locator,locator),
        encoder_contract=dict(image_hw=list(model.image_hw),feature_hw=list(model.feature_hw),
                              temperature=float(model.temperature)),
        sampling_context=config['sampling_context']))


def validate_geometry(geometry):
    require(geometry,['128','256'],'context.feature_geometry')
    for stage in ['128','256']:
        require(geometry[stage],['optical','sar'],'context.feature_geometry.'+stage)
        for side,g in geometry[stage].items():
            field=f'context.feature_geometry.{stage}.{side}'
            require(g,['image_hw','feature_hw','stride_xy','offset_xy'],field)
            for key in ['image_hw','feature_hw','stride_xy','offset_xy']:
                values=g[key]
                if not isinstance(values,list) or len(values)!=2:fail(field+'.'+key,'expected two entries')
                if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in values):fail(field+'.'+key,'nonfinite/non-numeric geometry')
                if key!='offset_xy' and any(v<=0 for v in values):fail(field+'.'+key,'must be positive')
            if any(not isinstance(v,int) for v in g['image_hw']+g['feature_hw']):fail(field,'image/feature dimensions must be integers')
