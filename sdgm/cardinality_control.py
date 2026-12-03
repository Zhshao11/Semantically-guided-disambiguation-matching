"""Cardinality experiment plumbing only; all model/loss/locator math is reused."""
import copy
import hashlib
import json
from pathlib import Path

import torch

from .cardinality_ablation import CardinalityAffine
from .four_branch_localization import refine_one_branch,filter_and_fit


def sha256(path):
    digest=hashlib.sha256()
    with open(path,'rb') as file:
        for chunk in iter(lambda:file.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def require_preparation_only(config):
    if config.get('training_authorized',False) or config.get('development_evaluation_authorized',False):
        raise PermissionError('This preparation round permits no training or complete evaluation')


def load_single_zero(path,expected_sha256):
    if sha256(path)!=expected_sha256:raise ValueError('Single-zero checkpoint identity mismatch')
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state['progress']!={'loops':0,'actual_updates':0,'natural_skips':0} or state['optimizer']['state']:
        raise ValueError('Only independently trained1x1 ZERO-update initialization is allowed')
    if state['model']['generator']['queries'].shape!=(1,128):raise ValueError('Expected the existing single query')
    if state['sampler']['epoch'] or state['sampler']['cursor'] or state['sampler']['order']:
        raise ValueError('Zero data schedule required')
    return state


def generator_from_single_zero(config,state):
    if config['module']['candidate_count']!=4 or config['module']['hypothesis_count']!=1:
        raise ValueError('This controlled experiment is K4/H1 only')
    # Module constructors may initialize scratch values; preserve caller RNG and
    # overwrite EVERY state key strictly. K changes no parameter/buffer shapes.
    with torch.random.fork_rng(devices=[]):
        model=CardinalityAffine(config)
    model.load_state_dict(state['model']['generator'],strict=True)
    for name,value in model.state_dict().items():
        if not torch.equal(value,state['model']['generator'][name]):raise AssertionError(name)
    return model


def original_four_inputs(inputs):
    """Keep the actual original tensors/order/masks. IDs are metadata only."""
    if inputs['candidate_xy'].shape[-2:]!=(4,2) or inputs['candidate_valid'].shape[-1]!=4:
        raise ValueError('Original K4 bank required, no duplication or padding here')
    return inputs,None


def native_grid_identity(inputs):
    """Exact original stride8,offset3.5 ID; no nearest-neighbor association."""
    def ids(xy,valid):
        grid=((xy.detach()-3.5)/8).round().long()
        if ((xy.detach()-(grid.to(xy.dtype)*8+3.5)).abs().amax(-1)[valid]>1e-6).any():
            raise ValueError('Input is not the original native structural grid')
        index=grid[...,1]*32+grid[...,0]
        return torch.where(valid,index,-torch.ones_like(index))
    return dict(source_ids=ids(inputs['source_xy'],inputs['source_valid']),
                candidate_ids=ids(inputs['candidate_xy'],inputs['candidate_valid']&inputs['source_valid'][...,None]))


@torch.inference_mode()
def refine_and_fit_single(refiner,maps,source_xy,coarse,coarse_valid,selected_valid,source_valid,
                          source_support,target_support,foundation):
    """Same accepted1x1 coarse-init -> mature64/128 -> old singleton backend.

    K in the generator does not alter localization. Actual accepted coarse
    source rows, a SINGLE A*x query per row, then actual local evidence.
    """
    if source_xy.ndim!=3 or len(source_xy)!=1 or coarse.shape!=(2,3):
        raise ValueError('One pair and exactly one affine required')
    n=source_xy.shape[1]
    if selected_valid.shape!=(n,) or source_valid.shape!=(1,n):raise ValueError('Invalid single-source mask shape')
    empty=dict(localized=None,selected=None,final=None,inliers=None,initial_xy=None,input_valid=None)
    if not bool(coarse_valid):return dict(**empty,failure_reason='coarse_invalid')
    if not torch.isfinite(coarse).all():return dict(**empty,failure_reason='coarse_nonfinite')
    centers=torch.einsum('ij,nj->ni',coarse[:,:2],source_xy[0])+coarse[:,2]
    active=selected_valid&source_valid[0]
    local=refine_one_branch(refiner,maps,source_xy,centers,active,source_support,target_support,
                            foundation['refiner']['chunk_queries'])
    selected,final,inliers=filter_and_fit(source_xy[0].cpu().numpy(),local['refined'],local['valid'],
                                         local['probability'],coarse.cpu().numpy(),foundation)
    return dict(localized=local,selected=selected,final=final,inliers=inliers,
                initial_xy=centers.cpu().numpy(),input_valid=active.cpu().numpy(),
                failure_reason=None if final['valid'] else final['reason'])


def initialization_pack(single_zero,config,generator_config):
    """An initialization artifact, never a resume of a trained run."""
    pack=copy.deepcopy(single_zero)
    pack.update(config=copy.deepcopy(config),generator_config=copy.deepcopy(generator_config),
                initialization_only=True,optimizer_constructed_this_round=False,
                source_single_zero=dict(path=config['ablation']['zero_initialization_path'],
                                        sha256=config['ablation']['zero_initialization_sha256']))
    return pack


def prepared_reference(config,single_zero):
    path=Path(config['ablation']['prepared_initialization_path'])
    receipt=json.loads(path.with_name('real_teacher_zero_update_check.json').read_text())
    if sha256(path)!=receipt['initial_checkpoint_sha256']:raise ValueError('Prepared initialization SHA mismatch')
    pack=torch.load(path,map_location='cpu',weights_only=False)
    if not pack['initialization_only'] or pack['progress']!=single_zero['progress'] or pack['optimizer']['state']:
        raise ValueError('Prepared checkpoint must have zero updates')
    if set(pack['model'])!=set(single_zero['model']):raise ValueError('Prepared model part mismatch')
    for part,state in single_zero['model'].items():
        if set(state)!=set(pack['model'][part]):raise ValueError('Prepared state key mismatch')
        for name,value in state.items():
            if not torch.equal(value,pack['model'][part][name]):raise ValueError('Prepared state differs: '+part+'.'+name)
    expected=dict(pack['config']);actual=dict(config)
    for key in ['training_authorized','development_evaluation_authorized','authorization']:
        expected.pop(key,None);actual.pop(key,None)
    if expected!=actual:raise ValueError('Prepared training protocol differs from reviewed configuration')
    if pack['generator_config']!=json.loads(Path(config['generator_config']).read_text()):raise ValueError('Prepared generator configuration differs')
    return pack
