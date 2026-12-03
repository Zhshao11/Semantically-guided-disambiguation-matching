"""Mature locator adapter contracts; synthetic only, no optimizer or real data."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sdgm.geometry import homogeneous
from sdgm.local_refinement import LocalEvidenceRefiner,sample_map
from sdgm.multicandidate_geometry import choose_after_refinement,robust_affine
from sdgm.four_branch_localization import localize_four


def case():
    cfg=json.loads(Path('configs/matching_foundation.json').read_text())
    torch.manual_seed(7);head=LocalEvidenceRefiner(cfg['refiner']).requires_grad_(False).eval()
    # Constant matching evidence gives symmetric soft offsets. Learned quality
    # explicitly deterministic for testing; production strictly loads old head.
    with torch.no_grad():
        for p in head.quality.parameters():p.zero_()
        head.quality[-1].bias.fill_(2.)
    maps={side+str(scale):torch.ones(1,32,256//scale,256//scale) for side in ['optical','sar'] for scale in [4,2]}
    y,x=torch.meshgrid(torch.linspace(40,200,4),torch.linspace(40,200,4),indexing='ij')
    source=torch.stack([x,y],-1).reshape(1,16,2)
    matrices=torch.eye(3)[:2].expand(4,2,3).clone();matrices[:,:,2]=torch.tensor([[2.,-1.],[4.,2.],[-2.,3.],[1.,-3.]])
    xy=source[:,:,None]+torch.tensor([[2.,-1.],[4.,2.],[-2.,3.],[1.,-3.]])
    args=dict(refiner=head,maps=maps,source_xy=source,candidate_xy=xy,coarse_transform=matrices,
        coarse_valid=torch.ones(4,dtype=torch.bool),selected_candidate=torch.arange(4)[:,None].expand(4,16).clone(),
        selected_valid=torch.ones(4,16,dtype=torch.bool),source_valid=torch.ones(1,16,dtype=torch.bool),
        source_support=torch.ones(1,1,256,256,dtype=torch.bool),target_support=torch.ones(1,1,256,256,dtype=torch.bool),foundation=cfg)
    return args


@pytest.mark.parametrize('stride',[4,2])
def test_real_scale_sampling_maps_original_pixel_centers_and_affine_direction(stride):
    y,x=torch.meshgrid(torch.arange(256//stride),torch.arange(256//stride),indexing='ij')
    physical=torch.stack([x,y],0).float()*stride+(stride-1)/2
    points=torch.tensor([[[43.25,86.75],[157.,186.]]])
    actual=sample_map(physical[None],points)
    torch.testing.assert_close(actual,points,atol=2e-5,rtol=1e-6)
    args=case();out=localize_four(**args)
    expected=np.einsum('hij,nj->hni',args['coarse_transform'][:,:,:2].numpy(),args['source_xy'][0].numpy())+args['coarse_transform'][:,:,2].numpy()[:,None]
    np.testing.assert_allclose(out['arrays']['initial_query_xy'],expected,atol=1e-5)
    assert out['arrays']['final_valid'].all()
    np.testing.assert_allclose(out['arrays']['final_transform'],args['coarse_transform'].numpy(),atol=3e-5)


def test_changed_legal_initialization_changes_actual_local_queries():
    args=case();seen=[]
    original=args['refiner'].local_cost
    def spy(maps,source,centers,*rest):seen.append(centers.clone());return original(maps,source,centers,*rest)
    args['refiner'].local_cost=spy
    localize_four(**args);first=seen[0];seen.clear()
    args['coarse_transform'][0,0,2]+=7
    localize_four(**args)
    assert not torch.equal(first,seen[0]);torch.testing.assert_close(seen[0][...,0],first[...,0]+7)


def test_branch_isolation_permutation_and_frozen_buffers():
    args=case();before={k:v.clone() for k,v in args['refiner'].state_dict().items()};maps=copy.deepcopy(args['maps'])
    original=localize_four(**args)
    args['coarse_transform'][0,0,2]+=5
    changed=localize_four(**args)
    for key in original['arrays']:
        if key=='source_xy':continue
        np.testing.assert_allclose(original['arrays'][key][1:],changed['arrays'][key][1:],atol=0,rtol=0)
    order=torch.tensor([2,0,3,1]);base=case();expected=localize_four(**base)
    for key in ['coarse_transform','coarse_valid','selected_candidate','selected_valid']:base[key]=base[key][order]
    permuted=localize_four(**base)
    for key in expected['arrays']:
        if key=='source_xy':continue
        np.testing.assert_allclose(permuted['arrays'][key],expected['arrays'][key][order],atol=0,rtol=0)
    assert all(torch.equal(v,args['refiner'].state_dict()[k]) for k,v in before.items())
    assert all(torch.equal(v,args['maps'][k]) for k,v in maps.items())
    assert not args['refiner'].training and all(p.grad is None and not p.requires_grad for p in args['refiner'].parameters())


def test_all_invalid_slots_do_not_call_locator_or_copy_valid_outputs():
    args=case();args['coarse_valid'].zero_()
    def forbidden(*a,**k):raise AssertionError('Invalid slot entered locator')
    args['refiner'].forward=forbidden
    out=localize_four(**args)
    assert not out['arrays']['final_valid'].any() and not out['arrays']['final_transform'].any()
    assert all(s['failure_reason']=='coarse_invalid' and not s['backend_called'] for s in out['statuses'])


@pytest.mark.parametrize('kind',['outside','insufficient','degenerate','nonfinite','no_queries'])
def test_explicit_safe_failures(kind):
    args=case()
    if kind=='outside':args['coarse_transform'][:,:,2]=10000
    if kind=='insufficient':args['selected_valid'][:,3:]=False
    if kind=='degenerate':args['source_xy'][0,:,1]=100
    if kind=='nonfinite':args['coarse_transform'][:,0,0]=float('nan')
    if kind=='no_queries':args['selected_valid'].zero_()
    out=localize_four(**args)
    assert not out['arrays']['final_valid'].any()
    assert all(s['failure_reason'] for s in out['statuses'])


def test_gt_cannot_enter_adapter_and_no_implicit_forward_access():
    args=case();first=localize_four(**args)
    with pytest.raises(TypeError):localize_four(**args,gt_affine=torch.eye(3))
    # Evaluation targets are separate objects and never function arguments.
    gt=torch.eye(3);gt[:2,2]=1000
    second=localize_four(**args)
    for key in first['arrays']:np.testing.assert_array_equal(first['arrays'][key],second['arrays'][key])


def test_single_branch_calls_match_original_locator_filter_and_backend():
    args=case();out=localize_four(**args);source=args['source_xy'][0].numpy();cfg=args['foundation']
    h=0;center=torch.einsum('ij,nj->ni',args['coarse_transform'][h,:,:2],args['source_xy'][0])+args['coarse_transform'][h,:,2]
    with torch.inference_mode():direct=args['refiner'](args['maps'],args['source_xy'],center[None,:,None],torch.ones(1,16,1,dtype=torch.bool),args['source_support'],args['target_support'])
    target=direct['refined'][0].numpy();valid=direct['valid'][0].numpy();q=direct['probability'][0].numpy()
    selected=choose_after_refinement(source,target,valid,q,dict(matrices=[homogeneous(args['coarse_transform'][h].numpy())]),cfg['geometry'],cfg['refiner']['confidence_threshold'])
    keep=selected['accepted'];final=robust_affine(source[keep],target[:,0][keep],q[:,0][keep],cfg['geometry'],cfg['geometry']['seed']+1)
    np.testing.assert_array_equal(out['arrays']['locator_refined'][h],target[:,0])
    np.testing.assert_array_equal(out['arrays']['fit_accepted'][h],keep)
    np.testing.assert_array_equal(out['arrays']['final_transform'][h],np.asarray(final['matrix'])[:2])


def test_archive_comparison_is_pairwise_and_catches_same_total_swaps():
    from types import SimpleNamespace
    from scripts.evaluate_four_branch_localization import coarse_records,evaluation_domain,errors
    args=case();src=args['source_xy'];batch=dict(id=['synthetic'],family_id=['family'],matrix=torch.eye(3)[None],source_support=args['source_support'],target_support=args['target_support'])
    cfg=dict(comparison=dict(control_grid=[17,17],coarse_rmse_atol=1e-6,coarse_rmse_rtol=1e-4))
    controls,valid=evaluation_domain(batch,dict(source_xy=src),cfg)
    out=dict(affine_hard=args['coarse_transform'][None],hard_valid=args['coarse_valid'][None])
    es=errors(out['affine_hard'],out['hard_valid'],controls,valid,batch['matrix'])[0]
    from sdgm.four_branch_smoke_audit import object_digest
    fp=object_digest(dict(controls=controls[0],valid=valid[0],gt=batch['matrix'][0],source_support=batch['source_support'][0],target_support=batch['target_support'][0]))
    archive=dict(family_id='family',candidate_method='A',candidate_fingerprint='fixed',domain_fingerprint=fp,valid_controls=int(valid[0].sum()),branches=[dict(hard_valid=True,hard_gt=dict(rmse_px=e)) for e in es])
    runtime=SimpleNamespace(cfg=cfg,archive={'synthetic':archive})
    meta=dict(candidate_methods=['A'],candidate_fingerprint='fixed')
    records=coarse_records(runtime,batch,out,{},controls,valid,meta)
    assert records[0]['historical_validity_and_error_and_inputs_matched']
    # Slot permutation preserves total successes, but per-slot replay must fail.
    out['affine_hard']=out['affine_hard'][:,[1,0,2,3]]
    with pytest.raises(AssertionError):coarse_records(runtime,batch,out,{},controls,valid,meta)


def test_gt_absent_from_coarse_inference_signature():
    import inspect
    from scripts.evaluate_four_branch_localization import Runtime
    assert list(inspect.signature(Runtime.infer).parameters)==['self','optical','sar','source_support','target_support','sample_ids']
