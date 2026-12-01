"""v2 corruption/mismatch detection, independent of retrieval performance."""
import copy
from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest
import torch

from sdgm.deferred_identity import canonical,metadata_digest,actual_weights,build_runtime_context
from sdgm.deferred_replay import save_replay,load_replay,load_verified_replay,replay_path
from sdgm.deferred_pipeline import run_prepared
from deferred_test_helpers import CONFIG,FOUNDATION,NUMERICS,analytic_prepared,locator,runtime_fixture


def fixture(tmp_path):
    prepared,pool=analytic_prepared();m,c=locator();model,legacy,expected=runtime_fixture(prepared,m,c)
    path=tmp_path/'fixed.npz'
    save_replay(path,prepared,pool,c,expected['weights'],c['sampling_context'],runtime_context=expected)
    return path,prepared,pool,m,c,model,legacy,expected


def change_json(path,change,reseal=False):
    side=path.with_suffix('.json');metadata=json.loads(side.read_text());change(metadata)
    if reseal:metadata['integrity_sha256']=metadata_digest(metadata)
    side.write_text(json.dumps(metadata))


def test_v2_roundtrip_exact_arrays_and_metadata_key_order(tmp_path):
    path,p,h,m,c,model,legacy,expected=fixture(tmp_path)
    loaded,pool,receipt=load_verified_replay(path,expected)
    assert receipt['schema']=='deferred_shared_replay_v2'
    for key in ['source_xy','source_valid','candidate_xy_coarse','candidate_score','candidate_valid','candidate_id','coverage_cells']:
        torch.testing.assert_close(getattr(p.bank,key),getattr(loaded.bank,key),atol=0,rtol=0)
    for key in ['hypothesis_affine_coarse','hypothesis_valid','hypothesis_id']:
        torch.testing.assert_close(getattr(h,key),getattr(pool,key),atol=0,rtol=0)
    def reverse(value):
        if isinstance(value,dict):return {k:reverse(v) for k,v in reversed(list(value.items()))}
        if isinstance(value,list):return [reverse(v) for v in value]
        return value
    changed=reverse(receipt);assert canonical(changed)==canonical(receipt)
    path.with_suffix('.json').write_text(json.dumps(changed))
    load_verified_replay(path,expected)


def test_array_mutation_cannot_be_hidden_by_updating_archive_hash(tmp_path):
    path,*_=fixture(tmp_path)
    with np.load(path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    arrays['bank_candidate_score'][0,0,0]+=.125;np.savez_compressed(path,**arrays)
    with pytest.raises(ValueError,match='archive_sha256'):load_replay(path)
    change_json(path,lambda d:d.update(archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),True)
    with pytest.raises(ValueError,match='array content digest'):load_replay(path)


@pytest.mark.parametrize('field',['size','offset','sample'])
def test_metadata_only_tampering_fails_unified_integrity(tmp_path,field):
    path,*_=fixture(tmp_path)
    def edit(d):
        if field=='size':d['context']['source_image_hw'][0]=250
        if field=='offset':d['context']['feature_geometry']['128']['sar']['offset_xy'][0]=.75
        if field=='sample':d['context']['sample_ids'][0]='different'
    change_json(path,edit)
    with pytest.raises(ValueError,match='metadata.integrity_sha256'):load_replay(path)


@pytest.mark.parametrize('field',['sample_ids','effective_config','weights','feature_geometry','image_identity','sampling_context','source_xy_identity'])
def test_internally_self_consistent_archive_still_requires_current_context(tmp_path,field):
    path,p,h,m,c,model,legacy,expected=fixture(tmp_path)
    def edit(d):
        ctx=d['context']
        if field=='sample_ids':ctx[field][0]='other-sample'
        if field=='effective_config':ctx[field]['pipeline']['coarse_support_radius']=7.
        if field=='weights':ctx[field]['projection256_state_sha256']='0'*64
        if field=='feature_geometry':ctx[field]['256']['sar']['offset_xy'][0]=.125
        if field=='image_identity':ctx[field]['optical']['sha256']='0'*64
        if field=='sampling_context':ctx[field]['version']=2
        if field=='source_xy_identity':ctx[field]['sha256']='0'*64
    change_json(path,edit,True)
    with pytest.raises(ValueError,match='context.'+field):load_verified_replay(path,expected)


def test_runtime_entry_checks_current_inputs_config_weights_without_fallback(tmp_path,monkeypatch):
    import sdgm.deferred_pipeline as pipeline
    path,p,h,m,c,model,legacy,expected=fixture(tmp_path)
    cfg=copy.deepcopy(c);cfg['pool_replay_path']=str(path)
    monkeypatch.setattr(pipeline,'prepare_matching',lambda *a,**k:pytest.fail('No fallback to encoding or pool regeneration'))
    def call(config=cfg,images=p.images):
        return pipeline.run_images(model,None,legacy,None,m,images['optical'],images['sar'],images['source_support'],images['target_support'],p.bank.sample_ids,config,NUMERICS,FOUNDATION)
    call()
    bad=copy.deepcopy(cfg);bad['coarse_support_radius']=7.
    with pytest.raises(ValueError,match='effective_config'):call(bad)
    images={**p.images,'optical':p.images['optical'].clone()};images['optical'][0,0,0,0]=1.
    with pytest.raises(ValueError,match='image_identity.optical'):call(images=images)
    with torch.no_grad():next(m.projection256.parameters()).add_(.01)
    with pytest.raises(ValueError,match='weights.locator_state_sha256'):call()


def test_new_untrained_projection_actual_initializations_have_distinct_identities(tmp_path):
    from sdgm.deferred_refinement import SharedTwoScaleLocator
    path,p,h,m,c,model,legacy,expected=fixture(tmp_path)
    cfg=copy.deepcopy(c);cfg['refinement']['new_projection_seed']+=1
    other=SharedTwoScaleLocator(legacy,cfg)
    assert actual_weights(model,legacy,m)['projection256_state_sha256']!=actual_weights(model,legacy,other)['projection256_state_sha256']


@pytest.mark.parametrize('field',['schema','missing','nonfinite','missing_nested'])
def test_old_format_missing_fields_and_nonfinite_geometry_explicit_errors(tmp_path,field):
    path,*_=fixture(tmp_path)
    if field=='schema':
        change_json(path,lambda d:d.update(schema='deferred_shared_replay_v1'))
        needle='schema.*unsupported'
    elif field=='missing':
        change_json(path,lambda d:d.pop('array_manifest'));needle='metadata.array_manifest.*missing'
    elif field=='missing_nested':
        change_json(path,lambda d:d['context'].pop('coordinates'),True);needle='context.coordinates.*missing'
    else:
        change_json(path,lambda d:d['context']['feature_geometry']['128']['sar'].update(offset_xy=[float('nan'),.5]));needle='nonfinite'
    with pytest.raises(ValueError,match=needle):load_replay(path)


def test_inspection_archive_is_not_a_formal_comparison_input(tmp_path):
    p,h=analytic_prepared();m,c=locator();model,legacy,expected=runtime_fixture(p,m,c)
    path=tmp_path/'inspection.npz';save_replay(path,p,h,c,expected['weights'],c['sampling_context'])
    inspected,_,meta=load_replay(path)
    assert meta['context_scope']=='inspection_only_not_formal_comparison'
    with pytest.raises(ValueError):load_verified_replay(path,expected)
    with pytest.raises(ValueError,match='independent'):load_verified_replay(path,None)


def test_invalid_slots_noncontiguous_ids_and_pool_order_preserved_no_resampling(tmp_path,monkeypatch):
    import sdgm.deferred_geometry as geometry
    p,h=analytic_prepared();m,c=locator()
    valid=p.bank.candidate_valid.clone();valid[:,0,2]=False
    xy=p.bank.candidate_xy_coarse.clone();xy[:,0,2]=float('nan')
    ids=p.bank.candidate_id.clone();ids[:,0,2]=9876
    p=replace(p,bank=replace(p.bank,candidate_valid=valid,candidate_xy_coarse=xy,candidate_id=ids))
    order=torch.tensor([2,1,3,0]);matrices=h.hypothesis_affine_coarse[:,order].clone();matrices[:,0]=float('nan')
    h=replace(h,hypothesis_affine_coarse=matrices,hypothesis_valid=h.hypothesis_valid[:,order],hypothesis_id=h.hypothesis_id[:,order])
    model,legacy,expected=runtime_fixture(p,m,c);path=tmp_path/'slots.npz'
    save_replay(path,p,h,c,expected['weights'],c['sampling_context'],runtime_context=expected)
    loaded,pool,_=load_verified_replay(path,expected)
    for key in ['candidate_xy_coarse','candidate_id','candidate_score','candidate_valid']:
        np.testing.assert_array_equal(getattr(p.bank,key).numpy(),getattr(loaded.bank,key).numpy())
    for key in ['hypothesis_affine_coarse','hypothesis_id','hypothesis_valid']:
        np.testing.assert_array_equal(getattr(h,key).numpy(),getattr(pool,key).numpy())
    def forbidden(*a,**k):pytest.fail('Fixed pool must not sample, sort proposals or deduplicate')
    monkeypatch.setattr(geometry,'solve_three',forbidden);monkeypatch.setattr(geometry,'projection_distance',forbidden)
    monkeypatch.setattr(geometry,'sorted',forbidden,raising=False)
    monkeypatch.setattr(geometry.np.random,'default_rng',forbidden)
    # Backend has its own private RNG, so only exercise the pool loader here.
    replayed=geometry.uniform_hypothesis_pool(loaded.bank,c,NUMERICS,{},replay=pool)
    assert replayed is pool
    assert torch.equal(h.hypothesis_id,pool.hypothesis_id)


def test_wrong_runtime_weights_rejected_by_explicit_replay_path(tmp_path):
    path,p,h,m,c,model,legacy,expected=fixture(tmp_path)
    with torch.no_grad():model.fixture_weight.add_(.01)
    with pytest.raises(ValueError,match='context.weights.encoder'):
        replay_path(path,model,None,legacy,None,m,c,NUMERICS,FOUNDATION,'multi_early',current_images=p.images,sample_ids=p.bank.sample_ids)


def test_metadata_float_policy_no_rounding_and_invalid_valid_distinction(tmp_path):
    from sdgm.deferred_identity import digest_json
    from sdgm.deferred_contracts import FeatureGeometry
    assert digest_json({'x':.1})!=digest_json({'x':np.nextafter(.1,1.).item()})
    assert digest_json({'x':0.})!=digest_json({'x':-0.})
    with pytest.raises(ValueError,match='Nonfinite'):FeatureGeometry((256,256),(128,128),(2,2),(float('inf'),.5))
    p,h=analytic_prepared();xy=p.bank.candidate_xy_coarse.clone();xy[:,0,0]=float('nan')
    with pytest.raises(ValueError,match='Nonfinite'):
        save_replay(tmp_path/'bad.npz',replace(p,bank=replace(p.bank,candidate_xy_coarse=xy)),h,CONFIG,{}, {})
