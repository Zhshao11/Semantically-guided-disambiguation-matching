"""Audit frozen metadata, ratios, coordinates and inheritance. No image IO."""
from pathlib import Path
import json
import hashlib
import sys
import numpy as np

root=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
c=read(root/'OSdataset_256模块验证配置_v3.json');p=read(root/'references/OSdataset_256实验配置_v1.json')
plan=read(root/'references/plan.json');sub=read(root/'subsets/subset_plan.json')
groups=read(root/'references/groups.json');freeze=read(root/'subsets/freeze.json')
instances=read(root/'subsets/evaluation_instances.json')['instances']
for path,digest in freeze['files'].items():assert sha(root/path)==digest,path
for section in ['coordinates','image_generation','common_geometry','evaluation_points','comparison']:
    assert c[section]==p[section],section
for key in ['primary','secondary','threshold_boundary','pair_error','RMSE_summary','failure_error_storage']:
    assert c['metrics'][key]==p['metrics'][key],key
assert c['evaluation_points']['grid_shape']==[16,16]
assert c['metrics']['primary']=='SR@5px' and c['metrics']['threshold_boundary']=='strict_less_than'
roles=['module_train','module_val','module_test']
expected=dict(zip(roles,[1500,176,316]))
ids={r:{x['pair_id'] for x in sub['roles'][r]} for r in roles}
original={r['pair_id']:r for r in plan['train']}
unused=read(root/'subsets/unused_original_train.json')
unused_ids=set(unused['pairs'])
assert len(unused_ids)==6052
assert set.union(*ids.values()).isdisjoint(unused_ids)
assert set.union(*ids.values())|unused_ids==set(original)
assert sum(len(v) for v in ids.values())==1992
for i,a in enumerate(roles):
    assert len(ids[a])==expected[a]
    assert sub['roles'][a]==[r for r in plan['train'] if r['pair_id'] in ids[a]]
    assert all(r['split']=='train' and r==original[r['pair_id']] for r in sub['roles'][a])
    for b in roles[i+1:]:
        assert not ids[a]&ids[b]
        assert not {groups[x] for x in ids[a]}&{groups[x] for x in ids[b]}
        for field in ['optical_sha256','sar_sha256']:
            assert not {r[field] for r in sub['roles'][a]}&{r[field] for r in sub['roles'][b]}
    group_set={groups[x] for x in ids[a]}
    assert {r['pair_id'] for r in plan['train'] if groups[r['pair_id']] in group_set}==ids[a]
for role,records in instances.items():
    assert [r['pair_id'] for r in records]==[r['pair_id'] for r in sub['roles'][role]]
    for r in records:
        z=r['parameters'];a=np.deg2rad(z['rotation_deg']);sx,sy=np.deg2rad(z['shear_deg'])
        linear=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])@np.array([[1.,np.tan(sx)],[np.tan(sy),1.]])@np.diag([z['uniform_scale']]*2)
        center=np.array([127.5,127.5]);matrix=np.column_stack([linear,center+z['translation_px']-linear@center])
        np.testing.assert_allclose(matrix,r['A_forward'],atol=1e-12,rtol=0)
        homogeneous=np.vstack([matrix,[0.,0.,1.]])
        np.testing.assert_allclose(np.linalg.inv(homogeneous)@homogeneous,np.eye(3),atol=1e-12,rtol=0)
assert set(c['resource_measurement']['pair_ids'])<=ids['module_val']
assert c['module_stage_plan']['training']['presentations']==2*1500
assert c['module_stage_plan']['training']['reference_updates']==750
assert not c['training_authorized'] and not c['development_evaluation_authorized'] and not c['module_test_authorized']
report=dict(status='passed_metadata_and_config_audit_only',ratios_parent=[8044,952,1696],active_pairs=expected,
 groups={role:len({groups[x] for x in ids[role]}) for role in roles},all_selected_records_partitioned_once=True,total_selected_pairs=1992,unused_original_train_pairs=6052,
 duplicate_records_retained=True,parent_groups_and_pair_ids_disjoint=True,single_side_file_hashes_disjoint=True,
 inherited_scientific_sections_exact=['coordinates','image_generation','common_geometry','evaluation_points','comparison'],
 fixed_module_evaluation_instances=sum(map(len,instances.values())),saved_matrix_parameter_checks=True,
 official_val_selected=0,official_test_selected=0,any_images_decoded=False,training_run=False,
 validation_run=False,module_test_run=False,official_test_run=False,resource_measurement_run=False,
 parent_reference_metadata_read=True,decoded_pixel_or_geographic_near_duplicate_audit_performed=False,
 runtime=dict(python=sys.version.split()[0],numpy=np.__version__),
 config_sha256=sha(root/'OSdataset_256模块验证配置_v3.json'),
 protocol_sha256=sha(root/'OSdataset_256模块评价协议_v3.md'),
 not_executed=['method adapters','model inference','image coordinate/warp checks','metric implementation correctness','initial weight exposure audit','training','any evaluation or timing'])
(root/'generation_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(report,indent=2,ensure_ascii=False))
