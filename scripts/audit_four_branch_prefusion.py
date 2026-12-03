from pathlib import Path
import json,hashlib,subprocess
import numpy as np
import cv2,torch
from sdgm.coarse import sample_support
from sdgm.four_branch_formal_data import FullSplit
from sdgm.four_branch_geometry import project
from sdgm.four_branch_smoke_audit import object_digest
repo=Path.cwd();base=repo/'artifacts/four_branch_localization_20261203';ev=base/'run/evaluation';out=repo/'artifacts/four_branch_prefusion_diagnostics_20261203'
if (out/'protocol.json').exists():
 raise FileExistsError('Protocol already locked; use diagnose_four_branch_prefusion to reproduce without overwriting it')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rs=[json.loads(x) for x in (ev/'pairs.jsonl').read_text().splitlines()]
manifest=repo/'artifacts/os_family_baseline_20261126/native256_val.jsonl';records=[json.loads(x) for x in manifest.read_text().splitlines()]
parent=json.loads((repo/'configs/os_family_baseline.json').read_text());data=FullSplit(records,parent,'val',False)
remote=json.loads((base/'remote_evaluate_hashes.json').read_text());relevant={};relevant['run/evaluation/pairs.jsonl']=sha(ev/'pairs.jsonl')
assert relevant['run/evaluation/pairs.jsonl']==remote['run_files']['evaluation/pairs.jsonl']['sha256']
axis=torch.linspace(0,31,12).round().long();yy,xx=torch.meshgrid(axis,axis,indexing='ij');expected=torch.stack([xx,yy],-1).reshape(-1,2).numpy();expected_xy=expected.astype(np.float32)*8+3.5
checks=[];source_ids=None;domains=[];target_masks=[]
for index,row in enumerate(rs):
 assert row['sample_id']==records[index]['sample_id'] and row['source_group_id']==records[index]['family_id']
 path=ev/row['diagnostic_arrays'];assert sha(path)==row['arrays_sha256']==remote['run_files']['evaluation/'+row['diagnostic_arrays']]['sha256']
 relevant['run/evaluation/'+row['diagnostic_arrays']]=row['arrays_sha256']
 with np.load(path,allow_pickle=False) as p:a={k:p[k] for k in p.files}
 np.testing.assert_array_equal(a['source_xy'],expected_xy)
 ids=expected[:,1]*32+expected[:,0]
 if source_ids is None:source_ids=ids.tolist()
 assert len(np.unique(ids))==144
 plan=data.transform_record(index);gt64=np.asarray(plan['optical_input_to_sar_input'],float)
 assert np.array_equal(gt64.astype(np.float32),a['gt_transform'])
 target=cv2.warpAffine(np.ones((256,256),np.float32),gt64[:2],(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>=1-1e-6
 source=torch.ones(1,1,256,256,dtype=torch.bool);target=torch.from_numpy(target)[None,None]
 controls=torch.from_numpy(a['control_xy'])[None];gt=torch.from_numpy(a['gt_transform'])[None]
 truth=project(gt[:,:2][:,None],controls)[:,0];td=project(gt[:,:2].double()[:,None],controls.double())[:,0]
 keep=sample_support(source,controls,(256,256))&sample_support(target,truth,(256,256))
 keep&=torch.isfinite(td).all(-1)&(td>=0).all(-1)&(td<=255).all(-1)&torch.isfinite(controls).all(-1)&(controls>=0).all(-1)&(controls<=255).all(-1)
 assert np.array_equal(keep[0].numpy(),a['control_valid']),row['sample_id']
 fp=object_digest(dict(controls=controls[0],valid=keep[0],gt=gt[0],source_support=source[0],target_support=target[0]))
 
 reconstruction='float64_metadata_warp'
 if fp!=row['domain_fingerprint']:
  # Recover the original Boolean array only if its full archived digest matches.
  candidate=cv2.warpAffine(np.ones((256,256),np.float32),gt64[:2].astype(np.float32),(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>=1-1e-6
  candidate=torch.from_numpy(candidate)[None,None]
  candidate_fp=object_digest(dict(controls=controls[0],valid=torch.from_numpy(a['control_valid']),gt=gt[0],source_support=source[0],target_support=candidate[0]))
  assert candidate_fp==row['domain_fingerprint'],(row['sample_id'],fp,candidate_fp,row['domain_fingerprint'])
  target=candidate;reconstruction='float32_matrix_warp_exact_archived_digest_recovery'
  keep=sample_support(source,controls,(256,256))&sample_support(target,truth,(256,256))
  keep&=torch.isfinite(td).all(-1)&(td>=0).all(-1)&(td<=255).all(-1)&torch.isfinite(controls).all(-1)&(controls>=0).all(-1)&(controls<=255).all(-1)
  np.testing.assert_array_equal(keep[0].numpy(),a['control_valid'])
  fp=object_digest(dict(controls=controls[0],valid=keep[0],gt=gt[0],source_support=source[0],target_support=target[0]))
 assert fp==row['domain_fingerprint']
 points=torch.from_numpy(a['source_xy'])[None];pt=project(gt[:,:2][:,None],points)[:,0];ptd=project(gt[:,:2].double()[:,None],points.double())[:,0]
 q=sample_support(source,points,(256,256))&sample_support(target,pt,(256,256))
 q&=torch.from_numpy(a['source_valid'])[None]&torch.isfinite(ptd).all(-1)&(ptd>=0).all(-1)&(ptd<=255).all(-1)
 q&=torch.isfinite(points).all(-1)&(points>=0).all(-1)&(points<=255).all(-1)
 domains.append(q[0].numpy());target_masks.append(target[0,0].numpy())

 for h,status in enumerate(row['stages']):
  mapped=np.zeros(144,bool);fit=a['fit_accepted'][h];d=status['backend_diagnostics']
  assert len(d['inliers'])==int(fit.sum())
  mapped[fit]=d['inliers'];assert np.array_equal(mapped,a['backend_inliers'][h])
  assert not (a['backend_inliers'][h]&~fit).any() and not (fit&~a['locator_valid'][h]).any()
 checks.append(dict(sample_id=row['sample_id'],source_group_id=row['source_group_id'],arrays=str(path.relative_to(repo)),sha256=row['arrays_sha256'],source_grid_sha256=hashlib.sha256(a['source_xy'].tobytes()).hexdigest(),support_recovery=reconstruction,control_domain_verified=True,gt_float64_recovery_verified=True,historical_flags_available=True))
old=np.array([r['coarse_success'] for r in rs]);new=np.array([r['final_success'] for r in rs]);actual=dict(coarse=old.sum(0).tolist(),final=new.sum(0).tolist(),added=(~old&new).sum(0).tolist(),lost=(old&~new).sum(0).tolist(),coarse_union=int(old.any(1).sum()),final_union=int(new.any(1).sum()),union_added=int((~old.any(1)&new.any(1)).sum()),union_lost=int((old.any(1)&~new.any(1)).sum()))
assert actual==dict(coarse=[337,536,500,445],final=[407,572,542,496],added=[90,74,85,92],lost=[20,38,43,41],coarse_union=601,final_union=657,union_added=85,union_lost=29)
protocol=dict(task='four_branch_prefusion_structured_diagnostics_only',status='locked_before_diagnostic_statistics',execution_input_commit='e1c5f19bfe21736e6d0aa855b6408462bf1014c8',delivery_input_commit='a7581599cb98141449d3fb866707e9fab457f0c1',working_base_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),pairs=952,source_groups=238,
 input_root=str(base),input_pairs_sha256=sha(ev/'pairs.jsonl'),input_files=relevant,manifest=str(manifest),manifest_sha256=sha(manifest),parent_data_config=parent,actual_statistics_verified=actual,
 weights=json.loads((base/'run/evaluate_initial_receipt.json').read_text())['sources'],locked_evaluation_config=json.loads((base/'run/evaluate_locked_config.json').read_text()),
 thresholds=dict(transform_success_rmse_px=3.,transform_operator='<=',point_correct_radius_px=2.,point_operator='<=',point_radius_source='user explicit fallback2px; training-label correct_local_px is not a diagnostic radius',direction_nearzero_rmse_px=1e-6,source_grid_validation_atol_px=1e-6,spatial_grid=[8,8],no_near_far_transform_thresholds=True),
 coordinates=dict(image_hw=[256,256],direction='optical/source pixel centers -> SAR/target pixel centers',matrix='column vector affine; xy@A[:2,:2].T+A[:2,2]',pixel_center_origin=0,align_corners=False,padding='zeros',feature_index='(xy-offset_xy)/stride_xy',sample_grid='2*(index+.5)/(feature_W,feature_H)-1',stages=[dict(size=[64,64],stride=[4,4],offset=[1.5,1.5]),dict(size=[128,128],stride=[2,2],offset=[.5,.5])],displacement_unit='original image pixels, no extra up/down scale',controls='cached original17x17 controls and exact cached validity'),
 source_identity=dict(method='exact inverse original stride8 grid (xy-3.5)/8 and original torch.linspace(0,31,12).round() sparse grid; native linear ID=y*32+x',native_grid_hw=[32,32],sparse_grid_hw=[12,12],native_ids=source_ids,source_count=144,all952_coordinates_exactly_match_original_grid=True,no_nearest_neighbor_join=True,duplicate_rule='collapse identical repeated observations for identical explicit source ID; inconsistent duplicates raise, no GT-based pick'),
 q_domain=dict(definition='all original source IDs satisfying source_valid + source native support + GT finite + GT target inside original256 bounds + complete target native bilinear support; independent of branch localization/selection/inliers',mask_reconstruction='original deterministic validation transform float64 from frozen sample ID/seed; cv2.warpAffine ones, INTER_LINEAR,constant0; threshold>=1-1e-6',all952_reconstructed_float32_GT_and_public_control_validity_and_domain_fingerprint_match=True,no_images_or_forward_needed=True,physical_visibility_certified=False),
 support_sets=dict(common='intersection over4 localization-valid sets within Q',union='union over4 localization-valid sets within Q',correct_valid_precision='correct_count / own valid count within support',correct_source_coverage='correct_count / unified support size (also separately /Q size)',cell_denominator='only8x8 source-image cells containing Q points',empty='counts and known-empty unions0; zero-denominator ratiosnull with reason; unavailable fieldsnull, not0'),
 flags=dict(localization_valid='original NPZ locator_valid',fit_eligible='original NPZ fit_accepted, actual post-quality/geometric selection backend input; pair fit_eligible separate >=6 qualification',backend_inlier='original NPZ backend_inliers crosschecked against historical backend_diagnostics.inliers compact mask, including failed-fit returned masks; not replay or GT inliers',unknown_code=-1,false_code=0,true_code=1),
 correspondence_source=dict(primary='locator_refined actual two-stage evidence query output; only original explicit source rows',not_primary=['initial_query_xy affine projection','original_selected_xy coarse candidate','17x17 analytic control-grid points'],interpolated_or_upsampled_correspondence_fields=False,feature_bilinear_sampling='descriptor sampling only, not extra independent correspondences',all_flags_historical=True,supplemental_exports=False),
 bootstrap=dict(unit='source_group_id',seed=2026112904,replicates=2000,percentiles=[2.5,97.5],paired_same_draws_for_all_metrics=True,statistic='mean over image-pair macro values; group resampling retains all rows and multiplicity; missing excluded with counts',group_concentration='all238 groups; positive groups, top1/5/10 share of nonnegative macro gains and effective group count; no sample exclusion'),
 historical_matrix_limit='coarse matrices were regenerated readonly under frozen5000 checkpoint; historical per-pair errors/validity verified, historical original matrix elementwise equality unverifiable',
 forbidden=dict(training=True,optimizer=True,model_forward=True,checkpoint_selection=True,refit=True,fusion=True,selector=True,localization256=True,test_access=True),
 field_provenance=dict(original_cache=['matrices','GT','controls','source_xy','locator_refined','three actual masks','statuses','sample/group IDs'],deterministic_metadata_reconstruction=['GT float64 augmentation matrix','source/target native support masks','original source grid IDs','Q'],this_round_derived=['projection distances/cosines','GT point errors/correct sets','source/cell complements','bootstrap intervals']),environment=dict(python=__import__('sys').version,numpy=np.__version__,opencv=cv2.__version__,torch=torch.__version__))
for short,full in [('e1c5f19',protocol['execution_input_commit']),('a758159',protocol['delivery_input_commit'])]:assert subprocess.check_output(['git','rev-parse',short],text=True).strip()==full
np.savez_compressed(out/'recovered_domains.npz',q=np.stack(domains),target_native_support=np.stack(target_masks),source_ids=np.asarray(source_ids))
protocol['q_domain']['exact_archived_digest_recovery_counts']={method:sum(c['support_recovery']==method for c in checks) for method in sorted({c['support_recovery'] for c in checks})}
protocol['q_domain']['numerical_recovery_limit']='Local OpenCV float64 metadata warp did not reproduce some archived full-domain digests; float32-matrix warp was accepted only when full archived digest matched exactly, including all support pixels and original control mask; reason for platform difference not established. No diagnostic outcome used.'
protocol['q_domain']['recovered_domains_sha256']=sha(out/'recovered_domains.npz')
(out/'protocol.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
(out/'logs/input_audit.json').write_text(json.dumps(dict(status='passed',statistics=actual,checked_arrays=952,checked_domain_masks=952,checked_inlier_masks=3808,missing_correspondence_fields=0,no_reexport=True,source_ids_exact=True,pairs=checks),indent=2)+'\n')
print(json.dumps(dict(status='passed',statistics=actual,arrays=952,public_domains=952,all_three_flags_historical=True)))
