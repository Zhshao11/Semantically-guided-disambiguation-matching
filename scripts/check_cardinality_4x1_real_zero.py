"""Exactly8 real training pairs, frozen-weight identity, no optimizer or updates."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import default_collate

from scripts.check_four_branch_zero_update import TrainSubset,state_sha
from scripts.smoke_four_branch_100 import gradient_groups,model_state,restore_rng
from scripts.train_cardinality_4x1 import Runtime as PreparedRuntime
from scripts.evaluate_four_branch_localization import evaluation_domain
from sdgm.cardinality_control import generator_from_single_zero,load_single_zero,prepared_reference,refine_and_fit_single,sha256
from sdgm.cardinality_zero_update import (TrainOnlyAccess,single_projection_diagnostics,strict_state_load,validate_check,verify_sources)
from sdgm.coarse import StructuralRetriever,sample_support
from sdgm.context_descriptors import ContextDescriptorHead,orthogonal_projection
from sdgm.deferred_locator_adaptation import AdaptableSharedLocator
from sdgm.four_branch_entry import FrozenFourBranchMatching
from sdgm.four_branch_loss_diagnostics import query_gradient_sources
from sdgm.four_branch_semantics import optical_teacher_input
from sdgm.four_branch_smoke_audit import object_digest
from sdgm.local_refinement import LocalEvidenceRefiner
from sdgm.structure_region_routing import StructuralRegionRouter


def read(path):return json.loads(Path(path).read_text())
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def append(path,value):
    with Path(path).open('a') as file:file.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n')


class CheckRuntime(PreparedRuntime):
    """Reuse actual prepared inputs/run_batch; no training constructor invoked."""
    def inputs(self,batch,pyramid):
        self.observed_pyramid=pyramid
        return super().inputs(batch,pyramid)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/cardinality_4x1_zero_update_20261204.json')
    parser.add_argument('--source-manifest',required=True);args=parser.parse_args()
    cfg=read(args.config);validate_check(cfg)
    output=Path(cfg['output'])
    if output.exists():raise FileExistsError('Refuse implicit rerun/overwrite')
    output.mkdir(parents=True);(output/'arrays').mkdir()
    calls=dict(optimizer_construction_attempts=0,optimizer_step_attempts=0,optimizer_updates=0,
               teacher_forward=0,legacy_locator_chunk_forward=0,legacy_projection_batches=0,legacy_backend_calls=0,stage256_calls=0)
    access=TrainOnlyAccess(cfg['family_root'])
    def file_guard(event,arguments):
        if event=='open' and isinstance(arguments[0],(str,bytes,os.PathLike)):
            access.check(os.fsdecode(arguments[0]))
    sys.addaudithook(file_guard)
    def no_optimizer(*a,**k):
        calls['optimizer_construction_attempts']+=1;raise RuntimeError('No optimizer may be constructed')
    def no_step(*a,**k):
        calls['optimizer_step_attempts']+=1;raise RuntimeError('No optimizer step is permitted')
    torch.optim.Optimizer.__init__=no_optimizer;torch.optim.AdamW.step=no_step
    started=time.perf_counter()
    try:
        manifest=read(args.source_manifest);verify_sources(manifest['files']);write(output/'execution_source.json',manifest)
        training_cfg=read(cfg['training_config']);gcfg=read(training_cfg['generator_config'])
        assert not training_cfg['training_authorized'] and not training_cfg['development_evaluation_authorized']
        assert gcfg['module']['candidate_count']==4 and gcfg['module']['hypothesis_count']==1
        assert gcfg['loss']['selection_epsilon']==.1
        source_files={v['path']:v['sha256'] for v in training_cfg['checkpoints'].values()}
        teacher=gcfg['semantics']['teacher'];source_files[teacher['weights_path']]=teacher['weights_sha256']
        source_files[training_cfg['ablation']['zero_initialization_path']]=training_cfg['ablation']['zero_initialization_sha256']
        source_files[training_cfg['ablation']['prepared_initialization_path']]=cfg['prepared_initialization_sha256']
        verified=verify_sources(source_files)  # BEFORE loading any module or image.
        write(output/'source_identity.json',dict(sha256=verified,all_required_weights_present=True,strict_load_pending=True))
        execution=training_cfg['execution'];os.environ['CUBLAS_WORKSPACE_CONFIG']=execution['CUBLAS_WORKSPACE_CONFIG']
        torch.set_num_threads(execution['cpu_threads']);torch.set_float32_matmul_precision(execution['float32_matmul_precision'])
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=execution['cudnn_benchmark'];torch.backends.cudnn.deterministic=execution['cudnn_deterministic']
        torch.use_deterministic_algorithms(execution['deterministic_algorithms'])
        device=torch.device(execution['device']);torch.cuda.set_device(device)
        assert str(torch.cuda.get_device_properties(device).uuid).removeprefix('GPU-')==execution['gpu_uuid'].removeprefix('GPU-')
        zero=load_single_zero(training_cfg['ablation']['zero_initialization_path'],training_cfg['ablation']['zero_initialization_sha256'])
        initial=prepared_reference(training_cfg,zero)
        parent=read(training_cfg['parent_data_config']);foundation=read(training_cfg['foundation_config'])
        pipeline=read(training_cfg['pipeline_config']);context_cfg=read(foundation['context_config']);region_cfg=read(training_cfg['region_config'])
        cp=training_cfg['checkpoints'];references={}
        structure=StructuralRetriever(parent['temperature'],image_hw=(256,256))
        references['structure']=torch.load(cp['structure']['path'],map_location='cpu',weights_only=False)['model'];strict_state_load(structure,references['structure'])
        context=ContextDescriptorHead();references['context']=torch.load(cp['context']['path'],map_location='cpu',weights_only=False)['head'];strict_state_load(context,references['context'])
        saved_legacy=torch.load(cp['legacy_refiner']['path'],map_location='cpu',weights_only=False)
        assert saved_legacy['steps']==2000 and saved_legacy['config']==foundation
        legacy=LocalEvidenceRefiner(foundation['refiner']);references['mature_legacy_eval']=saved_legacy['head'];strict_state_load(legacy,references['mature_legacy_eval'])
        unused_locator=AdaptableSharedLocator(legacy,pipeline,training_cfg['locator_mode'])
        references['locator128_256']=torch.load(cp['locator128_256']['path'],map_location='cpu',weights_only=False)['locators'][training_cfg['locator_mode']]
        strict_state_load(unused_locator,references['locator128_256'])
        router=StructuralRegionRouter(**region_cfg['module']);region_saved=torch.load(cp['region']['path'],map_location='cpu',weights_only=False)
        assert region_saved['step']==5000;references['region_generator']=region_saved['router'];strict_state_load(router,references['region_generator'])
        # Constructor uses the old wrapper contract, replaced BEFORE any forward.
        wrapper=FrozenFourBranchMatching(structure,context,unused_locator,orthogonal_projection(context_cfg['projection_seed']),
            foundation,read('configs/four_branch_affine.json'),region_router=router)
        wrapper.generator=generator_from_single_zero(gcfg,initial)
        strict_state_load(wrapper.semantics.sar_adapter,initial['model']['sar_adapter'])
        references['teacher']={'backbone.'+name:value for name,value in torch.load(teacher['weights_path'],map_location='cpu',weights_only=True).items()}
        strict_state_load(wrapper.semantics.teacher,references['teacher'])
        wrapper=wrapper.to(device);legacy=legacy.to(device).requires_grad_(False).eval();wrapper.train()
        frozen=dict(structure=structure,context=context,locator128_256=unused_locator,region_generator=router,
                    teacher=wrapper.semantics.teacher,mature_legacy_eval=legacy)
        before={name:state_sha(module) for name,module in frozen.items()}
        assert before==initial['frozen_state_hashes']==zero['frozen_state_hashes']
        tensor_audit=[]
        for name,module in frozen.items():
            parameters=dict(module.named_parameters())
            assert set(module.state_dict())==set(references[name])
            for key,value in module.state_dict().items():
                reference=references[name][key]
                assert value.dtype==reference.dtype and torch.equal(value.cpu(),reference.cpu()),name+'.'+key
                tensor_audit.append(dict(module=name,name=key,kind='parameter' if key in parameters else 'buffer',shape=list(value.shape),
                    numel=value.numel(),reference_sha256=object_digest(reference),loaded_sha256=object_digest(value),exact=True))
        write(output/'frozen_tensor_load_audit.json',dict(all_exact=True,tensors=tensor_audit,state_sha256=before))
        trainable_before=object_digest(model_state(wrapper));assert trainable_before==object_digest(initial['model'])
        projection_before=object_digest(wrapper.projection)
        def assert_frozen():
            for name,module in frozen.items():
                assert all(not child.training for child in module.modules()),name
                assert all(not p.requires_grad and p.grad is None for p in module.parameters()),name
                assert state_sha(module)==before[name],name
            assert object_digest(model_state(wrapper))==trainable_before
            assert object_digest(wrapper.projection)==projection_before
        assert_frozen()
        def no256(*a,**k):calls['stage256_calls']+=1;raise RuntimeError('256 stage forbidden')
        for name in ['project','refine_stage','finish','forward']:setattr(unused_locator,name,no256)
        expected_teacher_input=[None]
        def teacher_precheck(module,args):
            assert expected_teacher_input[0] is not None
            torch.testing.assert_close(args[0],expected_teacher_input[0],atol=0,rtol=0)
        wrapper.semantics.teacher.register_forward_pre_hook(teacher_precheck)
        wrapper.semantics.teacher.register_forward_hook(lambda *a:calls.__setitem__('teacher_forward',calls['teacher_forward']+1))
        legacy.register_forward_hook(lambda *a:calls.__setitem__('legacy_locator_chunk_forward',calls['legacy_locator_chunk_forward']+1))
        # Observe the unchanged A/R candidate function, never edit its returns.
        import scripts.train_cardinality_1x1 as single
        actual_candidates=single.frozen_relation_inputs;candidate_observations={}
        def observe(*a,**kw):
            value,bank=actual_candidates(*a,**kw);candidate_observations[a[6]]=(value,bank);return value,bank
        single.frozen_relation_inputs=observe
        runtime=object.__new__(CheckRuntime)
        runtime.wrapper=wrapper;runtime.device=device;runtime.cfg=training_cfg;runtime.generator_cfg=gcfg
        runtime.parent=parent;runtime.foundation=foundation;runtime.legacy_eval=legacy
        restore_rng(initial['rng'],device)
        # Select only the same8 train records; never invoke FullSplit/read_splits.
        family_root=Path(cfg['family_root']);freeze=read(family_root/'freeze_receipt.json')
        train_manifest=family_root/'native256_train.jsonl';assert sha256(train_manifest)==training_cfg['data']['train_manifest_sha256']==freeze['frozen_files'][train_manifest.name]
        reference=read(cfg['reference_eight']);assert sha256(cfg['reference_eight'])==cfg['reference_eight_sha256']
        access.allowed_images={str(Path(r[side+'_path']).resolve()) for r in reference['records'] for side in ['optical','sar']}
        data=TrainSubset(family_root,parent,cfg['sample_policy'])
        plans=[data.transform_record(i) for i in range(len(data))]
        assert dict(original_indices=data.original_indices,records=data.records,plans=plans)==reference
        assert len(data)==8
        write(output/'samples_and_transforms.json',reference);write(output/'locked_config.json',cfg)
        rows=[];batch_records=[]
        for batch_index,begin in enumerate(range(0,8,2)):
            ids=[begin,begin+1];cpu=default_collate([data[i] for i in ids]);batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in cpu.items()}
            for image in [batch['optical'],batch['sar']]:assert image.shape==(2,1,256,256) and torch.isfinite(image).all() and image.min()>=-1 and image.max()<=1
            torch.testing.assert_close(cpu['optical'],torch.from_numpy(data.arrays[ids,0].copy())[:,None].float()/127.5-1,atol=0,rtol=0)
            for j,index in enumerate(ids):
                matrix=np.asarray(plans[index]['optical_input_to_sar_input'])
                sar=cv2.warpAffine(data.arrays[index,1],matrix[:2],(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
                native=cv2.warpAffine(np.ones((256,256),np.float32),matrix[:2],(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>=1-1e-6
                torch.testing.assert_close(cpu['sar'][j,0],torch.from_numpy(sar).float()/127.5-1,atol=0,rtol=0)
                torch.testing.assert_close(cpu['target_support'][j,0],torch.from_numpy(native),atol=0,rtol=0)
            teacher_input=optical_teacher_input(batch['optical'],gcfg['semantics']['optical_input_range'])
            expected_teacher_input[0]=teacher_input
            assert teacher_input.min()>=0 and teacher_input.max()<=255
            wrapper.train();wrapper.zero_grad(set_to_none=True);candidate_observations.clear()
            runtime.batches=[batch]
            result,inputs,total,detail,controls,loss_control_valid,meta=runtime.run_batch()
            assert inputs['candidate_xy'].shape==(2,144,4,2) and result['affine_hard'].shape==(2,1,2,3)
            assert meta['candidate_fingerprint']==meta['full_candidate_fingerprint']
            for i,method in enumerate(meta['candidate_methods']):
                original,bank=candidate_observations[method]
                for key in ['candidate_xy','candidate_logits','candidate_features','candidate_valid']:
                    torch.testing.assert_close(inputs[key][i],original[key][i],atol=0,rtol=0)
                torch.testing.assert_close(inputs['candidate_xy'][i],bank['pixel_xy'][i],atol=0,rtol=0)
            valid=inputs['candidate_valid']&inputs['source_valid'][...,None]
            assert torch.isfinite(inputs['candidate_xy'][valid]).all() and (inputs['candidate_xy'][valid]>=0).all() and (inputs['candidate_xy'][valid]<=255).all()
            native=sample_support(batch['target_support'],inputs['candidate_xy'].flatten(1,2),(256,256)).reshape_as(valid)
            assert not (valid&~native).any()
            grid=(inputs['candidate_xy'][valid]-3.5)/8;torch.testing.assert_close(grid,grid.round(),atol=0,rtol=0)
            candidate_ids=torch.as_tensor(meta['candidate_ids'],device=device)
            for image in range(2):
                for n in range(144):assert candidate_ids[image,n,valid[image,n]].unique().numel()==int(valid[image,n].sum())
            assert result['final_prob'].shape==(2,1,144,5) and torch.isfinite(total)
            assert detail['selection_branch_weights'].shape==(2,1)
            components=query_gradient_sources(detail,wrapper.generator,gcfg['loss'])
            total.backward()
            parameters=list(wrapper.generator.parameters())+list(wrapper.semantics.sar_adapter.parameters())
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in parameters)
            qgrad=wrapper.generator.queries.grad
            assert qgrad is not None and torch.isfinite(qgrad).all()
            if detail['supervised_queries']>0:assert qgrad.norm()>0
            assert_frozen()
            gradients=gradient_groups(wrapper)
            evaluation_controls,evaluation_valid=evaluation_domain(batch,inputs,dict(comparison=dict(control_grid=[17,17])))
            with torch.inference_mode():maps=legacy.project(runtime.observed_pyramid)
            calls['legacy_projection_batches']+=1
            assert maps['optical4'].shape==(2,32,64,64) and maps['optical2'].shape==(2,32,128,128)
            for i,sid in enumerate(batch['id']):
                coarse=result['affine_hard'][i,0];coarse_valid=bool(result['hard_valid'][i,0])
                local=refine_and_fit_single(legacy,{k:v[i:i+1] for k,v in maps.items()},inputs['source_xy'][i:i+1],coarse,coarse_valid,
                    result['selected_valid'][i,0],inputs['source_valid'][i:i+1],batch['source_support'][i:i+1],batch['target_support'][i:i+1],foundation)
                if local['final'] is not None:calls['legacy_backend_calls']+=1
                probability=result['final_prob'][i,0].detach();sv=inputs['source_valid'][i]
                selected=result['selected_valid'][i,0];source_count=int(sv.sum())
                diagnostic=single_projection_diagnostics(result,i,batch['matrix'],evaluation_controls,evaluation_valid)
                final=local['final'];accepted=local['selected']['accepted'] if local['selected'] is not None else np.zeros(144,bool)
                local_result=local['localized']
                row=dict(sample_id=sid,source_group_id=batch['family_id'][i],batch=batch_index,model_K=4,model_H=1,
                    candidate_method=meta['candidate_methods'][i],source_valid=source_count,valid_candidate_edges=int(valid[i].sum()),
                    accepted_coarse_sources=int(selected.sum()),reject_fraction=float((sv&~selected).sum()/sv.sum().clamp_min(1)),
                    initial_soft_valid=bool(result['diagnostics']['initial_soft_valid'][i,0]),soft_valid=bool(result['soft_valid'][i,0]),coarse_valid=coarse_valid,
                    final_valid=bool(final and final['valid']),localization_completed=local_result is not None,
                    localization_valid_sources=int(local_result['valid'].sum()) if local_result else 0,fit_inputs=int(accepted.sum()),
                    backend_inliers=int(local['inliers'].sum()) if local['inliers'] is not None else 0,
                    failure_reason=local['failure_reason'],fit_status=final['reason'] if final else 'not_run',
                    mean_max_candidate_probability=float(probability[sv,:4].amax(-1).mean()),mean_null_probability=float(probability[sv,4].mean()),
                    soft_support=result['diagnostics']['soft_fit'][i][0],hard_support=result['diagnostics']['hard_fit'][i][0],
                    **diagnostic,arrays=f'arrays/{begin+i:04d}.npz')
                arrays=dict(source_xy=inputs['source_xy'][i].detach().cpu().numpy(),candidate_xy=inputs['candidate_xy'][i].detach().cpu().numpy(),
                    candidate_valid=valid[i].cpu().numpy(),source_ids=np.asarray(meta['source_ids'][i]),candidate_ids=np.asarray(meta['candidate_ids'][i]),
                    selected_candidate=result['selected_candidate'][i,0].detach().cpu().numpy(),selected_valid=selected.cpu().numpy(),
                    final_probability=probability.cpu().numpy(),coarse_transform=coarse.detach().cpu().numpy(),soft_transform=result['affine_soft'][i,0].detach().cpu().numpy(),
                    coarse_valid=np.asarray(coarse_valid),final_valid=np.asarray(row['final_valid']),
                    final_transform=np.asarray(final['matrix'])[:2] if final and final['valid'] else np.zeros((2,3)),
                    control_xy=evaluation_controls[i].cpu().numpy(),control_valid=evaluation_valid[i].cpu().numpy(),gt_transform=batch['matrix'][i].cpu().numpy(),
                    fit_accepted=accepted,backend_inliers=local['inliers'] if local['inliers'] is not None else np.zeros(144,bool))
                if local_result:arrays.update({'local_'+k:v for k,v in local_result.items()})
                np.savez_compressed(output/row['arrays'],**arrays);row['arrays_sha256']=sha256(output/row['arrays'])
                rows.append(row);append(output/'pairs.jsonl',row)
            b_record=dict(batch=batch_index,sample_ids=batch['id'],loss=float(total.detach()),
                components={k:float(detail[k].detach()) for k in ['distillation','auxiliary','initial_selection','final_selection','geometry']},
                supervised_queries=detail['supervised_queries'],distillation_samples=detail['distillation_log']['samples'],
                geometry_assignments=int(detail['branch_assignment'].sum()),all_soft_invalid=int(detail['all_soft_invalid'].sum()),
                query_gradient_norm=float(qgrad.norm()),query_gradient_sources=components,gradient_groups=gradients,
                loss_valid_control_counts=loss_control_valid.sum(-1).tolist(),evaluation_valid_control_counts=evaluation_valid.sum(-1).tolist(),
                optical_input_range=[float(batch['optical'].min()),float(batch['optical'].max())],teacher_input_range=[float(teacher_input.min()),float(teacher_input.max())],
                input_candidate_fingerprint=meta['candidate_fingerprint'],all_parameters_and_buffers_unchanged=True,
                preprocessing_and_native_masks_exact=True,teacher_input_forward_exact=True,frozen_eval_and_grad_checks=True,optimizer_updates=0)
            wrapper.zero_grad(set_to_none=True);assert all(p.grad is None for p in wrapper.parameters());assert_frozen()
            b_record['all_gradients_cleared']=True;batch_records.append(b_record);append(output/'batches.jsonl',b_record)
            print(json.dumps(dict(batch=batch_index+1,batches=4,pairs_done=len(rows),loss=b_record['loss'],query_gradient_norm=b_record['query_gradient_norm'],updates=0)),flush=True)
        after={name:state_sha(module) for name,module in frozen.items()};assert after==before
        assert len(rows)==8 and len(batch_records)==4 and len(access.opened_images)==16 and not access.denied
        assert calls['stage256_calls']==calls['optimizer_updates']==calls['optimizer_construction_attempts']==calls['optimizer_step_attempts']==0
        verify_sources(source_files);verify_sources(manifest['files'])
        write(output/'receipt.json',dict(status='passed_and_stopped',pairs=8,batches=4,split='train',checkpoint='prepared zero-update K4/H1',
            source_commit=manifest['execution_commit'],calls=calls,optimizer_objects=0,optimizer_updates=0,
            frozen_state_sha_before=before,frozen_state_sha_after=after,
            all_trainable_parameters_and_buffers_unchanged=True,all_frozen_modules_eval_and_no_grad=True,all_gradients_cleared=True,
            candidate_coordinates_masks_and_ids_match_original=True,real_teacher=True,actual_locator_scales=[64,128],
            fine_chain_exercised_pairs=sum(r['localization_completed'] for r in rows),final_valid_pairs=sum(r['final_valid'] for r in rows),
            coarse_valid_pairs=sum(r['coarse_valid'] for r in rows),soft_valid_pairs=sum(r['soft_valid'] for r in rows),
            opened_training_images=sorted(access.opened_images),opened_family_metadata=sorted(access.opened_metadata),denied_reads=access.denied,
            development_images_read=0,sealed_test_images_read=0,source_files_unchanged=True,elapsed_seconds=time.perf_counter()-started,
            training_or_update_smoke_started=False))
        print(json.dumps(read(output/'receipt.json'),ensure_ascii=False,indent=2),flush=True)
    except BaseException as exc:
        write(output/'failure.json',dict(status='stopped',error=repr(exc),calls=calls,optimizer_updates=0,
            opened_training_images=sorted(access.opened_images),denied_reads=access.denied,action='stop; no random replacement, no training'))
        raise


if __name__=='__main__':main()
