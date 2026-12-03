"""One bounded real-training-input integration check. No optimizer or updates.

Only selected train image bytes are loaded. The original dataset's augmentation
and normalization methods are inherited unchanged; its full constructor and
verify_freeze are deliberately not called (they would read val/test manifests).
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from sdgm.affine_hypothesis_pool import stable_seed
from sdgm.coarse import StructuralRetriever, sample_support, supervision_geometry
from sdgm.context_descriptors import ContextDescriptorHead, orthogonal_projection
from sdgm.deferred_contracts import FeatureGeometry
from sdgm.deferred_locator_adaptation import AdaptableSharedLocator
from sdgm.four_branch_entry import FrozenFourBranchMatching
from sdgm.four_branch_evaluation import branch_gradient_norms, four_branch_diagnostics
from sdgm.four_branch_geometry import control_grid, project
from sdgm.four_branch_loss import four_branch_loss
from sdgm.four_branch_loss_diagnostics import common_domain_diagnostics, query_gradient_sources
from sdgm.local_refinement import LocalEvidenceRefiner, frozen_pyramid
from sdgm.os_family_data import OSFamilyDataset, _load_native
from sdgm.relation_foundation import frozen_relation_inputs
from sdgm.structure_region_routing import StructuralRegionRouter


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda:file.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def state_sha(module):
    digest = hashlib.sha256()
    for name,value in sorted(module.state_dict().items()):
        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def output_sha(output):
    digest = hashlib.sha256()
    for name in ['initial_logits','final_logits','final_prob','selected_candidate','selected_weight',
                 'affine_soft','affine_hard','soft_valid','hard_valid']:
        digest.update(name.encode());digest.update(output[name].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class TrainSubset(OSFamilyDataset):
    def __init__(self, root, parent, policy):
        self.root = Path(root)
        receipt = json.loads((self.root/'freeze_receipt.json').read_text())
        manifest = self.root/'native256_train.jsonl'
        self.manifest_sha256 = sha(manifest)
        if self.manifest_sha256 != receipt['frozen_files']['native256_train.jsonl']:
            raise ValueError('Train manifest identity mismatch')
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        if any(row['split'] != 'train' or row['native_size'] != 256 for row in rows):
            raise ValueError('Only native256 frozen train rows allowed')
        groups = {}
        for index,row in enumerate(rows):
            groups.setdefault(row['family_id'],[]).append(index)
        if len(rows) != policy['expected_train_pairs'] or len(groups) != policy['expected_train_families']:
            raise ValueError('Training split size/family mismatch')
        rng = np.random.default_rng(policy['selection_seed'])
        families = rng.choice(sorted(groups),policy['families'],replace=False)
        self.original_indices = [int(rng.choice(groups[family])) for family in families]
        self.records = [rows[index] for index in self.original_indices]
        # Only the eight chosen pairs are ever decoded, never all7912 images.
        self.arrays = np.stack([_load_native(row) for row in self.records])
        self.split, self.training, self.epoch, self.config = 'train', True, policy['epoch'], parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/four_branch_zero_update_20261203.json')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if cfg['training_authorized'] or cfg['optimizer_updates'] != 0 or cfg['sample_policy']['split'] != 'train':
        raise ValueError('Zero-update train-only authorization required')
    output = Path(cfg['output'])
    if output.exists():
        raise FileExistsError('Never overwrite an integration receipt or rerun implicitly')
    output.mkdir(parents=True)
    access = dict(opened=set(),denied=[],allowed_images=None)
    family_root = Path(cfg['family_root']).resolve()
    def audit(event, arguments):
        if event != 'open' or not isinstance(arguments[0],(str,bytes,os.PathLike)):
            return
        path = Path(os.fsdecode(arguments[0])).resolve()
        text = str(path)
        forbidden = path.name in ['native256_val.jsonl','native256_test.jsonl','sample_manifest.jsonl','sample_assignments.csv','family_splits.csv','families.jsonl']
        if family_root in path.parents and path.name not in ['freeze_receipt.json','native256_train.jsonl']:
            forbidden = True
        image = path.suffix.lower() in ['.png','.jpg','.jpeg','.tif','.tiff']
        if image and (access['allowed_images'] is None or text not in access['allowed_images']):
            forbidden = True
        if forbidden:
            access['denied'].append(text)
            raise RuntimeError('Forbidden validation/sealed/unselected data read: '+text)
        if family_root in path.parents or image:
            access['opened'].add(text)
    sys.addaudithook(audit)
    calls = dict(optimizer_construction=0,refinement=0,backend_or_old_selection=0,teacher_forward=0)
    original_optimizer = torch.optim.Optimizer.__init__
    def no_optimizer(*a,**kw):
        calls['optimizer_construction'] += 1
        raise RuntimeError('Optimizer construction forbidden')
    torch.optim.Optimizer.__init__ = no_optimizer
    start = time.perf_counter()
    try:
        # Determine selected image allowlist before any image is opened, using
        # the same fixed, model-independent selection as TrainSubset.
        root = Path(cfg['family_root'])
        freeze = json.loads((root/'freeze_receipt.json').read_text())
        assert sha(root/'native256_train.jsonl') == freeze['frozen_files']['native256_train.jsonl']
        records = [json.loads(line) for line in (root/'native256_train.jsonl').read_text().splitlines()]
        groups = {}
        for i,row in enumerate(records):
            assert row['split'] == 'train'
            groups.setdefault(row['family_id'],[]).append(i)
        rng = np.random.default_rng(cfg['sample_policy']['selection_seed'])
        families = rng.choice(sorted(groups),cfg['sample_policy']['families'],replace=False)
        chosen = [int(rng.choice(groups[family])) for family in families]
        access['allowed_images'] = {str(Path(records[i][side+'_path']).resolve()) for i in chosen for side in ['optical','sar']}
        parent = json.loads(Path(cfg['parent_data_config']).read_text())
        data = TrainSubset(root,parent,cfg['sample_policy'])
        assert chosen == data.original_indices
        plans = [data.transform_record(i) for i in range(len(data))]
        extended = cfg.get('selection_patch_diagnostics',False)
        if extended:
            reference_root = Path(cfg['reference_zero_update_run'])
            reference_samples = json.loads((reference_root/'samples_and_transforms.json').read_text())
            assert reference_samples == dict(original_indices=chosen,records=data.records,plans=plans)
            reference_receipt = json.loads((reference_root/'receipt.json').read_text())
            reference_batches = [json.loads(line) for line in (reference_root/'batches.jsonl').read_text().splitlines()]
            path = Path('tests/fixtures/four_branch_loss_be57bcf.py')
            assert sha(path) == 'cf75e363104befa8643c5d41108f41111b660a1572d478ef95780eef7cf06622'
            spec = importlib.util.spec_from_file_location('sdgm._zero_update_legacy_loss',path)
            reference_loss_module = importlib.util.module_from_spec(spec);spec.loader.exec_module(reference_loss_module)
        (output/'samples_and_transforms.json').write_text(json.dumps(dict(original_indices=chosen,records=data.records,plans=plans),indent=2)+'\n')
        execution = cfg['execution']
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = execution['CUBLAS_WORKSPACE_CONFIG']
        torch.set_num_threads(execution['cpu_threads'])
        torch.set_float32_matmul_precision(execution['float32_matmul_precision'])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = execution['cudnn_benchmark']
        torch.backends.cudnn.deterministic = execution['cudnn_deterministic']
        torch.use_deterministic_algorithms(execution['deterministic_algorithms'])
        device = torch.device(execution['device']);torch.cuda.set_device(device)
        actual_uuid = str(torch.cuda.get_device_properties(device).uuid).removeprefix('GPU-')
        assert actual_uuid == execution['gpu_uuid'].removeprefix('GPU-')
        torch.manual_seed(cfg['initialization_seed'])
        torch.cuda.reset_peak_memory_stats(device)
        generator_cfg = json.loads(Path(cfg['generator_config']).read_text())
        assert not generator_cfg['training_authorized'] and generator_cfg['semantics']['enabled']
        foundation = json.loads(Path(cfg['foundation_config']).read_text())
        region_cfg = json.loads(Path(cfg['region_config']).read_text())
        pipeline = json.loads(Path(cfg['pipeline_config']).read_text())
        context_cfg = json.loads(Path(foundation['context_config']).read_text())
        source_files = {entry['path']:entry['sha256'] for entry in cfg['checkpoints'].values()}
        source_files[generator_cfg['semantics']['teacher']['weights_path']] = generator_cfg['semantics']['teacher']['weights_sha256']
        source_files[str(root/'native256_train.jsonl')] = data.manifest_sha256
        for name,expected in source_files.items():
            assert sha(name) == expected,name
        model = StructuralRetriever(parent['temperature'],image_hw=(256,256))
        model.load_state_dict(torch.load(cfg['checkpoints']['structure']['path'],map_location='cpu',weights_only=False)['model'],strict=True)
        assert len(model.source_pixel_xy) == 144
        context = ContextDescriptorHead()
        context.load_state_dict(torch.load(cfg['checkpoints']['context']['path'],map_location='cpu',weights_only=False)['head'],strict=True)
        legacy = LocalEvidenceRefiner(foundation['refiner'])
        legacy.load_state_dict(torch.load(cfg['checkpoints']['legacy_refiner']['path'],map_location='cpu',weights_only=False)['head'],strict=True)
        locator = AdaptableSharedLocator(legacy,pipeline,cfg['locator_mode'])
        locator_saved = torch.load(cfg['checkpoints']['locator128_256']['path'],map_location='cpu',weights_only=False)
        locator.load_state_dict(locator_saved['locators'][cfg['locator_mode']],strict=True)
        router = StructuralRegionRouter(**region_cfg['module'])
        region_saved = torch.load(cfg['checkpoints']['region']['path'],map_location='cpu',weights_only=False)
        assert region_saved['step'] == 5000
        router.load_state_dict(region_saved['router'],strict=True)
        wrapper = FrozenFourBranchMatching(model,context,locator,orthogonal_projection(context_cfg['projection_seed']),foundation,generator_cfg,region_router=router).to(device)
        wrapper.train()
        frozen = dict(structure=model,context=context,locator128_256=locator,region_generator=router,teacher=wrapper.semantics.teacher)
        all_modules = {**frozen,'new_generator':wrapper.generator,'new_sar_adapter':wrapper.semantics.sar_adapter}
        before = {name:state_sha(module) for name,module in all_modules.items()}
        if extended:
            assert before == reference_receipt['state_sha256_before']
        def forbidden(kind):
            def fail(*a,**kw):
                calls[kind] += 1
                raise RuntimeError('Forbidden '+kind+' call')
            return fail
        import sdgm.four_branch_entry as entry
        import sdgm.matching_foundation as old
        for owner,name in [(locator,'project'),(locator,'refine_stage'),(locator,'finish')]:
            setattr(owner,name,forbidden('refinement'))
        for owner,name in [(entry,'run_matching'),(old,'robust_affine'),(old,'diverse_hypotheses'),(old,'choose_after_refinement')]:
            setattr(owner,name,forbidden('backend_or_old_selection'))
        def teacher_hook(*a):
            calls['teacher_forward'] += 1
        wrapper.semantics.teacher.register_forward_hook(teacher_hook)
        rows = []
        for batch_index,begin in enumerate(range(0,len(data),cfg['sample_policy']['batch_size'])):
            ids = list(range(begin,min(begin+cfg['sample_policy']['batch_size'],len(data))))
            batch = default_collate([data[i] for i in ids])
            batch = {key:value.to(device) if isinstance(value,torch.Tensor) else value for key,value in batch.items()}
            assert batch['optical'].shape[1:] == (1,256,256)
            for image in [batch['optical'],batch['sar']]:
                assert torch.isfinite(image).all() and image.min() >= -1 and image.max() <= 1
            # Verify inherited uint8 normalization directly against raw optical.
            torch.testing.assert_close(batch['optical'].cpu(),torch.from_numpy(data.arrays[ids,0].copy())[:,None].float()/127.5-1,atol=0,rtol=0)
            wrapper.zero_grad(set_to_none=True)
            with torch.no_grad():
                pyramid = frozen_pyramid(model,batch['optical'],batch['sar'])
                a,bank_a = frozen_relation_inputs(model,context,pyramid,wrapper.projection,batch['source_support'],batch['target_support'],'A',batch['id'],{},router)
                r,bank_r = frozen_relation_inputs(model,context,pyramid,wrapper.projection,batch['source_support'],batch['target_support'],'R',batch['id'],{},router)
                choose_a = torch.tensor([stable_seed(cfg['candidate_policy']['choice_seed'],sid,dict(namespace='generator_choice',**cfg['candidate_policy']['context']))/2**64 < cfg['candidate_policy']['A_probability'] for sid in batch['id']],device=device)
                inputs = {key:value for key,value in a.items() if key not in ['sample_ids','sampling_context']}
                for key in ['candidate_xy','candidate_logits','candidate_features','candidate_valid']:
                    gate = choose_a.reshape(len(ids),*([1]*(a[key].ndim-1)))
                    inputs[key] = torch.where(gate,a[key],r[key])
                for original,bank in [(a,bank_a),(r,bank_r)]:
                    torch.testing.assert_close(original['candidate_xy'],bank['pixel_xy'],atol=0,rtol=0)
                    torch.testing.assert_close(original['candidate_logits'],bank['scores'],atol=0,rtol=0)
                valid = inputs['candidate_valid'] & inputs['source_valid'][...,None]
                assert (inputs['candidate_xy'][valid] >= 0).all() and (inputs['candidate_xy'][valid] <= 255).all()
                for key in ['source_xy','candidate_xy']:
                    mask = inputs['source_valid'] if key == 'source_xy' else valid
                    grid_coordinates = (inputs[key][mask]-3.5)/8
                    torch.testing.assert_close(grid_coordinates,grid_coordinates.round(),atol=0,rtol=0)
                native = sample_support(batch['target_support'],inputs['candidate_xy'].flatten(1,2),(256,256)).reshape_as(valid)
                assert not (valid & ~native).any()
                original_coordinates = inputs['candidate_xy'].clone()
                geometry = supervision_geometry(batch['matrix'],model.source_pixel_xy,model.target_pixel_xy,parent['positive_radius_px'],image_hw=(256,256),source_support=batch['source_support'],target_support=batch['target_support'])
                controls = control_grid((256,256),inputs['source_xy'],generator_cfg['module']['control_grid'])
                gt_controls = project(batch['matrix'][:,:2][:,None],controls)[:,0]
                control_valid = sample_support(batch['source_support'],controls,(256,256)) & sample_support(batch['target_support'],gt_controls,(256,256))
            field_geometry = FeatureGeometry((256,256),(32,32),(8.,8.),(3.5,3.5))
            fields = wrapper.semantics(batch['optical'],pyramid['sar8'],batch['source_support'],batch['target_support'],field_geometry)
            result = wrapper.generator(**inputs,semantic_fields=fields)
            forward_before = output_sha(result)
            loss,detail = four_branch_loss(result,inputs,batch['matrix'],geometry['supervised'],controls,control_valid,generator_cfg['loss'],semantic_fields=fields)
            assert torch.isfinite(loss) and all(torch.isfinite(detail[key]) for key in ['distillation','auxiliary','initial_selection','final_selection','geometry'])
            gradients = branch_gradient_norms(loss,result,wrapper.generator)
            extra = {}
            if extended:
                zero_cfg = dict(generator_cfg['loss'],selection_epsilon=0.)
                zero_loss,zero_detail = four_branch_loss(result,inputs,batch['matrix'],geometry['supervised'],controls,control_valid,zero_cfg,semantic_fields=fields)
                legacy_loss,legacy_detail = reference_loss_module.four_branch_loss(result,inputs,batch['matrix'],geometry['supervised'],controls,control_valid,zero_cfg,semantic_fields=fields)
                torch.testing.assert_close(zero_loss,legacy_loss,atol=0,rtol=0)
                for name in ['distillation','auxiliary','geometry','winner']:
                    torch.testing.assert_close(detail[name],zero_detail[name],atol=0,rtol=0)
                trainable = [parameter for parameter in wrapper.parameters() if parameter.requires_grad]
                zero_grads = torch.autograd.grad(zero_loss,trainable,retain_graph=True,allow_unused=True)
                legacy_grads = torch.autograd.grad(legacy_loss,trainable,retain_graph=True,allow_unused=True)
                gradient_difference = 0.
                for first,second in zip(zero_grads,legacy_grads):
                    assert (first is None) == (second is None)
                    if first is not None:
                        # CPU unit tests require exact equality. Repeated CUDA
                        # grid_sample backward can accumulate in different order.
                        torch.testing.assert_close(first,second,atol=1e-6,rtol=1e-5)
                        gradient_difference = max(gradient_difference,float((first-second).abs().max()))
                zero_diagnostics = branch_gradient_norms(zero_loss,result,wrapper.generator)
                sources = query_gradient_sources(detail,wrapper.generator,generator_cfg['loss'])
                domain = common_domain_diagnostics(result,inputs,batch['matrix'],controls,control_valid,detail)
                assert batch['id'] == reference_batches[batch_index]['sample_ids']
                assert detail['winner'].tolist() == reference_batches[batch_index]['winner']
                torch.testing.assert_close(result['diagnostics']['soft_hard_rmse_px'],
                    torch.tensor(reference_batches[batch_index]['soft_hard_rmse_px'],device=device),atol=1e-5,rtol=1e-5)
                extra = dict(epsilon_zero_total_loss=float(zero_loss.detach()),epsilon_zero_gradients=zero_diagnostics,
                    epsilon_zero_matches_frozen_original_loss_and_all_parameter_gradients=True,
                    epsilon_zero_gradient_comparison=dict(atol=1e-6,rtol=1e-5,max_absolute_difference=gradient_difference,
                        note='exact loss values; CPU reference tests exact gradients; CUDA backward permits accumulation-order roundoff'),
                    gradient_sources=sources,common_gt_domain=domain,
                    selection_branch_weights=detail['selection_branch_weights'].tolist(),
                    forward_sha256_before_loss=forward_before,
                    same_samples_initialization_and_winners_as_prior_run=True)
                del zero_grads,legacy_grads,zero_loss,zero_detail,legacy_loss,legacy_detail
            loss.backward()
            assert output_sha(result) == forward_before
            if extended:
                torch.testing.assert_close(wrapper.generator.queries.grad,
                    torch.tensor(extra['gradient_sources']['summed_query_gradient'],device=device),atol=1e-7,rtol=1e-4)
                extra['forward_sha256_after_loss_and_backward'] = output_sha(result)
                extra['gradient_component_sum_matches_total'] = True
            for name,module in all_modules.items():
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in module.parameters()),name
            for name,module in frozen.items():
                assert not module.training and all(not p.requires_grad and p.grad is None for p in module.parameters()),name
            module_gradients = {name:sum(float(p.grad.detach().double().square().sum()) for p in module.parameters() if p.grad is not None)**.5 for name,module in all_modules.items()}
            assert module_gradients['new_sar_adapter'] > 0 and module_gradients['new_generator'] > 0
            assert {name:state_sha(module) for name,module in all_modules.items()} == before
            torch.testing.assert_close(inputs['candidate_xy'],original_coordinates,atol=0,rtol=0)
            log = four_branch_diagnostics(result,detail,gradients)
            row = dict(batch_index=batch_index,sample_ids=batch['id'],families=batch['family_id'],candidate_method=['A' if value else 'R' for value in choose_a.tolist()],
                total_loss=float(loss.detach()),losses={key:float(detail[key].detach()) for key in ['distillation','auxiliary','initial_selection','final_selection','geometry']},
                branches=log['branches'],gradient_norms=gradients,module_gradients=module_gradients,
                soft_valid=result['soft_valid'].tolist(),hard_valid=result['hard_valid'].tolist(),winner=detail['winner'].tolist(),
                recovery=detail['recovery'].tolist(),soft_hard_rmse_px=result['diagnostics']['soft_hard_rmse_px'].tolist(),
                soft_hard_valid=result['diagnostics']['soft_hard_valid'].tolist(),
                source_valid_count=inputs['source_valid'].sum(-1).tolist(),candidate_valid_count=valid.sum((1,2)).tolist(),
                target_valid_pixels=batch['target_support'].sum((1,2,3)).tolist(),control_valid_count=control_valid.sum(-1).tolist(),
                supervised_queries=detail['supervised_queries'],distillation=detail['distillation_log'],
                hard_fit=result['diagnostics']['hard_fit'],soft_fit=result['diagnostics']['soft_fit'],
                pairwise=log['pairwise'],state_unchanged=True,**extra)
            rows.append(row)
            with (output/'batches.jsonl').open('a') as file:
                file.write(json.dumps(row,allow_nan=False)+'\n')
            print(json.dumps(dict(batch_index=batch_index,total_loss=row['total_loss'],winner=row['winner'],soft_valid=row['soft_valid'],hard_valid=row['hard_valid'],query_gradient_norm=gradients['query_gradient_norm']),allow_nan=False),flush=True)
            del result,fields,loss,detail,pyramid
        assert not access['denied'] and calls['optimizer_construction'] == calls['refinement'] == calls['backend_or_old_selection'] == 0
        assert calls['teacher_forward'] == len(rows)
        assert access['opened'] == access['allowed_images'] | {str((root/name).resolve()) for name in ['freeze_receipt.json','native256_train.jsonl']}
        for path,expected in source_files.items():
            assert sha(path) == expected
        after = {name:state_sha(module) for name,module in all_modules.items()}
        assert before == after
        torch.cuda.synchronize(device)
        receipt = dict(status='passed',scope='one bounded real-train-input zero-update integration run',
            config=cfg,generator_config=generator_cfg,source_files=source_files,
            teacher_identity=wrapper.semantics.teacher.identity,
            software=dict(torch=torch.__version__,cuda=torch.version.cuda,python=sys.version),
            actual_execution=dict(device=str(device),gpu_name=torch.cuda.get_device_name(device),gpu_uuid=actual_uuid,threads=torch.get_num_threads(),
                matmul_precision=torch.get_float32_matmul_precision(),matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
                cudnn_deterministic=torch.backends.cudnn.deterministic,cudnn_benchmark=torch.backends.cudnn.benchmark,amp=False,dtype='float32'),
            sample_count=len(data),family_count=len(data),batch_count=len(rows),optimizer_updates=0,calls=calls,
            access=dict(opened=sorted(access['opened']),denied=access['denied'],validation_or_sealed_images_opened=0),
            state_sha256_before=before,state_sha256_after=after,state_unchanged=True,
            total_branch_wins=[sum(row['branches'][h]['wins'] for row in rows) for h in range(4)],
            batches_with_nonzero_query_gradient=[sum(row['gradient_norms']['query_gradient_norm'][h] > 0 for row in rows) for h in range(4)],
            seconds=time.perf_counter()-start,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
            limits=['Only eight real training pairs; cannot establish long-term branch utilization',
                'No trusted cross-modal visibility mask; native support is not visibility',
                'Publisher nominal alignment plus synthetic training affine; not certified fine registration GT',
                'No real updates, validation, sealed tests, or full registration performance evaluation'])
        (output/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(status='passed',batches=len(rows),optimizer_updates=0,wins=receipt['total_branch_wins'],batches_with_query_gradient=receipt['batches_with_nonzero_query_gradient']),allow_nan=False),flush=True)
    finally:
        torch.optim.Optimizer.__init__ = original_optimizer


if __name__ == '__main__':
    main()
