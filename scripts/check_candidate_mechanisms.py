"""Bounded train8 forward/backward review. No optimizer and no development reads.

Each method is a separate process/output directory, fresh from the same trained
K4/H1 endpoint. No training or evaluation constructor is invoked.
"""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from scripts.check_four_branch_zero_update import TrainSubset,state_sha
from scripts.train_cardinality_4x1 import Runtime as CandidateRuntime
from scripts.smoke_four_branch_100 import restore_rng,model_state
from scripts.evaluate_four_branch_localization import evaluation_domain
from sdgm.cardinality_ablation import CardinalityAffine
from sdgm.cardinality_control import sha256
from sdgm.cardinality_zero_update import TrainOnlyAccess,strict_state_load,verify_sources
from sdgm.candidate_mechanisms import MechanismAffine,mechanism_forward,mechanism_loss,terminal_once,B3_LABEL_POLICY
from sdgm.candidate_mechanism_diagnostics import pair_diagnostics,export_pair
from sdgm.coarse import StructuralRetriever,supervision_geometry,sample_support
from sdgm.context_descriptors import ContextDescriptorHead,orthogonal_projection
from sdgm.deferred_contracts import FeatureGeometry
from sdgm.deferred_locator_adaptation import AdaptableSharedLocator
from sdgm.four_branch_entry import FrozenFourBranchMatching
from sdgm.four_branch_geometry import control_grid,project
from sdgm.four_branch_smoke_audit import object_digest
from sdgm.local_refinement import LocalEvidenceRefiner,frozen_pyramid
from sdgm.structure_region_routing import StructuralRegionRouter


def read(path):return json.loads(Path(path).read_text())
def write(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def gradient_summary(module):
    return {name:dict(present=p.grad is not None,finite=p.grad is None or bool(torch.isfinite(p.grad).all()),
                     norm=0. if p.grad is None else float(p.grad.norm())) for name,p in module.named_parameters()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--source-manifest',required=True)
    args=parser.parse_args();cfg=read(args.config)
    if cfg['training_authorized'] or cfg['development_evaluation_authorized'] or cfg['optimizer_updates']!=0:
        raise PermissionError('This driver only accepts review-only zero-update configuration')
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    calls=dict(optimizer_construction_attempts=0,optimizer_step_attempts=0,optimizer_updates=0,
               terminal_backend_calls=0,mature_locator_calls=0,mature_valid_candidate_queries=0,mature_dense_candidate_slots=0,forbidden256_calls=0,teacher_calls=0)
    def forbidden_optimizer(*a,**kw):
        calls['optimizer_construction_attempts']+=1
        raise RuntimeError('Optimizer construction forbidden in code-review round')
    def forbidden_step(*a,**kw):
        calls['optimizer_step_attempts']+=1
        raise RuntimeError('Parameter update forbidden')
    torch.optim.Optimizer.__init__=forbidden_optimizer
    torch.optim.AdamW.step=forbidden_step
    reference=read(cfg['reference_config']);zero_cfg=read(cfg['zero_check'])
    access=TrainOnlyAccess(reference['family_root'])
    def guard(event,arguments):
        if event=='open' and isinstance(arguments[0],(str,bytes,os.PathLike)):
            access.check(os.fsdecode(arguments[0]))
    sys.addaudithook(guard)
    started=time.perf_counter()
    try:
        manifest=read(args.source_manifest);verify_sources(manifest['files'])
        write(output/'execution_source.json',manifest);write(output/'protocol.json',cfg)
        gcfg=read(reference['generator_config']);cp=reference['checkpoints']
        sources={p['path']:p['sha256'] for p in cp.values()}
        teacher=gcfg['semantics']['teacher'];sources[teacher['weights_path']]=teacher['weights_sha256']
        sources[cfg['endpoint']['path']]=cfg['endpoint']['sha256']
        sources[zero_cfg['reference_eight']]=zero_cfg['reference_eight_sha256']
        verify_sources(sources)
        endpoint=torch.load(cfg['endpoint']['path'],map_location='cpu',weights_only=False)
        assert endpoint['progress']==dict(loops=5000,actual_updates=5000,natural_skips=0)
        assert endpoint['generator_config']==gcfg
        execution=reference['execution']
        os.environ['CUBLAS_WORKSPACE_CONFIG']=execution['CUBLAS_WORKSPACE_CONFIG']
        torch.set_num_threads(execution['cpu_threads']);torch.set_float32_matmul_precision(execution['float32_matmul_precision'])
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=execution['cudnn_benchmark'];torch.backends.cudnn.deterministic=execution['cudnn_deterministic']
        torch.use_deterministic_algorithms(execution['deterministic_algorithms'])
        device=torch.device(execution['device']);torch.cuda.set_device(device)
        assert str(torch.cuda.get_device_properties(device).uuid).removeprefix('GPU-')==execution['gpu_uuid'].removeprefix('GPU-')
        parent=read(reference['parent_data_config']);foundation=read(reference['foundation_config'])
        region_cfg=read(reference['region_config']);pipeline=read(reference['pipeline_config'])
        context_cfg=read(foundation['context_config'])
        modules={};references={}
        model=StructuralRetriever(parent['temperature'],image_hw=(256,256))
        context=ContextDescriptorHead()
        legacy=LocalEvidenceRefiner(foundation['refiner'])
        locator=AdaptableSharedLocator(legacy,pipeline,reference['locator_mode'])
        router=StructuralRegionRouter(**region_cfg['module'])
        modules.update(structure=model,context=context,mature_legacy_eval=legacy,locator128_256=locator,region_generator=router)
        references.update(structure=torch.load(cp['structure']['path'],map_location='cpu',weights_only=False)['model'],
            context=torch.load(cp['context']['path'],map_location='cpu',weights_only=False)['head'],
            mature_legacy_eval=torch.load(cp['legacy_refiner']['path'],map_location='cpu',weights_only=False)['head'],
            locator128_256=torch.load(cp['locator128_256']['path'],map_location='cpu',weights_only=False)['locators'][reference['locator_mode']],
            region_generator=torch.load(cp['region']['path'],map_location='cpu',weights_only=False)['router'])
        # Load locator first: it owns a copy of legacy projections in historical
        # architecture. Load actual standalone mature head last and audit both.
        for name in ['structure','context','locator128_256','region_generator','mature_legacy_eval']:
            strict_state_load(modules[name],references[name])
        wrapper=FrozenFourBranchMatching(model,context,locator,orthogonal_projection(context_cfg['projection_seed']),
            foundation,read('configs/four_branch_affine.json'),region_router=router)
        wrapper.generator=MechanismAffine(gcfg,cfg['mechanism'])
        rng_before=torch.random.get_rng_state().clone();wrapper.generator.load_endpoint(endpoint['model']['generator'])
        assert torch.equal(rng_before,torch.random.get_rng_state())
        strict_state_load(wrapper.semantics.sar_adapter,endpoint['model']['sar_adapter'])
        references['teacher']={'backbone.'+k:v for k,v in torch.load(teacher['weights_path'],map_location='cpu',weights_only=True).items()}
        strict_state_load(wrapper.semantics.teacher,references['teacher']);modules['teacher']=wrapper.semantics.teacher
        wrapper=wrapper.to(device);legacy=legacy.to(device).requires_grad_(False).eval();wrapper.train()
        before={name:state_sha(module) for name,module in modules.items()}
        assert before==endpoint['frozen_state_hashes']
        tensor_audit=[]
        for name,module in modules.items():
            for key,value in module.state_dict().items():
                target=references[name][key]
                assert value.dtype==target.dtype and torch.equal(value.cpu(),target.cpu()),name+'.'+key
                tensor_audit.append(dict(module=name,key=key,shape=list(value.shape),dtype=str(value.dtype),
                    reference_sha256=object_digest(target),loaded_sha256=object_digest(value),exact=True))
        write(output/'frozen_tensor_load_audit.json',dict(all_exact=True,tensors=tensor_audit,state_sha256=before))
        del references
        for name in ['project','refine_stage','finish','forward']:
            def no256(*a,**kw):
                calls['forbidden256_calls']+=1;raise RuntimeError('256 locator path forbidden')
            setattr(locator,name,no256)
        def locator_count(module, arguments, result):
            calls['mature_locator_calls']+=1
            calls['mature_valid_candidate_queries']+=int(arguments[3].sum())
            calls['mature_dense_candidate_slots']+=arguments[3].numel()
        legacy.register_forward_hook(locator_count)
        wrapper.semantics.teacher.register_forward_hook(lambda *a:calls.__setitem__('teacher_calls',calls['teacher_calls']+1))
        # Observe actual original backend calls, not a counter inferred from success.
        import sdgm.four_branch_localization as terminal_module
        original_backend=terminal_module.robust_affine
        def counted_backend(*a,**kw):
            calls['terminal_backend_calls']+=1;return original_backend(*a,**kw)
        terminal_module.robust_affine=counted_backend
        baseline=CardinalityAffine(gcfg).to(device)
        strict_state_load(baseline,endpoint['model']['generator']);baseline.eval()
        model_before=object_digest(model_state(wrapper));projection_before=object_digest(wrapper.projection)
        torch.save(dict(model=model_state(wrapper),config=cfg,endpoint_sha256=cfg['endpoint']['sha256'],
                        optimizer_constructed=False,parameter_updates=0),output/'review_initial.pt')
        ref=read(zero_cfg['reference_eight'])
        access.allowed_images={str(Path(r[side+'_path']).resolve()) for r in ref['records'] for side in ['optical','sar']}
        data=TrainSubset(Path(reference['family_root']),parent,zero_cfg['sample_policy'])
        assert dict(original_indices=data.original_indices,records=data.records,plans=[data.transform_record(i) for i in range(len(data))])==ref
        assert len(data)==8
        write(output/'samples_and_transforms.json',ref)
        runtime=object.__new__(CandidateRuntime)
        runtime.wrapper=wrapper;runtime.device=device;runtime.cfg=reference
        rows=[];batches=[];resources=[]
        restore_rng(endpoint['rng'],device)
        common_load={part:object_digest(endpoint['model'][part]) for part in endpoint['model']}
        common_actual=dict(generator=object_digest({k:v for k,v in wrapper.generator.state_dict().items() if not k.startswith('correction.')}),
                           sar_adapter=object_digest(wrapper.semantics.sar_adapter.state_dict()))
        assert common_load==common_actual
        for bi,begin in enumerate(range(0,8,2)):
            cpu=default_collate([data[j] for j in [begin,begin+1]])
            batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in cpu.items()}
            wrapper.zero_grad(set_to_none=True)
            rng_start=object_digest(torch.random.get_rng_state())
            query_before=calls['mature_valid_candidate_queries'];dense_before=calls['mature_dense_candidate_slots']
            torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device);start=time.perf_counter()
            with torch.no_grad():
                pyramid=frozen_pyramid(model,batch['optical'],batch['sar'])
                x,meta=runtime.inputs(batch,pyramid)
                maps=legacy.project(pyramid)
            fields=wrapper.semantics(batch['optical'],pyramid['sar8'],batch['source_support'],batch['target_support'],
                FeatureGeometry((256,256),(32,32),(8.,8.),(3.5,3.5)))
            out,active,local=mechanism_forward(wrapper.generator,x,semantic_fields=fields,refiner=legacy,maps=maps,pyramid=pyramid,
                source_support=batch['source_support'],target_support=batch['target_support'],chunk=foundation['refiner']['chunk_queries'])
            torch.cuda.synchronize(device);forward_seconds=time.perf_counter()-start
            with torch.no_grad():
                original=baseline(**x,semantic_fields=fields)
                wrapper.generator.mechanism_config['bypass']=True
                bypass=wrapper.generator(**x,semantic_fields=fields)
                wrapper.generator.mechanism_config['bypass']=False
                for key in ['initial_logits','final_logits','final_prob','affine_soft','affine_hard','selected_candidate']:
                    torch.testing.assert_close(original[key],bypass[key],atol=0,rtol=0)
            # Existing real losses; B3 uses explicitly versioned active-coordinate labels.
            controls=control_grid((256,256),x['source_xy'],gcfg['module']['control_grid'])
            with torch.no_grad():
                truth=project(batch['matrix'][:,:2][:,None],controls)[:,0]
                loss_valid=sample_support(batch['source_support'],controls,(256,256))&sample_support(batch['target_support'],truth,(256,256))
                supervised=supervision_geometry(batch['matrix'],model.source_pixel_xy,model.target_pixel_xy,parent['positive_radius_px'],
                    image_hw=(256,256),source_support=batch['source_support'],target_support=batch['target_support'])['supervised']
            method=cfg['mechanism']['method']
            loss,detail=mechanism_loss(out,active,batch['matrix'],supervised,controls,loss_valid,gcfg['loss'],
                method=method,label_policy=cfg['label_policy'].get('b3_loss'),semantic_fields=fields)
            backward_kind=('full_real_training_loss_active_8_12' if method=='refine_before_select'
                           else 'unchanged_original_loss_raw_coordinates')
            loss_components={key:float(detail[key].detach()) for key in
                             ['distillation','auxiliary','initial_selection','final_selection','geometry']}
            label_arrays={key:value.detach().cpu().numpy() for key,value in detail['labels'].items() if isinstance(value,torch.Tensor)}
            if method=='refine_before_select':
                assert detail['label_protocol']==B3_LABEL_POLICY
                assert torch.equal(out['diagnostics']['candidate_valid'],active['candidate_valid'] & active['source_valid'][...,None])
                assert not (detail['labels']['positive'] & ~active['candidate_valid']).any()
                assert not (out['final_prob'][...,:4] * ~active['candidate_valid'][:,None]).any()
            np.savez_compressed(output/('batch_%02d_training_labels.npz'%bi),**label_arrays)
            loss.backward()
            gradients=gradient_summary(wrapper.generator)
            sar_gradients=gradient_summary(wrapper.semantics.sar_adapter)
            assert all(v['finite'] for v in sar_gradients.values())
            if detail['distillation_log']['samples']>0:
                assert sum(v['norm'] for v in sar_gradients.values())>0
            assert all(v['finite'] for v in gradients.values())
            if method!='baseline_continue' and active['candidate_valid'].any():
                assert sum(v['norm'] for k,v in gradients.items() if k.startswith('correction.network.2.'))>0
            for name,module in modules.items():
                assert all(not child.training for child in module.modules()),name
                assert all(not p.requires_grad and p.grad is None for p in module.parameters()),name
                assert state_sha(module)==before[name],name
            assert object_digest(model_state(wrapper))==model_before
            assert object_digest(wrapper.projection)==projection_before
            # A separate NON-PERSISTENT test state proves upstream reachability.
            activation_probe=None
            if method!='baseline_continue' and active['candidate_valid'].any():
                saved=copy.deepcopy(wrapper.generator.correction.state_dict())
                wrapper.zero_grad(set_to_none=True)
                with torch.no_grad():wrapper.generator.correction.network[-1].weight.fill_(.02)
                context=local
                probe=wrapper.generator(**active,semantic_fields={side:({k:(v.detach() if isinstance(v,torch.Tensor) else v) for k,v in fields[side].items()}) for side in ['optical','sar']}|{'metadata':fields['metadata']},mechanism_context=context)
                probe_loss,probe_detail=mechanism_loss(probe,active,batch['matrix'],supervised,controls,loss_valid,gcfg['loss'],
                    method=method,label_policy=cfg['label_policy'].get('b3_loss'),
                    semantic_fields={side:({k:(v.detach() if isinstance(v,torch.Tensor) else v) for k,v in fields[side].items()}) for side in ['optical','sar']}|{'metadata':fields['metadata']})
                probe_loss.backward()
                probe_grad=gradient_summary(wrapper.generator.correction)
                assert probe_grad['network.0.weight']['norm']>0
                delta=probe['diagnostics']['mechanism']['delta']
                assert delta.abs().max()>0
                activation_probe=dict(state='temporary_final_layer_fill_0.02_not_checkpoint',backward='same_real_training_loss',loss=float(probe_loss.detach()),gradients=probe_grad,
                                      max_abs_score_change=float(delta.detach().abs().max()))
                wrapper.generator.correction.load_state_dict(saved,strict=True)
            wrapper.zero_grad(set_to_none=True)
            eval_controls,eval_valid=evaluation_domain(batch,x,dict(comparison=dict(control_grid=[17,17])))
            terminal_seconds=0.;actual_backend_before=calls['terminal_backend_calls']
            for i in range(2):
                count_before=calls['terminal_backend_calls'];local_calls_before=calls['mature_locator_calls']
                torch.cuda.synchronize(device);t=time.perf_counter()
                terminal=terminal_once(method,out,active,x,local,i,legacy,maps,batch['source_support'],batch['target_support'],foundation)
                torch.cuda.synchronize(device);terminal_seconds+=time.perf_counter()-t
                assert calls['terminal_backend_calls']-count_before==terminal['backend_calls']<=1
                if method=='refine_before_select':assert calls['mature_locator_calls']==local_calls_before
                diagnostic_rng=object_digest(torch.random.get_rng_state())
                row,arrays=pair_diagnostics(out,original,x,active,local,terminal,meta,i,batch['matrix'],eval_controls,eval_valid)
                assert diagnostic_rng==object_digest(torch.random.get_rng_state())
                # Diagnostics cannot mutate output/model or schedule.
                row.update(method=method,source_group_id=batch['family_id'][i])
                row=export_pair(output/'arrays'/('%02d'%(begin+i)),row,arrays,
                    dict(config=cfg,source_id=meta['source_ids'][i],candidate_id=meta['candidate_ids'][i],
                         input_fingerprint=meta['candidate_fingerprint'],source_manifest_sha256=sha256(args.source_manifest)))
                rows.append(row)
                with (output/'per_pair.jsonl').open('a') as file:file.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
            assert object_digest(model_state(wrapper))==model_before
            assert object_digest(torch.random.get_rng_state())==rng_start
            batches.append(dict(batch=bi,loss_or_probe=float(loss.detach()),backward_kind=backward_kind,
                loss_components=loss_components,label_protocol=detail.get('label_protocol','unchanged_original'),
                supervised_queries=detail['supervised_queries'],positive_candidates=int(detail['labels']['positive'].sum()),
                negative_candidates=int(detail['labels']['negative'].sum()),ambiguous_candidates=int(detail['labels']['ambiguous'].sum()),
                supervised_null_queries=int((detail['labels']['null_target'] & detail['labels']['supervised']).sum()),
                label_array='batch_%02d_training_labels.npz'%bi,
                gradients=gradients,sar_adapter_gradients=sar_gradients,activation_probe=activation_probe,common_input_fingerprint=meta['candidate_fingerprint'],
                bypass_exact=True,parameters_buffers_unchanged=True,rng_unchanged=True,gradients_cleared=True))
            resources.append(dict(batch=bi,forward_seconds=forward_seconds,terminal_seconds=terminal_seconds,
                max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                requested_candidate_queries=None if local is None else local['requested_valid_candidate_queries'],
                actual_candidate_queries=calls['mature_valid_candidate_queries']-query_before,
                dense_candidate_slots_evaluated=calls['mature_dense_candidate_slots']-dense_before,
                triangles=0 if method!='affine_higher_order_support' else int(out['diagnostics']['mechanism']['triangle_valid'].sum()),
                backend_calls=calls['terminal_backend_calls']-actual_backend_before))
            print(json.dumps(dict(method=method,batch=bi,pairs=begin+2,optimizer_updates=0)),flush=True)
        after={name:state_sha(module) for name,module in modules.items()};assert before==after
        assert len(rows)==8 and len(access.opened_images)==16 and not access.denied
        assert all(calls[k]==0 for k in ['optimizer_construction_attempts','optimizer_step_attempts','optimizer_updates','forbidden256_calls'])
        verify_sources(manifest['files']);verify_sources(sources)
        write(output/'batches.json',batches)
        write(output/'resource_summary.json',dict(batches=resources,trainable_parameters=sum(p.numel() for p in wrapper.parameters() if p.requires_grad),
            condition='single shared GPU6, no warmup, eight training pairs, forward excludes GT/disk/decode; diagnostic/probe calls excluded from forward/terminal timing; not comparable efficacy or strict speed benchmark'))
        write(output/'receipt.json',dict(status='passed_and_stopped',method=method,pairs=8,optimizer_objects=0,calls=calls,
            frozen_before=before,frozen_after=after,model_before=model_before,model_after=object_digest(model_state(wrapper)),
            common_endpoint_digests=common_actual,endpoint_sha256=sources[cfg['endpoint']['path']],
            review_initial_sha256=sha256(output/'review_initial.pt'),
            all_frozen_modules_eval_no_grad=True,
            supervised_loss_kind='full_real_training_loss' if cfg['mechanism']['method']=='refine_before_select' else 'original_loss',
            source_files_unchanged=True,opened_training_images=sorted(access.opened_images),denied_reads=access.denied,
            development_images_read=0,sealed_test_images_read=0,all_gradients_cleared=all(p.grad is None for p in wrapper.parameters()),
            label_policy=cfg['label_policy'],training_authorized=False,seconds=time.perf_counter()-started))
        with (output/'summary.csv').open('w') as file:
            keys=['pair_id','raw_correct_unique_sources','active_correct_unique_sources','accepted_sources','terminal_inliers','coarse_success','final_success','failure_stage']
            writer=csv.DictWriter(file,fieldnames=keys);writer.writeheader();writer.writerows({k:r[k] for k in keys} for r in rows)
    except BaseException as exc:
        write(output/'failure.json',dict(error=repr(exc),calls=calls,opened_training_images=sorted(access.opened_images),denied=access.denied,
            action='stopped; do not silently restart or substitute weights'))
        raise


if __name__=='__main__':main()
