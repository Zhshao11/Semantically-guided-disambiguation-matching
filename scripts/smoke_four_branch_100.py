"""Train-only fixed100 actual-update smoke. No automatic full-training path."""
import argparse
import copy
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import default_collate

from scripts.check_four_branch_zero_update import TrainSubset, sha, state_sha, output_sha
from sdgm.affine_hypothesis_pool import stable_seed
from sdgm.coarse import StructuralRetriever, sample_support, supervision_geometry
from sdgm.context_descriptors import ContextDescriptorHead, orthogonal_projection
from sdgm.deferred_contracts import FeatureGeometry
from sdgm.deferred_locator_adaptation import AdaptableSharedLocator
from sdgm.four_branch_entry import FrozenFourBranchMatching
from sdgm.four_branch_evaluation import branch_gradient_norms, branch_agreement, four_branch_diagnostics
from sdgm.four_branch_geometry import control_grid, project
from sdgm.four_branch_loss import four_branch_loss
from sdgm.four_branch_loss_diagnostics import common_domain_diagnostics
from sdgm.four_branch_smoke_audit import SmokeProgress, audited_step, compare_states, has_supervision, object_digest
from sdgm.local_refinement import LocalEvidenceRefiner, frozen_pyramid
from sdgm.relation_foundation import frozen_relation_inputs
from sdgm.structure_region_routing import StructuralRegionRouter


COMPONENTS = ['distillation','auxiliary','initial_selection','final_selection','geometry']


def trainables(wrapper):
    return list(wrapper.generator.parameters())+list(wrapper.semantics.sar_adapter.parameters())


def model_state(wrapper):
    return dict(generator=wrapper.generator.state_dict(),sar_adapter=wrapper.semantics.sar_adapter.state_dict())


def load_model(wrapper,state):
    wrapper.generator.load_state_dict(state['generator'],strict=True)
    wrapper.semantics.sar_adapter.load_state_dict(state['sar_adapter'],strict=True)


def optimizer_for(wrapper,config):
    return torch.optim.AdamW(trainables(wrapper),lr=config['learning_rate'],weight_decay=config['weight_decay'],
        betas=tuple(config['betas']),eps=config['eps'],foreach=config['foreach'],fused=config['fused'])


def rng_state(device):
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state(),
                torch_cuda_current=torch.cuda.get_rng_state(device))


def restore_rng(state,device):
    random.setstate(state['python']);np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'].cpu());torch.cuda.set_rng_state(state['torch_cuda_current'].cpu(),device)


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def append_json(path,value):
    with Path(path).open('a') as file:file.write(json.dumps(value,allow_nan=False)+'\n')


def module_groups(wrapper):
    result = {name:module for name,module in wrapper.generator.named_children()}
    result['queries'] = [wrapper.generator.queries]
    result['sar_adapter'] = wrapper.semantics.sar_adapter
    return result


def gradient_groups(wrapper):
    result = {}
    for name,module in module_groups(wrapper).items():
        params = module if isinstance(module,list) else list(module.parameters())
        gradients = [p.grad for p in params if p.grad is not None]
        assert all(torch.isfinite(value).all() for value in gradients),name
        norm = sum(float(value.detach().double().square().sum()) for value in gradients)**.5
        result[name] = dict(norm=norm,finite=True,parameters_with_gradient=len(gradients),parameters_total=len(params))
    return result


class Runtime:
    def __init__(self,cfg):
        self.cfg=cfg;self.phase='setup';self.calls={};self.opened=set();self.denied=[]
        root=Path(cfg['family_root']);family_root=root.resolve()
        manifest=root/'native256_train.jsonl'
        freeze=json.loads((root/'freeze_receipt.json').read_text())
        assert sha(manifest)==freeze['frozen_files']['native256_train.jsonl']
        rows=[json.loads(line) for line in manifest.read_text().splitlines()]
        assert all(row['split']=='train' for row in rows)
        groups={}
        for i,row in enumerate(rows):groups.setdefault(row['family_id'],[]).append(i)
        rng=np.random.default_rng(cfg['sample_policy']['selection_seed'])
        families=rng.choice(sorted(groups),cfg['sample_policy']['families'],replace=False)
        chosen=[int(rng.choice(groups[family])) for family in families]
        allowed_images={str(Path(rows[i][side+'_path']).resolve()) for i in chosen for side in ['optical','sar']}
        def audit(event,args):
            if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
            path=Path(os.fsdecode(args[0])).resolve();text=str(path)
            forbidden=path.name in ['native256_val.jsonl','native256_test.jsonl','sample_manifest.jsonl',
                'sample_assignments.csv','family_splits.csv','families.jsonl']
            if family_root in path.parents and path.name not in ['freeze_receipt.json','native256_train.jsonl']:forbidden=True
            image=path.suffix.lower() in ['.png','.jpg','.jpeg','.tif','.tiff']
            if image and text not in allowed_images:forbidden=True
            if forbidden:self.denied.append(text);raise RuntimeError('Forbidden data read '+text)
            if family_root in path.parents or image:self.opened.add(text)
        sys.addaudithook(audit)
        # Include the exact train metadata opened just above installation.
        self.opened.update([str(manifest.resolve()),str((root/'freeze_receipt.json').resolve())])
        parent=json.loads(Path(cfg['parent_data_config']).read_text())
        self.data=TrainSubset(root,parent,cfg['sample_policy'])
        assert chosen==self.data.original_indices
        self.samples=dict(original_indices=chosen,records=self.data.records,
            plans=[self.data.transform_record(i) for i in range(len(self.data))])
        reference=Path(cfg['reference_zero_update_run'])
        assert self.samples==json.loads((reference/'samples_and_transforms.json').read_text())
        self.reference_receipt=json.loads((reference/'receipt.json').read_text())
        execution=cfg['execution'];os.environ['CUBLAS_WORKSPACE_CONFIG']=execution['CUBLAS_WORKSPACE_CONFIG']
        torch.set_num_threads(execution['cpu_threads']);torch.set_float32_matmul_precision(execution['float32_matmul_precision'])
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=execution['cudnn_benchmark'];torch.backends.cudnn.deterministic=execution['cudnn_deterministic']
        torch.use_deterministic_algorithms(execution['deterministic_algorithms'])
        self.device=torch.device(execution['device']);torch.cuda.set_device(self.device)
        actual_uuid=str(torch.cuda.get_device_properties(self.device).uuid).removeprefix('GPU-')
        assert actual_uuid==execution['gpu_uuid'].removeprefix('GPU-')
        random.seed(cfg['initialization_seed']);np.random.seed(cfg['initialization_seed']);torch.manual_seed(cfg['initialization_seed'])
        self.generator_cfg=json.loads(Path(cfg['generator_config']).read_text())
        assert self.generator_cfg['loss']['selection_epsilon']==.1
        assert not self.generator_cfg['training_authorized']
        foundation=json.loads(Path(cfg['foundation_config']).read_text())
        region_cfg=json.loads(Path(cfg['region_config']).read_text())
        pipeline=json.loads(Path(cfg['pipeline_config']).read_text())
        context_cfg=json.loads(Path(foundation['context_config']).read_text())
        self.sources={entry['path']:entry['sha256'] for entry in cfg['checkpoints'].values()}
        self.sources[self.generator_cfg['semantics']['teacher']['weights_path']]=self.generator_cfg['semantics']['teacher']['weights_sha256']
        self.sources[str(manifest)]=self.data.manifest_sha256
        self.assert_sources()
        model=StructuralRetriever(parent['temperature'],image_hw=(256,256))
        model.load_state_dict(torch.load(cfg['checkpoints']['structure']['path'],map_location='cpu',weights_only=False)['model'])
        assert len(model.source_pixel_xy)==144
        context=ContextDescriptorHead()
        context.load_state_dict(torch.load(cfg['checkpoints']['context']['path'],map_location='cpu',weights_only=False)['head'])
        legacy=LocalEvidenceRefiner(foundation['refiner'])
        legacy.load_state_dict(torch.load(cfg['checkpoints']['legacy_refiner']['path'],map_location='cpu',weights_only=False)['head'])
        locator=AdaptableSharedLocator(legacy,pipeline,cfg['locator_mode'])
        locator.load_state_dict(torch.load(cfg['checkpoints']['locator128_256']['path'],map_location='cpu',weights_only=False)['locators'][cfg['locator_mode']])
        router=StructuralRegionRouter(**region_cfg['module'])
        router.load_state_dict(torch.load(cfg['checkpoints']['region']['path'],map_location='cpu',weights_only=False)['router'])
        self.wrapper=FrozenFourBranchMatching(model,context,locator,orthogonal_projection(context_cfg['projection_seed']),
            foundation,self.generator_cfg,region_router=router).to(self.device)
        self.wrapper.train()
        initial={**self.frozen(self.wrapper),'new_generator':self.wrapper.generator,'new_sar_adapter':self.wrapper.semantics.sar_adapter}
        assert {name:state_sha(module) for name,module in initial.items()}==self.reference_receipt['state_sha256_before']
        self.frozen_before=self.frozen_hashes(self.wrapper)
        self.batches=[]
        for begin in range(0,len(self.data),cfg['sample_policy']['batch_size']):
            batch=default_collate([self.data[i] for i in range(begin,begin+cfg['sample_policy']['batch_size'])])
            self.batches.append({k:v.to(self.device) if isinstance(v,torch.Tensor) else v for k,v in batch.items()})
        assert len(self.batches)==4
        self.parent=parent;self.candidate_hashes={}
        self.assert_frozen(self.wrapper,hashes=True)
        def teacher_hook(*args):self.count('teacher_forward')
        self.wrapper.semantics.teacher.register_forward_hook(teacher_hook)
        def forbidden(kind):
            def fail(*a,**kw):self.count(kind);raise RuntimeError('Forbidden '+kind)
            return fail
        import sdgm.four_branch_entry as entry
        import sdgm.matching_foundation as old
        # No bound-method replacement on copied locators: a forward-pre-hook
        # and forbidden methods are copied with the wrapper, and never called.
        for name in ['project','refine_stage','finish']:setattr(locator,name,forbidden('refinement'))
        for owner,name in [(entry,'run_matching'),(old,'robust_affine'),(old,'diverse_hypotheses'),(old,'choose_after_refinement')]:
            setattr(owner,name,forbidden('backend_or_selection'))

    def count(self,name):
        key=self.phase+'.'+name;self.calls[key]=self.calls.get(key,0)+1

    def frozen(self,wrapper):
        return dict(structure=wrapper.model,context=wrapper.context,locator128_256=wrapper.refiner,
                    region_generator=wrapper.region_router,teacher=wrapper.semantics.teacher)

    def frozen_hashes(self,wrapper):return {name:state_sha(module) for name,module in self.frozen(wrapper).items()}

    def assert_frozen(self,wrapper,hashes=False):
        for name,module in self.frozen(wrapper).items():
            assert not module.training,name
            assert all(not p.requires_grad and p.grad is None for p in module.parameters()),name
        if hashes:assert self.frozen_hashes(wrapper)==self.frozen_before

    def assert_sources(self):
        for path,expected in self.sources.items():assert sha(path)==expected,path

    def forward(self,index,wrapper,unsupervised=False):
        batch=self.batches[index]
        with torch.no_grad():
            pyramid=frozen_pyramid(wrapper.model,batch['optical'],batch['sar'])
            a,_=frozen_relation_inputs(wrapper.model,wrapper.context,pyramid,wrapper.projection,batch['source_support'],batch['target_support'],'A',batch['id'],{},wrapper.region_router)
            r,_=frozen_relation_inputs(wrapper.model,wrapper.context,pyramid,wrapper.projection,batch['source_support'],batch['target_support'],'R',batch['id'],{},wrapper.region_router)
            choose=torch.tensor([stable_seed(self.cfg['candidate_policy']['choice_seed'],sid,
                dict(namespace='generator_choice',**self.cfg['candidate_policy']['context']))/2**64<self.cfg['candidate_policy']['A_probability'] for sid in batch['id']],device=self.device)
            inputs={key:value for key,value in a.items() if key not in ['sample_ids','sampling_context']}
            for key in ['candidate_xy','candidate_logits','candidate_features','candidate_valid']:
                inputs[key]=torch.where(choose.reshape(len(choose),*([1]*(a[key].ndim-1))),a[key],r[key])
            fingerprint=object_digest({key:inputs[key] for key in ['source_xy','candidate_xy','candidate_logits','source_valid','candidate_valid']})
            if index not in self.candidate_hashes:self.candidate_hashes[index]=fingerprint
            assert self.candidate_hashes[index]==fingerprint
            geometry=supervision_geometry(batch['matrix'],wrapper.model.source_pixel_xy,wrapper.model.target_pixel_xy,
                self.parent['positive_radius_px'],image_hw=(256,256),source_support=batch['source_support'],target_support=batch['target_support'])
            controls=control_grid((256,256),inputs['source_xy'],self.generator_cfg['module']['control_grid'])
            truth=project(batch['matrix'][:,:2][:,None],controls)[:,0]
            control_valid=sample_support(batch['source_support'],controls,(256,256)) & sample_support(batch['target_support'],truth,(256,256))
            supervised=geometry['supervised'].clone()
        fields=wrapper.semantics(batch['optical'],pyramid['sar8'],batch['source_support'],batch['target_support'],
            FeatureGeometry((256,256),(32,32),(8.,8.),(3.5,3.5)))
        result=wrapper.generator(**inputs,semantic_fields=fields)
        trusted=None
        if unsupervised:
            supervised.zero_();control_valid.zero_();trusted=torch.zeros_like(supervised)
        loss,detail=four_branch_loss(result,inputs,batch['matrix'],supervised,controls,control_valid,
            self.generator_cfg['loss'],semantic_fields=fields,trusted_correspondence=trusted)
        assert torch.isfinite(loss)
        meta=dict(batch_index=index,sample_ids=batch['id'],candidate_methods=['A' if v else 'R' for v in choose.tolist()],
            candidate_fingerprint=fingerprint,control_valid=control_valid.sum(-1).tolist())
        return result,inputs,loss,detail,controls,control_valid,meta


def pack(runtime,wrapper,optimizer,progress,counters):
    return copy.deepcopy(dict(model=model_state(wrapper),optimizer=optimizer.state_dict(),rng=rng_state(runtime.device),
        progress=progress.state_dict(),data_schedule=dict(epoch=runtime.data.epoch,next_batch_index=progress.loops%4,
            samples=runtime.samples,candidate_fingerprints=runtime.candidate_hashes,candidate_policy=runtime.cfg['candidate_policy']),
        counters=counters,config=runtime.cfg,generator_config=runtime.generator_cfg,sources=runtime.sources,
        frozen_state_hashes=runtime.frozen_before))


def save_pack(path,value):
    temporary=Path(str(path)+'.tmp');torch.save(value,temporary);temporary.replace(path)


def parameter_changes(wrapper,initial):
    changes={}
    for part,module in [('generator',wrapper.generator),('sar_adapter',wrapper.semantics.sar_adapter)]:
        for name,value in module.named_parameters():
            delta=value.detach().cpu().double()-initial[part][name].detach().cpu().double()
            changes[part+'.'+name]=dict(l2=float(delta.norm()),max_abs=float(delta.abs().max()),numel=value.numel())
    delta=wrapper.generator.queries.detach().cpu().double()-initial['generator']['queries'].detach().cpu().double()
    return dict(parameters=changes,queries_row_delta_l2=delta.norm(dim=-1).tolist())


def monitor(runtime,wrapper,update,initial,output):
    runtime.phase='monitor'+str(update);wrapper.generator.eval();wrapper.semantics.eval()
    records=[]
    for index in range(4):
        wrapper.zero_grad(set_to_none=True)
        result,inputs,loss,detail,controls,valid,meta=runtime.forward(index,wrapper)
        runtime.count('query_gradient_probe')
        gradients=branch_gradient_norms(loss,result,wrapper.generator)
        domain=common_domain_diagnostics(result,inputs,runtime.batches[index]['matrix'],controls,valid,detail)
        logs=four_branch_diagnostics(result,detail,gradients)
        pairwise=branch_agreement(result,controls,valid)
        records.append(dict(**meta,update=update,loss=float(loss.detach()),losses={key:float(detail[key].detach()) for key in COMPONENTS},
            branches=logs['branches'],query_gradients=gradients,common_gt_domain=domain,pairwise_common_domain=pairwise,
            output_sha256=output_sha(result),winner=detail['winner'].tolist(),selection_branch_weights=detail['selection_branch_weights'].tolist()))
    runtime.assert_frozen(wrapper,hashes=True)
    result=dict(update=update,pairs=8,batches=records,parameter_changes=parameter_changes(wrapper,initial),
                thresholds=runtime.generator_cfg['evaluation'],scope='fixed training monitor only; invalid counts as failure; no deployable final selection')
    write_json(output/('monitor_%03d.json'%update),result)
    wrapper.train();wrapper.zero_grad(set_to_none=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/four_branch_smoke100_20261203.json')
    args=parser.parse_args();cfg=json.loads(Path(args.config).read_text());smoke=cfg['smoke']
    if not cfg['training_authorized'] or smoke['target_actual_updates']!=100 or smoke['max_main_loops']!=150:
        raise RuntimeError('Only the explicitly authorized100-update/150-loop bounded smoke is supported')
    output=Path(cfg['output'])
    if output.exists():raise FileExistsError('Fresh smoke directory required; never restart over evidence')
    output.mkdir(parents=True);write_json(output/'locked_config.json',cfg)
    counters=dict(main_optimizer_step_hooks=0,replay_optimizer_step_hooks=0,manual_probe_loops=0,manual_probe_updates=0,
                  replay_loops=0,replay_actual_updates=0,replay_skips=0,restoration_probe_episodes=0,monitor_batches=0)
    progress=SmokeProgress();started=time.perf_counter();runtime=None
    try:
        runtime=Runtime(cfg);wrapper=runtime.wrapper
        torch.cuda.reset_peak_memory_stats(runtime.device)
        initial=copy.deepcopy({part:{name:value.detach().cpu().clone() for name,value in state.items()} for part,state in model_state(wrapper).items()})
        optimizer=optimizer_for(wrapper,smoke['optimizer'])
        assert not optimizer.state
        optimizer.register_step_post_hook(lambda *args:counters.__setitem__('main_optimizer_step_hooks',counters['main_optimizer_step_hooks']+1))
        write_json(output/'start_receipt.json',dict(config=cfg,generator_config=runtime.generator_cfg,sources=runtime.sources,
            samples=runtime.samples,frozen_state_hashes=runtime.frozen_before,initial_model_digest=object_digest(initial),
            actual_optimizer=[{key:value for key,value in group.items() if key!='params'} for group in optimizer.param_groups],
            initial_optimizer_state_empty=True,software=dict(torch=torch.__version__,cuda=torch.version.cuda,python=sys.version),
            execution=cfg['execution'],execution_actual=dict(cpu_threads=torch.get_num_threads(),
                matmul_precision=torch.get_float32_matmul_precision(),matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_tf32=torch.backends.cudnn.allow_tf32,cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),amp=False),
            gpu_name=torch.cuda.get_device_name(runtime.device),gpu_uuid=str(torch.cuda.get_device_properties(runtime.device).uuid),
            prior_initial_state_matches=True))
        save_pack(output/'initial.pt',pack(runtime,wrapper,optimizer,progress,counters))
        monitor(runtime,wrapper,0,initial,output);counters['monitor_batches']+=4
        continuous_reference=None;continuous_rows=[]
        while progress.actual_updates<100 and progress.loops<smoke['max_main_loops']:
            runtime.phase='main';wrapper.train();optimizer.zero_grad(set_to_none=True)
            index=progress.loops%4
            result,inputs,loss,detail,controls,valid,meta=runtime.forward(index,wrapper)
            runtime.count('query_gradient_probe')
            qgrad=branch_gradient_norms(loss,result,wrapper.generator)
            def check_gradients():
                runtime.assert_frozen(wrapper)
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in trainables(wrapper))
                if detail['supervised_queries']:
                    assert wrapper.generator.queries.grad is not None and torch.isfinite(wrapper.generator.queries.grad).all()
            step=audited_step(loss,detail,trainables(wrapper),optimizer,runtime.generator_cfg['loss'],progress,
                smoke['optimizer']['gradient_clip'],check_gradients)
            assert counters['main_optimizer_step_hooks']==progress.actual_updates
            log=four_branch_diagnostics(result,detail,qgrad)
            row=dict(**step,**meta,loss=float(loss.detach()),losses={key:float(detail[key].detach()) for key in COMPONENTS},
                gradient_groups=gradient_groups(wrapper),query_gradients=qgrad,branches=log['branches'],
                winner=detail['winner'].tolist(),all_soft_invalid=detail['all_soft_invalid'].tolist(),
                supervision=dict(queries=detail['supervised_queries'],distillation_samples=detail['distillation_log']['samples'],
                    geometry_assignments=int(detail['branch_assignment'].sum())),output_sha256=output_sha(result),
                optimizer_step_hooks=counters['main_optimizer_step_hooks'])
            append_json(output/'main.jsonl',row)
            if progress.actual_updates in range(smoke['save_at_update']+1,smoke['save_at_update']+smoke['restore_replay_updates']+1) and not step['skipped']:
                continuous_rows.append(dict(batch_index=index,loss=row['loss'],sample_ids=meta['sample_ids'],candidate_fingerprint=meta['candidate_fingerprint']))
            runtime.assert_frozen(wrapper,hashes=progress.actual_updates%smoke['frozen_hash_every_updates']==0)
            if not step['skipped'] and progress.actual_updates%smoke['checkpoint_every_updates']==0:
                save_pack(output/('main_%03d.pt'%progress.actual_updates),pack(runtime,wrapper,optimizer,progress,counters))
            if not step['skipped'] and progress.actual_updates==smoke['save_at_update']:
                runtime.phase='artificial_unsupervised';counters['manual_probe_loops']+=1
                optimizer.zero_grad(set_to_none=True)
                model_before=object_digest(model_state(wrapper));opt_before=object_digest(optimizer.state_dict())
                probe_progress=SmokeProgress()
                pr,pi,pl,pd,pc,pv,pm=runtime.forward(progress.loops%4,wrapper,unsupervised=True)
                assert not has_supervision(pd,runtime.generator_cfg['loss']) and float(pl.detach())==0.
                hooks_before=counters['main_optimizer_step_hooks']
                probe=audited_step(pl,pd,trainables(wrapper),optimizer,runtime.generator_cfg['loss'],probe_progress,smoke['optimizer']['gradient_clip'])
                assert probe['skipped'] and counters['main_optimizer_step_hooks']==hooks_before
                assert model_before==object_digest(model_state(wrapper)) and opt_before==object_digest(optimizer.state_dict())
                write_json(output/'unsupervised_probe.json',dict(probe=probe,main_counts_unchanged=progress.state_dict(),
                    separate_probe_counts=dict(loops=1,actual_updates=0,skips=1),model_digest_before=model_before,
                    model_digest_after=object_digest(model_state(wrapper)),optimizer_digest_before=opt_before,
                    optimizer_digest_after=object_digest(optimizer.state_dict()),optimizer_has_warmed_momentum=bool(optimizer.state),
                    optimizer_step_hook_delta=0,all_losses={key:float(pd[key].detach()) for key in COMPONENTS},
                    interpretation='artificial mask probe only; excluded from natural skip/main-loop accounting'))
                runtime.assert_frozen(wrapper,hashes=True)
                del pr,pi,pl,pd,pc,pv
            if not step['skipped'] and progress.actual_updates==smoke['save_at_update']+smoke['restore_replay_updates']:
                continuous_reference=pack(runtime,wrapper,optimizer,progress,counters)
                save_pack(output/'continuous_after_resume_steps.pt',continuous_reference)
            if progress.actual_updates%10==0 or step['skipped']:
                print(json.dumps(dict(phase='main',**progress.state_dict(),loss=row['loss'],wins=[r['wins'] for r in log['branches']],
                    query_gradient_norm=qgrad['query_gradient_norm']),allow_nan=False),flush=True)
            del result,inputs,loss,detail,controls,valid
        if progress.actual_updates!=100:
            runtime.assert_frozen(wrapper,hashes=True);runtime.assert_sources()
            save_pack(output/'incomplete_main.pt',pack(runtime,wrapper,optimizer,progress,counters))
            write_json(output/'incomplete.json',dict(status='incomplete',progress=progress.state_dict(),counters=counters,reason='fixed loop cap reached'))
            return
        runtime.assert_frozen(wrapper,hashes=True);runtime.assert_sources()
        save_pack(output/'main_100.pt',pack(runtime,wrapper,optimizer,progress,counters))
        monitor(runtime,wrapper,100,initial,output);counters['monitor_batches']+=4
        changes=parameter_changes(wrapper,initial);write_json(output/'parameter_changes.json',changes)
        assert all(value>0 for value in changes['queries_row_delta_l2'])
        assert any(v['l2']>0 for k,v in changes['parameters'].items() if k.startswith('sar_adapter.'))
        # Resume is a separate branch starting from saved50, NOT extra main work.
        runtime.phase='replay';main_rng=rng_state(runtime.device)
        counters['restoration_probe_episodes']+=1
        main_model_digest=object_digest(model_state(wrapper));main_optimizer_digest=object_digest(optimizer.state_dict())
        checkpoint=torch.load(output/'main_050.pt',map_location=runtime.device,weights_only=False)
        assert checkpoint['config']==cfg and checkpoint['sources']==runtime.sources
        assert checkpoint['data_schedule']['samples']==runtime.samples
        assert checkpoint['data_schedule']['candidate_fingerprints']==runtime.candidate_hashes
        replay=copy.deepcopy(wrapper);load_model(replay,checkpoint['model']);replay.train()
        assert all(first.data_ptr()!=second.data_ptr() for first,second in zip(trainables(wrapper),trainables(replay)))
        replay_opt=optimizer_for(replay,smoke['optimizer']);replay_opt.load_state_dict(checkpoint['optimizer'])
        replay_opt.register_step_post_hook(lambda *args:counters.__setitem__('replay_optimizer_step_hooks',counters['replay_optimizer_step_hooks']+1))
        replay_progress=SmokeProgress(**checkpoint['progress']);restore_rng(checkpoint['rng'],runtime.device)
        assert checkpoint['data_schedule']['next_batch_index']==replay_progress.loops%4
        replay_records=[]
        for attempt in range(smoke['restore_replay_updates']):
            replay_opt.zero_grad(set_to_none=True);index=replay_progress.loops%4
            result,inputs,loss,detail,controls,valid,meta=runtime.forward(index,replay)
            row=audited_step(loss,detail,trainables(replay),replay_opt,runtime.generator_cfg['loss'],replay_progress,smoke['optimizer']['gradient_clip'])
            counters['replay_loops']+=1;counters['replay_actual_updates']+=int(not row['skipped']);counters['replay_skips']+=int(row['skipped'])
            row.update(meta);row['loss']=float(loss.detach());append_json(output/'replay.jsonl',row);replay_records.append(row)
            runtime.assert_frozen(replay,hashes=True)
        tolerance=smoke['replay_comparison']
        comparisons=dict(model=compare_states(continuous_reference['model'],model_state(replay),tolerance['atol'],tolerance['rtol']),
            optimizer=compare_states(continuous_reference['optimizer'],replay_opt.state_dict(),tolerance['atol'],tolerance['rtol']))
        assert replay_progress.state_dict()==continuous_reference['progress']
        assert object_digest(rng_state(runtime.device))==object_digest(continuous_reference['rng'])
        for expected,actual in zip(continuous_rows,replay_records):
            for key in ['batch_index','sample_ids','candidate_fingerprint']:assert expected[key]==actual[key]
            np.testing.assert_allclose(expected['loss'],actual['loss'],atol=tolerance['loss_atol'],rtol=tolerance['loss_rtol'])
        write_json(output/'restore_comparison.json',dict(passed=True,comparisons=comparisons,
            checkpoint='main_050.pt',reference='continuous_after_resume_steps.pt',replay_progress=replay_progress.state_dict(),
            replay_updates=counters['replay_actual_updates'],main_updates=progress.actual_updates,
            same_subsequent_batches_candidates=True,rng_state_equal=True,config_and_schedule_restored=True,
            tolerance=tolerance,bitwise_claim=False))
        save_pack(output/'replay_after_resume_steps.pt',pack(runtime,replay,replay_opt,replay_progress,counters))
        restore_rng(main_rng,runtime.device)
        assert main_model_digest==object_digest(model_state(wrapper))
        assert main_optimizer_digest==object_digest(optimizer.state_dict())
        assert progress.actual_updates==counters['main_optimizer_step_hooks']==100
        assert counters['replay_actual_updates']==counters['replay_optimizer_step_hooks']==2
        assert counters['manual_probe_updates']==0 and not runtime.denied
        runtime.assert_frozen(wrapper,hashes=True);runtime.assert_sources()
        assert all('refinement' not in key and 'backend_or_selection' not in key for key in runtime.calls)
        torch.cuda.synchronize(runtime.device)
        save_pack(output/'final_main.pt',pack(runtime,wrapper,optimizer,progress,counters))
        write_json(output/'completion.json',dict(status='complete',main_progress=progress.state_dict(),counters=counters,
            total_real_run_optimizer_updates=progress.actual_updates+counters['replay_actual_updates'],
            frozen_before=runtime.frozen_before,frozen_after=runtime.frozen_hashes(wrapper),frozen_unchanged=True,
            source_files_unchanged=True,calls=runtime.calls,access=dict(opened=sorted(runtime.opened),denied=runtime.denied,validation_or_sealed_reads=0),
            candidate_fingerprints=runtime.candidate_hashes,queries_parameter_delta_l2=changes['queries_row_delta_l2'],
            seconds=time.perf_counter()-started,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(runtime.device),
            full_training_started=False,scope='one fixed100-main-update smoke on8 train pairs; no generalization/performance claim'))
        print(json.dumps(dict(status='complete',main=progress.state_dict(),counters=counters,query_parameter_delta_l2=changes['queries_row_delta_l2'])),flush=True)
    except BaseException as error:
        write_json(output/'failure.json',dict(status='failed',error=repr(error),progress=progress.state_dict(),counters=counters,
            note='Do not reset/restart updates implicitly; inspect saved main checkpoints and count all existing work'))
        raise


if __name__=='__main__':main()
