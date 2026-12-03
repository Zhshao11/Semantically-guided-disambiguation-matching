"""Only zero-update initialization, metadata audit and one synthetic backward."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch

from sdgm.affine_hypothesis_pool import stable_seed
from sdgm.cardinality_control import (generator_from_single_zero,initialization_pack,load_single_zero,
    require_preparation_only,sha256)
from sdgm.cardinality_ablation_loss import cardinality_loss
from sdgm.deferred_contracts import FeatureGeometry
from sdgm.four_branch_formal_data import FullSampler
from sdgm.four_branch_geometry import control_grid
from sdgm.four_branch_semantics import SemanticProvider
from sdgm.four_branch_smoke_audit import object_digest
from scripts.check_four_branch_zero_update import output_sha,state_sha


ROOT=Path('artifacts/cardinality_4x1_20261203')
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def audit_schedule(cfg,zero):
    source=Path('artifacts/cardinality_1x1_20261203/run/schedule.jsonl')
    rows=[json.loads(s) for s in source.read_text().splitlines()]
    train_path=Path('artifacts/os_family_baseline_20261126/native256_train.jsonl')
    val_path=train_path.with_name('native256_val.jsonl')
    assert sha256(train_path)==cfg['data']['train_manifest_sha256']
    assert sha256(val_path)==cfg['data']['development_manifest_sha256']
    train=[json.loads(s) for s in train_path.read_text().splitlines()]
    val=[json.loads(s) for s in val_path.read_text().splitlines()]
    assert len(train)==7912 and len(val)==952
    assert len({r['family_id'] for r in train})==1976 and len({r['family_id'] for r in val})==238
    assert not ({r['family_id'] for r in train}&{r['family_id'] for r in val})
    assert not ({r['sample_id'] for r in train}&{r['sample_id'] for r in val})
    sampler=FullSampler(len(train),cfg['training']['batch_size'],cfg['training']['sampler_seed'])
    assert object_digest(sampler.state_dict())==object_digest(zero['sampler'])
    policy=cfg['candidate_policy'];presentations=0
    for r in rows:
        epoch,ids=sampler.next();assert epoch==r['epoch'] and ids==r['indices']
        sample_ids=[train[i]['sample_id'] for i in ids];assert sample_ids==r['sample_ids']
        methods=['A' if stable_seed(policy['choice_seed'],sid,dict(namespace='generator_choice',**policy['context']))/2**64<policy['A_probability'] else 'R' for sid in sample_ids]
        assert methods==r['candidate_methods'];presentations+=len(ids)
    return dict(historical_rows_verified=len(rows),future_training_performed=False,metadata_presentations_verified=presentations,
        historical_schedule_sha256=sha256(source),train_manifest_sha256=sha256(train_path),development_manifest_sha256=sha256(val_path),
        samples_and_A_R_schedule_exact=True,source_group_isolation=True,images_read=0,
        warning='candidate coordinates depend on frozen feature computation; exact schedule verified, no training images/candidate replay performed')


def main():
    cfg=json.loads(Path('configs/cardinality_4x1_20261203.json').read_text())
    require_preparation_only(cfg)
    ROOT.mkdir(exist_ok=True);(ROOT/'logs').mkdir(exist_ok=True);(ROOT/'tests').mkdir(exist_ok=True)
    if (ROOT/'initial.pt').exists():raise FileExistsError('Preserve prepared zero initialization')
    torch.set_num_threads(1)
    def forbidden(*a,**k):raise RuntimeError('Optimizer construction is forbidden in zero-update preparation')
    torch.optim.Optimizer.__init__=forbidden
    source=Path(cfg['ablation']['zero_initialization_path']);denied=[];opened_images=[]
    def file_guard(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        name=str(args[0])
        if Path(name).suffix.lower() in ['.png','.jpg','.jpeg','.tif','.tiff']:
            opened_images.append(name);raise RuntimeError('Image reads forbidden; synthetic inputs only')
        if 'native256_test' in name or 'UBCv2' in name or 'endpoint_5000.pt' in name or name.endswith('/last.pt'):
            denied.append(name);raise RuntimeError('Trained checkpoints or sealed data forbidden')
    sys.addaudithook(file_guard)
    zero=load_single_zero(source,cfg['ablation']['zero_initialization_sha256'])
    original=json.loads(Path(cfg['ablation']['reference_single_config']).read_text())
    assert zero['config']==original and cfg['training']==original['training'] and cfg['execution']==original['execution']
    assert cfg['candidate_policy']==original['candidate_policy'] and cfg['data']==original['data']
    generator_cfg=json.loads(Path(cfg['generator_config']).read_text())
    old_generator=copy.deepcopy(generator_cfg);old_generator['module']['candidate_count']=1
    old_generator['stage']=zero['generator_config']['stage']
    assert old_generator==zero['generator_config']
    schedule=audit_schedule(cfg,zero);write(ROOT/'schedule_audit.json',schedule)
    # All shared values strictly overwrite scratch construction; restore CPU RNG
    # around construction, independently of the archived future CUDA RNG bytes.
    initial_cpu_rng=torch.random.get_rng_state().clone()
    generator=generator_from_single_zero(generator_cfg,zero)
    with torch.random.fork_rng(devices=[]):provider=SemanticProvider(generator_cfg['semantics'])
    provider.sar_adapter.load_state_dict(zero['model']['sar_adapter'],strict=True)
    assert torch.equal(initial_cpu_rng,torch.random.get_rng_state())
    assert state_sha(provider.teacher)==zero['frozen_state_hashes']['teacher']
    provider.train();generator.train()
    mapping=[]
    for part,module in [('generator',generator),('sar_adapter',provider.sar_adapter)]:
        parameters=dict(module.named_parameters())
        assert set(module.state_dict())==set(zero['model'][part])
        for name,value in module.state_dict().items():
            expected=zero['model'][part][name];assert value.shape==expected.shape and torch.equal(value,expected)
            mapping.append(dict(name=part+'.'+name,kind='parameter' if name in parameters else 'buffer',shape=list(value.shape),
                numel=value.numel(),dtype=str(value.dtype),requires_grad=bool(parameters[name].requires_grad) if name in parameters else False,
                source_sha256=object_digest(expected),target_sha256=object_digest(value),exact=True))
    pack=initialization_pack(zero,cfg,generator_cfg)
    pack['sources'][str(source)]=sha256(source)
    torch.save(pack,ROOT/'initial.pt')
    reload=torch.load(ROOT/'initial.pt',map_location='cpu',weights_only=False)
    assert object_digest(reload)==object_digest(pack)
    write(ROOT/'initialization_mapping.json',dict(source=str(source),source_sha256=sha256(source),
        tensors=mapping,shape_changes=[],new_parameters=[],removed_parameters=[],
        trainable_numel=sum(p.numel() for p in list(generator.parameters())+list(provider.sar_adapter.parameters())),
        trainable_tensors=sum(p.requires_grad for p in list(generator.parameters())+list(provider.sar_adapter.parameters())),
        frozen_buffer_numel=sum(b.numel() for b in generator.buffers()),
        shared_values_exact=True,CPU_construction_rng_unchanged=True,archived_rng_and_sampler_copied_exact=True,
        frozen_state_hashes_reference=zero['frozen_state_hashes'],
        real_teacher_state_sha256=state_sha(provider.teacher),
        other_frozen_modules='reference identities preserved from1x1 zero; not instantiated in this CPU preparation. Synthetic fixtures exercise freeze contracts and mature locator interface. Actual frozen files required by future runtime strict loaders.'))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026120304)
        axis=torch.linspace(40,190,4);yy,xx=torch.meshgrid(axis,axis,indexing='ij');xy=torch.stack([xx,yy],-1).reshape(1,16,2)
        sf=torch.nn.functional.normalize(torch.randn(1,16,128),dim=-1)
        inputs=dict(source_xy=xy,candidate_xy=xy[:,:,None]+torch.tensor([[24.,0.],[0.,24.],[-20.,-12.],[8.,-7.]])[None,None],
            candidate_logits=torch.randn(1,16,4),source_features=sf,candidate_features=torch.randn(1,16,4,128),
            source_valid=torch.ones(1,16,dtype=torch.bool),candidate_valid=torch.ones(1,16,4,dtype=torch.bool),
            source_image_hw=(256,256),target_image_hw=(256,256))
        optical=(torch.rand(1,1,256,256)*2-1).requires_grad_();sar_structure=torch.randn(1,128,32,32,requires_grad=True)
        support=torch.ones(1,1,256,256,dtype=torch.bool)
    geometry=FeatureGeometry((256,256),(32,32),(8.,8.),(3.5,3.5))
    before=object_digest(dict(generator=generator.state_dict(),provider=provider.state_dict()))
    fields=provider(optical,sar_structure,support,support,geometry)
    out=generator(**inputs,semantic_fields=fields);output_before=output_sha(out)
    controls=control_grid((256,256),xy);gt=torch.tensor([[[1.,0.,8.],[0.,1.,-7.]]])
    total,detail=cardinality_loss(out,inputs,gt,inputs['source_valid'],controls,
        torch.ones(controls.shape[:2],dtype=torch.bool),generator_cfg['loss'],semantic_fields=fields)
    total.backward()
    assert torch.isfinite(total) and generator.queries.grad is not None and torch.isfinite(generator.queries.grad).all()
    assert generator.queries.grad.norm()>0 and all(p.grad is None or torch.isfinite(p.grad).all() for p in list(generator.parameters())+list(provider.parameters()))
    assert any(p.grad is not None and p.grad.norm()>0 for p in provider.sar_adapter.parameters())
    assert all(not p.requires_grad and p.grad is None for p in provider.teacher.parameters()) and not provider.teacher.training
    assert optical.grad is None and sar_structure.grad is None
    gradients={prefix+'.'+name:dict(present=p.grad is not None,norm=float(p.grad.norm()) if p.grad is not None else None)
        for prefix,module in [('generator',generator),('sar_adapter',provider.sar_adapter)] for name,p in module.named_parameters()}
    assert before==object_digest(dict(generator=generator.state_dict(),provider=provider.state_dict()))
    generator.zero_grad(set_to_none=True);provider.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in list(generator.parameters())+list(provider.parameters()))
    new_generator=generator_from_single_zero(generator_cfg,reload)
    provider.sar_adapter.load_state_dict(reload['model']['sar_adapter'],strict=True)
    with torch.no_grad():
        new_fields=provider(optical,sar_structure,support,support,geometry)
        reproduced=new_generator(**inputs,semantic_fields=new_fields)
    assert output_sha(reproduced)==output_before
    torch.save(dict(inputs=inputs,optical=optical.detach(),sar_structure=sar_structure.detach(),support=support,
                    expected_output_sha256=output_before,gt_for_loss_only=gt),ROOT/'synthetic_fixed_input.pt')
    write(ROOT/'real_teacher_zero_update_check.json',dict(passed=True,synthetic_pairs=1,real_teacher_used=True,
        teacher_state_exactly_matches_single_zero=True,teacher_eval=True,teacher_has_no_grad=True,
        original_input_gradients_absent=True,parameters_and_buffers_unchanged=True,all_gradients_cleared=True,
        query_gradient=gradients['generator.queries'],gradient_details=gradients,loss=float(total.detach()),
        single_hypothesis_output_shape=list(out['affine_hard'].shape),candidate_probability_shape=list(out['final_prob'].shape),
        reload_fixed_output_bitwise_equal=True,output_sha256=output_before,
        initial_checkpoint_sha256=sha256(ROOT/'initial.pt'),initialization_only=True,optimizer_objects=0,optimizer_updates=0,
        real_teacher_forwards=2,full_development_pairs_evaluated=0,images_read=opened_images,sealed_or_trained_checkpoint_reads=denied))
    print(json.dumps(dict(prepared=True,optimizer_updates=0,trainable_parameters=sum(p.numel() for p in list(generator.parameters())+list(provider.sar_adapter.parameters())),initial_sha256=sha256(ROOT/'initial.pt'))),flush=True)


if __name__=='__main__':main()
