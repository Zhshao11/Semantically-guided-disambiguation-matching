"""Shared A/R module2 training ENTRY ONLY; default config blocks all updates.

Import and --phase plan do not load data, initialize an optimizer, or write
weights. An explicit reviewed config authorization AND --phase train are both
required for a later training session. No implicit experiment dispatch.
"""
import argparse
import copy
import json
from pathlib import Path


def load_config(path, ablation=None):
    cfg=json.loads(Path(path).read_text())
    if ablation:
        override=cfg['ablation_overrides'][ablation]
        for key,value in override.items():
            if isinstance(value,dict):cfg[key].update(value)
            else:cfg[key]=value
    return cfg


def training_guard(cfg):
    if cfg.get('training_authorized') is not True:
        raise RuntimeError('Training disabled: implementation/code-review phase; zero optimizer updates authorized')
    if cfg.get('mode','learned')!='learned':
        raise ValueError('The nonlearning baseline has no training optimizer')


def train(cfg,resume=False):
    training_guard(cfg)  # MUST precede runtime/data/optimizer/checkpoint creation.
    import hashlib
    import time
    import numpy as np
    import torch
    from torch.utils.data import default_collate
    from sdgm.affine_hypothesis_pool import anchors,stable_seed
    from sdgm.candidate_relation_disambiguation import CandidateRelationDisambiguation
    from sdgm.candidate_relation_loss import relation_loss
    from sdgm.coarse import sample_support,apply_affine
    from sdgm.io import save_json
    from sdgm.local_refinement import frozen_pyramid
    from sdgm.raw_lineage import sha256_file
    from sdgm.relation_foundation import frozen_relation_inputs
    from sdgm.structure_region_routing import StructuralRegionRouter
    from scripts.run_region_training import setup,PairedSampler,digests,assert_frozen,seed_all,rng_state,restore_rng
    from scripts.train_structure_smoke import prepare,geometry_for
    t=cfg['training_entry'];root=Path(t['output'])
    if root.exists() and not resume:raise FileExistsError('New output required')
    foundation,region,semantic,parent,device,model,context,projection,refiner,data,frozen,sources=setup(cfg)
    assert sha256_file(cfg['region_checkpoint'])==cfg['region_checkpoint_sha256']
    router=StructuralRegionRouter(**region['module']).to(device)
    saved=torch.load(cfg['region_checkpoint'],map_location='cpu',weights_only=False)
    assert saved['step']==5000
    router.load_state_dict(saved['router']);router.eval()
    frozen['region_router']=router;sources[cfg['region_checkpoint']]=cfg['region_checkpoint_sha256']
    before=digests(frozen);seed_all(t['seed'])
    module=CandidateRelationDisambiguation(cfg).to(device)
    opt=torch.optim.AdamW(module.parameters(),lr=t['learning_rate'],weight_decay=t['weight_decay'],betas=tuple(t['betas']))
    sampler=PairedSampler(len(data),t['batch_size'],t['sampler_seed']);step0=0
    root.mkdir(parents=True,exist_ok=True)
    if resume:
        saved=torch.load(root/'last.pt',map_location='cpu',weights_only=False)
        assert saved['config']==cfg
        module.load_state_dict(saved['module']);opt.load_state_dict(saved['optimizer']);sampler.load_state_dict(saved['sampler']);restore_rng(saved['rng']);step0=saved['step']
        for name in ['training.jsonl','schedule.jsonl']:
            p=root/name;lines=[l for l in p.read_text().splitlines() if json.loads(l)['step']<=step0];p.write_text('\n'.join(lines)+'\n')
    else:save_json(root/'locked_protocol.json',cfg)
    control=torch.tensor(anchors(model.image_hw,cfg['loss']['control_grid']),dtype=torch.float32,device=device)
    with (root/'training.jsonl').open('a') as log,(root/'schedule.jsonl').open('a') as schedule:
        for step in range(step0+1,t['steps']+1):
            epoch,ids=sampler.next();data.set_epoch(epoch)
            batch=prepare(default_collate([data[i] for i in ids]),device)
            ctx=dict(phase='train',epoch=epoch,update=step)
            with torch.no_grad():
                pyramid=frozen_pyramid(model,batch['optical'],batch['sar'])
                a,_=frozen_relation_inputs(model,context,pyramid,projection,batch['source_support'],batch['target_support'],'A',batch['id'],ctx)
                r,_=frozen_relation_inputs(model,context,pyramid,projection,batch['source_support'],batch['target_support'],'R',batch['id'],ctx,router)
                choose=torch.tensor([stable_seed(t['seed'],sid,dict(namespace='generator_choice',**ctx))/2**64<t['candidate_A_probability'] for sid in batch['id']],device=device)
                inputs=dict(a)
                for key in ['candidate_xy','candidate_logits','candidate_features','candidate_valid']:
                    gate=choose.reshape(len(ids),*([1]*(a[key].ndim-1)))
                    inputs[key]=torch.where(gate,a[key],r[key])
                geometry=geometry_for(model,batch,parent)
                controls=control[None].expand(len(ids),-1,-1)
                truth=apply_affine(batch['matrix'],control)
                control_valid=sample_support(batch['source_support'],controls,model.image_hw)&sample_support(batch['target_support'],truth,model.image_hw)
            module.train();opt.zero_grad(set_to_none=True)
            output=module(**inputs)
            loss,detail=relation_loss(output,inputs,batch['matrix'],geometry['supervised'],controls,control_valid,cfg['loss'])
            if not detail['skip_update']:
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in module.parameters()):raise FloatingPointError('Nonfinite module2 gradient')
                torch.nn.utils.clip_grad_norm_(module.parameters(),t['gradient_clip'],error_if_nonfinite=True)
                opt.step()
            log.write(json.dumps(dict(step=step,loss=float(loss.detach()),skip_update=detail['skip_update'],supervised_queries=detail['supervised_queries']))+'\n')
            schedule.write(json.dumps(dict(step=step,epoch=epoch,sample_ids=batch['id'],sampling_context=ctx,generator=['A' if v else 'R' for v in choose.tolist()],transform_seeds=[data.transform_record(i)['transform_seed'] for i in ids]))+'\n')
            if step%100==0 or step==t['steps']:
                log.flush();schedule.flush();assert_frozen(frozen,before,sources)
                torch.save(dict(module=module.state_dict(),optimizer=opt.state_dict(),step=step,sampler=sampler.state_dict(),rng=rng_state(),sampling_context=ctx,config=cfg),root/'last.tmp.pt')
                (root/'last.tmp.pt').replace(root/'last.pt')
    assert_frozen(frozen,before,sources)
    save_json(root/'completion.json',dict(completed=True,shared_module_A_R=True,step=t['steps'],frozen_before=before,frozen_after=digests(frozen),OS_test_evaluated=False,UBC_evaluated=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/candidate_relation_disambiguation.json');p.add_argument('--phase',choices=['plan','train'],default='plan');p.add_argument('--ablation',choices=['no_neighbor_graph','no_geometry_conditioning','nonlearning_multi_affine']);p.add_argument('--resume',action='store_true');a=p.parse_args()
    cfg=load_config(a.config,a.ablation)
    if a.phase=='train':train(cfg,a.resume)
    else:print(json.dumps(dict(stage=cfg['stage'],training_authorized=cfg['training_authorized'],comparisons=cfg['prepared_comparisons'],ablation=a.ablation,optimizer_created=False,optimizer_updates=0,weights_written=False),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
