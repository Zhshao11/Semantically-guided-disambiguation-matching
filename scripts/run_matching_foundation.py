"""Development-only shared local training and complete A/B registration regression."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader,default_collate

from sdgm.coarse import StructuralRetriever,apply_affine,sample_support
from sdgm.context_descriptors import ContextDescriptorHead,orthogonal_projection
from sdgm.continuation_diagnostics import FrozenDiagnosticView,state_digest
from sdgm.geometry import homogeneous,transform_points
from sdgm.io import save_json,save_jsonl,save_csv
from sdgm.local_refinement import frozen_pyramid,LocalEvidenceRefiner,shared_refinement_loss
from sdgm.matching_foundation import generate_candidates,run_matching
from sdgm.multicandidate_geometry import probe_points
from sdgm.os_family_data import OSFamilyDataset,verify_freeze
from sdgm.raw_lineage import sha256_file
from sdgm.semantic_evaluation import frozen_views
from scripts.train_structure_smoke import prepare,geometry_for


def runtime(cfg):
    base=json.loads(Path(cfg['context_config']).read_text());semantic=json.loads(Path(base['semantic_config']).read_text());parent=json.loads(Path(semantic['parent_config']).read_text())
    assert sha256_file(base['structural_checkpoint'])==base['structural_checkpoint_sha256']
    assert sha256_file(cfg['structure_context_checkpoint'])==cfg['structure_context_sha256']
    verify_freeze(semantic['family_root'])
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    device=torch.device(f"cuda:{cfg['cuda_device']}");torch.cuda.set_device(device)
    model=StructuralRetriever(parent['temperature'],image_hw=(256,256)).to(device)
    model.load_state_dict(torch.load(base['structural_checkpoint'],map_location='cpu',weights_only=False)['model']);model.requires_grad_(False).eval()
    context=ContextDescriptorHead().to(device)
    saved=torch.load(cfg['structure_context_checkpoint'],map_location='cpu',weights_only=False);assert saved['step']==5000 and saved['seed']==2026112706
    context.load_state_dict(saved['head']);context.requires_grad_(False).eval()
    # Keep original descriptor inference flags for candidate bit-reproduction.
    # This head stays in no_grad during every candidate generation call.
    for p in context.parameters():p.requires_grad_(True)
    projection=orthogonal_projection(base['projection_seed']).to(device)
    train=OSFamilyDataset(semantic['family_root'],'train',parent,training=True)
    return base,semantic,parent,device,model,context,projection,train


def frozen_digest(model,context):return dict(structure=state_digest(model.state_dict()),context=state_digest(context.state_dict()))


@torch.no_grad()
def training_inputs(model,context,projection,batch,parent):
    pyramid=frozen_pyramid(model,batch['optical'],batch['sar'])
    pools=[generate_candidates(model,context,pyramid,projection,batch['source_support'],batch['target_support'],m) for m in ['A','B']]
    geometry=geometry_for(model,batch,parent)
    return pyramid,torch.cat([p['pixel_xy'] for p in pools],2),torch.cat([p['valid'] for p in pools],2),geometry


def branch_result(result,index):
    sl=slice(index*4,(index+1)*4)
    return {k:({n:v[:,:,sl] for n,v in value.items()} if isinstance(value,dict) else value[:,:,sl]) for k,value in result.items()}


def batch_loss(head,pyramid,centers,valid,geometry,source,source_support,target_support,config):
    result=head(head.project(pyramid),source,centers,valid,source_support,target_support)
    losses=[];details={}
    for index,method in enumerate(['A','B']):
        loss,detail=shared_refinement_loss(branch_result(result,index),geometry['gt_pixel_xy'],geometry['supervised'],centers[:,:,index*4:(index+1)*4],valid[:,:,index*4:(index+1)*4],config)
        losses.append(loss);details[method]=detail
    return sum(losses)/2,details


def make_optimizer(head,cfg):
    t=cfg['training'];return torch.optim.AdamW(head.parameters(),lr=t['learning_rate'],weight_decay=t['weight_decay'],betas=tuple(t['betas']))


def gradient_check(head):
    result={}
    for name,module in [('optical',head.optical),('sar',head.sar),('residual',head.residual),('quality',head.quality)]:
        grads=[p.grad for p in module.parameters()]
        if any(g is None or not torch.isfinite(g).all() for g in grads):raise FloatingPointError('Invalid local-head gradients '+name)
        norm=float(torch.sqrt(sum(g.double().square().sum() for g in grads)))
        if norm<=0:raise RuntimeError('Zero gradient '+name)
        result[name]=norm
    return result


def smoke(cfg):
    root=Path(cfg['output'])
    if root.exists():raise FileExistsError('New output required')
    base,semantic,parent,device,model,context,projection,train=runtime(cfg)
    root.mkdir(parents=True);save_json(root/'locked_protocol.json',cfg)
    before=frozen_digest(model,context)
    groups={}
    for i,r in enumerate(train.records):groups.setdefault(r['family_id'],[]).append(i)
    rng=np.random.default_rng(cfg['training']['seed']);indices=sorted(int(rng.choice(groups[f])) for f in rng.choice(sorted(groups),32,replace=False))
    train.set_epoch(1);plans=[train.transform_record(i) for i in indices]
    view=FrozenDiagnosticView(train,indices,plans)
    save_jsonl(root/'smoke_train_samples.jsonl',view.records);save_jsonl(root/'smoke_transforms.jsonl',plans)
    cache=[]
    for batch in DataLoader(view,batch_size=4,shuffle=False):
        batch=prepare(batch,device);p,c,v,g=training_inputs(model,context,projection,batch,parent)
        cache.append((p,c,v,g,model.source_pixel_xy[None].expand(len(c),-1,-1),batch['source_support'],batch['target_support']))
    torch.manual_seed(cfg['training']['seed']+10);head=LocalEvidenceRefiner(cfg['refiner']).to(device);optimizer=make_optimizer(head,cfg)
    def assess():
        head.eval();losses=[];dist={'A':[],'B':[]}
        with torch.no_grad():
            for p,c,v,g,src,ss,ts in cache:
                loss,detail=batch_loss(head,p,c,v,g,src,ss,ts,cfg['training']);losses.append(float(loss))
                for m in dist:
                    if detail[m]['local_error_mean'] is not None:dist[m].append(detail[m]['local_error_mean'])
        return dict(loss=float(np.mean(losses)),capture_error={m:float(np.mean(a)) for m,a in dist.items()})
    first=assess();rows=[];generator=np.random.default_rng(cfg['training']['sampler_seed'])
    for step in range(1,cfg['training']['smoke_steps']+1):
        head.train();optimizer.zero_grad(set_to_none=True)
        loss,details=batch_loss(head,*cache[int(generator.integers(len(cache)))],cfg['training'])
        loss.backward();grads=gradient_check(head) if step in [1,cfg['training']['smoke_steps']] else None
        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),cfg['training']['gradient_clip'],error_if_nonfinite=True);optimizer.step()
        rows.append(dict(step=step,loss=float(loss.detach()),gradient_norm=float(norm),details=details,gradient_components=grads))
    last=assess();assert frozen_digest(model,context)==before
    save_jsonl(root/'smoke_training.jsonl',rows)
    save_json(root/'smoke_response.json',dict(passed=last['loss']<first['loss'],before=first,after=last,
        finite_gradients=True,frozen_unchanged=True,shared_equal_A_B_training=True,formal_will_reset=True,validation_used=False))
    print(json.dumps(dict(stage='smoke',before=first,after=last)),flush=True)


def train_shared(cfg):
    root=Path(cfg['output']);assert json.loads((root/'locked_protocol.json').read_text())==cfg
    assert json.loads((root/'smoke_response.json').read_text())['passed']
    out=root/'training'
    if out.exists():raise FileExistsError('Never overwrite shared training')
    base,semantic,parent,device,model,context,projection,train=runtime(cfg);out.mkdir()
    torch.manual_seed(cfg['training']['seed']);head=LocalEvidenceRefiner(cfg['refiner']).to(device);optimizer=make_optimizer(head,cfg)
    start_digest=state_digest(head.state_dict());before=frozen_digest(model,context)
    files={p:sha256_file(p) for p in [base['structural_checkpoint'],cfg['structure_context_checkpoint'],
        'sdgm/coarse.py','sdgm/context_descriptors.py','sdgm/semantic_supplement.py',str(Path(semantic['family_root'])/'freeze_receipt.json')]}
    save_json(out/'frozen_sources_before.json',files)
    generator=torch.Generator().manual_seed(cfg['training']['sampler_seed'])
    query_generator=torch.Generator().manual_seed(cfg['training']['sampler_seed']+1)
    loader=DataLoader(list(range(len(train))),batch_size=cfg['training']['batch_size'],shuffle=True,generator=generator)
    iterator=None;epoch=0;schedule=hashlib.sha256();start=time.perf_counter();torch.cuda.reset_peak_memory_stats(device)
    logs=(out/'training.jsonl').open('w');plans=(out/'shared_schedule.jsonl').open('w');gradients=[]
    for step in range(1,cfg['training']['steps']+1):
        if iterator is None:epoch+=1;train.set_epoch(epoch);iterator=iter(loader)
        try:index=next(iterator).tolist()
        except StopIteration:epoch+=1;train.set_epoch(epoch);iterator=iter(loader);index=next(iterator).tolist()
        batch=prepare(default_collate([train[i] for i in index]),device)
        pyramid,centers,valid,g=training_inputs(model,context,projection,batch,parent)
        q=torch.randperm(144,generator=query_generator)[:cfg['training']['queries_per_pair']].to(device)
        src=model.source_pixel_xy[q][None].expand(len(index),-1,-1)
        geometry={k:v[:,q] for k,v in g.items() if k in ['gt_pixel_xy','supervised']}
        head.train();optimizer.zero_grad(set_to_none=True)
        loss,detail=batch_loss(head,pyramid,centers[:,q],valid[:,q],geometry,src,batch['source_support'],batch['target_support'],cfg['training'])
        loss.backward()
        if step in [1,1000,cfg['training']['steps']]:gradients.append(dict(step=step,**gradient_check(head)))
        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),cfg['training']['gradient_clip'],error_if_nonfinite=True);optimizer.step()
        assert all(p.grad is None for p in model.parameters()) and all(p.grad is None for p in context.parameters())
        record=dict(step=step,epoch=epoch,indices=index,sample_ids=batch['id'],source_indices=q.cpu().tolist(),transform_seeds=[train.transform_record(i)['transform_seed'] for i in index])
        line=json.dumps(record);plans.write(line+'\n');schedule.update(line.encode())
        row=dict(step=step,loss=float(loss.detach()),gradient_norm=float(norm),details=detail);logs.write(json.dumps(row)+'\n')
        if step%100==0:logs.flush();plans.flush();save_json(out/'progress.json',row);print(json.dumps(dict(stage='train_shared',**row)),flush=True)
    logs.close();plans.close();assert frozen_digest(model,context)==before
    assert files=={p:sha256_file(p) for p in files};save_json(out/'frozen_sources_after.json',files)
    checkpoint=out/'shared_refiner.pt'
    torch.save(dict(head=head.state_dict(),optimizer=optimizer.state_dict(),steps=cfg['training']['steps'],initial_digest=start_digest,config=cfg),checkpoint)
    save_json(out/'gradient_checks.json',gradients)
    save_json(out/'completion.json',dict(completed=True,steps=cfg['training']['steps'],fresh_model_and_optimizer=True,
        one_shared_A_B_head=True,initial_digest=start_digest,schedule_digest=schedule.hexdigest(),frozen_before_after=before,
        checkpoint_sha256=sha256_file(checkpoint),wall_seconds=time.perf_counter()-start,peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
        OS_test_evaluated=False,UBC_evaluated=False))


def evaluate(cfg,limit=None):
    root=Path(cfg['output']);assert json.loads((root/'locked_protocol.json').read_text())==cfg
    name='evaluation' if limit is None else 'pilot'
    out=root/name
    if out.exists():raise FileExistsError('Evaluation version already exists')
    base,semantic,parent,device,model,context,projection,train=runtime(cfg)
    val=OSFamilyDataset(semantic['family_root'],'val',parent);monitor,view=frozen_views(semantic,train,val)
    if limit is not None:view.indices=view.indices[:limit];view.plans=view.plans[:limit];view.records=view.records[:limit]
    saved=torch.load(root/'training/shared_refiner.pt',map_location='cpu',weights_only=False)
    assert saved['config']==cfg
    refiner=LocalEvidenceRefiner(cfg['refiner']).to(device);refiner.load_state_dict(saved['head']);refiner.eval()
    before=frozen_digest(model,context);refiner_before=state_digest(refiner.state_dict());out.mkdir()
    rows=[];queries=[];matrices=[];timings=[];grid=probe_points(n=17)
    loader=DataLoader(view,batch_size=1,shuffle=False)
    # Real A/B warmup excluded from timed metric, no backward or parameter updates.
    warm=prepare(next(iter(loader)),device)
    for method in ['A','B']:run_matching(model,context,refiner,projection,warm['optical'],warm['sar'],warm['source_support'],warm['target_support'],method,cfg)
    for pair,batch in enumerate(loader):
        batch=prepare(batch,device);gt=batch['matrix'][0].cpu().numpy();g=geometry_for(model,batch,parent)
        true=g['gt_pixel_xy'][0].cpu().numpy();keep=g['supervised'][0].cpu().numpy()
        gt_grid=transform_points(gt,grid)
        probe_valid=sample_support(batch['target_support'],torch.tensor(gt_grid,device=device,dtype=torch.float32),(256,256))[0].cpu().numpy()
        actual={}
        for method in (['A','B'] if pair%2==0 else ['B','A']):
            result=run_matching(model,context,refiner,projection,batch['optical'],batch['sar'],batch['source_support'],batch['target_support'],method,cfg)
            actual[method]=result;final=result['final']
            error=np.linalg.norm(result['candidates']-true[:,None],axis=-1);error=np.where(result['candidate_valid'],error,np.inf)
            fine_error=np.linalg.norm(result['refined']-true[:,None],axis=-1);fine_error=np.where(result['refined_valid'],fine_error,np.inf)
            selected_error=np.linalg.norm(result['selected_xy']-true,axis=-1)
            accepted=result['selected_valid'];slot=result['selected_slots'].clip(0)
            before_error=error[np.arange(144),slot]
            if final['valid']:
                distance=np.linalg.norm(transform_points(final['matrix'],grid)-gt_grid,axis=-1)[probe_valid]
                rmse=float(np.sqrt((distance**2).mean())) if len(distance) else None
            else:distance=np.array([]);rmse=None
            row=dict(sample_id=batch['id'][0],family_id=batch['family_id'][0],method=method,operational_valid=bool(final['valid']),reason=final['reason'],
                registration_rmse_px=rmse,registration_median_px=float(np.median(distance)) if len(distance) else None,
                registration_p95_px=float(np.percentile(distance,95)) if len(distance) else None,
                probe_count=int(probe_valid.sum()),query_count=int(keep.sum()),coarse_hits=int((error.min(-1)[keep]<=8).sum()),
                refined_oracle_hits3=int((fine_error.min(-1)[keep]<=3).sum()),selected_supported=int((accepted&keep).sum()),
                selected_unsupported=int((accepted&~keep).sum()),selected_correct3=int((accepted&keep&(selected_error<=3)).sum()),
                chosen_coarse_correct8=int((accepted&keep&(before_error<=8)).sum()),selected_total=int(accepted.sum()),
                selected_before_median=float(np.median(before_error[accepted&keep])) if (accepted&keep).any() else None,
                selected_after_median=float(np.median(selected_error[accepted&keep])) if (accepted&keep).any() else None,
                inliers=final.get('inlier_count',0),retained_hypotheses=result['retained_hypotheses'],refined_candidates=result['refined_candidates'],
                selection_reason=result['selection_reason'],
                total_seconds=result['timings']['total'])
            for threshold in cfg['development']['success_thresholds_px']:row['success_'+str(threshold)]=rmse is not None and rmse<=threshold
            rows.append(row);timings.append(dict(sample_id=batch['id'][0],method=method,**result['timings']))
            matrices.append(dict(sample_id=batch['id'][0],method=method,GT_optical_to_sar=gt.tolist(),**final))
            queries.append(dict(sample_id=batch['id'][0],method=method,supervised=keep,gt=true,candidates=result['candidates'],
                candidate_valid=result['candidate_valid'],refined=result['refined'],refined_valid=result['refined_valid'],
                probability=result['local_probability'],selected_slots=result['selected_slots'],selected_xy=result['selected_xy'],selected_valid=accepted))
            if pair<4:render_pair(out,batch,result,method,gt,pair)
        if pair%50==0:
            save_json(out/'progress.json',dict(pairs_completed=pair+1,total_pairs=len(view)))
            print(json.dumps(dict(stage='evaluate',pair=pair+1,total=len(view),A_rmse=rows[-2]['registration_rmse_px'],B_rmse=rows[-1]['registration_rmse_px'])),flush=True)
    save_csv(out/'per_pair.csv',rows);save_csv(out/'timings.csv',timings);save_jsonl(out/'transforms.jsonl',matrices)
    keys=[k for k in queries[0] if k not in ['sample_id','method']]
    np.savez_compressed(out/'queries.npz',sample_id=np.array([r['sample_id'] for r in queries]),method=np.array([r['method'] for r in queries]),**{k:np.stack([r[k] for r in queries]) for k in keys})
    assert frozen_digest(model,context)==before and state_digest(refiner.state_dict())==refiner_before
    save_json(out/'completion.json',dict(completed=True,pairs=len(view),methods=['A','B'],same_shared_refiner_sha256=sha256_file(root/'training/shared_refiner.pt'),
        shared_weights_windows_iterations_and_rejection=True,parameters_unchanged_during_evaluation=True,
        affine_development_regression_only=True,formal_paper_protocol_confirmed=False,OS_test_evaluated=False,UBC_evaluated=False))


def render_pair(out,batch,result,method,gt,index):
    optical=np.clip((batch['optical'][0,0].cpu().numpy()+1)*127.5,0,255).astype('uint8')
    sar=np.clip((batch['sar'][0,0].cpu().numpy()+1)*127.5,0,255).astype('uint8')
    folder=out/'previews';folder.mkdir(exist_ok=True)
    if result['final']['valid']:
        registered=np.clip((result['registered_sar']+1)*127.5,0,255).astype('uint8')
        cv2.imwrite(str(folder/f'pair{index:03d}_{method}_sar_in_optical.png'),registered)
        cv2.imwrite(str(folder/f'pair{index:03d}_{method}_registered_valid.png'),result['registered_valid'].astype('uint8')*255)
    else:registered=np.zeros_like(optical)
    canvas=np.concatenate([optical,sar,registered],axis=1)
    cv2.imwrite(str(folder/f'pair{index:03d}_{method}_optical_inputSAR_registeredSAR.png'),canvas)
    canvas=cv2.cvtColor(np.concatenate([optical,sar],axis=1),cv2.COLOR_GRAY2BGR)
    axis=np.rint(np.linspace(0,31,12)).astype(int)*8+3.5
    y,x=np.meshgrid(axis,axis,indexing='ij');source=np.stack([x,y],-1).reshape(-1,2)
    for i,(src,accepted) in enumerate(zip(source,result['selected_valid'])):
        first=tuple(np.rint(src).astype(int))
        cv2.circle(canvas,first,2,(0,180,0) if accepted else (0,0,220),-1)
        if accepted and i%3==0:
            target=np.rint(result['selected_xy'][i]).astype(int);target[0]+=256
            cv2.line(canvas,first,tuple(target),(0,180,0),1)
    cv2.imwrite(str(folder/f'pair{index:03d}_{method}_selected_green_rejected_red.png'),canvas)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/matching_foundation.json');p.add_argument('--phase',choices=['smoke','train','evaluate','pilot'],required=True)
    args=p.parse_args();cfg=json.loads(Path(args.config).read_text())
    if args.phase=='smoke':smoke(cfg)
    elif args.phase=='train':train_shared(cfg)
    else:evaluate(cfg,limit=32 if args.phase=='pilot' else None)


if __name__=='__main__':main()
