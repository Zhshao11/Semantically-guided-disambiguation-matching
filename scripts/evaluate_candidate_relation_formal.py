"""Six complete pinned pipelines, fixed5000 endpoint and validation view only."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from sdgm.affine_hypothesis_pool import anchors
from sdgm.candidate_relation_disambiguation import CandidateRelationDisambiguation
from sdgm.candidate_relation_loss import relation_loss
from sdgm.coarse import sample_support,apply_affine
from sdgm.continuation_diagnostics import state_digest
from sdgm.geometry import transform_points
from sdgm.io import save_json,save_jsonl,save_csv
from sdgm.local_refinement import LocalEvidenceRefiner
from sdgm.os_family_data import OSFamilyDataset
from sdgm.raw_lineage import sha256_file
from sdgm.relation_foundation import run_relation_matching
from sdgm.semantic_evaluation import frozen_views
from sdgm.structure_region_routing import StructuralRegionRouter
from scripts.run_matching_foundation import runtime,render_pair
from scripts.train_structure_smoke import prepare,geometry_for

PIN='abdd3631777b4c7cfb2a6777925f91a0504d575d'
METHODS=['A_original','R_original','A_module2','R_module2','A_nonlearning','R_nonlearning']


def evaluate(path,extension_root):
    assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()==PIN
    cfg=json.loads(Path(path).read_text());root=Path(cfg['training_entry']['output']).parent;out=root/'evaluation'
    assert json.loads((root/'training/endpoint_receipt.json').read_text())['optimizer_updates']==5000
    if out.exists():raise FileExistsError('Endpoint evaluation evidence already exists')
    f=json.loads(Path(cfg['foundation_config']).read_text())
    base,semantic,parent,device,model,context,projection,train=runtime(f)
    val=OSFamilyDataset(semantic['family_root'],'val',parent);_,view=frozen_views(semantic,train,val)
    assert len(view)==952
    refiner_path=Path(f['output'])/'training/shared_refiner.pt';assert sha256_file(refiner_path)==cfg['shared_refiner_sha256']
    refiner=LocalEvidenceRefiner(f['refiner']).to(device)
    refiner.load_state_dict(torch.load(refiner_path,map_location='cpu',weights_only=False)['head']);refiner.eval()
    region_cfg=json.loads(Path(cfg['region_config']).read_text())
    assert sha256_file(cfg['region_checkpoint'])==cfg['region_checkpoint_sha256']
    router=StructuralRegionRouter(**region_cfg['module']).to(device)
    router.load_state_dict(torch.load(cfg['region_checkpoint'],map_location='cpu',weights_only=False)['router']);router.eval()
    checkpoint=root/'training/last.pt';saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert saved['optimizer_updates']==5000 and saved['config']==cfg
    module=CandidateRelationDisambiguation(cfg).to(device);module.load_state_dict(saved['module']);module.eval()
    modules=dict(structure=model,context=context,refiner=refiner,router=router,module2=module)
    before={k:state_digest(m.state_dict()) for k,m in modules.items()}
    sources={str(p):sha256_file(p) for p in [checkpoint,refiner_path,Path(cfg['region_checkpoint']),Path(base['structural_checkpoint'])]}
    spec=importlib.util.spec_from_file_location('quality_observer',Path(extension_root)/'sdgm/relation_quality_diagnostics.py')
    quality=importlib.util.module_from_spec(spec);spec.loader.exec_module(quality)
    out.mkdir();save_json(out/'locked_evaluation_config.json',cfg['formal_evaluation'])
    loader=DataLoader(view,batch_size=1,shuffle=False)
    def call(batch,method):
        generator=method.split('_')[0];kind=method.split('_')[1]
        return run_relation_matching(model,context,refiner,projection,batch['optical'],batch['sar'],batch['source_support'],batch['target_support'],generator,f,
            module2=module,enabled=kind!='original',region_router=router if generator=='R' else None,
            sample_ids=batch['id'],sampling_context=cfg['formal_evaluation']['sampling_context'],mode='nonlearning' if kind=='nonlearning' else 'learned',relation_config=cfg)
    warm=prepare(next(iter(loader)),device)
    with torch.no_grad():
        for method in METHODS:call(warm,method)
    rows=[];timings=[];transforms=[];queries=[];quality_rows=[];pools=[]
    probes=anchors((256,256),(17,17));control=torch.tensor(probes,device=device,dtype=torch.float32)[None]
    start=time.perf_counter()
    for pair,batch in enumerate(loader):
        batch=prepare(batch,device);gt=batch['matrix'][0].cpu().numpy();geometry=geometry_for(model,batch,parent)
        true=geometry['gt_pixel_xy'][0].cpu().numpy();keep=geometry['supervised'][0].cpu().numpy()
        gt_probes=transform_points(gt,probes)
        probe_valid=sample_support(batch['target_support'],torch.tensor(gt_probes,device=device,dtype=torch.float32),(256,256))[0].cpu().numpy()
        source_valid=sample_support(batch['source_support'],model.source_pixel_xy,(256,256))
        control_valid=sample_support(batch['source_support'],control,(256,256)) & sample_support(batch['target_support'],apply_affine(batch['matrix'],control[0]),(256,256))
        for method in METHODS[pair%6:]+METHODS[:pair%6]:
            # Includes complete extraction, CPU sampler/sync, graph, gate,
            # localization, geometry and image resampling; offline GT excluded.
            torch.cuda.synchronize(device);tick=time.perf_counter()
            result=call(batch,method)
            torch.cuda.synchronize(device);wall=time.perf_counter()-tick
            final=result['final'];generator,kind=method.split('_')
            error=np.where(result['candidate_valid'],np.linalg.norm(result['candidates']-true[:,None],axis=-1),np.inf)
            fine=np.where(result['refined_valid'],np.linalg.norm(result['refined']-true[:,None],axis=-1),np.inf)
            accepted=result['selected_valid'];selected_error=np.linalg.norm(result['selected_xy']-true,axis=-1)
            rmse=None
            if final['valid']:
                displacement=np.linalg.norm(transform_points(final['matrix'],probes)-gt_probes,axis=-1)[probe_valid]
                if len(displacement):rmse=float(np.sqrt(np.mean(displacement**2)))
            decision=result.get('relation_output');qrow=None
            if decision is not None:
                inputs=dict(source_xy=model.source_pixel_xy[None],candidate_xy=torch.tensor(result['candidates'][None],device=device),
                    source_image_hw=(256,256),target_image_hw=(256,256))
                with torch.no_grad():
                    detail=quality.offline_quality_detail(decision,batch['matrix'],control,control_valid,cfg['loss']['quality_rmse_px'])
                    qrow=quality.quality_records(decision,detail,cfg['module']['quality_probability_threshold'],[generator])[0]
                qrow.update(sample_id=batch['id'][0],family_id=batch['family_id'][0],method=method)
                quality_rows.append(qrow)
                pool=decision['hypothesis_pool']
                pools.append(dict(sample_id=batch['id'][0],method=method,affine=pool['affine'][0].cpu().numpy(),valid=pool['valid'][0].cpu().numpy(),
                    rank=decision['hypothesis_rank_logits'][0].cpu().numpy(),quality=decision['hypothesis_quality_logits'][0].cpu().numpy(),
                    gt_rmse=detail['hypothesis_rmse_px'][0].cpu().numpy(),gt_supervised=detail['geometric_supervision'][0].cpu().numpy(),
                    sampled_source_indices=pool['sampled_source_indices'][0].cpu().numpy(),sampled_candidate_indices=pool['sampled_candidate_indices'][0].cpu().numpy()))
            backend_calls=result.get('backend_calls',1)
            if decision is not None:
                assert backend_calls<=1 and result['retained_hypotheses']<=4
                assert decision['hypothesis_pool']['diagnostics'][0]['attempts']<=256
            row=dict(sample_id=batch['id'][0],family_id=batch['family_id'][0],method=method,operational_valid=bool(final['valid']),reason=final['reason'],selection_reason=result['selection_reason'],
                registration_rmse_px=rmse,success3=rmse is not None and rmse<=3,
                query_count=int(keep.sum()),candidate_hits8=int(((error.min(-1)<=8)&keep).sum()),
                refined_oracle_hits3=int(((fine.min(-1)<=3)&keep).sum()),selected_supported=int((accepted&keep).sum()),
                selected_correct3=int((accepted&keep&(selected_error<=3)).sum()),selected_queries=int(accepted.sum()),
                retained_hypotheses=result['retained_hypotheses'],backend_calls=backend_calls,
                proposal_attempts=decision['hypothesis_pool']['diagnostics'][0]['attempts'] if decision is not None else f['geometry']['proposal_trials'],
                no_valid_hypothesis=bool(qrow['no_hypothesis']) if qrow else result['retained_hypotheses']==0,
                all_quality_failed=bool(qrow['all_quality_failed']) if qrow else False,
                point_null_queries=int(qrow['null_queries']) if qrow else 0,
                point_null_eligible_queries=int(qrow['null_eligible_queries']) if qrow else 0,
                backend_invalid=bool(backend_calls and not final['valid']),backend_error_gt3=bool(backend_calls and final['valid'] and (rmse is None or rmse>3)),
                final_inliers=final.get('inlier_count',0),total_seconds=wall,internal_total_seconds=result['timings']['total'])
            for threshold in [1.,2.,3.,5.]:row['success_'+str(threshold)]=rmse is not None and rmse<=threshold
            rows.append(row);timings.append(dict(sample_id=batch['id'][0],method=method,complete_call_wall_seconds=wall,**result['timings']))
            transforms.append(dict(sample_id=batch['id'][0],method=method,GT_optical_to_sar=gt.tolist(),probe_valid=probe_valid.tolist(),**final))
            queries.append(dict(sample_id=batch['id'][0],method=method,supervised=keep,gt=true,candidates=result['candidates'],candidate_valid=result['candidate_valid'],
                refined=result['refined'],refined_valid=result['refined_valid'],selected_xy=result['selected_xy'],selected_valid=accepted,selected_slots=result['selected_slots']))
            if pair<3:render_pair(out,batch,result,method,gt,pair)
        if pair%25==0:
            save_json(out/'progress.json',dict(pairs_completed=pair+1,total_pairs=len(view),wall_seconds=time.perf_counter()-start))
            print(json.dumps(dict(stage='endpoint_evaluation',pair=pair+1,total_pairs=len(view))),flush=True)
    save_csv(out/'per_pair.csv',rows);save_csv(out/'timings.csv',timings);save_jsonl(out/'transforms.jsonl',transforms);save_jsonl(out/'quality_per_pair.jsonl',quality_rows)
    for name,records,exclude in [('queries',queries,['sample_id','method']),('hypothesis_pools',pools,['sample_id','method'])]:
        keys=[k for k in records[0] if k not in exclude]
        np.savez_compressed(out/(name+'.npz'),sample_id=np.array([r['sample_id'] for r in records]),method=np.array([r['method'] for r in records]),**{k:np.stack([r[k] for r in records]) for k in keys})
    assert before=={k:state_digest(m.state_dict()) for k,m in modules.items()}
    assert sources=={p:sha256_file(p) for p in sources}
    save_json(out/'completion.json',dict(completed=True,pairs=len(view),methods=METHODS,pinned_commit=PIN,endpoint_optimizer_updates=5000,
        shared_checkpoint_sha256=sha256_file(checkpoint),source_weights_sha256=sources,modules_before_after=before,
        no_evaluation_parameter_updates=True,matched_nonlearning_attempts=256,nonlearning_dedup_px=2,nonlearning_backend_calls_max=1,
        quality_truth_inference_separated=True,wall_seconds=time.perf_counter()-start,OS_test_evaluated=False,UBC_evaluated=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--extension-root',required=True);a=p.parse_args();evaluate(a.config,a.extension_root)
