"""Four-way development registration; identical frozen full downstream."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sdgm.coarse import sample_support
from sdgm.geometry import transform_points
from sdgm.io import save_json,save_jsonl,save_csv
from sdgm.local_refinement import LocalEvidenceRefiner
from sdgm.matching_foundation import run_matching
from sdgm.multicandidate_geometry import probe_points
from sdgm.os_family_data import OSFamilyDataset
from sdgm.raw_lineage import sha256_file
from sdgm.semantic_evaluation import frozen_views
from sdgm.continuation_diagnostics import state_digest
from sdgm.region_routing_config import load_region_config,build_region_variants
from scripts.run_matching_foundation import runtime,frozen_digest,render_pair
from scripts.train_structure_smoke import prepare,geometry_for

def evaluate(run_cfg):
    cfg=json.loads(Path(run_cfg["foundation_config"]).read_text())
    limit=None
    root=Path(run_cfg['output']);assert json.loads((root/'locked_protocol.json').read_text())==run_cfg
    assert json.loads((root/'training/completion.json').read_text())['completed']
    name='evaluation' if limit is None else 'pilot'
    out=root/name
    if out.exists():raise FileExistsError('Evaluation version already exists')
    base,semantic,parent,device,model,context,projection,train=runtime(cfg)
    val=OSFamilyDataset(semantic['family_root'],'val',parent);monitor,view=frozen_views(semantic,train,val)
    if limit is not None:view.indices=view.indices[:limit];view.plans=view.plans[:limit];view.records=view.records[:limit]
    refiner_path=Path(cfg['output'])/'training/shared_refiner.pt'
    saved=torch.load(refiner_path,map_location='cpu',weights_only=False)
    assert saved['config']==cfg
    refiner=LocalEvidenceRefiner(cfg['refiner']).to(device);refiner.load_state_dict(saved['head']);refiner.eval()
    # Preserve original inference flags; run_matching is no_grad and all
    # downstream parameters are excluded from training optimizers.
    region=load_region_config(run_cfg['region_config'])
    assert sha256_file(refiner_path)==region['frozen_shared_refiner_sha256']
    variants=build_region_variants(region);routers={}
    for method,name in [('R','region_learned'),('R_fixed','region_spatial')]:
        checkpoint=root/'training'/(name+'_step05000.pt')
        saved_region=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert saved_region['step']==5000 and saved_region['config']==run_cfg
        module=variants[name].to(device);module.load_state_dict(saved_region['router']);module.eval()
        routers[method]=module
    router_before={k:state_digest(m.state_dict()) for k,m in routers.items()}
    before=frozen_digest(model,context);refiner_before=state_digest(refiner.state_dict());out.mkdir()
    methods=['A','B','R','R_fixed']
    rows=[];queries=[];matrices=[];timings=[];grid=probe_points(n=17)
    loader=DataLoader(view,batch_size=1,shuffle=False)
    # Four-method warmup excluded from timed metric, no backward or parameter updates.
    warm=prepare(next(iter(loader)),device)
    for method in methods:
        run_matching(model,context,refiner,projection,warm['optical'],warm['sar'],warm['source_support'],warm['target_support'],method,cfg,region_router=routers.get(method))
    for pair,batch in enumerate(loader):
        batch=prepare(batch,device);gt=batch['matrix'][0].cpu().numpy();g=geometry_for(model,batch,parent)
        true=g['gt_pixel_xy'][0].cpu().numpy();keep=g['supervised'][0].cpu().numpy()
        gt_grid=transform_points(gt,grid)
        probe_valid=sample_support(batch['target_support'],torch.tensor(gt_grid,device=device,dtype=torch.float32),(256,256))[0].cpu().numpy()
        actual={}
        order=methods[pair%4:]+methods[:pair%4]
        for method in order:
            result=run_matching(model,context,refiner,projection,batch['optical'],batch['sar'],batch['source_support'],batch['target_support'],method,cfg,region_router=routers.get(method))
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
            queries.append(dict(sample_id=batch['id'][0],method=method,probe_valid=probe_valid,supervised=keep,gt=true,candidates=result['candidates'],
                candidate_valid=result['candidate_valid'],refined=result['refined'],refined_valid=result['refined_valid'],
                probability=result['local_probability'],selected_slots=result['selected_slots'],selected_xy=result['selected_xy'],selected_valid=accepted))
            if pair<4:render_pair(out,batch,result,method,gt,pair)
        if pair%50==0:
            save_json(out/'progress.json',dict(pairs_completed=pair+1,total_pairs=len(view)))
            print(json.dumps(dict(stage='evaluate',pair=pair+1,total=len(view),last_method=method)),flush=True)
    save_json(out/'progress.json',dict(pairs_completed=len(view),total_pairs=len(view),completed=True))
    save_csv(out/'per_pair.csv',rows);save_csv(out/'timings.csv',timings);save_jsonl(out/'transforms.jsonl',matrices)
    keys=[k for k in queries[0] if k not in ['sample_id','method']]
    np.savez_compressed(out/'queries.npz',sample_id=np.array([r['sample_id'] for r in queries]),method=np.array([r['method'] for r in queries]),**{k:np.stack([r[k] for r in queries]) for k in keys})
    assert frozen_digest(model,context)==before and state_digest(refiner.state_dict())==refiner_before
    assert router_before=={k:state_digest(m.state_dict()) for k,m in routers.items()}
    save_json(out/'completion.json',dict(completed=True,pairs=len(view),methods=methods,same_shared_refiner_sha256=sha256_file(refiner_path),
        shared_weights_windows_iterations_and_rejection=True,parameters_unchanged_during_evaluation=True,
        affine_development_regression_only=True,formal_paper_protocol_confirmed=False,OS_test_evaluated=False,UBC_evaluated=False))

