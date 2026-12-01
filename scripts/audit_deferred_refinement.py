"""Synthetic only: four independent paths, exact replay, freeze and full costs.

No dataset reader, optimizer, module2/region weights, or training checkpoint
creation. Replays contain INPUT/features, explicitly not learned parameters.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np
import torch
from torch import nn

from sdgm.coarse import StructuralRetriever
from sdgm.continuation_diagnostics import state_digest
from sdgm.deferred_pipeline import prepare_matching,make_pool,run_prepared,run_images,synchronize
from sdgm.deferred_refinement import SharedTwoScaleLocator
from sdgm.deferred_replay import save_replay,load_verified_replay,save_trace
from sdgm.deferred_identity import build_runtime_context,actual_weights
from sdgm.io import save_json
from sdgm.local_refinement import LocalEvidenceRefiner
from sdgm.raw_lineage import sha256_file


def audit(config_path,output,device,repetitions):
    # Enforced boundary, including any indirectly called helper.
    def forbidden_optimizer(*args,**kwargs):raise RuntimeError('Review forbids creating optimizers')
    torch.optim.Optimizer.__init__=forbidden_optimizer
    if repetitions<1:raise ValueError('At least one measured repetition required')
    cfg=json.loads(Path(config_path).read_text())
    if cfg['training_enabled'] or cfg['refinement_mode']!='shared':raise ValueError('Audit allows only no-training shared mode')
    out=Path(output)
    if out.exists():raise FileExistsError('New audit output required')
    out.mkdir(parents=True);torch.set_num_threads(2);torch.manual_seed(2026113016)
    f=json.loads(Path(cfg['final_estimator_config'].split(':')[0]).read_text())
    numerical_source=json.loads(Path(cfg['hypothesis_numerics_from'].split(':')[0]).read_text())['hypotheses']
    w=cfg['weights_and_freeze_manifest']
    for path,sha in [(w['structure_checkpoint'],w['structure_sha256']),(w['legacy_refiner_checkpoint'],w['legacy_refiner_sha256'])]:
        assert sha256_file(path)==sha
    model=StructuralRetriever(.1,image_hw=(256,256)).to(device)
    model.load_state_dict(torch.load(w['structure_checkpoint'],map_location='cpu',weights_only=False)['model']);model.requires_grad_(False).eval()
    legacy=LocalEvidenceRefiner(f['refiner']).to(device)
    legacy.load_state_dict(torch.load(w['legacy_refiner_checkpoint'],map_location='cpu',weights_only=False)['head']);legacy.requires_grad_(False).eval()
    # Legacy A never uses context; no context/region/module2 weight is loaded.
    context=nn.Identity().to(device).eval();projection=None
    locator=SharedTwoScaleLocator(legacy,cfg).to(device).eval()
    modules=dict(structure=model,legacy_locator=legacy,new_shared_locator=locator)
    before={k:state_digest(m.state_dict()) for k,m in modules.items()}
    input_weights=actual_weights(model,legacy,locator)
    provenance=dict(structure_checkpoint_sha256=w['structure_sha256'],legacy_checkpoint_sha256=w['legacy_refiner_sha256'],
        new256_projection_status='UNTRAINED fixed random seed;not written as checkpoint',new256_projection_seed=cfg['refinement']['new_projection_seed'])
    optical=torch.randn(1,1,256,256,device=device);sar=torch.roll(optical,shifts=(2,4),dims=(-2,-1))
    ss=torch.ones_like(optical,dtype=torch.bool);ts=ss.clone();ss[:,:,75:90,95:115]=False;ts[:,:,140:160,70:100]=False
    ss[:,:,:6,100:180]=False;ts[:,:,-7:,140:200]=False
    prepared=prepare_matching(model,locator,optical,sar,ss,ts,['synthetic_random_rolled'],cfg)
    pool=make_pool(prepared,cfg,numerical_source,cfg['sampling_context'])
    expected=build_runtime_context(model,legacy,locator,prepared.images,prepared.bank.sample_ids,cfg,numerical_source,f)
    save_replay(out/'synthetic_input_pool.npz',prepared,pool,cfg,input_weights,cfg['sampling_context'],runtime_context=expected,numerics=numerical_source,foundation_config=f)
    reload,rpool,_=load_verified_replay(out/'synthetic_input_pool.npz',expected,device)
    reuse={}
    for mode in ['single_candidate','multi_early','multi_late_shared']:
        result=run_prepared(prepared,locator,mode,cfg,numerical_source,f['geometry'],pool=pool,sampling_context=cfg['sampling_context'])
        replay=run_prepared(reload,locator,mode,cfg,numerical_source,f['geometry'],pool=rpool,sampling_context={'different':True})
        for key in ['final_affine','final_valid','selected_candidate_id','selected_hypothesis_id']:
            torch.testing.assert_close(result[key],replay[key],atol=0,rtol=0)
        save_trace(out/(mode+'_trace.npz'),result)
        reuse[mode]=dict(exact_replay=True,refinement_candidates128=result['refinement_candidates128'],refinement_candidates256=result['refinement_candidates256'],
            backend_calls=result['backend_calls'],final_valid=result['final_valid'].tolist(),failure_reason=result['failure_reason'])
    shared_preparation=dict(**prepared.metadata,source_valid=int(prepared.bank.source_valid.sum()),
        candidate_valid=int(prepared.bank.effective_valid.sum()),hypothesis_count=int(pool.hypothesis_valid.sum()),pool_diagnostics=list(pool.diagnostics))
    # Release archive/shared-run buffers before standalone resource measurement.
    del prepared,reload,rpool,pool,result,replay
    synchronize(device)
    # Complete independently executed calls, each includes ONE encoding, coarse
    # retrieval, CPU sampling where used, all refinement/fits and resampling.
    performance={}
    for mode in cfg['paths']:
        for _ in range(3):
            run_images(model,context,legacy,projection,locator,optical,sar,ss,ts,['synthetic_random_rolled'],cfg,numerical_source,f,mode=mode)
        synchronize(device)
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        baseline=torch.cuda.memory_allocated(device)/2**20 if device.type=='cuda' else None
        times=[];last_info=None
        for _ in range(repetitions):
            result,timing=run_images(model,context,legacy,projection,locator,optical,sar,ss,ts,['synthetic_random_rolled'],cfg,numerical_source,f,mode=mode)
            times.append(timing['complete_wall_seconds'])
            last_info=dict(candidate_refinements128=result.get('refinement_candidates128'),candidate_refinements256=result.get('refinement_candidates256'),
                final_fit_calls=result.get('backend_calls',1))
            del result
        peak=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None
        performance[mode]=dict(warmup=3,repetitions=repetitions,complete_seconds=times,mean_complete_seconds=float(np.mean(times)),
            peak_cuda_allocated_mib=peak,cuda_resident_baseline_mib=baseline,
            peak_increment_above_resident_mib=peak-baseline if peak is not None else None,
            includes_encoding_candidates_cpu_sampling_refinement_all_backend_calls_resampling=True,
            **last_info,
            note='legacy actual64/128;new actual128/256 withUNTRAINED256 projection;unequal candidate/fit budgets disclosed,not fairness claim')
        del last_info
        synchronize(device)
    # Meaningful backward through actual new256 projection on synthetic data;
    # absolutely no optimizer/step. Former copied weights are frozen.
    locator.zero_grad(set_to_none=True)
    projected=locator.project(__import__('sdgm.deferred_refinement',fromlist=['exposed_pyramid']).exposed_pyramid(model,optical,sar),ss,ts)
    feature=projected['256']['optical']['feature']
    synthetic_probe=feature[:,0].square().mean()+feature[:,1,:,1:].abs().mean()
    synthetic_probe.backward()
    gradient=[p.grad for p in locator.projection256['optical'].parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in gradient) and sum(float(g.abs().sum()) for g in gradient)>0
    assert all(p.grad is None for p in model.parameters()) and all(p.grad is None for p in legacy.parameters())
    assert before=={k:state_digest(m.state_dict()) for k,m in modules.items()}
    assert not list(out.rglob('*.pt'))
    # Analytic generated feature evidence/trajectory is a separate functional
    # example, explicitly no pretraining/accuracy certificate.
    import sys
    sys.path.insert(0,str(Path('tests').resolve()))
    from deferred_test_helpers import analytic_prepared,locator as analytic_locator
    example,ex_pool=analytic_prepared(shift=(4.,0.),random_field=True);test_locator,test_cfg=analytic_locator()
    outcomes={}
    for mode in ['single_candidate','multi_early','multi_late_shared']:
        r=run_prepared(example,test_locator,mode,test_cfg,numerical_source,f['geometry'],pool=ex_pool,sampling_context={})
        save_trace(out/('analytic_'+mode+'_trace.npz'),r)
        truth=example.bank.source_xy+torch.tensor([4.,0.]);prediction=torch.einsum('bij,bnj->bni',r['final_affine'][...,:2],example.bank.source_xy)+r['final_affine'][...,2][:,None]
        outcomes[mode]=dict(final_valid=r['final_valid'].tolist(),selected_hypothesis_id=r['selected_hypothesis_id'].tolist(),
            median_mapping_error_to_synthetic_truth=float((prediction-truth).norm(dim=-1).median()),branch_results=r['branch_results'],
            stage128_candidate_count=r['refinement_candidates128'],stage256_candidate_count=r['refinement_candidates256'],backend_calls=r['backend_calls'])
    save_json(out/'analytic_example.json',dict(case='coarse wrong+28 affine wins tie;translated nonperiodic true+4 descriptors',
        status='analytic test fixture with residual zero/local quality forcedpass;NOT pretrained model or data accuracy result',outcomes=outcomes))
    render_analytic(out,example,outcomes)
    save_json(out/'audit.json',dict(passed=True,device=str(device),python=platform.python_version(),torch=torch.__version__,input_weights=input_weights,checkpoint_provenance=provenance,
        input_shape=[1,1,256,256],source_queries=len(model.source_pixel_xy),
        candidate_budget=4,hypothesis_budget=4,cpu_threads=torch.get_num_threads(),
        gpu_name=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        frozen_before=before,frozen_after={k:state_digest(m.state_dict()) for k,m in modules.items()},
        new256_projection_parameter_count=sum(p.numel() for p in locator.projection256.parameters()),new256_projection_status='UNTRAINED',
        new256_optical_synthetic_backward_finite=True,new256_optical_gradient_norm=float(torch.sqrt(sum(g.double().square().sum() for g in gradient))),
        optimizer_created=False,optimizer_updates=0,training_started=False,new_training_checkpoint_written=False,
        validation_dataset_read=False,OS_test_evaluated=False,UBC_evaluated=False,model2_weights_loaded=False,region_weights_loaded=False,
        shared_preparation=shared_preparation,reuse=reuse,performance=performance,
        rss_highwater_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024 if platform.system()=='Linux' else 1024**2),
        memory_scope='standalone inference absolute allocator peak includes all loaded frozen modules and raw synthetic inputs;shared/archive/output buffers released before measurement and each repeated output released;baseline and incremental peak shown;not dataset throughput',
        unavailable_pretraining='No pretrained256 matcher found;new projection NOT trained;old learned local heads transferred to new evidence distribution unvalidated'))
    save_json(out/'locked_config.json',cfg)
    save_json(out/'source_hashes.json',{str(p):sha256_file(p) for pattern in ['sdgm/deferred*.py','scripts/audit_deferred_refinement.py','tests/*deferred*.py','configs/deferred_refinement_review.json'] for p in Path('.').glob(pattern)})
    print(json.dumps(dict(passed=True,device=str(device),optimizer_updates=0,new_training_checkpoint_written=False,performance=performance)),flush=True)


def render_analytic(out,prepared,outcomes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    source=prepared.bank.source_xy[0].numpy();candidate=prepared.bank.candidate_xy_coarse[0].numpy()
    for k in [0,1]:axes[0].scatter(candidate[:,k,0],candidate[:,k,1],s=20,label='coarse ID'+str(int(prepared.bank.candidate_id[0,0,k])))
    axes[0].scatter(source[:,0]+4,source[:,1],marker='+',s=60,label='synthetic target')
    axes[0].set(xlim=(0,255),ylim=(255,0),title='Coarse competing candidate banks',xlabel='original x (px)',ylabel='original y (px)');axes[0].legend(fontsize=7)
    axes[1].bar(range(3),[outcomes[m]['median_mapping_error_to_synthetic_truth'] for m in ['single_candidate','multi_early','multi_late_shared']])
    axes[1].set_xticks(range(3),['single','early','late/shared']);axes[1].set(ylabel='Synthetic median mapping error (px)',title='Functional example,not efficacy evidence')
    fig.tight_layout();fig.savefig(out/'analytic_opportunity.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/deferred_refinement_review.json');p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');p.add_argument('--repetitions',type=int,default=3);a=p.parse_args()
    audit(a.config,a.output,torch.device(a.device),a.repetitions)
