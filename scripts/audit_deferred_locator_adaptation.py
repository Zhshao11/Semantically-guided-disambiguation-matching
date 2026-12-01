"""Actual frozen checkpoints + synthetic evidence, forward/backward NO updates.

No OS/validation/test data, no optimizer, no new weight checkpoint. Coordinates
are a controlled synthetic local-training fixture, not GT-injected A candidates
claimed as deployed retrieval performance.
"""
import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
import torch

from sdgm.coarse import StructuralRetriever
from sdgm.continuation_diagnostics import state_digest
from sdgm.deferred_contracts import FeatureGeometry
from sdgm.deferred_locator_adaptation import paired_locators
from sdgm.deferred_locator_training import supervised_loss,candidate_diagnostics
from sdgm.deferred_locator_protocol import evidence_control
from sdgm.deferred_pipeline import PreparedMatching,synchronize
from sdgm.deferred_refinement import exposed_pyramid
from sdgm.local_refinement import LocalEvidenceRefiner
from sdgm.raw_lineage import sha256_file
from scripts.train_deferred_locator import validate_config


def audit(config_path,output,device):
    def forbidden(*args,**kwargs):raise RuntimeError('Review prohibits optimizer creation/updates')
    torch.optim.Optimizer.__init__=forbidden
    cfg=json.loads(Path(config_path).read_text());validate_config(cfg)
    if cfg['training_authorized']:raise ValueError('Audit must keep formal training disabled')
    root=Path(output)
    if root.exists():raise FileExistsError('New audit directory required')
    root.mkdir(parents=True)
    torch.set_num_threads(2);torch.manual_seed(cfg['training']['seed']);torch.backends.cudnn.benchmark=False
    if device.type=='cuda':torch.cuda.set_device(device)
    pipeline=json.loads(Path(cfg['pipeline_config']).read_text())
    foundation=json.loads(Path(pipeline['final_estimator_config'].split(':')[0]).read_text())
    w=pipeline['weights_and_freeze_manifest']
    for key,sha in [('structure_checkpoint','structure_sha256'),('legacy_refiner_checkpoint','legacy_refiner_sha256')]:
        if sha256_file(w[key])!=w[sha]:raise ValueError('Frozen checkpoint mismatch '+key)
    model=StructuralRetriever(.1,image_hw=(256,256)).to(device)
    model.load_state_dict(torch.load(w['structure_checkpoint'],map_location='cpu',weights_only=False)['model']);model.requires_grad_(False).eval()
    legacy=LocalEvidenceRefiner(foundation['refiner']).to(device)
    legacy.load_state_dict(torch.load(w['legacy_refiner_checkpoint'],map_location='cpu',weights_only=False)['head']);legacy.requires_grad_(False).eval()
    before_external=dict(encoder=state_digest(model.state_dict()),legacy=state_digest(legacy.state_dict()))
    image=torch.randn(1,1,256,256,device=device);sar=torch.roll(image,shifts=(2,4),dims=(-2,-1))
    ss=torch.ones_like(image,dtype=torch.bool);ts=ss.clone()
    ss[:,:,18:29,170:190]=False;ts[:,:,180:197,48:62]=False
    ss[:,:,:5,90:145]=False;ts[:,:,-5:,130:180]=False
    raw=exposed_pyramid(model,image,sar)
    axis=torch.tensor([56.3,102.3,148.3,194.3],device=device);y,x=torch.meshgrid(axis,axis,indexing='ij')
    source=torch.stack([x,y],-1).reshape(1,-1,2)
    candidates=source[:,:,None]+source.new_tensor([[0.,0.],[5.,0.],[12.,0.],[-12.,-12.]])
    geometry={stage:{side:FeatureGeometry((256,256),(256//stride,256//stride),(stride,stride),((stride-1)/2,(stride-1)/2)) for side in ['optical','sar']} for stage,stride in [('128',2),('256',1)]}
    args=dict(F_o128=raw['optical2'],F_s128=raw['sar2'],F_o256=raw['optical1'],F_s256=raw['sar1'],
        source_xy=source,candidate_xy=candidates,candidate_valid=torch.ones(1,16,4,dtype=torch.bool,device=device),feature_geometry=geometry,
        source_context=dict(source_valid=torch.ones(1,16,dtype=torch.bool,device=device),source_support=ss,target_support=ts))
    truth=source+source.new_tensor([4.,2.]);gt_valid=torch.ones(1,16,dtype=torch.bool,device=device)
    models={k:m.to(device) for k,m in paired_locators(legacy,pipeline).items()}
    initial={k:state_digest(m.state_dict()) for k,m in models.items()}
    if len(set(initial.values()))!=1:raise RuntimeError('Paired initial weights differ')
    reports={};arrays={}
    for name,locator in models.items():
        locator.train();synchronize(device)
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        tick=time.perf_counter();out=locator(**args);loss,detail=supervised_loss(out,truth,gt_valid,cfg['loss']);synchronize(device)
        forward_seconds=time.perf_counter()-tick
        if detail['skip_update']:raise RuntimeError('Synthetic actual-feature fixture has no trainable supervision')
        tick=time.perf_counter();loss.backward();synchronize(device);backward_seconds=time.perf_counter()-tick
        grads={n:dict(finite=bool(p.grad is not None and torch.isfinite(p.grad).all()),
                norm=float(p.grad.double().norm()) if p.grad is not None else None)
               for n,p in locator.named_parameters() if p.requires_grad}
        if not all(g['finite'] for g in grads.values()):raise FloatingPointError('Nonfinite/missing adapter gradient')
        if any(p.grad is not None for p in locator.parameters() if not p.requires_grad):raise RuntimeError('Gradient reached frozen parameters')
        if state_digest(locator.state_dict())!=initial[name]:raise RuntimeError('Parameter/buffer changed without optimizer')
        diagnostic=candidate_diagnostics(out,candidates,args['candidate_valid'],truth,gt_valid,detail)
        for key in ['delta128','xy128','delta256','refined_xy','refined_valid','local_quality']:
            arrays[name+'_'+key]=out[key].detach().cpu().numpy()
        for stage in ['128','256']:
            arrays[name+'_reachable'+stage]=detail['labels'][stage]['reachable'].cpu().numpy()
        # In-memory state serialization, no optimizer/no disk training weights.
        buffer=io.BytesIO();torch.save(locator.state_dict(),buffer);buffer.seek(0)
        restored=copy.deepcopy(locator);restored.load_state_dict(torch.load(buffer,map_location=device,weights_only=True));restored.zero_grad(set_to_none=True)
        with torch.no_grad():
            repeat=restored(**args)
        torch.testing.assert_close(out['refined_xy'],repeat['refined_xy'],atol=0,rtol=0)
        reports[name]=dict(parameter_contract=locator.parameter_contract(),initial_state_sha256=initial[name],
            final_state_sha256=state_digest(locator.state_dict()),loss=float(loss.detach()),loss_components=detail['loss_components'],
            diagnostics=diagnostic['summary'],gradients=grads,serialization_forward_exact=True,
            measured_single_synthetic_forward_loss_seconds=forward_seconds,measured_single_backward_seconds=backward_seconds,
            peak_cuda_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
            timing_scope='single synthetic forward+loss/backward only; no warmup and NOT complete registration throughput')
        del restored,repeat
    assert before_external==dict(encoder=state_digest(model.state_dict()),legacy=state_digest(legacy.state_dict()))
    assert all(p.grad is None for m in [model,legacy] for p in m.parameters())
    # Evidence controls on a fixed analytic translated field, no pretrained
    # efficacy claim. Save actual displacement/coverage response, no pass mark
    # based on an assumed real-image accuracy threshold.
    import sys
    sys.path.insert(0,str(Path('tests').resolve()))
    from deferred_test_helpers import analytic_prepared
    example,pool=analytic_prepared(shift=(4.,0.),random_field=True)
    from sdgm.deferred_locator_adaptation import AdaptableSharedLocator
    controlled=AdaptableSharedLocator(copy.deepcopy(legacy).cpu(),pipeline,cfg['adaptation_modes'][0])
    responses={}
    for kind in ['unaltered','flat','spatial_shuffle']:
        changed=evidence_control(example,kind,2026120103)
        from sdgm.deferred_pipeline import run_prepared
        result=run_prepared(changed,controlled,'multi_late_shared',controlled.config,
            json.loads(Path(pipeline['hypothesis_numerics_from'].split(':')[0]).read_text())['hypotheses'],foundation['geometry'],pool=pool)
        responses[kind]=dict(final_valid=result['final_valid'].tolist(),fit_eligible_count=int(result['fit_eligible'].sum()),
            final_affine=result['final_affine'].tolist(),backend_calls=result['backend_calls'],
            refined_candidate_count=int(result['refined_valid'].sum()))
        arrays['evidence_'+kind+'_refined_xy']=result['stage256']['refined_xy'].cpu().numpy()
        arrays['evidence_'+kind+'_valid']=result['refined_valid'].cpu().numpy()
    evidence_changes={}
    for kind in ['flat','spatial_shuffle']:
        common=arrays['evidence_unaltered_valid'] & arrays['evidence_'+kind+'_valid']
        difference=np.linalg.norm(arrays['evidence_unaltered_refined_xy']-arrays['evidence_'+kind+'_refined_xy'],axis=-1)
        if not common.any() or not (difference[common]>1e-6).any():
            raise RuntimeError('Synthetic evidence control failed to change any supported coordinate: '+kind)
        evidence_changes[kind]=dict(common_valid=int(common.sum()),mean_coordinate_change_px=float(difference[common].mean()),
            max_coordinate_change_px=float(difference[common].max()),
            status='evidence sensitivity only; not accuracy or causal-benefit proof')
    np.savez_compressed(root/'synthetic_candidates.npz',source_xy=source.cpu().numpy(),candidate_xy=candidates.cpu().numpy(),gt_xy=truth.cpu().numpy(),**arrays)
    artifact=dict(passed=True,device=str(device),torch=torch.__version__,input_shape=[1,1,256,256],N=16,K=4,
        optimizer_created=False,optimizer_updates=0,training_started=False,dataset_loaded=False,validation_evaluated=False,sealed_test=False,
        actual_checkpoint_files={w[k]:sha256_file(w[k]) for k in ['structure_checkpoint','legacy_refiner_checkpoint']},
        external_before=before_external,external_after=dict(encoder=state_digest(model.state_dict()),legacy=state_digest(legacy.state_dict())),
        controlled_candidate_fixture='predetermined offsets from source; synthetic GT=(+4,+2) known image roll; NOT A-retrieval performance',
        label_status='synthetic engineering only; no base-image precision claim',modes=reports,evidence_controls=responses,evidence_coordinate_changes=evidence_changes,
        resume_limit='model forward/backward state and sampler replay tested without updates; real optimizer-step/resume equality awaits separately authorized smoke')
    (root/'audit.json').write_text(json.dumps(artifact,indent=2,allow_nan=False)+'\n')
    (root/'locked_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    files=[*Path('sdgm').glob('deferred_locator*.py'),Path('scripts/train_deferred_locator.py'),Path(__file__),Path(config_path),Path('tests/test_deferred_locator_adaptation.py')]
    (root/'source_sha256.json').write_text(json.dumps({str(p):sha256_file(p) for p in files},indent=2)+'\n')
    print(json.dumps(dict(passed=True,device=str(device),optimizer_created=False,optimizer_updates=0,
        mode_supervision={n:r['diagnostics']['stages']['256']['reachable'] for n,r in reports.items()})),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/deferred_locator_training.json');p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
    audit(a.config,a.output,torch.device(a.device))
