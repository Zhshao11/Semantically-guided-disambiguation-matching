"""Synthetic forward/backward+resource audit; creates NO optimizer or weights."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sdgm.affine_hypothesis_pool import anchors
from sdgm.candidate_relation_disambiguation import CandidateRelationDisambiguation
from sdgm.candidate_relation_loss import relation_loss
from sdgm.coarse import StructuralRetriever
from sdgm.context_descriptors import ContextDescriptorHead,orthogonal_projection
from sdgm.continuation_diagnostics import state_digest
from sdgm.io import save_json
from sdgm.local_refinement import LocalEvidenceRefiner,frozen_pyramid
from sdgm.raw_lineage import sha256_file
from sdgm.relation_foundation import frozen_relation_inputs
from sdgm.semantic_routing import sample_native_map
from sdgm.structure_region_routing import StructuralRegionRouter


def frozen_assets(cfg,device):
    foundation=json.loads(Path(cfg['foundation_config']).read_text())
    context_cfg=json.loads(Path(foundation['context_config']).read_text())
    region_cfg=json.loads(Path(cfg['region_config']).read_text())
    paths={context_cfg['structural_checkpoint']:cfg['structural_checkpoint_sha256'],
        foundation['structure_context_checkpoint']:foundation['structure_context_sha256'],
        str(Path(foundation['output'])/'training/shared_refiner.pt'):cfg['shared_refiner_sha256'],
        cfg['region_checkpoint']:cfg['region_checkpoint_sha256']}
    for path,digest in paths.items():assert sha256_file(path)==digest
    model=StructuralRetriever(.1,image_hw=(256,256)).to(device)
    model.load_state_dict(torch.load(context_cfg['structural_checkpoint'],map_location='cpu',weights_only=False)['model']);model.requires_grad_(False).eval()
    context=ContextDescriptorHead().to(device)
    context.load_state_dict(torch.load(foundation['structure_context_checkpoint'],map_location='cpu',weights_only=False)['head']);context.eval()
    refiner=LocalEvidenceRefiner(foundation['refiner']).to(device)
    refiner.load_state_dict(torch.load(Path(foundation['output'])/'training/shared_refiner.pt',map_location='cpu',weights_only=False)['head']);refiner.eval()
    router=StructuralRegionRouter(**region_cfg['module']).to(device)
    router.load_state_dict(torch.load(cfg['region_checkpoint'],map_location='cpu',weights_only=False)['router']);router.eval()
    return dict(structure=model,context=context,refiner=refiner,region=router),paths


def norm(module):
    grads=[p.grad for p in module.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    value=float(torch.sqrt(sum(g.detach().double().square().sum() for g in grads)))
    assert value>0
    return value


def audit(cfg,device,output):
    root=Path(output)
    if root.exists():raise FileExistsError('New audit output required')
    root.mkdir(parents=True)
    torch.set_num_threads(2);torch.manual_seed(2026113004)
    assets,paths=frozen_assets(cfg,device)
    before={k:state_digest(m.state_dict()) for k,m in assets.items()}
    # Synthetic random images only; no real dataset reader, no validation/test.
    optical=torch.randn(1,1,256,256,device=device);sar=torch.randn_like(optical)
    pyramid=frozen_pyramid(assets['structure'],optical,sar)
    foundation=json.loads(Path(cfg['foundation_config']).read_text())
    cc=json.loads(Path(foundation['context_config']).read_text())
    projection=orthogonal_projection(cc['projection_seed']).to(device)
    ss=torch.ones(1,1,256,256,dtype=torch.bool,device=device);ts=ss.clone()
    ss[:,:,60:75,70:90]=False;ts[:,:,130:155,100:120]=False
    ss[:,:,:6,80:140]=False;ts[:,:,-7:,160:230]=False
    actual_inputs={}
    for method in ['A','R']:
        actual_inputs[method],_=frozen_relation_inputs(assets['structure'],assets['context'],pyramid,projection,ss,ts,method,
            ['synthetic_random_images'],{'phase':'review','version':1},assets['region'] if method=='R' else None)
    y,x=torch.meshgrid(torch.linspace(30,200,12,device=device),torch.linspace(30,200,12,device=device),indexing='ij')
    source=torch.stack([x,y],-1).reshape(1,-1,2)
    target=source[:,:,None].expand(-1,-1,4,-1).clone()
    target[:,:,1,0]+=32;target[:,:,2,1]+=25;target[:,:,3]+=torch.tensor([12.,17.],device=device)
    source_feature=sample_native_map(pyramid['optical8'],source,(256,256)).transpose(1,2)
    target_feature=sample_native_map(pyramid['sar8'],target.flatten(1,2),(256,256)).transpose(1,2).reshape(1,144,4,128)
    source_feature=F.normalize(source_feature,dim=-1);target_feature=F.normalize(target_feature,dim=-1)
    base=(source_feature[:,:,None]*target_feature).sum(-1)/.1
    inputs=dict(source_xy=source,candidate_xy=target,candidate_logits=base,source_features=source_feature,candidate_features=target_feature,
        source_valid=torch.ones(1,144,device=device,dtype=torch.bool),candidate_valid=torch.ones(1,144,4,device=device,dtype=torch.bool),
        source_image_hw=(256,256),target_image_hw=(256,256),sample_ids=['synthetic_audit_only'],sampling_context={'phase':'review','version':1})
    matrix=torch.zeros(1,4,2,3,device=device);matrix[:,:,0,0]=1;matrix[:,:,1,1]=1;matrix[:,1,0,2]=32
    replay=dict(affine=matrix,valid=torch.tensor([[True,True,False,False]],device=device))
    module=CandidateRelationDisambiguation(cfg).to(device);module_before=state_digest(module.state_dict())
    out=module(**inputs,hypothesis_replay=replay)
    control=torch.tensor(anchors((256,256),cfg['loss']['control_grid']),dtype=torch.float32,device=device)[None]
    loss,detail=relation_loss(out,inputs,torch.eye(3,device=device)[None],inputs['source_valid'],control,torch.ones(1,289,dtype=torch.bool,device=device),cfg['loss'])
    loss.backward()
    groups=['source_projection','target_projection','node_encoder','graph','initial_candidate','initial_null','condition_encoder','condition_candidate','condition_null','hypothesis_encoder','hypothesis_rank','hypothesis_quality']
    gradients={name:norm(getattr(module,name)) for name in groups}
    assert state_digest(module.state_dict())==module_before
    assert before=={k:state_digest(m.state_dict()) for k,m in assets.items()}
    assert all(p.grad is None for m in assets.values() for p in m.parameters())
    assert not out['hypothesis_affine'].requires_grad
    actual_branches={}
    # Exercise both frozen candidate generators on synthetic images. Their
    # random-image labels do not establish accuracy or meaningful geometry.
    for method,actual in actual_inputs.items():
        module.zero_grad(set_to_none=True)
        result=module(**actual)
        null_safe=torch.where(torch.isfinite(result['initial_logits']),result['initial_logits'],torch.zeros_like(result['initial_logits'])).square().mean()
        null_safe.backward()
        actual_branches[method]=dict(source_queries=int(actual['source_valid'].sum()),valid_candidates_raw=int(actual['candidate_valid'].sum()),valid_candidates_native_effective=int((actual['candidate_valid']&actual['source_valid'][...,None]).sum()),
            valid_hypotheses=int(result['hypothesis_valid'].sum()),finite_initial_backward=all(p.grad is None or torch.isfinite(p.grad).all() for p in module.parameters()),
            generator_frozen_gradients_absent=all(p.grad is None for m in assets.values() for p in m.parameters()))
        assert actual_branches[method]['generator_frozen_gradients_absent'] and actual_branches[method]['finite_initial_backward']
    def sync():
        if device.type=='cuda':torch.cuda.synchronize(device)
    # Profile the actual sampler too, not only fixed-pool replay. Warmup2,
    # measured5, no gradients, and no optimizer or mutation of running stats.
    times=[]
    with torch.no_grad():
        for _ in range(2):module(**inputs)
        cuda_baseline=torch.cuda.memory_allocated(device)/2**20 if device.type=='cuda' else None
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        for _ in range(5):
            sync();start=time.perf_counter();sampled=module(**inputs);sync();times.append(time.perf_counter()-start)
    assert before=={k:state_digest(m.state_dict()) for k,m in assets.items()}
    assert state_digest(module.state_dict())==module_before
    save_json(root/'numerical_audit.json',dict(passed=True,device=str(device),torch=torch.__version__,python=platform.python_version(),
        synthetic_only=True,real_dataset_read=False,validation_evaluated=False,OS_test_evaluated=False,UBC_evaluated=False,
        optimizer_created=False,optimizer_updates=0,training_weight_written=False,
        parameter_count=sum(p.numel() for p in module.parameters()),new_module_before_after_digest=module_before,
        frozen_before=before,frozen_after={k:state_digest(m.state_dict()) for k,m in assets.items()},frozen_file_sha256=paths,
        frozen_gradients_absent=True,gradient_norms=gradients,
        loss=float(loss.detach()),loss_parts={k:float(detail[k].detach()) for k in ['initial','conditional','rank','quality']},
        frozen_A_R_synthetic_interface=actual_branches,replay_hypotheses=int(out['hypothesis_valid'].sum()),sampler_diagnostics=sampled['hypothesis_pool']['diagnostics'],
        sampler_statistics=sampled['hypothesis_pool']['statistics'].tolist(),statistic_names=sampled['hypothesis_pool']['statistic_names'],
        timing=dict(warmup=2,repetitions=5,seconds=times,mean_seconds=float(np.mean(times)),median_seconds=float(np.median(times)),includes_cpu_discrete_sampling=True),
        cuda_baseline_allocated_mib=cuda_baseline,
        cuda_peak_scope='absolute live allocator peak during no_grad module inference,including resident frozen weights/features and existing gradient buffers; not training peak',
        peak_cuda_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
        process_rss_highwater_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024 if platform.system()=='Linux' else 1024**2),
        rss_scope='whole-process highwater including frozen weights; not isolated module tensor peak',
        resources=dict(sources=144,candidates=4,neighbors=8,source_chunk=32,max_hypotheses=4,max_attempts=256,
                       max_sources=cfg['module']['max_sources'],max_batch=cfg['module']['max_batch'],dense_candidate_attention=False),
        interpretation='synthetic arithmetic/gradient/freeze/resource audit only; no learning or accuracy claim'))
    save_json(root/'config.json',cfg)
    save_json(root/'source_hashes.json',{str(p):sha256_file(p) for pattern in ['sdgm/*relation*.py','sdgm/affine_hypothesis_pool.py','scripts/*candidate_relation*.py','tests/*relation*.py','tests/test_affine_hypothesis_pool.py','configs/candidate_relation_disambiguation.json'] for p in Path('.').glob(pattern)})
    print(json.dumps(dict(passed=True,device=str(device),loss=float(loss.detach()),optimizer_updates=0,weights_written=False)),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/candidate_relation_disambiguation.json');p.add_argument('--device',default='cpu');p.add_argument('--output',required=True);a=p.parse_args()
    audit(json.loads(Path(a.config).read_text()),torch.device(a.device),a.output)


if __name__=='__main__':main()
