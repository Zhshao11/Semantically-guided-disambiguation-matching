"""Consume the fixed module_test once, using the unchanged supplied core.

Separate resource processes use only preregistered module_val24. No training,
optimizer, test retries, checkpoint selection or automatic method changes.
"""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import traceback

import numpy as np
import torch

from sdgm.module_protocol import digest,canonical
from scripts import module_test_eight_metrics_adapter as adapter


def write(p,x):
    Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def claim_once(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:f.write(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')


def run_test(config,out):
    out.mkdir(parents=True,exist_ok=False)
    # Stable checkpoint-level consumption registry, not bypassable by changing
    # this delivery's output directory. Do not mutate historical selection.json.
    registry=Path(config['source_run']).parent.parent/'module_test_consumption_e4'/f"{config['method']}.json"
    claim=dict(method=config['method'],checkpoint_sha256=config['checkpoint_sha256'],
        model_state_digest=config['model_state_digest'],test_plan_sha256=config['test_plan_sha256'],
        metric_core_sha256=config['tool_core_sha256'],inference_authorized_passes=1,status='consumed_before_test',output=str(out.resolve()))
    claim_once(registry,claim);write(out/'test_consumed.json',claim)
    rows=[];source=[];target=[];confidence=[];offsets=[0];ids=[]
    try:
        model,bundle,fixed,accessed=adapter.load_deployment(config,'cuda:0','test')
        from registration_metrics import evaluate_pair,summarize_accuracy
        planned=json.loads(Path(config['test_plan']).read_text())['module_test']
        if planned!=bundle.instances['module_test'] or len(planned)!=316:raise ValueError('Test plan is not the frozen316 instances')
        raw={r['pair_id']:r for r in bundle.roles['module_test']}
        with torch.inference_mode(),(out/'per_pair.jsonl').open('x') as records,(out/'prediction_ledger.jsonl').open('x') as ledger:
            for i,inst in enumerate(planned):
                pid=inst['pair_id'];pair=adapter.load_pair(raw[pid],inst['A_forward'],config['dataset_root'])
                inputs=adapter.prepare_inputs(pair,'cuda:0')
                p,q,c=adapter.forward_fn(model,inputs)  # Exactly one model call for this pair.
                row=evaluate_pair(pid,p,q,c,inst['A_forward'],mask0=pair.mask0,mask1=pair.mask1)
                rows.append(row);records.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');records.flush()
                ledger.write(json.dumps(dict(index=i,pair_id=pid,forward_count=1,native_eligible_matches=len(p)),ensure_ascii=False)+'\n');ledger.flush()
                ids.append(pid);source.append(p);target.append(q);confidence.append(c);offsets.append(offsets[-1]+len(p))
                if (i+1)%79==0:print(json.dumps(dict(method=config['method'],phase='module_test',completed=i+1,planned=316)),flush=True)
        if [r['pair_id'] for r in rows]!=[r['pair_id'] for r in planned]:raise RuntimeError('Incomplete test order')
        np.savez_compressed(out/'correspondences.npz',pair_ids=np.asarray(ids,dtype=str),offsets=np.asarray(offsets,np.int64),
            source=np.concatenate(source),target=np.concatenate(target),confidence=np.concatenate(confidence))
        result=summarize_accuracy(rows,ids)
        result.update(split='module_test',pairs=316,parent_groups=78,checkpoint_sha256=config['checkpoint_sha256'],
            model_state_digest=config['model_state_digest'],metric_core_sha256=config['tool_core_sha256'],
            plan_sha256=config['test_plan_sha256'],cache_sha256=digest(out/'correspondences.npz'),
            model_forwards=316,training=False,optimizer_constructed=False)
        write(out/'accuracy.json',result);adapter.state_audit(out/'test_state_audit.json',accessed)
        claim['status']='completed';claim['model_forwards']=316;write(out/'test_completion.json',claim)
        print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    except BaseException as e:
        write(out/'failure.json',dict(error=repr(e),completed=len(rows),traceback=traceback.format_exc(),test_consumed=True,no_automatic_retry=True))
        raise


def run_resources(config,out):
    out.mkdir(parents=True,exist_ok=False)
    claim_once(out/'resource_consumed.json',dict(method=config['method'],phase='module_val24_resources',test_images=False))
    # User explicitly disabled FPS after the exclusive-GPU gate rejected an
    # attempt BEFORE model/image access. Arithmetic counting needs no exclusivity.
    from registration_metrics import count_parameters,measure_flops,gpu_metadata
    torch.set_num_threads(4);torch.set_num_interop_threads(4)
    bundle=adapter.build(config,'cuda:0')
    parameters=count_parameters(bundle['model'])
    flops=measure_flops(bundle['model'],bundle['samples'],bundle['prepare_inputs'],bundle['forward_fn'],
        device='cuda:0',opaque_specs=bundle['opaque_specs'],opaque_ops_present=bundle['opaque_ops_present'])
    result=dict(parameters=parameters,flops=flops,speed=None,Speed='not_measured_user_disabled',
        sample_ids=[s.pair_id for s in bundle['samples']],metadata=bundle['metadata'],
        GPU=gpu_metadata(os.environ['CUDA_VISIBLE_DEVICES']),GPU_exclusivity_required_for_FLOPs=False,
        settings=dict(batch_size=1,FPS_enabled=False,cpu_threads=4,cv2_threads=1,AMP=False,TF32=False))
    write(out/'resources.json',result)
    adapter.state_audit(out/'resource_state_audit.json')
    print(json.dumps(dict(method=config['method'],Params_M=parameters['Params_M'],GFLOPs=flops['GFLOPs'],FPS='not_measured_user_disabled')),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--method',required=True,choices=['B0','B1','B2','B3']);p.add_argument('--phase',required=True,choices=['resources','test']);p.add_argument('--root',required=True);a=p.parse_args()
    manifest=json.loads(Path('execution_manifest.json').read_text())
    for name,h in manifest['files'].items():
        if digest(name)!=h:raise ValueError('Execution package changed '+name)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=manifest['GPU_uuid']:raise ValueError('GPU UUID differs')
    config=json.loads(Path(f'artifacts/module_test_e4_eight_metrics_20261205/{a.method}.json').read_text())
    toolkit=Path('artifacts/k4h1_independent_metrics_20261205/provided_toolkit').resolve();sys.path.insert(0,str(toolkit))
    if a.phase=='test':run_test(config,Path(a.root)/a.method/'test')
    else:run_resources(config,Path(a.root)/a.method/'resources')


if __name__=='__main__':main()
