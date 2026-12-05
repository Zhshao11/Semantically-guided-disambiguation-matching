"""One explicitly registered supplement of frozen historical K4/H1 checkpoints.

No training/optimizer. Writes ONLY to a new supplement directory. Original
source/checkpoints/config/test receipts are verified and never modified.
Correspondence replay is one newly disclosed observation, not a new test for
model selection. Resource measurement is a separate independent process.
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def read(p):
    return json.loads(Path(p).read_text())


def write(p, data):
    p=Path(p)
    if p.exists():
        raise FileExistsError('No overwrite: '+str(p))
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda:f.read(1024*1024), b''):h.update(c)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', required=True)
    parser.add_argument('--track', choices=['full','module'], required=True)
    parser.add_argument('--phase', choices=['correspondences','resources'], required=True)
    a=parser.parse_args();registration=Path(a.registration).resolve();reg=read(registration)
    if not reg['supplemental_metrics_authorized'] or reg['training_authorized'] or reg['optimizer_authorized']:
        raise PermissionError('Supplement-only authorization required')
    if a.phase not in reg['allowed_phases']:raise PermissionError(a.phase)
    root=Path(reg['historical_root']).resolve();os.chdir(root)
    sys.path.insert(0,str(root))
    import cv2
    import numpy as np
    import torch
    import scripts.run_k4h1_scratch as old
    from sdgm.os8044_reference.geomcore.evaluation import _mask_at as mask_at
    spec=importlib.util.spec_from_file_location('sdgm.eight_metric_reporting',registration.parent/'eight_metric_reporting.py')
    metrics=importlib.util.module_from_spec(spec);spec.loader.exec_module(metrics)
    for name, sha in reg['supplement_source_sha256'].items():
        if digest(registration.parent/name)!=sha:raise ValueError('Supplement source changed: '+name)
    manifest=read(root/'execution_source.json')
    if digest(root/'execution_source.json')!=reg['historical_source_manifest_sha256']:
        raise ValueError('Historical code identity changed')
    for path,sha in manifest['files'].items():
        if digest(root/path)!=sha:raise ValueError('Pinned historical source changed: '+path)
    cfg=read(root/'runs'/a.track/'locked_config.json')
    selection=read(root/'runs'/a.track/'best_selection.json')
    checkpoint=root/'runs'/a.track/'best.pt'
    expected=reg['tracks'][a.track]
    if digest(checkpoint)!=selection['checkpoint_sha256'] or selection['checkpoint_sha256']!=expected['checkpoint_sha256']:
        raise ValueError('Frozen checkpoint differs')
    if old.canonical_hash(cfg)!=expected['config_hash']:raise ValueError('Historical config differs')
    if not (root/'runs'/a.track/'training_finished.json').exists():raise ValueError('Incomplete training')
    run=registration.parent/'runs'/a.track/a.phase
    run.mkdir(parents=True,exist_ok=False)
    write(run/'admission.json',dict(registration_sha256=digest(registration),track=a.track,phase=a.phase,
        checkpoint_sha256=selection['checkpoint_sha256'],config_hash=expected['config_hash'],
        parent_test_freeze_sha256=digest(root/'runs'/a.track/'final/test_freeze.json'),
        started_unix=time.time(),pid=os.getpid(),training=False,optimizer=False,
        observation='additional fixed-checkpoint metric observation; disclosed; not selection or tuning'))
    torch.optim.Optimizer.__init__=lambda *a,**k:(_ for _ in ()).throw(PermissionError('Optimizer forbidden'))
    old.initialize(cfg)
    physical=os.environ['CUDA_VISIBLE_DEVICES']
    identity=subprocess.check_output(['nvidia-smi','-i',physical,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    if identity!=reg['GPU_uuid']:raise RuntimeError('GPU identity differs')
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model=old.ScratchK4H1(cfg).cuda();old.load_state(model,saved['model']);del saved
    model.requires_grad_(False).eval()
    before=old.object_digest(model.state_dict())
    active,groups,_=old.records(cfg);guard=old.ImageGuard(cfg,active)
    params=metrics.parameter_inventory(model)
    # All parameters are temporarily frozen for supplementary inference; retain
    # training inventory separately from frozen deployment runtime status.
    params['training_trainable_numel_from_original_receipt']=sum(read(root/'runs'/a.track/'initialization.json')['project_modules'].values())
    write(run/'parameter_inventory.json',params)
    if a.phase=='correspondences':
        guard.phase='test';data=old.make_data(cfg,active,'test')
        prior=[json.loads(s) for s in (root/'runs'/a.track/'final/test_records.jsonl').read_text().splitlines()]
        expected_ids=[r['pair_id'] for r in active['test']]
        if [r['pair_id'] for r in prior]!=expected_ids:raise ValueError('Frozen test order differs')
        write(run/'expected_pair_ids.json',expected_ids)
        rows=[];registration_rows=[];max_rmse_delta=0.;matrix_delta=0.;changed_success=0
        (run/'correspondences').mkdir()
        for i in range(len(data)):
            sample=data[i];inputs=old.tensors(sample)
            with torch.inference_mode():
                prediction=model.predict_tensors(*inputs,[sample['pair_id']])
                source,target,score,native=model.native_correspondences(prediction)
            # Prediction and all native decisions have completed BEFORE GT is read.
            fs,ft,fq,kept=metrics.common_filtered_correspondences(source,target,score,sample['valid0'],sample['valid1'])
            est=old.fit_prediction(source,target,score,sample,cfg)
            p=prediction
            isource=np.broadcast_to(p['source'][0].cpu().numpy()[:,None],p['candidate_xy'][0].shape).reshape(-1,2).copy()
            itarget=p['candidate_xy'][0].cpu().numpy().reshape(-1,2).copy()
            ivalid=p['candidate_valid'][0].cpu().numpy().reshape(-1).copy()
            # GT-free support of both initial endpoints; no GT-based pruning.
            ii=np.flatnonzero(ivalid)
            ivalid[ii]&=mask_at(isource[ii],sample['valid0']) & mask_at(itarget[ii],sample['valid1'])
            row=metrics.matching_record(sample['pair_id'],isource,itarget,ivalid,fs,ft,sample['matrix'])
            probes,truth=old.fixed_synthetic_probes(sample['matrix'],grid=(16,16),optical_mask=sample['valid0'],sar_aug_mask=sample['valid1'])
            measured=old.evaluate_transform(est['matrix'],probes,truth,thresholds=(3,5))
            previous=prior[i]
            if measured['solved']!=previous['solved']:
                raise RuntimeError('Supplement changed solved status; stop without tuning')
            if measured['solved']:
                delta=abs(measured['rmse_px']-previous['rmse_px']);max_rmse_delta=max(max_rmse_delta,delta)
                matrix_delta=max(matrix_delta,float(np.max(np.abs(np.asarray(est['matrix'])-np.asarray(previous['predicted_matrix'])))))
                if delta>reg['replay_max_abs_RMSE_difference_px']:
                    raise RuntimeError('Replay exceeds registered tolerance; stop without changing model')
            changed_success+=measured['success']['5']!=previous['success']['5']
            registration_rows.append(dict(pair_id=sample['pair_id'],solved=measured['solved'],rmse_px=measured['rmse_px']))
            row.update(parent_group=groups[sample['pair_id']],replay_rmse_px=measured['rmse_px'],original_rmse_px=previous['rmse_px'],
                       original_matches=previous['matches'],supplement_matches=len(fs))
            if previous['matches']!=len(fs):raise RuntimeError('Replay correspondence count differs')
            np.savez_compressed(run/'correspondences'/f'{i:04d}.npz',initial_source=isource,initial_target=itarget,
                initial_valid=ivalid,final_source=fs,final_target=ft,final_scores=fq,A_forward=sample['matrix'],
                pair_id=np.asarray(sample['pair_id']),kept_indices=kept)
            with (run/'matching_records.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            rows.append(row)
            if (i+1)%100==0 or i+1==len(data):print(json.dumps(dict(track=a.track,phase=a.phase,pairs=i+1,N=len(data))),flush=True)
        write(run/'matching_summary.json',metrics.summarize_matching(rows,expected_ids))
        write(run/'registration_summary.json',metrics.registration_columns(registration_rows,expected_ids))
        write(run/'replay_comparison.json',dict(N=len(data),max_abs_RMSE_difference_px=max_rmse_delta,
            max_abs_matrix_element_difference=matrix_delta,changed_SR5_pairs=changed_success,
            original_test_records_sha256=digest(root/'runs'/a.track/'final/test_records.jsonl')))
        if changed_success:raise RuntimeError('SR status changed; no automatic model/threshold adjustment')
    else:
        if old.other_processes():raise RuntimeError('Exclusive GPU required; no other process terminated')
        from torch.utils.flop_counter import FlopCounterMode
        from torch.utils._python_dispatch import TorchDispatchMode
        opcounts=collections.Counter()
        class Observe(TorchDispatchMode):
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                opcounts[str(func)]+=1
                return func(*args,**(kwargs or {}))
        flop_runs=[]
        # No real dataset image, teacher preprocessed at actual252 input size;
        # full native network executed, kernel FLOPs only, two fixed seeds.
        for seed in reg['flops_synthetic_seeds']:
            gen=torch.Generator(device='cuda').manual_seed(seed)
            v=torch.ones(1,256,256,device='cuda',dtype=torch.bool)
            x=torch.rand(1,1,256,256,device='cuda',generator=gen)
            y=torch.rand(1,1,256,256,device='cuda',generator=gen)
            with torch.inference_mode(),Observe(),FlopCounterMode(display=False) as mode:
                pred=model.predict_tensors(x,y,v,v,['synthetic/FLOPs/pair'])
            counts=mode.get_flop_counts()['Global']
            flop_runs.append(dict(seed=seed,FLOPs=mode.get_total_flops(),GFLOPs=mode.get_total_flops()/1e9,
                counted_operations={str(k):int(v) for k,v in counts.items()},
                coarse_valid=bool(pred['coarse_valid'][0])))
            del pred,x,y,v
        write(run/'FLOPs.json',dict(scope='complete native predict_tensors including public DINO teacher; synthetic image pair',
            count_convention='2 FLOPs/MAC; supported conv/matmul/attention kernels',input_shape=[1,1,256,256],
            teacher_input_shape=[1,3,252,252],measurement='synthetic supported-kernel operation count, not measured real-data total arithmetic',
            excludes='elementwise/norm/softmax/grid_sample/interpolation and QR/SVD/CPU scalar/selector/common RANSAC not included by torch counter; explicit partial-operator scope',
            observed_operation_calls=dict(opcounts),runs=flop_runs))
        # Separate speed from hooks/profiler. Fixed resource inputs from val only.
        guard.phase='val';spec=reg['tracks'][a.track]['timing_plan']
        lookup={r['pair_id']:r for r in active['val']}
        if not set(spec['pair_ids'])<=set(lookup):raise ValueError('Timing IDs outside current validation role')
        records=[lookup[i] for i in spec['pair_ids']]
        ds=old.OSPairs(cfg['dataset_root'],records,cfg['data'],'val',preload=True)
        samples=[ds[i] for i in range(len(ds))];measured=[]
        def e2e(sample):
            inputs=old.tensors(sample)
            with torch.inference_mode():
                pred=model.predict_tensors(*inputs,[sample['pair_id']])
                corr=model.native_correspondences(pred)
            est=old.fit_prediction(*corr[:3],sample,cfg)
            return inputs,pred,est
        for round_id in range(spec['rounds']):
            for sample in samples:
                if old.other_processes():raise RuntimeError('GPU exclusivity changed; measurement incomplete')
                for _ in range(spec['warmup_per_pair_per_round']):
                    warm=e2e(sample);del warm
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                for repeat in range(spec['repeats_per_pair_per_round']):
                    torch.cuda.synchronize();start=time.perf_counter()
                    inputs,pred,est=e2e(sample);torch.cuda.synchronize()
                    duration=(time.perf_counter()-start)*1000
                    solved=bool(est['success']);del pred,est
                    e1,e2=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    with torch.inference_mode():
                        e1.record();pred=model.predict_tensors(*inputs,[sample['pair_id']]);e2.record();e2.synchronize()
                    row=dict(pair_id=sample['pair_id'],round=round_id,repeat=repeat,E2E_ms=duration,
                        network_forward_ms=e1.elapsed_time(e2),solved=solved,
                        peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                        peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
                    measured.append(row)
                    with (run/'timing_records.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                    del pred,inputs
                if old.other_processes():raise RuntimeError('GPU exclusivity changed')
        elapsed=sum(r['E2E_ms'] for r in measured)/1000
        summary=dict(measurements=len(measured),input_pairs=len(samples),GPU_uuid=identity,physical_GPU=physical,
            CPU_exclusive=False,exclusive_GPU=True,resource_profile=spec['profile_id'],
            E2E_measured_pairs_per_second=len(measured)/elapsed,
            FPS_scope='completed timed pairs / sum of measured E2E durations; batch1 repeated latency trials, not pipelined throughput',
            timing_hooks_or_profiler=False,
            network_timer_limitation='native forward includes CPU scalar sync and float64 fitting; mixed execution not pure GPU operator sum',
            max_peak_allocated_MiB=max(r['peak_allocated_MiB'] for r in measured),
            max_peak_reserved_MiB=max(r['peak_reserved_MiB'] for r in measured))
        for key in ['E2E_ms','network_forward_ms']:
            values=[r[key] for r in measured]
            summary[key]=dict(median=float(np.median(values)),P90=float(np.quantile(values,.9)),mean=float(np.mean(values)))
        write(run/'timing_summary.json',summary)
    if before!=old.object_digest(model.state_dict()):raise RuntimeError('Parameter or buffer changed')
    if any(m.training for m in model.modules()) or any(p.grad is not None for p in model.parameters()):
        raise RuntimeError('Inference modes/gradients changed')
    if digest(checkpoint)!=expected['checkpoint_sha256']:raise RuntimeError('Original checkpoint changed')
    write(run/'completion.json',dict(status='complete',track=a.track,phase=a.phase,parameters_buffers_unchanged=True,
        all_eval=True,all_parameter_gradients_none=True,optimizer_constructed=False,updates=0,
        access=guard.summary(),finished_unix=time.time(),GPU_uuid=identity,
        torch=torch.__version__,numpy=np.__version__,opencv=cv2.__version__))
    print(json.dumps(dict(status='complete',track=a.track,phase=a.phase,output=str(run))),flush=True)


if __name__=='__main__':main()
