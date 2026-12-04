"""Read-only independent formal K4/H1 audit and paired K1/H1 comparison."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts.audit_four_branch_formal import dist
from scripts.summarize_cardinality_4x1 import paired_summary,additional_fixed_slots
from scripts.summarize_four_branch_localization import transitions,paired_bootstrap
from sdgm.cardinality_control import sha256
from sdgm.cardinality_formal_audit import validate_formal
from sdgm.cardinality_smoke_audit import parameter_group_changes
from sdgm.four_branch_formal_data import FullSampler,FullSplit
from sdgm.four_branch_smoke_audit import object_digest


def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(v) for v in Path(p).read_text().splitlines()]
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def error_and_status(records,stage):
    errors=[p[stage+'_error'] for p in records]
    return dict(pairs=len(records),success=sum(p[stage+'_success'] for p in records),valid=sum(p[stage+'_valid'] for p in records),
        invalid=sum(not p[stage+'_valid'] for p in records),missing_controls=sum(not p['valid_controls'] for p in records),
        nonfinite_matrices=sum(not np.isfinite(np.asarray(p[stage+'_transform'])).all() for p in records),
        finite_valid_error_gt3=sum(p[stage+'_valid'] and p[stage+'_error'] is not None and p[stage+'_error']>3 for p in records),
        error_px=dist(errors),success_rate=sum(p[stage+'_success'] for p in records)/len(records))


def paired_errors(old,new,stage):
    before=[];after=[]
    for p,q in zip(old,new):
        if all(t[stage+'_valid'] and t[stage+'_error'] is not None and math.isfinite(t[stage+'_error']) for t in [p,q]):
            before.append(p[stage+'_error']);after.append(q[stage+'_error'])
    delta=np.asarray(after)-np.asarray(before)
    return dict(both_valid_pairs=len(delta),total_pairs=len(old),definition='new4x1 minus reference1x1 on the explicitly both-valid subset; not the overall success denominator',
                reference_error_px=dist(before),new_error_px=dist(after),error_change_px=dist(delta.tolist()),
                improved=int((delta<0).sum()),unchanged=int((delta==0).sum()),worsened=int((delta>0).sum()))


def cost(records):
    fields=dict(full='full_inference_seconds_per_pair_amortized',local_and_fit='local_and_fit_seconds')
    result={key:dist([p['timing'][field] for p in records]) for key,field in fields.items()}
    for key,field in [('coarse','coarse_batch_seconds'),('projection','local_projection_batch_seconds')]:
        result[key]=dist([p['timing'][field]/p['timing']['batch_size'] for p in records])
    result['max_cuda_allocated_bytes']=max(p['peak_cuda_allocated_bytes'] for p in records)
    result['condition']='same batch2, synchronized CUDA wall time, shared frozen encoding/A-R candidates; training optimizer remains resident; decode/GT/disk excluded; prior fixed train monitor fine warmup; different shared-GPU execution times'
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=Path('artifacts/cardinality_4x1_formal_20261204'))
    args=parser.parse_args();root=args.root;run=root/'run';out=root/'analysis';out.mkdir(exist_ok=True)
    def forbid_optimizer(*a,**k):raise RuntimeError('Read-only audit cannot construct optimizer')
    torch.optim.Optimizer.__init__=forbid_optimizer
    completion=read(run/'completion.json');cfg=read(run/'locked_config.json');progress=completion['progress']
    canonical=read('configs/cardinality_4x1_20261203.json');singlecfg=read(cfg['ablation']['reference_single_config']);validate_formal(cfg,canonical,singlecfg)
    assert completion['status']=='complete_and_stopped' and progress['actual_updates']==5000 and progress['loops']<=7500
    assert progress['loops']==5000+progress['natural_skips']
    assert completion['counts']['main_step_hooks']==completion['scheduler']['last_epoch']==5000
    assert all(completion['counts'][key]==0 for key in ['amp_overflow_skips','other_failures','replay_updates','probe_updates'])
    assert completion['frozen_before']==completion['frozen_after'] and completion['sources_unchanged'] and not completion['denied'] and completion['sealed_reads']==0
    initial=torch.load(run/'initial.pt',map_location='cpu',weights_only=False)
    final=torch.load(run/'endpoint_5000.pt',map_location='cpu',weights_only=False)
    last=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
    prepared=torch.load(cfg['ablation']['prepared_initialization_path'],map_location='cpu',weights_only=False)
    zero=torch.load(cfg['ablation']['zero_initialization_path'],map_location='cpu',weights_only=False)
    assert sha256(cfg['ablation']['zero_initialization_path'])==cfg['ablation']['zero_initialization_sha256']
    assert sha256(cfg['ablation']['prepared_initialization_path'])==read('artifacts/cardinality_4x1_20261203/real_teacher_zero_update_check.json')['initial_checkpoint_sha256']
    assert initial['progress']==dict(loops=0,actual_updates=0,natural_skips=0) and not initial['optimizer']['state']
    assert initial['sampler']['epoch']==initial['sampler']['cursor']==0 and initial['sampler']['order']==[]
    assert object_digest(initial['model'])==object_digest(prepared['model'])==object_digest(zero['model'])
    assert object_digest(initial['rng'])==object_digest(prepared['rng'])==object_digest(zero['rng'])
    assert object_digest(initial['sampler'])==object_digest(zero['sampler'])
    assert final['model']['generator']['queries'].shape==(1,128) and final['model']['generator']['fixed_preferences'].shape==(1,3)
    assert torch.equal(final['model']['generator']['fixed_preferences'],initial['model']['generator']['fixed_preferences'])
    for key in ['model','optimizer','scheduler','sampler','progress']:assert object_digest(final[key])==object_digest(last[key]),key
    steps=[int(v['step']) for v in final['optimizer']['state'].values()];assert steps and min(steps)>0 and max(steps)==5000
    assert final['scheduler']['last_epoch']==5000 and final['progress']==progress
    frozen=read(run/'frozen_tensor_load_audit.json');assert frozen['all_exact'] and len(frozen['tensors'])==264
    assert frozen['state_sha256']==completion['frozen_before']
    assert all(t['exact'] and t['source_digest']==t['loaded_digest'] for t in frozen['tensors'])
    schedule=rows(run/'schedule.jsonl');training=rows(run/'training.jsonl');reference_schedule=rows('artifacts/cardinality_1x1_20261203/run/schedule.jsonl')
    assert len(schedule)==len(training)==progress['loops']
    sampler=FullSampler(7912,2,cfg['training']['sampler_seed']);counts=[0]*7912;actual=0;group_positive=Counter();query_positive=0
    comparison_fields=['indices','sample_ids','epoch','candidate_methods']
    for i,(s,t) in enumerate(zip(schedule,training)):
        epoch,ids=sampler.next();assert s['indices']==ids and s['epoch']==epoch and s['loops']==t['loops']==i+1
        for j in ids:counts[j]+=1
        if i<len(reference_schedule):
            for key in comparison_fields:assert s[key]==reference_schedule[i][key],(i,key)
            assert s['full_candidate_fingerprint']==reference_schedule[i]['full_candidate_fingerprint'],i
        assert s['candidate_fingerprint']==s['full_candidate_fingerprint'] and s['original_top1_indices'] is None
        assert len(s['source_ids'])==len(s['candidate_ids'])==2
        assert all(len(v)==144 for v in s['source_ids']) and all(len(point)==4 for pair in s['candidate_ids'] for point in pair)
        eligible=t['supervised_queries']>0 or t['distillation_samples']>0 or t['geometry_assignments']>0
        assert t['skipped']==(not eligible);actual+=int(eligible)
        assert t['actual_updates']==t['scheduler_last_epoch']==t['step_hooks']==actual and t['lr']==.001
        assert math.isfinite(t['loss'])
        q=t['query_gradients']['query_gradient_norm'];assert len(q)==1 and math.isfinite(q[0]);query_positive+=q[0]>0
        for name,v in t['gradient_groups'].items():assert v['finite'] and math.isfinite(v['norm']);group_positive[name]+=v['norm']>0
    assert object_digest(sampler.state_dict())==object_digest(final['sampler'])
    coverage=read(run/'data_coverage.json');assert coverage['presentations']==sum(counts) and coverage['distinct_samples']==sum(x>0 for x in counts)
    changes=read(run/'parameter_changes.json')
    for part,state in initial['model'].items():
        for name,value in state.items():
            delta=final['model'][part][name].double()-value.double();assert torch.isfinite(delta).all()
            key=part+'.'+name
            if key in changes['parameters']:np.testing.assert_allclose(float(delta.norm()),changes['parameters'][key]['l2'],atol=1e-12,rtol=1e-12)
    assert changes['queries_row_delta_l2'][0]>0
    module_changes=parameter_group_changes(changes,group_positive.keys())
    assert len(module_changes)==16 and all(v>0 for v in module_changes.values())
    write(out/'module_parameter_changes.json',module_changes)
    # Complete copied manifests are metadata only; no source image access.
    manifest_root=root/'data_manifests';trainrows=rows(manifest_root/'native256_train.jsonl');devrows=rows(manifest_root/'native256_val.jsonl')
    assert len(trainrows)==7912 and len(devrows)==952 and len({r['family_id'] for r in trainrows})==1976 and len({r['family_id'] for r in devrows})==238
    for field in ['sample_id','family_id','joint_pixel_sha256']:
        assert not ({r[field] for r in trainrows}&{r[field] for r in devrows}),field
    assert sha256(manifest_root/'native256_train.jsonl')==cfg['data']['train_manifest_sha256']
    assert sha256(manifest_root/'native256_val.jsonl')==cfg['data']['development_manifest_sha256']
    allowed_images={str(Path(r[side+'_path'])) for r in trainrows+devrows for side in ['optical','sar']}
    actual_images={p for p in completion['opened_data_paths'] if Path(p).suffix.lower() in ['.png','.jpg','.jpeg','.tif','.tiff']}
    assert actual_images==allowed_images
    assert coverage['sample_counts']=={r['sample_id']:counts[i] for i,r in enumerate(trainrows)}
    family_counts=Counter()
    for r,n in zip(trainrows,counts):family_counts[r['family_id']]+=n
    assert dict(family_counts)==coverage['family_counts']
    # Evaluation comparisons and independent pixel projection recomputation.
    new=rows(run/'evaluation/development_5000.jsonl');zero_eval=rows(run/'evaluation/development_0000.jsonl')
    old=rows('artifacts/cardinality_1x1_20261203/run/evaluation/development_5000.jsonl')
    archived_root=Path('artifacts/four_branch_localization_20261203/run/evaluation');archived=rows(archived_root/'pairs.jsonl')
    assert len(new)==len(old)==len(archived)==len(zero_eval)==952
    assert len({r['source_group_id'] for r in new})==238
    for index,(record,baseline,source,z) in enumerate(zip(new,old,archived,zero_eval)):
        for key in ['sample_id','source_group_id','domain_fingerprint']:assert record[key]==baseline[key]==source[key]==z[key],(index,key)
        assert record['full_candidate_fingerprint']==record['candidate_fingerprint']==baseline['full_candidate_fingerprint']==z['full_candidate_fingerprint']
        path=run/'evaluation'/record['diagnostic_arrays'];assert sha256(path)==record['arrays_sha256']
        with np.load(path,allow_pickle=False) as p:a={k:p[k] for k in p.files}
        assert a['candidate_xy'].shape==(144,4,2) and a['candidate_valid'].shape==(144,4)
        assert a['selected_valid'].shape==a['selected_candidate'].shape==(144,)
        accepted=a['selected_valid'];choices=a['selected_candidate'];assert np.all(choices[~accepted]==-1)
        assert np.all((choices[accepted]>=0)&(choices[accepted]<4))
        assert np.all(a['candidate_valid'][np.where(accepted)[0],choices[accepted]])
        with np.load(archived_root/source['diagnostic_arrays'],allow_pickle=False) as p:
            controls=p['control_xy'].astype(float);keep=p['control_valid'];gt=p['gt_transform'].astype(float)
        truth=controls@gt[:2,:2].T+gt[:2,2]
        assert record['valid_controls']==int(keep.sum())
        for stage in ['coarse','final']:
            valid=record[stage+'_valid'];error=record[stage+'_error'];matrix=np.asarray(record[stage+'_transform'],float)
            if valid:
                assert np.isfinite(matrix).all() and keep.any()
                prediction=controls@matrix[:,:2].T+matrix[:,2]
                computed=float(np.sqrt(np.mean(np.sum((prediction[keep]-truth[keep])**2,axis=-1))))
                np.testing.assert_allclose(computed,error,atol=1e-9,rtol=1e-9)
            else:assert error is None
            assert record[stage+'_success']==bool(valid and error is not None and error<=3)
        if 'fit_accepted' in a:
            assert not (a['fit_accepted']&~a['local_valid']).any() and not (a['backend_inliers']&~a['fit_accepted']).any()
            assert not (a['fit_accepted']&(a['local_probability']<.5)).any()
    paired=paired_summary(old,new)
    own_before=np.asarray([p['coarse_success'] for p in new],bool);own_after=np.asarray([p['final_success'] for p in new],bool)
    own=dict(**transitions(own_before,own_after),bootstrap=paired_bootstrap(own_before[:,None],own_after[:,None],[p['source_group_id'] for p in new],2026112904,2000))
    error_tables={stage:{'reference1x1':error_and_status(old,stage),'new4x1':error_and_status(new,stage),'paired_both_valid':paired_errors(old,new,stage)} for stage in ['coarse','final']}
    cost_report=dict(reference1x1=cost(old),new4x1=cost(new),
        same_trainable_parameter_count=True,trainable_parameters=sum(p['numel'] for p in read(run/'initialization_receipt.json')['trainable']),
        inference_time_ratio_descriptive_only=cost(new)['full']['mean']/cost(old)['full']['mean'],
        training_seconds=completion['seconds'],reference1x1_training_seconds=read('artifacts/cardinality_1x1_20261203/run/completion.json')['seconds'],
        warning='Different shared-GPU execution times, no causal hardware speedup claim; same update count does not mean same compute')
    result=dict(status='readonly_audit_passed',execution_commit=read(run/'execution_source.json')['execution_commit'],progress=progress,counts=completion['counts'],
        fresh_zero_shared_model_and_empty_optimizer=True,same_first5000_full_candidate_and_sample_schedule=True,
        frozen_exact_state_tensors=264,frozen_unchanged=True,query_positive_gradient_batches=query_positive,
        module_positive_gradient_batches=dict(group_positive),module_parameter_changes=module_changes,query_parameter_delta_l2=changes['queries_row_delta_l2'],
        optimizer_state_count=len(steps),optimizer_step_min=min(steps),optimizer_step_max=max(steps),coverage=coverage,
        checkpoint_sha256={name:sha256(run/name) for name in ['initial.pt','endpoint_5000.pt','last.pt']},
        zero_coarse_success=sum(r['coarse_success'] for r in zero_eval),paired=paired,error_tables=error_tables,cost=cost_report,
        new_coarse_to_final=own,fit_failure_reasons=dict(Counter(p['fit_status'] for p in new)),
        fixed4x4_context_only=additional_fixed_slots(archived,new),
        sealed_reads=0,extra_optimizer_updates=0,extra_inference_or_fits_during_audit=0,
        recovery_claim='Prior real smoke continuation agrees within predeclared tolerance; no bitwise continuation claim; formal serialization reload checked; formal resume not exercised')
    write(out/'summary.json',result)
    write(out/'bootstrap_config.json',dict(seed=2026112904,replicates=2000,unit='source_group_id',source_groups=238,percentiles=[2.5,97.5],
                                         primary_endpoint='final_success_rate_difference_4x1_minus1x1',one_model_seed=True))
    per_pair=[]
    for a,b in zip(old,new):
        record=dict(sample_id=a['sample_id'],source_group_id=a['source_group_id'],domain_fingerprint=a['domain_fingerprint'])
        for stage in ['coarse','final']:
            record.update({stage+'_1x1_error':a[stage+'_error'],stage+'_4x1_error':b[stage+'_error'],stage+'_1x1_success':a[stage+'_success'],
                           stage+'_4x1_success':b[stage+'_success'],stage+'_transition':('success' if a[stage+'_success'] else 'failure')+'_to_'+('success' if b[stage+'_success'] else 'failure')})
        per_pair.append(record)
    (out/'paired_results.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False,allow_nan=False)+'\n' for p in per_pair))
    with (out/'paired_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,list(per_pair[0]),lineterminator='\n');writer.writeheader();writer.writerows(per_pair)
    print(json.dumps(dict(status=result['status'],progress=progress,paired=paired,query_delta=changes['queries_row_delta_l2'])),flush=True)


if __name__=='__main__':main()
