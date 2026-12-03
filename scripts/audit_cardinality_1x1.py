"""Read-only independent1x1 training audit and matched4x4 comparison."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from scripts.audit_four_branch_formal import dist
from scripts.summarize_four_branch_localization import paired_bootstrap,transitions
from sdgm.four_branch_formal_data import FullSampler
from sdgm.four_branch_smoke_audit import object_digest


def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()]
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('artifacts/cardinality_1x1_20261203'));args=p.parse_args()
    root=args.root;run=root/'run';out=root/'analysis';out.mkdir(exist_ok=True)
    def forbidden(*a,**kw):raise RuntimeError('Read-only audit cannot construct an optimizer')
    torch.optim.Optimizer.__init__=forbidden
    c=read(run/'completion.json');cfg=read(run/'locked_config.json');progress=c['progress']
    assert c['status']=='complete_and_stopped' and progress['actual_updates']==5000 and progress['loops']<=7500
    assert progress['loops']==5000+progress['natural_skips'] and c['counts']['main_step_hooks']==c['scheduler']['last_epoch']==5000
    assert c['counts']['other_failures']==c['counts']['amp_overflow_skips']==c['counts']['replay_updates']==c['counts']['probe_updates']==0
    assert c['frozen_before']==c['frozen_after'] and c['sources_unchanged'] and not c['denied'] and c['sealed_reads']==0
    initial=torch.load(run/'initial.pt',map_location='cpu',weights_only=False);final=torch.load(run/'endpoint_5000.pt',map_location='cpu',weights_only=False)
    assert initial['progress']['actual_updates']==0 and not initial['optimizer']['state']
    zero_path=Path(cfg['ablation']['zero_initialization_path']);assert sha(zero_path)==cfg['ablation']['zero_initialization_sha256']
    zero=torch.load(zero_path,map_location='cpu',weights_only=False);assert zero['progress']['actual_updates']==0 and not zero['optimizer']['state']
    for part in initial['model']:
        for name,value in initial['model'][part].items():
            target=zero['model'][part][name]
            if part=='generator' and name in ['queries','fixed_preferences']:target=target[:1]
            assert torch.equal(value,target),(part,name)
    assert final['model']['generator']['queries'].shape==(1,128)
    assert final['model']['generator']['fixed_preferences'].shape==(1,3)
    opt_steps=[int(v['step']) for v in final['optimizer']['state'].values()];assert opt_steps and max(opt_steps)==5000 and min(opt_steps)>0
    assert final['scheduler']['last_epoch']==5000 and final['progress']==progress
    old_schedule=rows(Path('artifacts/four_branch_formal_20261203/run/schedule.jsonl'));schedule=rows(run/'schedule.jsonl');training=rows(run/'training.jsonl')
    assert len(schedule)==len(training)==progress['loops']
    sampler=FullSampler(7912,2,cfg['training']['sampler_seed']);query_positive=0;group_positive=Counter();sample_counts=[0]*7912;actual=0
    for i,(s,t) in enumerate(zip(schedule,training)):
        epoch,indices=sampler.next();assert s['epoch']==epoch and s['indices']==indices and s['loops']==t['loops']==i+1
        for index in indices:sample_counts[index]+=1
        if i<len(old_schedule):
            old=old_schedule[i]
            for key in ['indices','sample_ids','epoch','candidate_methods']:assert s[key]==old[key],(i,key)
            assert s['full_candidate_fingerprint']==old['candidate_fingerprint'],i
        assert len(s['original_top1_indices'])==2 and all(len(x)==144 for x in s['original_top1_indices'])
        assert all(0<=v<4 for x in s['original_top1_indices'] for v in x)
        eligible=t['supervised_queries']>0 or t['distillation_samples']>0 or t['geometry_assignments']>0
        assert t['skipped']==(not eligible);actual+=int(eligible)
        assert t['actual_updates']==t['scheduler_last_epoch']==t['step_hooks']==actual and t['lr']==.001
        assert math.isfinite(t['loss']);q=t['query_gradients']['query_gradient_norm'];assert len(q)==1 and math.isfinite(q[0]);query_positive+=q[0]>0
        for key,value in t['gradient_groups'].items():assert value['finite'];group_positive[key]+=value['norm']>0
    assert object_digest(sampler.state_dict())==object_digest(final['sampler'])
    coverage=read(run/'data_coverage.json');assert coverage['presentations']==sum(sample_counts) and coverage['distinct_samples']==sum(x>0 for x in sample_counts)
    changes=read(run/'parameter_changes.json')
    for part,state in initial['model'].items():
        for name,value in state.items():
            delta=final['model'][part][name].double()-value.double();assert torch.isfinite(delta).all()
            if part+'.'+name in changes['parameters']:np.testing.assert_allclose(float(delta.norm()),changes['parameters'][part+'.'+name]['l2'],atol=1e-12,rtol=1e-12)
    assert changes['queries_row_delta_l2'][0]>0
    oldfine_root=Path('artifacts/four_branch_localization_20261203/run/evaluation');oldfine=rows(oldfine_root/'pairs.jsonl')
    val=rows(run/'evaluation/development_5000.jsonl');zero_eval=rows(run/'evaluation/development_0000.jsonl');assert len(val)==len(zero_eval)==len(oldfine)==952
    oldcoarse=np.array([r['coarse_success'] for r in oldfine]);oldfinal=np.array([r['final_success'] for r in oldfine])
    coarse=np.array([r['coarse_success'] for r in val]);fine=np.array([r['final_success'] for r in val]);families=[r['source_group_id'] for r in val]
    assert len(set(families))==238
    for i,(r,old) in enumerate(zip(val,oldfine)):
        assert r['sample_id']==old['sample_id'] and r['source_group_id']==old['source_group_id'] and r['domain_fingerprint']==old['domain_fingerprint']
        assert r['coarse_success']==(r['coarse_valid'] and r['coarse_error'] is not None and r['coarse_error']<=3)
        assert r['final_success']==(r['final_valid'] and r['final_error'] is not None and r['final_error']<=3)
        path=run/'evaluation'/r['diagnostic_arrays'];assert sha(path)==r['arrays_sha256']
        with np.load(path,allow_pickle=False) as p:arr={k:p[k] for k in p.files}
        assert arr['candidate_xy'].shape==(144,1,2) and arr['candidate_valid'].shape==(144,1) and arr['coarse_transform'].shape==(2,3)
        with np.load(oldfine_root/old['diagnostic_arrays'],allow_pickle=False) as p:controls=p['control_xy'].astype(float);keep=p['control_valid'];gt=p['gt_transform'].astype(float)
        for stage in ['coarse','final']:
            if not r[stage+'_valid']:assert r[stage+'_error'] is None;continue
            m=np.asarray(r[stage+'_transform'],float);pred=controls@m[:,:2].T+m[:,2];truth=controls@gt[:2,:2].T+gt[:2,2]
            error=np.sqrt(np.mean(np.sum((pred[keep]-truth[keep])**2,-1)))
            np.testing.assert_allclose(error,r[stage+'_error'],atol=1e-9,rtol=1e-9)
        if 'fit_accepted' in arr:
            assert not (arr['fit_accepted']&~arr['local_valid']).any() and not (arr['backend_inliers']&~arr['fit_accepted']).any()
            assert not (arr['fit_accepted']&(arr['local_probability']<.5)).any()
    contrasts=[]
    for stage,reference,target in [('coarse',oldcoarse,coarse),('final',oldfinal,fine)]:
        repeated=np.repeat(target[:,None],4,axis=1)
        boot=paired_bootstrap(reference,repeated,families,2026112904,2000)
        for h in range(4):contrasts.append(dict(stage=stage,original4x4_slot=h+1,reference_success=int(reference[:,h].sum()),single1x1_success=int(target.sum()),**transitions(reference[:,h],target),difference_pp=100*float(target.mean()-reference[:,h].mean()),interval95_pp=boot['interval95_pp'][h]))
    ownboot=paired_bootstrap(coarse[:,None],fine[:,None],families,2026112904,2000)
    report=dict(status='readonly_audit_passed',execution_commit=read(run/'execution_source.json')['execution_commit'],progress=progress,
        independent_training=True,no_trained_state_reused=True,all_shared_initial_values_equal_4x4_zero=True,query_positive_gradient_batches=query_positive,
        major_module_positive_gradient_batches=dict(group_positive),query_parameter_delta_l2=changes['queries_row_delta_l2'],optimizer_tensor_count=len(opt_steps),optimizer_step_min=min(opt_steps),optimizer_step_max=max(opt_steps),
        same_training_sample_augmentation_and_full_candidate_schedule=True,coverage=coverage,frozen_unchanged=True,
        zero_coarse_success=sum(r['coarse_success'] for r in zero_eval),coarse_success=int(coarse.sum()),coarse_success_rate=float(coarse.mean()),
        fine_success=int(fine.sum()),fine_success_rate=float(fine.mean()),coarse_valid=sum(r['coarse_valid'] for r in val),fine_valid=sum(r['final_valid'] for r in val),
        coarse_error_px=dist([r['coarse_error'] for r in val]),fine_error_px=dist([r['final_error'] for r in val]),
        coarse_to_fine=transitions(coarse,fine),coarse_to_fine_interval95_pp=ownboot['interval95_pp'][0],
        original4x4_coarse_slots=oldcoarse.sum(0).tolist(),original4x4_final_slots=oldfinal.sum(0).tolist(),
        original4x4_coarse_union_upper_bound=int(oldcoarse.any(1).sum()),original4x4_final_union_upper_bound=int(oldfinal.any(1).sum()),
        paired_contrasts=contrasts,failure_reasons=dict(Counter(r['fit_status'] for r in val)),
        localization_completed_pairs=sum(r['localization_completed'] for r in val),
        primary_reference_slot_prespecified=1,single_query_preference=[.6,.1,.3],joint_cardinality_ablation_only=True,
        checkpoint_sha256={name:sha(run/name) for name in ['initial.pt','endpoint_5000.pt','last.pt']},
        peak_evaluation_cuda_bytes=max(r['peak_cuda_allocated_bytes'] for r in val),
        inference_seconds_per_pair=dist([r['timing']['full_inference_seconds_per_pair_amortized'] for r in val]),
        updates_outside_main_chain=0,original4x4_results_reused_without_retraining=True,params_and_buffers_and_public_domain_unchanged=True)
    write(out/'summary.json',report)
    write(out/'bootstrap_config.json',dict(seed=2026112904,replicates=2000,unit='source_group_id',families=238,interval=[2.5,97.5],paired=True))
    with (out/'paired_results.jsonl').open('w') as f:
        for r,old in zip(val,oldfine):f.write(json.dumps(dict(sample_id=r['sample_id'],source_group_id=r['source_group_id'],single_coarse_error=r['coarse_error'],single_fine_error=r['final_error'],single_coarse_success=r['coarse_success'],single_fine_success=r['final_success'],original4x4_coarse_error=old['coarse_error'],original4x4_fine_error=old['final_error'],original4x4_coarse_success=old['coarse_success'],original4x4_fine_success=old['final_success']),allow_nan=False)+'\n')
    print(json.dumps(dict(status=report['status'],coarse_success=report['coarse_success'],fine_success=report['fine_success'],fine_valid=report['fine_valid'],progress=progress,query_delta=changes['queries_row_delta_l2'])))


if __name__=='__main__':main()
