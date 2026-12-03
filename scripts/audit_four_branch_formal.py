"""Read-only formal-run audit and fixed endpoint tables; no model/optimizer execution."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from sdgm.affine_hypothesis_pool import stable_seed
from sdgm.raw_tiles import sample_seed
from sdgm.four_branch_formal_data import FullSampler
from sdgm.four_branch_smoke_audit import object_digest


def read(path):return json.loads(path.read_text())
def rows(path):return [json.loads(line) for line in path.read_text().splitlines()]
def write(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def dist(values,total=None):
    finite=[float(v) for v in values if v is not None and math.isfinite(v)]
    n=len(values) if total is None else total
    unavailable=n-len(finite)
    if not finite:return dict(total=n,available=0,unavailable=n,mean=None,median=None,p90=None,p95=None,overall_mean='+inf' if n else None,overall_median='+inf' if n else None,overall_p90='+inf' if n else None,overall_p95='+inf' if n else None)
    a=sorted(finite+[float('inf')]*unavailable)
    def quantile(q):
        x=q*(len(a)-1);lo=math.floor(x);hi=math.ceil(x)
        if not math.isfinite(a[hi]):return '+inf'
        return a[lo]+(a[hi]-a[lo])*(x-lo)
    return dict(total=n,available=len(finite),unavailable=unavailable,
        mean=float(np.mean(finite)),median=float(np.median(finite)),p90=float(np.quantile(finite,.9)),p95=float(np.quantile(finite,.95)),
        overall_mean='+inf' if unavailable else float(np.mean(finite)),overall_median=quantile(.5),overall_p90=quantile(.9),overall_p95=quantile(.95))


def vectors(records,baseline=False):
    if baseline:
        e=[r['baseline_hard_rmse_px'] for r in records];v=[r['baseline_valid'] for r in records];f=[r['baseline_finite'] for r in records]
    else:
        e=[[b['hard_gt']['rmse_px'] if b['hard_gt'] else None for b in r['branches']] for r in records]
        v=[[b['hard_valid'] for b in r['branches']] for r in records];f=[[b['hard_affine_finite'] for b in r['branches']] for r in records]
    errors=np.array([[float('inf') if x is None else x for x in row] for row in e])
    valid=np.array(v,dtype=bool)&np.array(f,dtype=bool)
    success=valid & np.isfinite(errors)&(errors<=3.)
    return errors,valid,np.array(f,dtype=bool),success


def performance(records,method,baseline=False):
    e,v,f,s=vectors(records,baseline);n=len(records);result=[]
    for h in range(4):
        values=[float(x) if math.isfinite(x) else None for x in e[:,h]]
        result.append(dict(method=method,slot=h+1,pairs=n,success=int(s[:,h].sum()),success_rate=float(s[:,h].mean()),
            valid=int(v[:,h].sum()),validity_rate=float(v[:,h].mean()),invalid=int((~v[:,h]).sum()),
            failures=int((~s[:,h]).sum()),nonfinite_affines=int((~f[:,h]).sum()),missing_controls=sum(r['valid_controls']==0 for r in records),
            hard_error_px=dist(values)))
    return result


def complementarity(records):
    e,v,f,s=vectors(records);n=len(records);any_success=s.any(1);counts=s.sum(0);best=int(counts.argmax())
    minimum=e.min(1);both=np.isfinite(e[:,0])&np.isfinite(minimum)
    improvements=np.subtract(e[:,0],minimum,out=np.full(len(e),np.nan),where=both)
    return dict(pairs=n,success_by_slot=counts.tolist(),any_success_count=int(any_success.sum()),any_success_rate=float(any_success.mean()),
        unique_success_by_slot=[int((s[:,h]&~np.delete(s,h,axis=1).any(1)).sum()) for h in range(4)],
        set_coverage_gain_vs_branch1=int((any_success&~s[:,0]).sum()),best_fixed_slot_descriptive=best+1,
        set_coverage_gain_vs_best_fixed=int((any_success&~s[:,best]).sum()),
        finite_min_error_improvement_vs_branch1_px=dist(improvements[both].tolist()),
        positive_finite_improvement_pairs=int(((improvements>0)&both).sum()),
        minimum_recovers_invalid_branch1=int((~np.isfinite(e[:,0])&np.isfinite(e.min(1))).sum()),
        pair_rows=[dict(sample_id=r['sample_id'],success=s[i].tolist(),any_success=bool(any_success[i]),
            branch1_rmse_px=float(e[i,0]) if np.isfinite(e[i,0]) else None,
            minimum_rmse_px=float(e[i].min()) if np.isfinite(e[i].min()) else None,
            improvement_px=float(improvements[i]) if both[i] else None) for i,r in enumerate(records)],
        interpretation='Offline set upper bound; no final selector; fixed-slot best is descriptive, not selected output')


def paired(reference,target):
    assert [r['sample_id'] for r in reference]==[r['sample_id'] for r in target]
    be,bv,bf,bs=vectors(reference,True);ne,nv,nf,ns=vectors(target)
    return [dict(original_slot=b+1,new_slot=h+1,paired=len(reference),
        both_success=int((bs[:,b]&ns[:,h]).sum()),original_success_new_failure=int((bs[:,b]&~ns[:,h]).sum()),
        original_failure_new_success=int((~bs[:,b]&ns[:,h]).sum()),both_failure=int((~bs[:,b]&~ns[:,h]).sum()),
        finite_error_reduction_px=dist([(float(be[i,b]-ne[i,h]) if np.isfinite(be[i,b]) and np.isfinite(ne[i,h]) else None) for i in range(len(reference))]))
        for b in range(4) for h in range(4)]


def mechanisms(records):
    pairs=[]
    for j in range(6):
        source=[r['pairwise'][j]['source_selection_agreement'] for r in records]
        edge=[r['pairwise'][j]['edge_jaccard'] for r in records]
        transforms=[r['pairwise'][j]['transform_rmse_px'] if r['pairwise'][j]['transform_available'] else None for r in records]
        pairs.append(dict(branches=records[0]['pairwise'][j]['branches'],source_agreement=dist(source),edge_jaccard=dist(edge),transform_rmse_px=dist(transforms)))
    branches=[]
    for h in range(4):
        bs=[r['branches'][h] for r in records]
        metrics={}
        for key in ['soft_gt','hard_gt','soft_hard']:
            metrics[key]=dist([b[key]['rmse_px'] if b[key] else None for b in bs])
        for key in ['max_candidate_probability','null_probability']:
            metrics[key+'_pair_means']=dist([b[key]['mean'] for b in bs])
        for fit in ['soft_support_and_coverage','hard_support_and_coverage']:
            metrics[fit]={key:dist([b[fit].get(key) for b in bs]) for key in ['effective_sources','distinct_sources','accepted_sources','total_weight','source_coverage','target_coverage']}
        metrics['responsibility_soft_rmse_px']=dist([b['responsibility_soft_rmse_px'] for b in bs])
        metrics['soft_success_count']=sum(b['soft_gt'] is not None and b['soft_gt']['rmse_px']<=3 for b in bs)
        metrics['soft_valid_count']=sum(b['soft_valid'] and b['soft_affine_finite'] for b in bs)
        branches.append(dict(branch=h+1,reject_fraction=dist([b['reject_fraction'] for b in bs]),accepted_sources=dist([b['accepted_sources'] for b in bs]),**metrics))
    return dict(winner_counts=[sum(r['winner']==h for r in records) for h in range(4)],no_geometry_assignment=sum(r['winner']<0 for r in records),branches=branches,pairwise=pairs,
        nonfinite_diagnostic_fields=sum(len(r['nonfinite_diagnostic_fields']) for r in records))


def timing(records):
    # Each JSON row contains batch-level time, so take each batch once.
    batch=[r for i,r in enumerate(records) if i%r['timing']['batch_size']==0 and not r['timing']['first_batch_warmup']]
    return {key:dist([r['timing'][key]/r['timing']['batch_size'] if r['timing'][key] is not None else None for r in batch])
        for key in ['new_hypothesis_seconds','semantic_provider_seconds','generator_seconds','shared_prepare_and_loss_metric_overhead_seconds','baseline_seconds']}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run=args.run;out=args.output;out.mkdir(parents=True,exist_ok=True)
    def forbidden_optimizer(*args,**kwargs):raise RuntimeError('Read-only audit cannot construct an optimizer')
    torch.optim.Optimizer.__init__=forbidden_optimizer
    completion=read(run/'completion.json');assert completion['status']=='complete'
    p=completion['progress'];counts=completion['counts'];assert p['actual_updates']==5000 and p['loops']<=7500
    assert p['loops']==p['actual_updates']+p['natural_skips'] and counts['main_step_hooks']==5000
    assert counts['amp_overflow_skips']==counts['other_failures']==counts['probe_updates']==0
    assert completion['scheduler']['last_epoch']==5000 and completion['frozen_before']==completion['frozen_after']
    assert not completion['denied_data_reads'] and completion['sources_unchanged']
    cfg=read(run/'locked_config.json');train=rows(run/'training.jsonl');schedule=rows(run/'schedule.jsonl')
    manifests=read(run/'locked_manifests.json');coverage=read(run/'data_coverage.json')
    sampler=FullSampler(len(manifests['train']),2,cfg['training']['sampler_seed']);stream='0'*64
    parent=read(Path(cfg['parent_data_config']))
    visits=[0]*len(manifests['train']);wins=np.zeros(4,dtype=int);positive_queries=np.zeros(4,dtype=int);group_positive={}
    previous_updates=0
    for i,(t,s) in enumerate(zip(train,schedule)):
        assert t['loops']==s['loops']==i+1 and t['actual_updates']==t['step_hooks']==t['scheduler_last_epoch']
        epoch,ids=sampler.next();assert ids==s['indices'] and epoch==s['epoch']
        expected_ids=[manifests['train'][j]['sample_id'] for j in ids]
        assert s['sample_ids']==expected_ids
        assert s['families']==[manifests['train'][j]['family_id'] for j in ids]
        assert s['transform_seeds']==[sample_seed(parent['seed'],'train_epoch',sid,epoch) for sid in expected_ids]
        policy=cfg['candidate_policy']
        assert s['candidate_methods']==['A' if stable_seed(policy['choice_seed'],sid,dict(namespace='generator_choice',**policy['context']))/2**64<policy['A_probability'] else 'R' for sid in expected_ids]
        for index in ids:visits[index]+=1
        d={k:v for k,v in s.items() if k!='stream_digest'}
        stream=hashlib.sha256((stream+json.dumps(d,sort_keys=True,separators=(',',':'))).encode()).hexdigest()
        assert stream==s['stream_digest']==t['stream_digest']
        eligible=(t['supervised_queries']>0 or t['geometry_assignments']>0 or t['distillation_samples']>0)
        assert t['skipped']==(not eligible)
        assert t['actual_updates']==previous_updates+int(eligible)
        previous_updates=t['actual_updates']
        assert t['lr']==.001 and math.isfinite(t['loss'])
        q=np.array(t['query_gradients']['query_gradient_norm']);assert np.isfinite(q).all();positive_queries+=q>0
        wins+=np.array(t['wins'])
        for key,value in t['gradient_groups'].items():
            assert value['finite'] and math.isfinite(value['norm'])
            group_positive[key]=group_positive.get(key,0)+int(value['norm']>0)
    assert len(train)==len(schedule)==p['loops'] and stream==completion['stream_digest']
    assert coverage['sample_counts']=={row['sample_id']:count for row,count in zip(manifests['train'],visits)}
    assert coverage['presentations']==sum(visits) and coverage['distinct_samples']==sum(x>0 for x in visits)
    family_counts={row['family_id']:0 for row in manifests['train']}
    for row,count in zip(manifests['train'],visits):family_counts[row['family_id']]+=count
    assert family_counts==coverage['family_counts']
    assert coverage['distinct_families']==sum(x>0 for x in family_counts.values())
    assert coverage['unvisited_samples']==[row['sample_id'] for row,count in zip(manifests['train'],visits) if not count]
    assert coverage['unvisited_families']==[family for family,count in family_counts.items() if not count]
    checkpoints={name:torch.load(run/name,map_location='cpu',weights_only=False) for name in ['initial.pt','endpoint_5000.pt','last.pt']}
    initial=checkpoints['initial.pt'];endpoint=checkpoints['endpoint_5000.pt'];last=checkpoints['last.pt']
    assert initial['progress']['actual_updates']==0 and initial['optimizer']['state']=={}
    assert endpoint['progress']==last['progress']==p and endpoint['sources']==initial['sources']
    assert initial['config']==endpoint['config']==cfg and initial['frozen_state_hashes']==endpoint['frozen_state_hashes']==completion['frozen_before']
    assert torch.equal(initial['model']['generator']['fixed_preferences'],endpoint['model']['generator']['fixed_preferences'])
    assert object_digest(endpoint['model'])==object_digest(last['model'])
    assert object_digest(endpoint['optimizer'])==object_digest(last['optimizer'])
    assert object_digest(endpoint['sampler'])==object_digest(sampler.state_dict())
    assert endpoint['scheduler']['last_epoch']==5000
    receipt=read(run/'initialization_receipt.json')
    group=endpoint['optimizer']['param_groups'][0]
    assert len(group['params'])==receipt['trainable_tensor_count']==73
    assert group['lr']==.001 and group['weight_decay']==.0001 and not group['foreach'] and not group['fused']
    optimizer_steps_by_name={name:int(endpoint['optimizer']['state'][index]['step']) if index in endpoint['optimizer']['state'] else 0
        for name,index in zip(receipt['optimizer_groups'][0]['names'],group['params'])}
    opt_steps=[int(v['step']) for v in endpoint['optimizer']['state'].values()]
    assert all(0<x<=5000 for x in opt_steps)
    deltas={}
    for part in initial['model']:
        for name,value in initial['model'][part].items():
            d=endpoint['model'][part][name].double()-value.double();assert torch.isfinite(d).all()
            deltas[part+'.'+name]=dict(l2=float(d.norm()),maximum=float(d.abs().max()))
    qdelta=(endpoint['model']['generator']['queries'].double()-initial['model']['generator']['queries'].double()).norm(dim=-1).tolist();assert all(v>0 for v in qdelta)
    audit=dict(status='passed',execution_commit=read(run/'execution_source.json')['execution_commit'],progress=p,counts=counts,
        schedule_reproduced=True,coverage=coverage,all_frozen_hashes_unchanged=True,
        query_positive_gradient_batches=positive_queries.tolist(),module_positive_gradient_batches=group_positive,
        query_parameter_delta_l2=qdelta,parameter_deltas=deltas,cumulative_wins=wins.tolist(),
        optimizer_tensor_count=len(opt_steps),optimizer_step_range=[min(opt_steps),max(opt_steps)],optimizer_steps_by_name=optimizer_steps_by_name,
        scheduler_actual_updates_agree=True,checkpoint_sha256={k:digest(run/k) for k in checkpoints},
        checkpoint_serialization_checks=len(rows(run/'checkpoint_audit.jsonl')),formal_extra_updates=0,
        serialization_audit_is_not_continuation_replay=True,formal_resume_events=counts['resume_events'],
        cuda_bitwise_continuation_claim=False)
    write(out/'audit.json',audit)
    main_tables=[];all_analysis={}
    for split in ['train_monitor','development']:
        zero=rows(run/'evaluation'/(split+'_0000.jsonl'));end=rows(run/'evaluation'/(split+'_5000.jsonl'))
        expected=8 if split=='train_monitor' else 952
        assert len(zero)==len(end)==expected
        for a,b in zip(zero,end):
            assert a['sample_id']==b['sample_id'] and a['candidate_fingerprint']==b['candidate_fingerprint'] and a['domain_fingerprint']==b['domain_fingerprint']
            assert a['baseline_hard_rmse_px']==b['baseline_hard_rmse_px']
        tables=performance(zero,'uniform_pool',True)+performance(zero,'new_zero')+performance(end,'new_5000')
        main_tables.extend([dict(split=split,**r) for r in tables])
        all_analysis[split]=dict(performance=tables,paired_zero_vs_original=paired(zero,zero),paired_endpoint_vs_original=paired(zero,end),
            zero_complementarity=complementarity(zero),endpoint_complementarity=complementarity(end),
            zero_mechanisms=mechanisms(zero),endpoint_mechanisms=mechanisms(end),zero_timing=timing(zero),endpoint_timing=timing(end),
            peak_total_cuda_allocated_bytes=max(r['peak_total_cuda_allocated_bytes'] for r in zero+end))
        write(out/(split+'_analysis.json'),all_analysis[split])
        be,bv,bf,bs=vectors(zero,True);ze,zv,zf,zs=vectors(zero);ee,ev,ef,es=vectors(end)
        with (out/(split+'_paired_results.jsonl')).open('w') as file:
            for i,r in enumerate(zero):
                def errors(values):return [float(x) if np.isfinite(x) else None for x in values]
                record=dict(sample_id=r['sample_id'],family_id=r['family_id'],valid_controls=r['valid_controls'],
                    uniform_hard_rmse_px=errors(be[i]),uniform_success=bs[i].tolist(),
                    new_zero_hard_rmse_px=errors(ze[i]),new_zero_success=zs[i].tolist(),
                    new_endpoint_hard_rmse_px=errors(ee[i]),new_endpoint_success=es[i].tolist(),
                    endpoint_against_original_slot1=['both_success' if bs[i,0] and es[i,h] else
                        'original_failure_new_success' if es[i,h] else 'original_success_new_failure' if bs[i,0] else 'both_failure' for h in range(4)])
                file.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
    write(out/'performance.json',main_tables)
    evaluation_access={}
    for path in sorted((run/'evaluation').glob('*.jsonl')):
        rs=rows(path)
        evaluation_access[path.stem]=dict(pairs=len(rs),sample_ids=[r['sample_id'] for r in rs],
            family_counts={family:sum(r['family_id']==family for r in rs) for family in sorted({r['family_id'] for r in rs})})
    write(out/'evaluation_access.json',evaluation_access)
    lines=['# 固定终点主性能表','','总体分母保留无效/非有限/缺公共控制点样本。误差列为总体分布（无效为+∞）；可用误差及计数另见JSON。原pool保留原支持排序四槽；新模块保留固定分支身份。','','| 划分 | 方案 | 槽 | 成功/总数 | 有效/总数 | 总体均值px | 总体中位px | 总体P90px | 总体P95px |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in main_tables:
        d=r['hard_error_px']
        def fmt(v):return f'{v:.3f}' if isinstance(v,(int,float)) else str(v)
        lines.append('| '+' | '.join([r['split'],r['method'],str(r['slot']),f"{r['success']}/{r['pairs']}",f"{r['valid']}/{r['pairs']}",*[fmt(d[k]) for k in ['overall_mean','overall_median','overall_p90','overall_p95']]])+' |')
    (out/'PERFORMANCE.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status='passed',progress=p,cumulative_wins=wins.tolist(),coverage_pairs=coverage['distinct_samples'],endpoint_success={k:v['endpoint_complementarity']['success_by_slot'] for k,v in all_analysis.items()})))


if __name__=='__main__':main()
