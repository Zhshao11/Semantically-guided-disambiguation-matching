"""Read historical NPZ results only; deterministic pre-fusion diagnostics."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from sdgm.prefusion_diagnostics import (BRANCH_PAIRS, bootstrap_mean,
    correspondence_diagnostics, distribution, group_bootstrap_weights,
    transform_diagnostics)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def numeric_fields(value, prefix=''):
    """Typed numeric leaves; string/reason fields never become zero."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from numeric_fields(v, prefix+'.'+k if prefix else k)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from numeric_fields(v, prefix+f'.{i+1}')
    elif value is None or isinstance(value, (int, float, bool)):
        yield prefix, value


def concentration(values, groups):
    sums = {g:float(sum(v for v, name in zip(values, groups) if name == g and v is not None))
            for g in sorted(set(groups))}
    total = sum(sums.values()); ranked = sorted(sums.items(), key=lambda p:(-p[1],p[0]))
    return dict(positive_pairs=sum(v is not None and v>0 for v in values),
                positive_groups=sum(v>0 for v in sums.values()), total_groups=len(sums),
                top1_share=sum(v for _,v in ranked[:1])/total if total else None,
                top5_share=sum(v for _,v in ranked[:5])/total if total else None,
                top10_share=sum(v for _,v in ranked[:10])/total if total else None,
                effective_group_count=total**2/sum(v*v for v in sums.values()) if total else None,
                group_total=dict(ranked))


def run(protocol_path, output):
    protocol_path=Path(protocol_path); p=json.loads(protocol_path.read_text())
    root=Path(p['input_root']); source=root/'run/evaluation'
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    if (output/'per_pair.jsonl').exists():
        raise FileExistsError('Refuse to overwrite diagnostic result')
    for name, digest in p['input_files'].items():
        assert sha(root/name)==digest, name
    domain_path=protocol_path.parent/'recovered_domains.npz'
    assert sha(domain_path)==p['q_domain']['recovered_domains_sha256']
    domains=np.load(domain_path,allow_pickle=False)
    records=[json.loads(s) for s in (source/'pairs.jsonl').read_text().splitlines()]
    points_dir=output/'points';points_dir.mkdir()
    metrics=[];pairs=[];point_conflicts=defaultdict(list)
    pooled=defaultdict(lambda:np.zeros(4,np.int64))
    max_error_diff=0.
    for i, old in enumerate(records):
        with np.load(source/old['diagnostic_arrays'],allow_pickle=False) as cache:
            a={k:cache[k] for k in cache.files}
        t=transform_diagnostics(a['final_transform'],a['final_valid'],a['control_xy'],a['control_valid'],
                                a['gt_transform'],p['thresholds']['direction_nearzero_rmse_px'])
        assert t['success']==old['final_success']
        for recomputed, archived in zip(t['rmse'],old['final_error']):
            assert (recomputed is None)==(archived is None)
            if recomputed is not None:
                np.testing.assert_allclose(recomputed,archived,atol=1e-6,rtol=1e-4)
                max_error_diff=max(max_error_diff,abs(recomputed-archived))
        d,point,conflicts=correspondence_diagnostics(domains['source_ids'],a['source_xy'],a['locator_refined'],
            a['locator_valid'].astype(np.int8),a['fit_accepted'].astype(np.int8),a['backend_inliers'].astype(np.int8),
            domains['q'][i],a['gt_transform'],t['success'],p['thresholds']['point_correct_radius_px'])
        filename=f'points/{i:04d}.npz';np.savez_compressed(output/filename,**point)
        pair=dict(sample_id=old['sample_id'],source_group_id=old['source_group_id'],
            fixed_branch_identity=[1,2,3,4],final_valid=old['final_valid'],
            failure_reason=old['failure_reason'],localization_status=old['localization_status'],
            fit_status=old['fit_status'],transform=t,correspondence=d,
            points_file=filename,points_sha256=sha(output/filename),
            raw_cache=old['diagnostic_arrays'],raw_cache_sha256=old['arrays_sha256'],
            provenance='historical actual locator_refined and three historical flags; Q exact-digest recovered metadata')
        pairs.append(pair)
        metric=dict(numeric_fields(dict(transform={k:t[k] for k in ['rmse','projection_difference','error_cosine']},
                                       correspondence=d)))
        # Raw list positions in transform pair metrics follow BRANCH_PAIRS, not slot rank.
        metrics.append(metric)
        for key, values in conflicts.items():
            point_conflicts[key].append(values)
        for support, s in d['supports'].items():
            if s['available']:
                pooled[support+'.correct']+=s['correct_count'];pooled[support+'.valid']+=s['valid_count']
                pooled[support+'.support']+=s['support_size']
        if (i+1)%200==0:print(f'processed {i+1}/952 historical pairs',flush=True)
    groups=[r['source_group_id'] for r in pairs]
    names,draws,weights=group_bootstrap_weights(groups,p['bootstrap']['replicates'],p['bootstrap']['seed'])
    np.save(output/'bootstrap_group_draws.npy',draws,allow_pickle=False)
    keys=sorted(set().union(*(m.keys() for m in metrics)))
    summary_rows=[];bootstrap={};concentrations={}
    for subgroup in ['all']+list(range(5)):
        mask=np.array([subgroup=='all' or r['transform']['success_slots']==subgroup for r in pairs])
        label=str(subgroup)
        for key in keys:
            values=[metrics[i].get(key) for i in np.flatnonzero(mask)]
            stats=distribution(values)
            missing=Counter()
            if 'error_cosine.' in key or 'projection_difference.' in key or key.startswith('transform.rmse.'):
                index=int(key.rsplit('.',1)[1])-1
                field=('error_cosine_missing_reason' if 'error_cosine.' in key else
                       'projection_difference_missing_reason' if 'projection_difference.' in key else 'missing_reason')
                missing.update(pairs[i]['transform'][field][index] for i in np.flatnonzero(mask)
                               if pairs[i]['transform'][field][index])
            elif stats['n']<len(values):
                missing['predicate_not_applicable_or_empty_denominator']=len(values)-stats['n']
            row=dict(level='pair_macro',subgroup=label,metric=key,pair_count=int(mask.sum()),
                     available_count=stats.pop('n'),missing_count=len(values)-sum(v is not None for v in values),
                     missing_reasons=json.dumps(missing,sort_keys=True),denominator='image pairs with defined metric; full group size given',
                     **stats)
            summary_rows.append(row)
        for support in ['common','union']:
            for metric in ['gain','cell_gain','leave_out_loss','leave_out_cell_loss','failed_addition_to_success',
                           'failed_cell_addition_to_success','all_failed_union_correct','all_failed_union_cells']:
                suffixes=[f'.{h+1}' for h in range(4)] if metric.startswith('leave_out') else ['']
                for suffix in suffixes:
                    key=f'correspondence.supports.{support}.{metric}{suffix}'
                    values=[metrics[i].get(key) if mask[i] else None for i in range(len(pairs))]
                    bootstrap[f'{label}.{support}.{metric}{suffix}']=bootstrap_mean(values,weights)
                    if subgroup=='all':
                        concentrations[f'{support}.{metric}{suffix}']=concentration(values,groups)
    for key, arrays in sorted(point_conflicts.items()):
        v=np.concatenate(arrays);st=distribution(v)
        summary_rows.append(dict(level='point_micro',subgroup='all',metric='conflict_delta.'+key,
            pair_count=len(pairs),available_count=st.pop('n'),missing_count=0,missing_reasons='{}',
            denominator='same source ID, both localization-valid in fixed Q; point observations, not pairs',**st))
    for support in ['common','union']:
        for h in range(4):
            for metric,den in [('correct_valid_precision','valid'),('correct_support_coverage','support')]:
                n=int(pooled[support+'.correct'][h]);total=int(pooled[support+'.'+den][h])
                summary_rows.append(dict(level='point_micro',subgroup='all',metric=f'{support}.{metric}.{h+1}',
                    pair_count=952,available_count=n,missing_count=None,missing_reasons='{}',
                    denominator=f'{total} '+den+' source observations across pairs',mean=n/total if total else None))
    with (output/'summary.csv').open('w',newline='') as f:
        fields=['level','subgroup','metric','pair_count','available_count','missing_count','missing_reasons',
                'mean','p25','median','p75','p90','sum','denominator']
        w=csv.DictWriter(f,fields,lineterminator='\n');w.writeheader();w.writerows(summary_rows)
    with (output/'per_pair.jsonl').open('w') as f:
        for r in pairs:f.write(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')
    summary=dict(pairs=952,source_groups=len(names),final_success=np.sum([r['transform']['success'] for r in pairs],0).tolist(),
        success_slot_histogram=np.bincount([r['transform']['success_slots'] for r in pairs],minlength=5).tolist(),
        final_union=sum(r['transform']['success_slots']>0 for r in pairs),
        final_valid=np.sum([r['final_valid'] for r in pairs],0).tolist(),
        max_recomputed_vs_archived_rmse_difference_px=max_error_diff,
        bootstrap=bootstrap,group_concentration=concentrations,
        bootstrap_draws_sha256=sha(output/'bootstrap_group_draws.npy'),
        bootstrap_group_order=names.tolist(),
        protocol_sha256=sha(protocol_path),
        diagnostic_execution_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        diagnostic_sources={path:sha(path) for path in ['sdgm/prefusion_diagnostics.py','scripts/diagnose_four_branch_prefusion.py']},
        no_model_instantiated=True,model_forward_calls=0,optimizer_updates=0,fitting_calls=0,fusion_calls=0,
        data_reads='historical validation result caches and frozen metadata only; no image/weight/test reads')
    assert summary['final_success']==[407,572,542,496] and summary['final_union']==657
    write(output/'summary.json',summary)
    print(json.dumps({k:summary[k] for k in ['pairs','source_groups','final_success','final_union','success_slot_histogram']},sort_keys=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--protocol',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();run(args.protocol,args.output)
