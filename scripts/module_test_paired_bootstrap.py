"""Paired SR@5 bootstrap over saved errors and frozen parent identities only.

No model, image, coordinate, reference-matrix, solver or metric-tool imports.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def access_guard(event,args):
    if event=='import' and args[0].split('.')[0] in {'torch','cv2','PIL','rasterio'}:
        raise PermissionError('No inference/image/geometry runtime in error-only bootstrap')
    if event=='open' and isinstance(args[0],(str,bytes)):
        if str(args[0]).lower().endswith(('.png','.jpg','.jpeg','.tif','.tiff','.pt','.pth','.ckpt')):
            raise PermissionError('Images and weights are forbidden')


def success_from_error(value,solved):
    if value is None:
        if solved:raise ValueError('Solved output requires a finite RMSE')
        return False
    if not solved or not np.isfinite(value) or value<0:raise ValueError('Invalid saved RMSE/validity')
    return bool(value<5.)


def compare(success,group_indices,*,group_count,repeats=2000,seed=20261204):
    """One shared G-group draw matrix, pair-weighted with sample multiplicity."""
    success=np.asarray(success,bool);group_indices=np.asarray(group_indices,np.int64)
    if success.ndim!=2 or len(group_indices)!=success.shape[1]:raise ValueError('Unaligned methods/pairs')
    counts=np.bincount(group_indices,minlength=group_count)
    if len(counts)!=group_count or (counts==0).any():raise ValueError('Every frozen parent must be represented')
    totals=np.stack([np.bincount(group_indices,weights=row,minlength=group_count).astype(np.int64) for row in success])
    draws=np.random.default_rng(seed).integers(0,group_count,size=(repeats,group_count))
    denominators=counts[draws].sum(axis=1)
    sr=totals[:,draws].sum(axis=-1)/denominators[None,:]
    delta=sr[1:]-sr[0]
    cis=np.quantile(delta,[.025,.975],axis=1,method='linear').T
    return dict(group_sizes=counts,group_successes=totals,draws=draws,denominators=denominators,
                bootstrap_sr=sr,bootstrap_delta=delta,ci95=cis)


def csv_write(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--frozen',required=True);p.add_argument('--output',required=True);args=p.parse_args()
    source=Path(args.source).resolve();frozen=Path(args.frozen).resolve();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError('No overwrite of a completed analysis')
    sys.addaudithook(access_guard)
    source_index=read(source/'remote_results/results_manifest.json')['files']
    frozen_index=read(frozen/'files.sha256.json')
    for name in ['subsets/membership.json','subsets/groups.json','subsets/module_test.jsonl']:
        assert sha(frozen/name)==frozen_index[name],name
    members=read(frozen/'subsets/membership.json')['module_test']
    ids=[r['pair_id'] for r in members];parents=[r['parent_group'] for r in members]
    groups=sorted(set(parents));assert len(ids)==len(set(ids))==316 and len(groups)==78
    mapping=read(frozen/'subsets/groups.json');assert [mapping[pid] for pid in ids]==parents
    role=[json.loads(s)['pair_id'] for s in (frozen/'subsets/module_test.jsonl').read_text().splitlines()];assert role==ids
    binding=read(source/'protocol_binding.json');assert binding['test_pairs']==316 and binding['test_groups']==78
    rows={};input_hashes={};success=[]
    for method in ['B0','B1','B2','B3']:
        relative=f'results/{method}/test/per_pair.jsonl';path=source/'remote_results'/relative
        assert sha(path)==source_index[relative]['sha256'],method
        input_hashes[str(path)]=sha(path)
        records=[json.loads(line) for line in path.read_text().splitlines()]
        assert [r['pair_id'] for r in records]==ids
        # Read only the saved error, validity and already-saved success flag.
        rows[method]=[dict(pair_id=r['pair_id'],rmse_px=r['rmse_px'],solved=r['solved']) for r in records]
        flags=[success_from_error(r['rmse_px'],r['solved']) for r in records]
        assert flags==[r['success_at_5'] for r in records]
        success.append(flags)
    for path in [source/'protocol_binding.json',source/'remote_results/results_manifest.json',frozen/'files.sha256.json',
                 frozen/'subsets/membership.json',frozen/'subsets/groups.json',frozen/'subsets/module_test.jsonl']:
        input_hashes[str(path)]=sha(path)
    success=np.asarray(success,bool);lookup={g:i for i,g in enumerate(groups)};gi=np.asarray([lookup[g] for g in parents])
    boot=compare(success,gi,group_count=78)
    comparisons=[];pair_rows=[];group_rows=[]
    for j,method in enumerate(['B1','B2','B3'],1):
        b=success[0];m=success[j]
        masks=dict(common_success=b&m,gained_success=~b&m,lost_success=b&~m,common_failure=~b&~m)
        counts={name:int(mask.sum()) for name,mask in masks.items()}
        assert sum(counts.values())==316
        assert counts['common_success']+counts['lost_success']==int(b.sum())
        assert counts['common_success']+counts['gained_success']==int(m.sum())
        result=dict(method=method,baseline='B0',N=316,parent_groups=78,**counts,
            B0_successes=int(b.sum()),method_successes=int(m.sum()),B0_SR_percent=100*float(b.mean()),method_SR_percent=100*float(m.mean()),
            delta_SR_percentage_points=100*(int(m.sum())-int(b.sum()))/316,
            delta_SR_CI95_pp=(boot['ci95'][j-1]*100).tolist())
        comparisons.append(result)
        for i,pid in enumerate(ids):
            pair_rows.append(dict(method=method,pair_id=pid,parent_group=parents[i],B0_RMSE=rows['B0'][i]['rmse_px'],
                method_RMSE=rows[method][i]['rmse_px'],B0_success=bool(b[i]),method_success=bool(m[i]),
                category=next(name for name,mask in masks.items() if mask[i])))
    for k,g in enumerate(groups):
        mask=gi==k
        r=dict(parent_group=g,pairs=int(mask.sum()))
        for j,method in enumerate(['B0','B1','B2','B3']):r[method+'_successes']=int(success[j,mask].sum())
        group_rows.append(r)
    csv_write(out/'paired_summary.csv',[dict(**{k:v for k,v in c.items() if k!='delta_SR_CI95_pp'},CI95_low_pp=c['delta_SR_CI95_pp'][0],CI95_high_pp=c['delta_SR_CI95_pp'][1]) for c in comparisons])
    csv_write(out/'paired_per_pair.csv',pair_rows);csv_write(out/'parent_group_counts.csv',group_rows)
    np.savez_compressed(out/'bootstrap_draws_and_values.npz',group_ids=np.asarray(groups,dtype=str),
        draw_indices=boot['draws'],group_sizes=boot['group_sizes'],group_successes=boot['group_successes'],
        sampled_denominators=boot['denominators'],bootstrap_SR=boot['bootstrap_sr'],bootstrap_delta_SR=boot['bootstrap_delta'])
    csv_write(out/'bootstrap_2000_replicates.csv',[dict(replicate=i,sampled_pairs=int(boot['denominators'][i]),
        B0_SR_percent=100*boot['bootstrap_sr'][0,i],B1_minus_B0_pp=100*boot['bootstrap_delta'][0,i],
        B2_minus_B0_pp=100*boot['bootstrap_delta'][1,i],B3_minus_B0_pp=100*boot['bootstrap_delta'][2,i]) for i in range(2000)])
    summary=dict(comparisons=comparisons,bootstrap=dict(groups=78,repeats=2000,seed=20261204,rng='numpy.default_rng',
        group_order='lexicographic',draw='78 groups with replacement, preserve all pairs and repeated group multiplicity',
        identical_draw_matrix_for_all_methods=True,denominator='actual pair count in each draw, not constant316',
        sampled_denominator_min=int(boot['denominators'].min()),sampled_denominator_max=int(boot['denominators'].max()),
        group_size_histogram=dict(Counter(map(int,boot['group_sizes']))),quantile='percentile2.5/97.5, numpy linear',
        difference='method SR minus B0 SR on the SAME sampled groups',units='percentage points'),
        success_definition='saved valid finite RMSE strictly<5px; failure/null remains unsuccessful in full denominator',
        fixed_prediction_delivery_commit='647ff70da16fd5aa6732f686d79be166fd40220a',input_sha256=input_hashes,
        no_images_weights_forward_solver_or_reselection=True)
    assert all(sha(Path(path))==h for path,h in input_hashes.items())
    write(out/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
