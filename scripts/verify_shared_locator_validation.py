"""Independent NPZ/CSV registration verification; no model or dataset images."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from sdgm.io import save_json
from sdgm.raw_lineage import sha256_file


def bilinear_complete(mask,points):
    points=np.asarray(points,dtype=np.float64)
    x0=np.floor(points[:,0]).astype(int);y0=np.floor(points[:,1]).astype(int)
    fx=points[:,0]-x0;fy=points[:,1]-y0;total=np.zeros(len(points))
    for dx,wx in [(0,1-fx),(1,fx)]:
        for dy,wy in [(0,1-fy),(1,fy)]:
            x=x0+dx;y=y0+dy;legal=(x>=0)&(x<mask.shape[1])&(y>=0)&(y<mask.shape[0])
            total[legal]+=mask[y[legal],x[legal]]*wx[legal]*wy[legal]
    return total>=1-1e-6


def verify(root,output):
    root=Path(root);cfg=json.loads((root/'locked_protocol.json').read_text())
    methods=json.loads((root/'method_order.json').read_text())
    rows=[json.loads(l) for l in (root/'per_pair.jsonl').read_text().splitlines()]
    lookup={(r['pair_index'],r['method']):r for r in rows}
    axis=np.linspace(0,255,17);xx,yy=np.meshgrid(axis,axis,indexing='xy');probes=np.stack([xx,yy],-1).reshape(-1,2)
    success={method:0 for method in methods};max_difference=0.;fit_counts={method:0 for method in methods};inliers={method:0 for method in methods}
    files=json.loads((root/'pair_state_files.json').read_text())
    valid_comparisons=0
    for index,record in enumerate(files):
        with np.load(root/record['path'],allow_pickle=False) as z:a={k:z[k] for k in z.files}
        matrix=a['gt_matrix'].astype(np.float64)
        mask=cv2.warpAffine(np.ones((256,256),'float32'),matrix[:2],(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>=1-1e-6
        gt=probes@matrix[:2,:2].T+matrix[:2,2]
        keep=bilinear_complete(mask,gt)
        for mi,method in enumerate(methods):
            row=lookup[index,method]
            if row['gt_probe_count']!=int(keep.sum()):raise ValueError('Independent probe mask mismatch '+str(index))
            if bool(a['final_valid'][mi])!=row['final_valid']:raise ValueError('Stored final validity mismatch')
            estimate=probes@a['final_affine'][mi,:,:2].astype(np.float64).T+a['final_affine'][mi,:,2]
            rmse=float(np.sqrt(np.square(estimate[keep]-gt[keep]).sum(-1).mean())) if a['final_valid'][mi] and keep.any() else None
            if rmse is not None:
                delta=abs(rmse-row['rmse_px']);max_difference=max(max_difference,delta)
                if delta>1e-10:raise ValueError('Independent RMSE mismatch')
            if (rmse is not None and rmse<=3.)!=row['success_le3px']:raise ValueError('Independent success mismatch')
            success[method]+=int(row['success_le3px'])
            fit=int(a['fit_eligible'][mi].sum());fit_counts[method]+=fit
            if fit!=row['fit_eligible_count']:raise ValueError('Fit eligibility count mismatch')
            if a['robust_inlier_available'][mi]:
                count=int(a['robust_inlier_mask'][mi].sum());inliers[method]+=count
                if count!=row['robust_inlier_count'] or (a['robust_inlier_mask'][mi]&~a['fit_eligible'][mi]).any():raise ValueError('Backend inlier/eligibility mismatch')
            valid_comparisons+=1
    summary=json.loads((root/'summary/summary.json').read_text())
    for row in summary['method_summary']:
        method=row['method']
        if success[method]!=row['successes'] or fit_counts[method]!=row['fit_eligible_total'] or inliers[method]!=row['robust_inlier_total_available_only']:
            raise ValueError('Summary aggregate mismatch')
    after=json.loads((root/'sources_after.json').read_text())
    if any(sha256_file(path)!=sha for path,sha in after.items()):raise ValueError('Sources changed')
    report=dict(passed=True,independent_registration_metric='NumPy direct affine multiplication + independent bilinear mask sampling;no model calls',
        pairs=len(files),route_records=valid_comparisons,success_counts=success,
        max_rmse_difference_px=max_difference,fit_counts=fit_counts,available_backend_inliers=inliers,
        all_rejections_retained_in_denominator=True,model_forward_calls=0,optimizer_updates=0)
    save_json(output,report);print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--output',required=True);a=p.parse_args();verify(a.run,a.output)
