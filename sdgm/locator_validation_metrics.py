"""GT-only offline nine-route metrics with explicit common-ID attrition masks."""
import numpy as np


def validate_split_isolation(train,validation):
    if len({r['sample_id'] for r in train})!=len(train) or len({r['sample_id'] for r in validation})!=len(validation):
        raise ValueError('Duplicate sample ID in split')
    checks=dict(sample_ids={r['sample_id'] for r in train}&{r['sample_id'] for r in validation},
        families={r['family_id'] for r in train}&{r['family_id'] for r in validation},
        joint_pixels={r['joint_pixel_sha256'] for r in train}&{r['joint_pixel_sha256'] for r in validation},
        paired_paths={(r['optical_path'],r['sar_path']) for r in train}&{(r['optical_path'],r['sar_path']) for r in validation})
    if any(checks.values()):raise ValueError('Train/validation overlap: '+repr({k:list(v)[:8] for k,v in checks.items() if v}))
    if any(r['split']!='train' for r in train) or any(r['split']!='val' for r in validation):raise ValueError('Wrong split record')
    return dict(train_pairs=len(train),validation_pairs=len(validation),train_families=len({r['family_id'] for r in train}),
        validation_families=len({r['family_id'] for r in validation}),overlaps={k:0 for k in checks},
        interpretation='sample/content/source-family disjoint; larger-scene geographic independence not established')


def distribution(values):
    values=np.asarray(values,dtype=np.float64).reshape(-1)
    if not np.isfinite(values).all():raise ValueError('Metric values must be finite after validity masking')
    if not len(values):return dict(count=0,mean=None,median=None,p95=None)
    return dict(count=len(values),mean=float(values.mean()),median=float(np.median(values)),p95=float(np.percentile(values,95)))


def candidate_comparison(old_error,new_error,old_valid,new_valid,universe,epsilon=1e-4,thresholds=(1.,3.,8.)):
    """All arrays aligned to the SAME source-row/candidate stable IDs.

    Paired error difference uses both-valid intersection. Fixed-universe
    threshold coverage counts invalid candidates as failures, alongside the
    validity transition table, so removal cannot look like error improvement.
    """
    for a in [old_error,new_error,old_valid,new_valid]:
        if np.shape(a)!=np.shape(universe):raise ValueError('Common candidate identity/shape contract mismatch')
    base=np.asarray(universe,dtype=bool);a=base&old_valid;b=base&new_valid;common=a&b
    delta=np.asarray(new_error)[common]-np.asarray(old_error)[common]
    return dict(universe=int(base.sum()),both_valid=int(common.sum()),old_only_valid=int((a&~b).sum()),
        new_only_valid=int((b&~a).sum()),both_invalid=int((base&~a&~b).sum()),
        old_common_error=distribution(np.asarray(old_error)[common]),new_common_error=distribution(np.asarray(new_error)[common]),
        paired_error_delta=distribution(delta),improved=int((delta < -epsilon).sum()),worsened=int((delta > epsilon).sum()),
        unchanged=int((np.abs(delta)<=epsilon).sum()),
        fixed_universe_coverage={str(t):dict(old_hits=int((a&(old_error<=t)).sum()),new_hits=int((b&(new_error<=t)).sum()),denominator=int(base.sum())) for t in thresholds})


def paired_family_difference(old_rows,new_rows,seed,replicates):
    old={r['sample_id']:r for r in old_rows};new={r['sample_id']:r for r in new_rows}
    if old.keys()!=new.keys():raise ValueError('Paired evaluation must retain every sample, including failures')
    families={};added=[];lost=[]
    for sid,a in old.items():
        b=new[sid]
        if a['family_id']!=b['family_id']:raise ValueError('Paired family mismatch')
        key=a['family_id'];f=families.setdefault(key,dict(family_id=key,pairs=0,old_success=0,new_success=0,added=0,lost=0))
        f['pairs']+=1;f['old_success']+=int(a['success_le3px']);f['new_success']+=int(b['success_le3px'])
        if b['success_le3px'] and not a['success_le3px']:f['added']+=1;added.append(sid)
        if a['success_le3px'] and not b['success_le3px']:f['lost']+=1;lost.append(sid)
    data=np.array([[f['pairs'],f['new_success']-f['old_success']] for f in families.values()],dtype=float)
    rng=np.random.default_rng(seed);draw=rng.integers(0,len(data),size=(replicates,len(data)))
    totals=data[draw].sum(1);difference=totals[:,1]/totals[:,0]
    return dict(pairs=len(old),families=len(families),old_success=sum(r['success_le3px'] for r in old.values()),
        new_success=sum(r['success_le3px'] for r in new.values()),added_successes=len(added),lost_successes=len(lost),
        difference_pp=100*(len(added)-len(lost))/len(old),interval95_pp=(100*np.percentile(difference,[2.5,97.5])).tolist(),
        added_sample_ids=added,lost_sample_ids=lost,family_rows=list(families.values()),bootstrap_seed=seed,bootstrap_replicates=replicates,
        interpretation='conditional family-sampling uncertainty for ONE paired training seed;unadjusted intervals across predeclared comparisons;not training-seed stability or geographic independence')


def fixed_route_stage(error,valid,universe,thresholds=(1.,3.,8.)):
    mask=universe&valid
    return dict(fixed_initial_candidates=int(universe.sum()),retained=int(mask.sum()),invalid_after=int((universe&~valid).sum()),
        conditional_valid_error=distribution(error[mask]),
        fixed_universe_coverage={str(t):dict(hits=int((mask&(error<=t)).sum()),denominator=int(universe.sum())) for t in thresholds})


def registration_rmse(affine,final_valid,gt_affine,probes,valid):
    """Original float64 probe mapping metric; invalid transforms have no RMSE."""
    from .geometry import transform_points
    if not final_valid or not np.asarray(valid,dtype=bool).any():return None
    predicted=transform_points(affine,probes);truth=transform_points(gt_affine,probes)
    distance=np.linalg.norm(predicted-truth,axis=-1)[valid]
    return float(np.sqrt(np.square(distance).mean()))
