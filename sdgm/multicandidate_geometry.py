"""GT-free joint multi-candidate affine hypotheses, deferred choice and robust fit."""

import numpy as np

from .geometry import homogeneous,solve_affine,transform_points


def probe_points(size=256,n=5):
    y,x=np.meshgrid(np.linspace(0,size-1,n),np.linspace(0,size-1,n),indexing='ij')
    return np.stack([x,y],-1).reshape(-1,2)


def affine_proposals(source,candidates,valid,trials,rng,config):
    eligible=np.flatnonzero(valid.any(-1))
    if len(eligible)<3:return np.empty((0,3,3))
    ids=rng.choice(eligible,(trials,3),replace=True)
    distinct=(ids[:,0]!=ids[:,1])&(ids[:,0]!=ids[:,2])&(ids[:,1]!=ids[:,2])
    p=source[ids]
    u=p[:,1]-p[:,0];v=p[:,2]-p[:,0]
    area=np.abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])/2
    keep=distinct&(area>=config['minimum_source_triangle_area'])
    ids=ids[keep];p=p[keep]
    if not len(ids):return np.empty((0,3,3))
    # Uniform among available candidates at each selected source, no ranking
    # scale/slot preference: A and B generator scores are incomparable.
    draw=rng.random((len(ids),3,valid.shape[1]));draw=np.where(valid[ids],draw,-1)
    slots=draw.argmax(-1);q=candidates[ids,slots]
    design=np.concatenate([p,np.ones((*p.shape[:2],1))],axis=-1)
    coefficients=np.linalg.solve(design,q)
    matrices=np.broadcast_to(np.eye(3),(len(ids),3,3)).copy()
    matrices[:,:2,:]=coefficients.transpose(0,2,1)
    singular=np.linalg.svd(matrices[:,:2,:2],compute_uv=False)
    good=(singular[:,1]>=config['minimum_linear_singular'])&(singular[:,0]<=config['maximum_linear_singular'])
    return matrices[good]


def proposal_support(matrices,source,candidates,valid,threshold):
    scores=[]
    for start in range(0,len(matrices),128):
        m=matrices[start:start+128]
        prediction=np.einsum('hij,nj->hni',m[:,:2,:2],source)+m[:,:2,2,None].transpose(0,2,1)
        d2=((prediction[:,:,None,:]-candidates[None])**2).sum(-1)
        nearest=np.where(valid[None],d2,np.inf).min(-1)
        count=(nearest<=threshold**2).sum(-1)
        soft=np.exp(-nearest/(2*threshold**2)).sum(-1)
        scores.extend(zip(count.tolist(),soft.tolist()))
    return np.array(scores,dtype=float).reshape(-1,2)


def diverse_hypotheses(source,candidates,valid,config,seed):
    rng=np.random.default_rng(seed)
    matrices=affine_proposals(source,candidates,valid,config['proposal_trials'],rng,config)
    if not len(matrices):return dict(matrices=[],support=[],reason='no_nondegenerate_coarse_proposal',proposals=0)
    scores=proposal_support(matrices,source,candidates,valid,config['coarse_threshold_px'])
    order=np.lexsort((-scores[:,1],-scores[:,0]))
    kept=[];support=[];probes=probe_points()
    for index in order:
        m=matrices[index]
        if scores[index,0]<config['minimum_inliers']:continue
        pred=transform_points(m,probes)
        if any(np.median(np.linalg.norm(pred-transform_points(old,probes),axis=-1))<config['diversity_px'] for old in kept):continue
        kept.append(m);support.append(dict(unique_source_support=int(scores[index,0]),soft_support=float(scores[index,1])))
        if len(kept)==config['hypotheses']:break
    return dict(matrices=kept,support=support,reason='ok' if kept else 'insufficient_coarse_support',proposals=len(matrices))


def choose_after_refinement(source,refined,valid,probability,hypotheses,config,confidence_threshold):
    """Retain every coarse alternative through local inference; then select/reject."""
    options=[]
    for initial in hypotheses['matrices']:
        m=initial.copy()
        for iteration in range(3):
            expected=transform_points(m,source)
            distance=np.linalg.norm(refined-expected[:,None],axis=-1)
            allowed=valid&(probability>=confidence_threshold)&(distance<=config['selection_gate_px'])
            utility=np.log(probability.clip(1e-8,1))-0.5*(distance/config['fine_geometry_sigma_px'])**2
            slot=np.where(allowed,utility,-np.inf).argmax(-1)
            accepted=allowed.any(-1)
            if accepted.sum()<config['minimum_inliers']:break
            weight=probability[np.arange(len(source)),slot]*accepted
            fit=solve_affine(source,refined[np.arange(len(source)),slot],weight)
            if not fit.valid:break
            m=homogeneous(fit.matrix)
        expected=transform_points(m,source)
        distance=np.linalg.norm(refined-expected[:,None],axis=-1)
        allowed=valid&(probability>=confidence_threshold)&(distance<=config['selection_gate_px'])
        utility=np.log(probability.clip(1e-8,1))-0.5*(distance/config['fine_geometry_sigma_px'])**2
        slot=np.where(allowed,utility,-np.inf).argmax(-1);accepted=allowed.any(-1)
        # Source-exclusive score; number of tentative correspondences first,
        # local evidence + geometric compatibility break remaining ambiguity.
        score=(int(accepted.sum()),float((probability[np.arange(len(source)),slot]*np.exp(-0.5*(distance[np.arange(len(source)),slot]/config['fine_geometry_sigma_px'])**2)*accepted).sum()))
        options.append((score,slot,accepted,m))
    if not options:return dict(slots=np.full(len(source),-1),accepted=np.zeros(len(source),bool),reason='no_retained_geometry',hypothesis_index=None)
    index=max(range(len(options)),key=lambda i:options[i][0]);score,slot,accepted,m=options[index]
    probes=probe_points()
    alternatives=[o for j,o in enumerate(options) if j!=index and np.median(np.linalg.norm(transform_points(o[3],probes)-transform_points(m,probes),axis=-1))>=config['diversity_px']]
    if alternatives:
        second=max(alternatives,key=lambda o:o[0])[0]
        if score[0]-second[0]<=max(1,.01*len(source)) and (score[1]-second[1])/max(score[1],1e-8)<config.get('hypothesis_relative_margin',.01):
            return dict(slots=np.full(len(source),-1),accepted=np.zeros(len(source),bool),reason='ambiguous_distinct_refined_geometries',hypothesis_index=None)
    return dict(slots=np.where(accepted,slot,-1),accepted=accepted,reason='ok' if accepted.any() else 'all_local_candidates_rejected',
        hypothesis_index=index,geometry=m,refined_hypotheses=len(options),score=score)


def robust_affine(source,target,weights,config,seed):
    if len(source)<config['minimum_inliers']:return dict(valid=False,reason='insufficient_selected_correspondences',matrix=None,inliers=[])
    candidates=target[:,None];valid=np.ones((len(target),1),bool)
    rng=np.random.default_rng(seed)
    matrices=affine_proposals(source,candidates,valid,config['final_trials'],rng,config)
    if not len(matrices):return dict(valid=False,reason='no_nondegenerate_final_proposal',matrix=None,inliers=[])
    scores=proposal_support(matrices,source,candidates,valid,config['final_threshold_px'])
    index=np.lexsort((-scores[:,1],-scores[:,0]))[0];matrix=matrices[index]
    for _ in range(config['irls_iterations']):
        residual=np.linalg.norm(transform_points(matrix,source)-target,axis=-1)
        inlier=residual<=config['final_threshold_px']
        w=weights*inlier*np.minimum(1,config['final_threshold_px']/np.maximum(residual,1e-8))
        fit=solve_affine(source,target,w)
        if not fit.valid:return dict(valid=False,reason='degenerate_final_refit:'+fit.reason,matrix=None,inliers=inlier.tolist())
        matrix=homogeneous(fit.matrix)
    residual=np.linalg.norm(transform_points(matrix,source)-target,axis=-1)
    inlier=residual<=config['final_threshold_px']
    if inlier.sum()<config['minimum_inliers']:return dict(valid=False,reason='insufficient_robust_inliers',matrix=None,inliers=inlier.tolist())
    span=np.ptp(source[inlier],axis=0)
    if np.prod(span)/(255**2)<config['minimum_source_bbox_area_fraction']:
        return dict(valid=False,reason='insufficient_spatial_support',matrix=None,inliers=inlier.tolist())
    return dict(valid=True,reason='ok',matrix=matrix.tolist(),inliers=inlier.tolist(),inlier_count=int(inlier.sum()),
        inlier_rmse=float(np.sqrt((residual[inlier]**2).mean())),source_bbox_area_fraction=float(np.prod(span)/(255**2)))
