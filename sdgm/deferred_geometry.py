"""Uniform, GT-free nonlearning affine pool and stable identity selectors."""
import numpy as np
import torch

from .affine_hypothesis_pool import solve_three,projection_distance,stable_seed,normalization_matrix,cell_ids
from .deferred_contracts import HypothesisBank


def coverage_domain(native_support,grid):
    b,_,h,w=native_support.shape
    result=torch.zeros(b,grid[0]*grid[1],dtype=torch.bool,device=native_support.device)
    for y in range(grid[0]):
        for x in range(grid[1]):
            patch=native_support[:,:,y*h//grid[0]:(y+1)*h//grid[0],x*w//grid[1]:(x+1)*w//grid[1]]
            result[:,y*grid[1]+x]=patch.flatten(1).any(-1)
    return result


def support_tuple(matrix,source,candidates,valid,source_hw,domain,grid,radius,identity):
    residual=np.linalg.norm(candidates-(source@matrix[:,:2].T+matrix[:,2])[:,None],axis=-1)
    residual=np.where(valid,residual,np.inf)
    nearest=residual.min(-1) if len(source) else np.empty(0)
    supported=valid.any(-1)&(nearest<=radius)
    cells=cell_ids(source,source_hw,grid)
    occupied=np.unique(cells[supported])
    coverage=float(domain[occupied].sum()/max(domain.sum(),1)) if len(occupied) else 0.
    median=float(np.median(nearest[supported])) if supported.any() else float('inf')
    return dict(unique_support=int(supported.sum()),source_coverage=coverage,median_residual_px=median,
                stable_id=int(identity),rank_key=(-int(supported.sum()),-coverage,median,int(identity)))


def _np(value):return value.detach().cpu().numpy()


@torch.no_grad()
def uniform_hypothesis_pool(bank,config,numerics,context,replay=None):
    bank.validate();b,n,k=bank.candidate_valid.shape
    if config['K']!=4 or config['H_max']!=4 or not 1<=config['proposal_attempts']<=256:
        raise ValueError('Only K4,H4,and at most256 attempts supported; no truncation')
    if replay is not None:
        # Replay is exact slots/order/identities. No reweighting, sorting,
        # resampling or dedup; numerical affine validation only.
        replay.validate(b)
        for batch in range(b):
            for h in torch.nonzero(replay.hypothesis_valid[batch]).flatten().tolist():
                m=_np(replay.hypothesis_affine_coarse[batch,h]).astype(float)
                normalized=normalization_matrix(bank.target_image_hw)@np.vstack([m,[0,0,1]])@np.linalg.inv(normalization_matrix(bank.source_image_hw))
                s=np.linalg.svd(normalized[:2,:2],compute_uv=False)
                if s[-1]<numerics['min_linear_singular_normalized'] or s[0]/s[-1]>numerics['max_condition']:
                    raise ValueError('Degenerate valid replay affine')
        return replay
    affine=torch.eye(3,device=bank.source_xy.device,dtype=bank.source_xy.dtype)[:2].expand(b,4,2,3).clone()
    valid=torch.zeros(b,4,dtype=torch.bool,device=bank.source_xy.device)
    identity=torch.full((b,4),-1,dtype=torch.long,device=bank.source_xy.device)
    source=np.where(_np(bank.source_valid)[...,None],_np(bank.source_xy),0.)
    cv=_np(bank.effective_valid);target=np.where(cv[...,None],_np(bank.candidate_xy_coarse),0.)
    ids=_np(bank.candidate_id);domain=_np(bank.coverage_cells);diagnostics=[]
    for batch in range(b):
        seed=stable_seed(config['proposal_seed'],bank.sample_ids[batch],context)
        rng=np.random.default_rng(seed);eligible=np.flatnonzero(cv[batch].any(-1));proposals=[]
        info=dict(seed=seed,attempts=0,numerical_proposals=0,supported_proposals=0,rejected={},sampled_source_indices=[],sampled_candidate_ids=[])
        def reject(reason):info['rejected'][reason]=info['rejected'].get(reason,0)+1
        if len(eligible)>=3:
            for attempt in range(config['proposal_attempts']):
                info['attempts']+=1;queries=rng.choice(eligible,3,replace=False)
                choices=[]
                for i in queries:
                    available=np.flatnonzero(cv[batch,i]);available=available[np.argsort(ids[batch,i,available],kind='stable')]
                    choices.append(int(rng.choice(available)))
                info['sampled_source_indices'].append(queries.tolist());info['sampled_candidate_ids'].append(ids[batch,queries,choices].tolist())
                matrix,reason=solve_three(source[batch,queries],target[batch,queries,choices],bank.source_image_hw,bank.target_image_hw,numerics)
                if matrix is None:reject(reason);continue
                matrix=matrix.astype(_np(bank.source_xy).dtype).astype(np.float64)
                if not np.isfinite(matrix).all():reject('nonfinite_output_dtype');continue
                info['numerical_proposals']+=1
                stats=support_tuple(matrix,source[batch],target[batch],cv[batch],bank.source_image_hw,domain[batch],config['coverage_grid'],config['coarse_support_radius'],attempt)
                if stats['unique_support']<numerics['min_unique_support']:reject('insufficient_unique_support');continue
                info['supported_proposals']+=1;proposals.append((matrix,stats))
        kept=[]
        for matrix,stats in sorted(proposals,key=lambda x:x[1]['rank_key']):
            if any(projection_distance(matrix,m,bank.source_image_hw,numerics['dedup_grid'])<config['hypothesis_dedup_distance'] for m,_ in kept):
                reject('projection_duplicate');continue
            kept.append((matrix,stats))
            if len(kept)==config['H_max']:break
        for h,(matrix,stats) in enumerate(kept):
            affine[batch,h]=torch.as_tensor(matrix,device=affine.device,dtype=affine.dtype);valid[batch,h]=True;identity[batch,h]=stats['stable_id']
        info['retained']=len(kept);info['ranked_support']=[{k:v for k,v in stats.items() if k!='rank_key'} for _,stats in kept]
        diagnostics.append(info)
    return HypothesisBank(affine,valid,identity,tuple(diagnostics)).validate(b)


@torch.no_grad()
def update_support(bank,pool,coordinates,valid,radius):
    matrices=pool.hypothesis_affine_coarse
    source=torch.where(bank.source_valid[...,None],bank.source_xy,torch.zeros_like(bank.source_xy))
    target=torch.where(valid[...,None],coordinates,torch.zeros_like(coordinates))
    predicted=torch.einsum('bhij,bnj->bnhi',matrices[...,:2],source)+matrices[...,2][:,None]
    residual=torch.linalg.vector_norm(target[:,:,:,None]-predicted[:,:,None],dim=-1)
    legal=valid[:,:,:,None]&bank.source_valid[:,:,None,None]&pool.hypothesis_valid[:,None,None]
    residual=residual.masked_fill(~legal,torch.inf)
    support=legal&(residual<=radius)
    unique=support.any(2).sum(1)
    return dict(candidate_residual=residual,candidate_support=support,unique_source_support=unique)


@torch.no_grad()
def select_candidates(bank,coordinates,valid,local_score,matrix):
    """One stable candidate per query; never average alternative coordinates."""
    b,n,k=valid.shape
    selected=torch.full((b,n),-1,dtype=torch.long,device=valid.device)
    for batch in range(b):
        src=_np(bank.source_xy[batch]);xy=_np(coordinates[batch]);mask=_np(valid[batch]&bank.source_valid[batch,:,None])
        score=_np(local_score[batch]);base=_np(bank.candidate_score[batch]);ids=_np(bank.candidate_id[batch]);m=_np(matrix[batch])
        expected=src@m[:,:2].T+m[:,2]
        for i in range(n):
            options=np.flatnonzero(mask[i])
            if len(options):
                chosen=min(options,key=lambda j:(float(np.linalg.norm(xy[i,j]-expected[i])),-float(score[i,j]),-float(base[i,j]),int(ids[i,j])))
                selected[batch,i]=int(chosen)
    return selected


@torch.no_grad()
def highest_structure(bank):
    b,n,k=bank.candidate_valid.shape;selected=torch.full((b,n),-1,dtype=torch.long,device=bank.source_xy.device)
    valid=_np(bank.effective_valid);score=_np(bank.candidate_score);ids=_np(bank.candidate_id)
    for batch in range(b):
        for i in range(n):
            options=np.flatnonzero(valid[batch,i])
            if len(options):selected[batch,i]=int(min(options,key=lambda j:(-float(score[batch,i,j]),int(ids[batch,i,j]))))
    return selected


