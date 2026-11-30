"""Sparse candidate graph -> initial scores -> detached pool -> shared rescore.

The inference API contains no GT, route identity, slot embeddings, or region
intermediates. Candidate coordinates/order and frozen input evidence are never
modified. Graph insufficiency is not a new source-validity criterion.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .affine_hypothesis_pool import AffineHypothesisPool, STAT_NAMES


def masked_mean(value, mask, dim):
    clean = torch.where(mask[..., None], value, torch.zeros_like(value))
    return clean.sum(dim)/mask.sum(dim).clamp_min(1)[..., None]


def sizes_tensor(hw, batch, reference):
    size = torch.as_tensor(hw, device=reference.device, dtype=reference.dtype)
    if size.shape == (2,):
        size = size[None].expand(batch, -1)
    if size.shape != (batch, 2) or not torch.isfinite(size).all() or (size < 2).any():
        raise ValueError('Expected finite image(H,W) or Bx2 sizes>=2')
    return size


def normalize_coordinates(xy, hw):
    scale = hw.flip(-1)
    while scale.ndim < xy.ndim:
        scale = scale.unsqueeze(1)
    return 2*(xy+.5)/scale-1


def source_knn(source, valid, count, chunk):
    """Source-only chunked distances, never dense(NK)x(NK) attention."""
    b, n, _ = source.shape
    count = min(count, max(n-1, 0))
    if count == 0:
        return torch.zeros((b, n, 0), dtype=torch.long, device=source.device), valid.new_zeros((b, n, 0))
    ids, keeps = [], []
    for start in range(0, n, chunk):
        end = min(n, start+chunk)
        d2 = (source[:, start:end, None]-source[:, None]).square().sum(-1)
        allowed = valid[:, start:end, None] & valid[:, None]
        rows = torch.arange(start, end, device=source.device)
        allowed[:, torch.arange(end-start, device=source.device), rows] = False
        order = d2.masked_fill(~allowed, torch.inf).argsort(dim=-1, stable=True)[..., :count]
        ids.append(order); keeps.append(allowed.gather(-1, order))
    return torch.cat(ids, 1), torch.cat(keeps, 1)


class CandidateGraphLayer(nn.Module):
    def __init__(self, dimension, chunk):
        super().__init__()
        self.chunk = chunk
        self.message_self = nn.Linear(dimension, dimension, bias=False)
        self.message_neighbor = nn.Linear(dimension, dimension, bias=False)
        self.message_edge = nn.Linear(4, dimension)
        self.message_out = nn.Linear(dimension, dimension)
        self.update = nn.Sequential(nn.Linear(3*dimension, dimension), nn.GELU(), nn.Linear(dimension, dimension))
        self.norm = nn.LayerNorm(dimension)

    def forward(self, nodes, source, target, valid, neighbors, neighbor_valid):
        b, n, k, d = nodes.shape
        same = masked_mean(nodes, valid, 2)
        pieces = []
        batch = torch.arange(b, device=nodes.device)[:, None, None]
        for start in range(0, n, self.chunk):
            stop = min(start+self.chunk, n)
            h = nodes[:, start:stop]
            total = torch.zeros_like(h)
            denominator = h.new_zeros((b, stop-start, k, 1))
            for j in range(neighbors.shape[-1]):
                index = neighbors[:, start:stop, j]
                nh = nodes[batch[:, :, 0], index]
                ny = target[batch[:, :, 0], index]
                nv = valid[batch[:, :, 0], index]
                nx = source[batch[:, :, 0], index]
                dx = source[:, start:stop]-nx
                dy = target[:, start:stop, :, None]-ny[:, :, None]
                edge = torch.cat([dx[:, :, None, None].expand(-1, -1, k, k, -1), dy], -1)
                message = self.message_out(F.gelu(
                    self.message_self(h)[:, :, :, None] +
                    self.message_neighbor(nh)[:, :, None] + self.message_edge(edge)))
                edges = valid[:, start:stop, :, None] & nv[:, :, None] & neighbor_valid[:, start:stop, j, None, None]
                # First average candidates within one neighbor source, then
                # average neighbor sources; candidate multiplicity is not weight.
                per_neighbor = masked_mean(message, edges, 3)
                has_neighbor = edges.any(-1)
                total = total+per_neighbor
                denominator = denominator+has_neighbor[..., None]
            surrounding = total/denominator.clamp_min(1)
            update = self.update(torch.cat([h, same[:, start:stop, None].expand(-1, -1, k, -1), surrounding], -1))
            pieces.append(self.norm(h+update))
        updated = torch.cat(pieces, 1) if pieces else nodes
        return torch.where(valid[..., None], updated, torch.zeros_like(updated))


def prepare_inputs(source_xy, candidate_xy, candidate_logits, source_features,
                   candidate_features, source_valid, candidate_valid,
                   source_image_hw, target_image_hw, module_config):
    b, n, k = candidate_valid.shape
    if k != 4 or source_xy.shape != (b, n, 2) or candidate_xy.shape != (b, n, 4, 2) or candidate_logits.shape != (b, n, 4):
        raise ValueError('v1 requires B,N,4 candidates and source pixel coordinates')
    if source_features.shape != (b, n, module_config['source_dim']) or candidate_features.shape != (b, n, 4, module_config['candidate_dim']):
        raise ValueError('Structural feature shape mismatch')
    if source_valid.shape != (b, n) or source_valid.dtype != torch.bool or candidate_valid.dtype != torch.bool:
        raise ValueError('Boolean native validity masks required')
    if n > module_config['max_sources'] or b > module_config['max_batch']:
        raise ValueError('Explicit source/batch resource bound exceeded')
    tensors = [candidate_xy, candidate_logits, source_features, candidate_features]
    if any(t.device != source_xy.device or t.dtype != source_xy.dtype for t in tensors):
        raise ValueError('Floating evidence must share device and dtype')
    sh = sizes_tensor(source_image_hw, b, source_xy)
    th = sizes_tensor(target_image_hw, b, source_xy)
    sv = source_valid.detach()
    cv = candidate_valid.detach() & sv[..., None]
    def clean(value, mask):
        while mask.ndim < value.ndim:
            mask = mask[..., None]
        result = torch.where(mask, value.detach(), torch.zeros_like(value))
        if not torch.isfinite(result).all():
            raise ValueError('Nonfinite evidence in declared valid input')
        return result
    source = clean(source_xy, sv); target = clean(candidate_xy, cv)
    # Contract violations raise; graph/coarse support never silently changes sv.
    for xy, mask, hw in [(source, sv, sh), (target, cv, th)]:
        extent = hw.flip(-1)-1
        while extent.ndim < xy.ndim:
            extent = extent.unsqueeze(1)
        inside = (xy >= 0).all(-1) & (xy <= extent).all(-1)
        if (mask & ~inside).any():
            raise ValueError('Valid coordinates must lie in declared native image')
    return dict(source_xy=source, candidate_xy=target,
                candidate_logits=clean(candidate_logits, cv),
                source_features=clean(source_features, sv), candidate_features=clean(candidate_features, cv),
                source_valid=sv, candidate_valid=cv, source_image_hw=sh, target_image_hw=th)


def select_one_hypothesis(conditional, rank, quality, pool_valid, source_valid,
                          candidate_valid, quality_threshold):
    """One global explanation per pair; never per-query hypothesis mixing."""
    b, n, h, _ = conditional.shape
    acceptable = pool_valid & (torch.sigmoid(quality) >= quality_threshold)
    if b:
        selected_h = rank.masked_fill(~acceptable, -torch.inf).argmax(-1)
        selected_h = torch.where(acceptable.any(-1), selected_h, -torch.ones_like(selected_h))
        chosen = conditional[torch.arange(b, device=conditional.device), :, selected_h.clamp_min(0)]
    else:
        selected_h = torch.empty(0, dtype=torch.long, device=conditional.device)
        chosen = conditional.new_empty((0, n, 5))
    slot = chosen.argmax(-1)
    valid = (selected_h >= 0)[:, None] & source_valid & (slot < 4)
    valid &= candidate_valid.gather(-1, slot.clamp_max(3)[..., None]).squeeze(-1)
    selected = torch.where(valid, slot, -torch.ones_like(slot))
    probability = torch.softmax(chosen, -1).gather(-1, slot[..., None]).squeeze(-1)
    probability = torch.where(valid, probability, torch.zeros_like(probability))
    reason = ['no_numerically_valid_hypothesis' if not pool_valid[i].any() else
              'all_hypotheses_failed_quality' if selected_h[i] < 0 else
              'ok' if valid[i].any() else 'all_queries_selected_null_or_invalid' for i in range(b)]
    return dict(selected_hypothesis=selected_h, selected_candidate=selected,
                selected_valid=valid, selected_probability=probability, rejection_reason=reason)


class CandidateRelationDisambiguation(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        c = config['module']; self.pool = AffineHypothesisPool(config['hypotheses'])
        if c['layers'] != 2 or c['neighbors'] > 8 or c['neighbors'] < 0 or c['source_chunk'] < 1:
            raise ValueError('v1 requires2 updates and at most8 neighbors')
        if not 0 < c['quality_probability_threshold'] < 1 or min(c['logit_scale'], c['residual_scale_px'], c['residual_clip']) <= 0:
            raise ValueError('Invalid score/residual/quality settings')
        d, p = c['hidden_dim'], c['projection_dim']
        self.source_projection = nn.Linear(c['source_dim'], p)
        self.target_projection = nn.Linear(c['candidate_dim'], p)
        self.node_encoder = nn.Sequential(nn.Linear(4*p+7, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.graph = nn.ModuleList([CandidateGraphLayer(d, c['source_chunk']) for _ in range(c['layers'])])
        self.initial_candidate = nn.Linear(d, 1)
        self.initial_null = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        g = 6+len(STAT_NAMES)
        self.condition_encoder = nn.Sequential(nn.Linear(d+1+g, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.condition_candidate = nn.Linear(d, 1)
        self.condition_null = nn.Sequential(nn.Linear(2*d+1+len(STAT_NAMES), d), nn.GELU(), nn.Linear(d, 1))
        self.hypothesis_encoder = nn.Sequential(nn.Linear(2*d+len(STAT_NAMES), d), nn.GELU())
        self.hypothesis_rank = nn.Linear(d, 1)
        self.hypothesis_quality = nn.Linear(d, 1)

    def forward(self, source_xy, candidate_xy, candidate_logits, source_features,
                candidate_features, source_valid, candidate_valid,
                source_image_hw, target_image_hw, sample_ids, sampling_context,
                hypothesis_replay=None):
        c = self.config['module']
        x = prepare_inputs(source_xy, candidate_xy, candidate_logits, source_features,
                           candidate_features, source_valid, candidate_valid,
                           source_image_hw, target_image_hw, c)
        sv, cv = x['source_valid'], x['candidate_valid']
        b, n, k = cv.shape; hmax = self.config['hypotheses']['max_hypotheses']
        sx = normalize_coordinates(x['source_xy'], x['source_image_hw'])
        ty = normalize_coordinates(x['candidate_xy'], x['target_image_hw'])
        of = F.normalize(self.source_projection(x['source_features']), dim=-1)
        sf = F.normalize(self.target_projection(x['candidate_features']), dim=-1)
        of = of[:, :, None].expand(-1, -1, k, -1)
        score = x['candidate_logits']/c['logit_scale']
        relative = score-masked_mean(score[..., None], cv, 2).squeeze(-1)[..., None]
        encoded = torch.cat([of, sf, of-sf, of*sf, score[..., None], relative[..., None],
                             sx[:, :, None].expand(-1, -1, k, -1), ty, cv[..., None].to(score.dtype)], -1)
        nodes = self.node_encoder(encoded)
        nodes = torch.where(cv[..., None], nodes, torch.zeros_like(nodes))
        neighbors, neighbor_valid = source_knn(x['source_xy'], sv, c['neighbors'] if c['neighbor_graph'] else 0, c['source_chunk'])
        for layer in self.graph:
            nodes = layer(nodes, sx, ty, cv, neighbors, neighbor_valid)
        context = masked_mean(nodes, cv, 2)
        initial_candidate = self.initial_candidate(nodes).squeeze(-1).masked_fill(~cv, -torch.inf)
        initial_null = self.initial_null(context)
        initial = torch.cat([initial_candidate, initial_null], -1)
        pool = self.pool(x['source_xy'], x['candidate_xy'], initial.detach(), sv, cv,
                         x['source_image_hw'], x['target_image_hw'], sample_ids,
                         sampling_context, replay=hypothesis_replay)
        matrix, hv, stats = pool['affine'].detach(), pool['valid'], pool['statistics'].detach()
        prediction = torch.einsum('bhij,bnj->bnhi', matrix[..., :2], x['source_xy'])+matrix[..., 2][:, None]
        residual = x['candidate_xy'][:, :, None]-prediction[:, :, :, None]
        norm = torch.linalg.vector_norm(residual, dim=-1)
        scaled = (residual/c['residual_scale_px']).clamp(-c['residual_clip'], c['residual_clip'])
        length = (norm/c['residual_scale_px']).clamp_max(c['residual_clip'])
        geometry = torch.cat([scaled, length[..., None], torch.tanh(scaled), torch.tanh(length)[..., None],
                              stats[:, None, :, None].expand(-1, n, -1, k, -1)], -1)
        legal = cv[:, :, None] & hv[:, None, :, None]
        initial_finite = torch.where(cv, initial_candidate, torch.zeros_like(initial_candidate))
        conditional_state = self.condition_encoder(torch.cat([
            nodes[:, :, None].expand(-1, -1, hmax, -1, -1),
            initial_finite[:, :, None, :, None].expand(-1, -1, hmax, -1, -1), geometry], -1))
        conditional_mean = masked_mean(conditional_state, legal, 3)
        if c['geometry_conditioning']:
            candidates = initial_finite[:, :, None]+self.condition_candidate(conditional_state).squeeze(-1)
            null = initial_null[:, :, None]+self.condition_null(torch.cat([
                conditional_mean, context[:, :, None].expand(-1, -1, hmax, -1),
                initial_null[:, :, None].expand(-1, -1, hmax, -1), stats[:, None].expand(-1, n, -1, -1)], -1))
        else:
            candidates = initial_finite[:, :, None].expand(-1, -1, hmax, -1)
            null = initial_null[:, :, None].expand(-1, -1, hmax, -1)
            # Ablation still scores hypotheses; no residual-conditioned node
            # evidence leaks into the ranking/quality aggregation.
            conditional_mean = context[:, :, None].expand(-1, -1, hmax, -1)
        candidates = candidates.masked_fill(~legal, -torch.inf)
        null = torch.where(hv[:, None, :, None], null, torch.zeros_like(null))
        conditional = torch.cat([candidates, null], -1)
        per_source_valid = legal.any(-1)
        pooled = masked_mean(conditional_mean.transpose(1, 2), per_source_valid.transpose(1, 2), 2)
        global_context = masked_mean(context, sv & cv.any(-1), 1)
        hyp = self.hypothesis_encoder(torch.cat([pooled, global_context[:, None].expand(-1, hmax, -1), stats], -1))
        rank = self.hypothesis_rank(hyp).squeeze(-1).masked_fill(~hv, -torch.inf)
        quality = self.hypothesis_quality(hyp).squeeze(-1).masked_fill(~hv, -torch.inf)
        selected = select_one_hypothesis(conditional, rank, quality, hv, sv, cv, c['quality_probability_threshold'])
        return dict(relation_features=nodes, initial_logits=initial,
                    hypothesis_affine=matrix, hypothesis_valid=hv,
                    hypothesis_rank_logits=rank, hypothesis_quality_logits=quality,
                    conditional_logits=conditional, hypothesis_pool=pool, **selected,
                    diagnostics=dict(neighbor_indices=neighbors, neighbor_valid=neighbor_valid,
                                     residual_vector_px=residual.detach(), residual_norm_px=norm.detach(),
                                     source_valid=sv, candidate_valid=cv,
                                     pool=pool['diagnostics']))


def nonlearning_disambiguation(inputs, config, hypothesis_replay=None):
    """Same256-attempt pool and one-backend budget, no new network.

    Supported hypotheses pass the baseline quality rule (logit0 => .5).
    Rank is the fixed balanced/count/median lexicographic rule. Query choices
    use structural score inside the8px geometric gate, otherwise null.
    This is a heuristic baseline, not a learned/calibrated quality predictor.
    """
    x = prepare_inputs(**{k:inputs[k] for k in [
        'source_xy','candidate_xy','candidate_logits','source_features','candidate_features',
        'source_valid','candidate_valid','source_image_hw','target_image_hw']}, module_config=config['module'])
    cv = x['candidate_valid']; b, n, _ = cv.shape
    initial = torch.cat([x['candidate_logits'].masked_fill(~cv, -torch.inf), x['candidate_logits'].new_zeros((b, n, 1))], -1)
    pool = AffineHypothesisPool(config['hypotheses'])(x['source_xy'],x['candidate_xy'],initial,x['source_valid'],cv,
        x['source_image_hw'],x['target_image_hw'],inputs['sample_ids'],inputs['sampling_context'],replay=hypothesis_replay)
    matrix, hv = pool['affine'],pool['valid']
    prediction = torch.einsum('bhij,bnj->bnhi',matrix[..., :2],x['source_xy'])+matrix[...,2][:,None]
    norm = (x['candidate_xy'][:,:,None]-prediction[:,:,:,None]).norm(dim=-1)
    legal = cv[:,:,None]&hv[:,None,:,None]&(norm<=config['hypotheses']['support_radius_px'])
    value = x['candidate_logits'][:,:,None].expand(-1,-1,4,-1)
    minimum = value.masked_fill(~legal,torch.inf).min(-1).values
    null = torch.where(legal.any(-1),minimum-1,torch.zeros_like(minimum))
    conditional = torch.cat([value.masked_fill(~legal,-torch.inf),null[...,None]],-1)
    rank = value.new_full((b,4),-torch.inf)
    for i in range(b):
        order=sorted(torch.nonzero(hv[i]).flatten().tolist(),key=lambda h:(
            -float(pool['statistics'][i,h,3]),-int(pool['support_count'][i,h]),float(pool['statistics'][i,h,5])))
        for ordinal,h in enumerate(order):rank[i,h]=-ordinal
    quality = torch.zeros_like(rank).masked_fill(~hv,-torch.inf)
    selected=select_one_hypothesis(conditional,rank,quality,hv,x['source_valid'],cv,config['module']['quality_probability_threshold'])
    return dict(initial_logits=initial,conditional_logits=conditional,hypothesis_affine=matrix,hypothesis_valid=hv,
                hypothesis_rank_logits=rank,hypothesis_quality_logits=quality,hypothesis_pool=pool,**selected,
                diagnostics=dict(source_valid=x['source_valid'],candidate_valid=cv,pool=pool['diagnostics']))
