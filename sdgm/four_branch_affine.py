"""Candidate-relation driven FOUR fixed preference branches; GT-free forward.

No candidate IDs/embeddings, hypothesis sampling, sorting, deduplication,
cross-branch normalization, pair-quality gate, or final branch selection.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .candidate_relation_disambiguation import masked_mean, normalize_coordinates, prepare_inputs, source_knn
from .four_branch_geometry import control_grid, project, projection_rmse, weighted_affine
from .four_branch_semantics import sample_context


def geometry_knn(source, valid, count, chunk, tie_evidence=None):
    """Break equal-distance ties by source (y,x), not input row number.

    Native source grids have distinct coordinates. For exact duplicate source
    positions only, compare full detached evidence with candidates canonically
    ordered; identical rows are interchangeable. No index/slot embeddings.
    """
    order = source[..., 0].argsort(dim=-1, stable=True)
    y = source[..., 1].gather(1, order)
    order = order.gather(1, y.argsort(dim=-1, stable=True))
    ordered = source.gather(1, order[..., None].expand(-1, -1, 2))
    if tie_evidence is not None and source.shape[1] > 1:
        duplicate = (ordered[:, 1:] == ordered[:, :-1]).all(-1)
        if duplicate.any():
            order = order.clone()
            for batch in range(len(source)):
                if not duplicate[batch].any():
                    continue
                ids = order[batch].tolist()
                coordinates = source[batch].detach().cpu().tolist()
                sf = tie_evidence['source_features'][batch].detach().cpu().tolist()
                target = tie_evidence['candidate_xy'][batch].detach().cpu().tolist()
                score = tie_evidence['candidate_logits'][batch].detach().cpu().tolist()
                features = tie_evidence['candidate_features'][batch].detach().cpu().tolist()
                cv = tie_evidence['candidate_valid'][batch].detach().cpu().tolist()
                def key(i):
                    edges = sorted((cv[i][k], *target[i][k], score[i][k], *features[i][k]) for k in range(4))
                    return (*coordinates[i][::-1], *sf[i], tuple(edges))
                order[batch] = torch.tensor(sorted(ids, key=key), device=source.device)
            ordered = source.gather(1, order[..., None].expand(-1, -1, 2))
    ordered_valid = valid.gather(1, order)
    ids, keeps = source_knn(ordered, ordered_valid, count, chunk)
    mapped = order.gather(1, ids.flatten(1)).reshape_as(ids)
    inverse = order.argsort(1)
    return (mapped.gather(1, inverse[..., None].expand_as(mapped)),
            keeps.gather(1, inverse[..., None].expand_as(keeps)))


class SparseRelationLayer(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.left = nn.Linear(dimension, dimension)
        self.right = nn.Linear(dimension, dimension, bias=False)
        self.relative = nn.Linear(4, dimension, bias=False)
        self.support_score = nn.Linear(dimension, 1)
        self.no_support = nn.Linear(dimension, 1)
        self.message = nn.Linear(dimension, dimension)
        self.update = nn.Sequential(nn.Linear(3*dimension, dimension), nn.GELU(), nn.Linear(dimension, dimension))
        self.norm = nn.LayerNorm(dimension)

    def forward(self, hidden, source, target, valid, neighbors, neighbor_valid):
        b, n, k, d = hidden.shape
        total, support = torch.zeros_like(hidden), hidden.new_zeros((b, n, k))
        count = hidden.new_zeros((b, n, k))
        batch = torch.arange(b, device=hidden.device)[:, None]
        for j in range(neighbors.shape[-1]):
            index = neighbors[..., j]
            nh, ny, nx, nv = hidden[batch, index], target[batch, index], source[batch, index], valid[batch, index]
            dx = (source-nx)[:, :, None, None].expand(-1, -1, k, k, -1)
            dy = target[:, :, :, None]-ny[:, :, None]
            pair = F.gelu(self.left(hidden)[:, :, :, None]+self.right(nh)[:, :, None]+
                          self.relative(torch.cat([dx, dy], -1)))
            allowed = valid[..., None] & nv[:, :, None] & neighbor_valid[..., j, None, None]
            score = self.support_score(pair).squeeze(-1).masked_fill(~allowed, -torch.inf)
            # One neighbor gives ONE conditional categorical distribution over
            # its four mutually exclusive candidates and an explicit null.
            probability = torch.cat([score, self.no_support(hidden)], -1).softmax(-1)
            has = allowed.any(-1)
            total = total+(probability[..., :k, None]*self.message(pair)).sum(-2)*has[..., None]
            support = support+(1-probability[..., -1])*has
            count = count+has
        surrounding = total/count.clamp_min(1)[..., None]
        same = masked_mean(hidden, valid, 2)[:, :, None].expand_as(hidden)
        # A permutation-equivariant same-source competition exchange.
        updated = self.norm(hidden+self.update(torch.cat([hidden, same-hidden, surrounding], -1)))
        return torch.where(valid[..., None], updated, 0.), support/count.clamp_min(1), count > 0


class FourBranchAffine(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = copy.deepcopy(config)
        c, s = config['module'], config['semantics']
        d, p = c['hidden_dim'], c['projection_dim']
        if min(d, p, c['source_chunk']) < 1 or not 0 <= c['neighbors'] <= 8 or c['layers'] < 1:
            raise ValueError('Positive dimensions/layers and 0..8 source neighbors required')
        if min(c['logit_scale'], c['residual_scale_px']) <= 0:
            raise ValueError('Positive evidence and residual scales required')
        if c['source_dim'] != c['candidate_dim']:
            raise ValueError('Named structural cosine requires same-dimensional descriptors')
        self.source_projection = nn.Linear(c['source_dim'], p)
        self.target_projection = nn.Linear(c['candidate_dim'], p)
        self.semantic_enabled = s['enabled']
        self.semantic_samples = 1+4*len(s['context_radii_px'])
        semantic_input = 0
        if self.semantic_enabled:
            self.semantic_projection = nn.Linear(s['dimension'], p)
            semantic_input = self.semantic_samples*(2*p+1)
        self.encoder = nn.Sequential(nn.Linear(4*p+8+semantic_input, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.relations = nn.ModuleList([SparseRelationLayer(d) for _ in range(c['layers'])])
        self.queries = nn.Parameter(torch.randn(4, d)/math.sqrt(d))
        self.key = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.branch_state = nn.Sequential(nn.Linear(2*d, d), nn.GELU())
        self.score = nn.Sequential(nn.Linear(2*d, d), nn.GELU(), nn.Linear(d, 1))
        self.reject = nn.Sequential(nn.Linear(2*d, d), nn.GELU(), nn.Linear(d, 1))
        self.feedback = nn.Sequential(nn.Linear(2*d+4, d), nn.GELU(), nn.Linear(d, 1))
        self.feedback_reject = nn.Sequential(nn.Linear(2*d+4, d), nn.GELU(), nn.Linear(d, 1))
        self.auxiliary = nn.Linear(d, 1)
        self.auxiliary_reject = nn.Linear(d, 1)
        preferences = torch.tensor(c['preferences'], dtype=torch.float32)
        if preferences.shape != (4, 3) or not torch.isfinite(preferences).all() or (preferences <= 0).any():
            raise ValueError('Four positive structure/semantic/neighborhood preferences required')
        preferences = preferences/preferences.sum(-1, keepdim=True)
        if c['learnable_preferences']:
            self.preference_logits = nn.Parameter(preferences.log())
        else:
            self.register_buffer('fixed_preferences', preferences)

    def forward(self, source_xy, candidate_xy, candidate_logits, source_features, candidate_features,
                source_valid, candidate_valid, source_image_hw, target_image_hw, *, semantic_fields=None):
        c = self.config['module']
        x = prepare_inputs(source_xy, candidate_xy, candidate_logits, source_features, candidate_features,
                           source_valid, candidate_valid, source_image_hw, target_image_hw, c)
        sv, cv = x['source_valid'], x['candidate_valid']
        b, n, k = cv.shape
        sx = normalize_coordinates(x['source_xy'], x['source_image_hw'])
        ty = normalize_coordinates(x['candidate_xy'], x['target_image_hw'])
        sf = F.normalize(self.source_projection(x['source_features']), dim=-1)[:, :, None].expand(-1, -1, k, -1)
        tf = F.normalize(self.target_projection(x['candidate_features']), dim=-1)
        # Explicit structural evidence has named, bounded physical inputs:
        # equal mean of descriptor cosine mapped to[0,1] and sigmoid(raw/T).
        cosine = (F.normalize(x['source_features'], dim=-1)[:, :, None]*
                  F.normalize(x['candidate_features'], dim=-1)).sum(-1).clamp(-1, 1)
        structure = .5*((cosine+1)/2+torch.sigmoid(x['candidate_logits']/c['logit_scale']))
        score = torch.tanh(x['candidate_logits']/c['logit_scale'])
        parts = [sf, tf, sf-tf, sf*tf, score[..., None], structure[..., None],
                 sx[:, :, None].expand(-1, -1, k, -1), ty, cv[..., None].to(score.dtype),
                 (score-masked_mean(score[..., None], cv, 2).squeeze(-1)[..., None])[..., None]]
        semantic, semantic_available = torch.zeros_like(score), torch.zeros_like(cv)
        semantic_sample_valid = cv.new_zeros((b, n, k, self.semantic_samples))
        if self.semantic_enabled:
            if semantic_fields is None:
                raise ValueError('Enabled semantics requires explicit optical-teacher and SAR-adapter fields')
            radii = self.config['semantics']['context_radii_px']
            optical_field = dict(semantic_fields['optical'])
            optical_field['feature'] = optical_field['feature'].detach()
            so, so_valid = sample_context(optical_field, x['source_xy'], radii)
            st, st_valid = sample_context(semantic_fields['sar'], x['candidate_xy'], radii)
            semantic_sample_valid = so_valid[:, :, None] & st_valid & cv[..., None]
            so = so[:, :, None].expand_as(st)
            cosine_sem = (F.normalize(so, dim=-1)*F.normalize(st, dim=-1)).sum(-1).clamp(-1, 1)
            semantic = (((cosine_sem+1)/2)*semantic_sample_valid).sum(-1)/semantic_sample_valid.sum(-1).clamp_min(1)
            semantic_available = semantic_sample_valid.any(-1)
            # Keep continuous two-sided context, not only the scalar cosine.
            ps = self.semantic_projection(so)*semantic_sample_valid[..., None]
            pt = self.semantic_projection(st)*semantic_sample_valid[..., None]
            parts.append(torch.cat([ps, pt, semantic_sample_valid[..., None].to(score.dtype)], -1).flatten(-2))
        elif semantic_fields is not None:
            raise ValueError('Explicit semantic ablation cannot silently consume semantic fields')
        nodes = torch.where(cv[..., None], self.encoder(torch.cat(parts, -1)), 0.)
        neighbors, neighbor_valid = geometry_knn(x['source_xy'], sv, c['neighbors'], c['source_chunk'], x)
        support, support_available = torch.zeros_like(score), torch.zeros_like(cv)
        for layer in self.relations:
            nodes, support, support_available = layer(nodes, sx, ty, cv, neighbors, neighbor_valid)
        evidence = torch.stack([structure, semantic, support], -1)*cv[..., None]
        available = torch.stack([cv, semantic_available, support_available], -1)
        preferences = self.preference_logits.softmax(-1) if c['learnable_preferences'] else self.fixed_preferences
        effective = preferences[None, :, None, None]*available[:, None]
        effective = effective/effective.sum(-1, keepdim=True).clamp_min(1e-12)
        flat, legal = nodes.flatten(1, 2), cv.flatten(1, 2)
        attention = torch.einsum('hd,bmd->bhm', self.queries, self.key(flat))/math.sqrt(nodes.shape[-1])
        # Null attention token makes empty/all-invalid pairs finite.
        attention = torch.cat([attention.masked_fill(~legal[:, None], -torch.inf), attention.new_zeros((b, 4, 1))], -1).softmax(-1)
        state = torch.einsum('bhm,bmd->bhd', attention[..., :-1], self.value(flat))
        state = self.branch_state(torch.cat([state, self.queries[None].expand(b, -1, -1)], -1))
        branch_nodes = nodes[:, None].expand(-1, 4, -1, -1, -1)
        z = state[:, :, None, None].expand_as(branch_nodes)
        context = masked_mean(nodes, cv, 2)
        null_input = torch.cat([context[:, None].expand(-1, 4, -1, -1), state[:, :, None].expand(-1, -1, n, -1)], -1)
        initial_scores = self.score(torch.cat([branch_nodes, z], -1)).squeeze(-1)
        initial_scores = initial_scores+c['preference_strength']*(effective*evidence[:, None]).sum(-1)
        initial = torch.cat([initial_scores.masked_fill(~cv[:, None], -torch.inf), self.reject(null_input)], -1)
        fit_args = (x['source_xy'], x['candidate_xy'])
        first, first_valid, first_log = weighted_affine(*fit_args, initial.softmax(-1)[..., :k],
                                                        x['source_image_hw'], x['target_image_hw'], self.config['fit'])
        feedback_matrix = first.detach() if c['feedback_detach_affine'] else first
        residual = x['candidate_xy'][:, None]-project(feedback_matrix, x['source_xy'])[:, :, :, None]
        scaled = torch.tanh(residual/c['residual_scale_px'])*first_valid[:, :, None, None, None]
        length = torch.tanh(torch.linalg.vector_norm(residual, dim=-1)/c['residual_scale_px'])*first_valid[:, :, None, None]
        geometry = torch.cat([scaled, length[..., None], first_valid[:, :, None, None, None].expand(-1, -1, n, k, -1)], -1)
        feedback_input = torch.cat([branch_nodes, z, geometry], -1)
        candidate_update = self.feedback(feedback_input).squeeze(-1)
        null_update = self.feedback_reject(masked_mean(feedback_input, cv[:, None].expand(-1, 4, -1, -1), 3))
        final = initial+torch.cat([candidate_update, null_update], -1)
        probability = final.softmax(-1)
        soft, soft_valid, soft_log = weighted_affine(*fit_args, probability[..., :k],
                                                     x['source_image_hw'], x['target_image_hw'], self.config['fit'])
        choice = probability.argmax(-1)
        selected_valid = (choice < k) & sv[:, None] & cv[:, None].expand(-1, 4, -1, -1).gather(-1, choice.clamp_max(3)[..., None]).squeeze(-1)
        selected = torch.where(selected_valid, choice, -torch.ones_like(choice))
        selected_weight = probability.gather(-1, choice[..., None]).squeeze(-1)*selected_valid
        hard_weights = F.one_hot(choice.clamp_max(3), 4).to(probability.dtype)*selected_weight[..., None]
        hard, hard_valid, hard_log = weighted_affine(*fit_args, hard_weights,
                                                     x['source_image_hw'], x['target_image_hw'], self.config['fit'])
        controls = control_grid(x['source_image_hw'], x['source_xy'], c['control_grid'])
        both_valid = soft_valid & hard_valid
        gap = torch.where(both_valid, projection_rmse(soft.detach(), hard.detach(), controls), 0.)
        auxiliary = torch.cat([self.auxiliary(nodes).squeeze(-1).masked_fill(~cv, -torch.inf), self.auxiliary_reject(context)], -1)
        return dict(edge_features=nodes, explicit_evidence=evidence, semantic_available=semantic_available,
                    initial_logits=initial, final_logits=final, final_prob=probability,
                    auxiliary_logits=auxiliary, selected_candidate=selected, selected_valid=selected_valid,
                    selected_weight=selected_weight, affine_soft=soft, affine_hard=hard,
                    soft_valid=soft_valid, hard_valid=hard_valid,
                    diagnostics=dict(initial_affine_soft=first, initial_soft_valid=first_valid,
                        initial_fit=first_log, soft_fit=soft_log, hard_fit=hard_log,
                        source_valid=sv, candidate_valid=cv, branch_state=state,
                        preference_weights=preferences.detach(), effective_preference_weights=effective.detach(),
                        evidence_available=available, semantic_sample_valid=semantic_sample_valid,
                        semantic_enabled=self.semantic_enabled, semantic_metadata=None if semantic_fields is None else semantic_fields['metadata'],
                        neighbor_indices=neighbors, neighbor_valid=neighbor_valid,
                        repeat_rmse_px=self.config['evaluation']['repeat_rmse_px'],
                        feedback_residual_px=residual, feedback_affine_detached=c['feedback_detach_affine'],
                        soft_hard_rmse_px=gap, soft_hard_valid=both_valid, control_xy=controls,
                        slots='fixed branch order 0..3; invalid ZERO matrices; no selection or deduplication'))
