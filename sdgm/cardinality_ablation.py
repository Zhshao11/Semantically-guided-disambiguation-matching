"""Isolated K/H cardinality ablation; defaults exactly reproduce reviewed4x4 math."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from .candidate_relation_disambiguation import masked_mean,normalize_coordinates,source_knn,sizes_tensor
from .four_branch_affine import SparseRelationLayer
from .four_branch_geometry import control_grid,project,projection_rmse,weighted_affine
from .four_branch_semantics import sample_context


def prepare_inputs(source_xy,candidate_xy,candidate_logits,source_features,candidate_features,source_valid,candidate_valid,source_image_hw,target_image_hw,module_config):
    b,n,k=candidate_valid.shape
    if k!=module_config.get('candidate_count',4) or k not in (1,4):raise ValueError('Locked K1 or K4 required')
    if source_xy.shape!=(b,n,2) or candidate_xy.shape!=(b,n,k,2) or candidate_logits.shape!=(b,n,k):raise ValueError('Candidate shape mismatch')
    if source_features.shape!=(b,n,module_config['source_dim']) or candidate_features.shape!=(b,n,k,module_config['candidate_dim']):raise ValueError('Structural feature shape mismatch')
    if source_valid.shape!=(b,n) or source_valid.dtype!=torch.bool or candidate_valid.dtype!=torch.bool:raise ValueError('Boolean masks required')
    if n>module_config['max_sources'] or b>module_config['max_batch']:raise ValueError('Resource bound exceeded')
    if any(t.device!=source_xy.device or t.dtype!=source_xy.dtype for t in [candidate_xy,candidate_logits,source_features,candidate_features]):raise ValueError('Evidence dtype/device mismatch')
    sh=sizes_tensor(source_image_hw,b,source_xy);th=sizes_tensor(target_image_hw,b,source_xy)
    sv=source_valid.detach();cv=candidate_valid.detach()&sv[...,None]
    def clean(value,mask):
        while mask.ndim<value.ndim:mask=mask[...,None]
        result=torch.where(mask,value.detach(),torch.zeros_like(value))
        if not torch.isfinite(result).all():raise ValueError('Nonfinite valid evidence')
        return result
    source=clean(source_xy,sv);target=clean(candidate_xy,cv)
    for xy,mask,hw in [(source,sv,sh),(target,cv,th)]:
        extent=hw.flip(-1)-1
        while extent.ndim<xy.ndim:extent=extent.unsqueeze(1)
        if (mask&~((xy>=0).all(-1)&(xy<=extent).all(-1))).any():raise ValueError('Valid coordinates outside image')
    return dict(source_xy=source,candidate_xy=target,candidate_logits=clean(candidate_logits,cv),source_features=clean(source_features,sv),candidate_features=clean(candidate_features,cv),source_valid=sv,candidate_valid=cv,source_image_hw=sh,target_image_hw=th)


def top_one_inputs(inputs):
    """Highest original frozen structural score, ties by physical target(y,x).

    Return TRUE K1 tensors before graph/attention/selection, not4 copies.
    An all-invalid source remains invalid and retains its source-valid flag.
    """
    valid=inputs['candidate_valid']&inputs['source_valid'][...,None]
    xy=inputs['candidate_xy'];score=inputs['candidate_logits']
    ids=((xy[...,1]-3.5)/8).round().long()*32+((xy[...,0]-3.5)/8).round().long()
    canonical=ids.masked_fill(~valid,torch.iinfo(torch.long).max).argsort(dim=-1,stable=True)
    ordered=score.gather(-1,canonical).masked_fill(~valid.gather(-1,canonical),-torch.inf)
    best=canonical.gather(-1,ordered.argmax(-1,keepdim=True))
    result=dict(inputs)
    for key in ['candidate_xy','candidate_logits','candidate_features','candidate_valid']:
        value=inputs[key];index=best
        while index.ndim<value.ndim:index=index[...,None]
        result[key]=value.gather(2,index.expand(*best.shape,*value.shape[3:]))
    result['candidate_valid']=valid.any(-1,keepdim=True)
    return result,best.squeeze(-1)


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
                    edges = sorted((cv[i][k], *target[i][k], score[i][k], *features[i][k]) for k in range(tie_evidence['candidate_valid'].shape[-1]))
                    return (*coordinates[i][::-1], *sf[i], tuple(edges))
                order[batch] = torch.tensor(sorted(ids, key=key), device=source.device)
            ordered = source.gather(1, order[..., None].expand(-1, -1, 2))
    ordered_valid = valid.gather(1, order)
    ids, keeps = source_knn(ordered, ordered_valid, count, chunk)
    mapped = order.gather(1, ids.flatten(1)).reshape_as(ids)
    inverse = order.argsort(1)
    return (mapped.gather(1, inverse[..., None].expand_as(mapped)),
            keeps.gather(1, inverse[..., None].expand_as(keeps)))


class CardinalityAffine(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = copy.deepcopy(config)
        c, s = config['module'], config['semantics']
        d, p = c['hidden_dim'], c['projection_dim']
        hypotheses=int(c.get('hypothesis_count',4))
        if hypotheses not in (1,4):raise ValueError('Only fixed H1/H4')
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
        self.queries = nn.Parameter(torch.randn(hypotheses, d)/math.sqrt(d))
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
        if preferences.shape != (hypotheses, 3) or not torch.isfinite(preferences).all() or (preferences <= 0).any():
            raise ValueError('Four positive structure/semantic/neighborhood preferences required')
        preferences = preferences/preferences.sum(-1, keepdim=True)
        if c['learnable_preferences']:
            self.preference_logits = nn.Parameter(preferences.log())
        else:
            self.register_buffer('fixed_preferences', preferences)

    def _prefit_adjustment(self, inputs, nodes, relation_input, neighbors, neighbor_valid, scores, mechanism_context):
        """Identity extension point; no parameters, sampling, or arithmetic on B0."""
        if mechanism_context is not None:
            raise ValueError('Baseline does not consume mechanism evidence')
        return scores, {}

    def _feedback_geometry(self, geometry, candidate_valid, mechanism_context):
        """Identity for existing paths; B3 masks unusable candidate evidence."""
        return geometry

    def forward(self, source_xy, candidate_xy, candidate_logits, source_features, candidate_features,
                source_valid, candidate_valid, source_image_hw, target_image_hw, *, semantic_fields=None,
                mechanism_context=None, feedback_scale=1., capture_relation_input=False):
        # Review-only caller may scale the actual additive feedback residual.
        # Default/one keeps the exact original addition, including null update.
        if type(feedback_scale) not in (int, float) or not math.isfinite(feedback_scale) or feedback_scale < 0:
            raise ValueError('Finite nonnegative scalar feedback strength required')
        c = self.config['module']
        x = prepare_inputs(source_xy, candidate_xy, candidate_logits, source_features, candidate_features,
                           source_valid, candidate_valid, source_image_hw, target_image_hw, c)
        sv, cv = x['source_valid'], x['candidate_valid']
        b, n, k = cv.shape
        h=self.queries.shape[0]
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
            relation_input = nodes
            nodes, support, support_available = layer(nodes, sx, ty, cv, neighbors, neighbor_valid)
        evidence = torch.stack([structure, semantic, support], -1)*cv[..., None]
        available = torch.stack([cv, semantic_available, support_available], -1)
        preferences = self.preference_logits.softmax(-1) if c['learnable_preferences'] else self.fixed_preferences
        effective = preferences[None, :, None, None]*available[:, None]
        effective = effective/effective.sum(-1, keepdim=True).clamp_min(1e-12)
        flat, legal = nodes.flatten(1, 2), cv.flatten(1, 2)
        attention = torch.einsum('hd,bmd->bhm', self.queries, self.key(flat))/math.sqrt(nodes.shape[-1])
        # Null attention token makes empty/all-invalid pairs finite.
        attention = torch.cat([attention.masked_fill(~legal[:, None], -torch.inf), attention.new_zeros((b, h, 1))], -1).softmax(-1)
        state = torch.einsum('bhm,bmd->bhd', attention[..., :-1], self.value(flat))
        state = self.branch_state(torch.cat([state, self.queries[None].expand(b, -1, -1)], -1))
        branch_nodes = nodes[:, None].expand(-1, h, -1, -1, -1)
        z = state[:, :, None, None].expand_as(branch_nodes)
        context = masked_mean(nodes, cv, 2)
        null_input = torch.cat([context[:, None].expand(-1, h, -1, -1), state[:, :, None].expand(-1, -1, n, -1)], -1)
        initial_scores = self.score(torch.cat([branch_nodes, z], -1)).squeeze(-1)
        initial_scores = initial_scores+c['preference_strength']*(effective*evidence[:, None]).sum(-1)
        scores_before_adjustment = initial_scores
        initial_scores, mechanism_log = self._prefit_adjustment(
            x, nodes, relation_input, neighbors, neighbor_valid, initial_scores, mechanism_context)
        initial = torch.cat([initial_scores.masked_fill(~cv[:, None], -torch.inf), self.reject(null_input)], -1)
        fit_args = (x['source_xy'], x['candidate_xy'])
        first, first_valid, first_log = weighted_affine(*fit_args, initial.softmax(-1)[..., :k],
                                                        x['source_image_hw'], x['target_image_hw'], self.config['fit'])
        feedback_matrix = first.detach() if c['feedback_detach_affine'] else first
        residual = x['candidate_xy'][:, None]-project(feedback_matrix, x['source_xy'])[:, :, :, None]
        scaled = torch.tanh(residual/c['residual_scale_px'])*first_valid[:, :, None, None, None]
        length = torch.tanh(torch.linalg.vector_norm(residual, dim=-1)/c['residual_scale_px'])*first_valid[:, :, None, None]
        geometry = torch.cat([scaled, length[..., None], first_valid[:, :, None, None, None].expand(-1, -1, n, k, -1)], -1)
        geometry = self._feedback_geometry(geometry, cv, mechanism_context)
        feedback_input = torch.cat([branch_nodes, z, geometry], -1)
        candidate_update = self.feedback(feedback_input).squeeze(-1)
        null_update = self.feedback_reject(masked_mean(feedback_input, cv[:, None].expand(-1, h, -1, -1), 3))
        feedback_update = torch.cat([candidate_update, null_update], -1)
        final = initial+feedback_update if feedback_scale == 1. else initial+feedback_scale*feedback_update
        probability = final.softmax(-1)
        soft, soft_valid, soft_log = weighted_affine(*fit_args, probability[..., :k],
                                                     x['source_image_hw'], x['target_image_hw'], self.config['fit'])
        choice = probability.argmax(-1)
        selected_valid = (choice < k) & sv[:, None] & cv[:, None].expand(-1, h, -1, -1).gather(-1, choice.clamp_max(k-1)[..., None]).squeeze(-1)
        selected = torch.where(selected_valid, choice, -torch.ones_like(choice))
        selected_weight = probability.gather(-1, choice[..., None]).squeeze(-1)*selected_valid
        hard_weights = F.one_hot(choice.clamp_max(k-1), k).to(probability.dtype)*selected_weight[..., None]
        hard, hard_valid, hard_log = weighted_affine(*fit_args, hard_weights,
                                                     x['source_image_hw'], x['target_image_hw'], self.config['fit'])
        controls = control_grid(x['source_image_hw'], x['source_xy'], c['control_grid'])
        both_valid = soft_valid & hard_valid
        gap = torch.where(both_valid, projection_rmse(soft.detach(), hard.detach(), controls), 0.)
        auxiliary = torch.cat([self.auxiliary(nodes).squeeze(-1).masked_fill(~cv, -torch.inf), self.auxiliary_reject(context)], -1)
        result = dict(edge_features=nodes, explicit_evidence=evidence, semantic_available=semantic_available,
                    initial_logits=initial, final_logits=final, final_prob=probability,
                    auxiliary_logits=auxiliary, selected_candidate=selected, selected_valid=selected_valid,
                    selected_weight=selected_weight, affine_soft=soft, affine_hard=hard,
                    soft_valid=soft_valid, hard_valid=hard_valid,
                    diagnostics=dict(initial_affine_soft=first, initial_soft_valid=first_valid,
                        scores_before_adjustment=scores_before_adjustment,
                        mechanism=mechanism_log,
                        initial_fit=first_log, soft_fit=soft_log, hard_fit=hard_log,
                        source_valid=sv, candidate_valid=cv, branch_state=state,
                        preference_weights=preferences.detach(), effective_preference_weights=effective.detach(),
                        evidence_available=available, semantic_sample_valid=semantic_sample_valid,
                        semantic_enabled=self.semantic_enabled, semantic_metadata=None if semantic_fields is None else semantic_fields['metadata'],
                        neighbor_indices=neighbors, neighbor_valid=neighbor_valid,
                        repeat_rmse_px=self.config['evaluation']['repeat_rmse_px'],
                        feedback_residual_px=residual, feedback_affine_detached=c['feedback_detach_affine'],
                        feedback_geometry=geometry, feedback_candidate_valid=cv,
                        soft_hard_rmse_px=gap, soft_hard_valid=both_valid, control_xy=controls,
                        slots='fixed retained query identities; invalid ZERO matrices; no selection or deduplication'))
        if capture_relation_input:
            result['diagnostics'].update(feedback_candidate_update=candidate_update,
                feedback_null_update=null_update, feedback_scale=feedback_scale,
                relation_input_for_joint_support=relation_input)
        return result
