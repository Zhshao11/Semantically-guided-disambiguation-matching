"""Four isolated K4/H1 review paths; no optimizer or training driver here."""
import copy

import numpy as np
import torch
from torch import nn

from .cardinality_ablation import CardinalityAffine, prepare_inputs
from .cardinality_ablation_loss import cardinality_loss
from .candidate_support import BoundedScoreHead, joint_support, affine_support
from .four_branch_localization import filter_and_fit
from .cardinality_control import refine_and_fit_single
from .local_refinement import sample_map


METHODS = ('baseline_continue', 'candidate_joint_support',
           'affine_higher_order_support', 'refine_before_select')


class MechanismAffine(CardinalityAffine):
    def __init__(self, generator_config, mechanism_config):
        # All construction is CPU under fork_rng, preserving public RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(mechanism_config['initialization_seed'])
            super().__init__(generator_config)
            self.mechanism_config = copy.deepcopy(mechanism_config)
            if generator_config['module']['candidate_count'] != 4 or self.queries.shape[0] != 1:
                raise ValueError('K4/H1 required')
            method = mechanism_config['method']
            if method not in METHODS:
                raise ValueError('Unknown mechanism')
            if mechanism_config.get('neighbors', generator_config['module']['neighbors']) != generator_config['module']['neighbors']:
                raise ValueError('B1 reuses existing source neighborhood; counts must agree')
            a = mechanism_config['affine']
            if not (1 <= a['max_triangles'] <= 4 and 3 <= a['anchor_pool'] <= 16 and a['min_area_px2'] > 0 and a['max_condition'] >= 1 and a['max_abs_barycentric'] >= 1 and a['sigma_px'] > 0):
                raise ValueError('Invalid bounded affine factor configuration')
            d = generator_config['module']['hidden_dim']
            if method != 'baseline_continue':
                extra = {'candidate_joint_support': 1, 'affine_higher_order_support': 3, 'refine_before_select': 13}[method]
                self.correction = BoundedScoreHead(d+extra, mechanism_config['hidden_dim'], mechanism_config['residual_bound'])

    def load_endpoint(self, state):
        """Strict common-state equality; only correction.* may be newly added."""
        with torch.random.fork_rng(devices=[]):
            common = CardinalityAffine(self.config)
        common.load_state_dict(state, strict=True)
        missing, unexpected = self.load_state_dict(state, strict=False)
        expected = {k for k in self.state_dict() if k.startswith('correction.')}
        if set(missing) != expected or unexpected:
            raise ValueError('Unexpected checkpoint mapping')
        for key, value in state.items():
            if not torch.equal(self.state_dict()[key].cpu(), value.cpu()):
                raise ValueError('Common endpoint state differs: '+key)

    def _prefit_adjustment(self, inputs, nodes, relation_input, neighbors, neighbor_valid, scores, mechanism_context):
        cfg = self.mechanism_config
        method = cfg['method']
        if method == 'baseline_continue' or cfg['bypass']:
            return scores, dict(method=method, bypass=True)
        valid = inputs['candidate_valid']
        if method == 'candidate_joint_support':
            if cfg['support_mode'] != 'cross_source':
                raise NotImplementedError('pointwise_only is a reserved control, not run')
            support, log = joint_support(self.relations[-1], relation_input, inputs, neighbors, neighbor_valid)
            usable = valid & (log['valid_neighbor_count'] > 0)
            features = torch.cat([nodes, support[...,None]], -1)
        elif method == 'affine_higher_order_support':
            stats, usable, log = affine_support(inputs, cfg['affine'])
            features = torch.cat([nodes, stats], -1)
        else:
            if cfg['readout_mode'] != 'relational' or cfg['query_allocation'] != 'four_candidates':
                raise NotImplementedError('Independent/matched-query controls reserved for review')
            if mechanism_context is None:
                raise ValueError('B3 requires genuine frozen locator evidence')
            usable = valid  # Failed reviews remain identifiable and can be rejected by the head.
            features = torch.cat([nodes, mechanism_context['evidence'].detach()], -1)
            log = dict(local=mechanism_context)
        delta = self.correction(features, usable)
        return scores+delta[:,None], dict(**log, delta=delta, method=method, bypass=False)


@torch.no_grad()
def review_candidates(refiner, maps, inputs, source_support, target_support, chunk):
    """Mature locator with four actual raw centers, no affine prior/warping.

    Source windows stride4/2 have physical centers s*i+(s-1)/2. Offsets and
    residuals already use ORIGINAL pixel units. Failed endpoints retain raw
    coordinates and IDs; final eligibility still requires refine_valid.
    """
    if refiner.training or any(p.requires_grad for p in refiner.parameters()):
        raise ValueError('Mature locator must be frozen/eval')
    raw = inputs['candidate_xy']
    valid = inputs['candidate_valid'] & inputs['source_valid'][...,None]
    b, n, k, _ = raw.shape
    if k != 4 or chunk < 1:
        raise ValueError('Four distinct candidate slots and positive source chunk required')
    # Clean invalid evidence before invoking the legacy sampler, retaining raw
    # arrays separately (including arbitrary invalid placeholders).
    clean = torch.where(valid[...,None], raw, 0.)
    outputs = []
    query_count = 0
    for begin in range(0, n, chunk):
        end = min(begin+chunk, n)
        keep = valid[:,begin:end]
        if not keep.any():
            outputs.append(None)
            continue
        local = refiner(maps, inputs['source_xy'][:,begin:end], clean[:,begin:end], keep,
                        source_support, target_support)
        outputs.append(local)
        query_count += int(keep.sum())
    result = dict(refined=clean.clone(), first=clean.clone(), residual=torch.zeros_like(clean),
                  valid=torch.zeros_like(valid), probability=raw.new_zeros(valid.shape),
                  quality_logit=raw.new_zeros(valid.shape))
    for stage, offset in [('stage4',refiner.offset4),('stage2',refiner.offset2)]:
        shape = (b,n,k,len(offset))
        result[stage] = dict(score=raw.new_zeros(shape), prob=raw.new_zeros(shape),
                             valid=valid.new_zeros(shape), active=torch.zeros_like(valid),
                             positions=raw.new_zeros((*shape,2)))
    for j, local in enumerate(outputs):
        if local is None:
            continue
        begin, end = j*chunk, min((j+1)*chunk,n)
        for key in ['refined','first','residual','valid','probability','quality_logit']:
            result[key][:,begin:end] = local[key]
        for stage in ['stage4','stage2']:
            for key in result[stage]:
                result[stage][key][:,begin:end] = local[stage][key]
    refine_valid = valid & result['valid'] & torch.isfinite(result['refined']).all(-1)
    active = torch.where(refine_valid[...,None], result['refined'], clean)
    evidence = []
    for key in ['peak','gap','entropy','fraction']:
        for stage in ['stage4','stage2']:
            item = result[stage]
            if key == 'peak':
                value = item['prob'].amax(-1)
            elif key == 'gap':
                values = item['score'].masked_fill(~item['valid'], -torch.inf).topk(2,-1).values
                value = torch.where(item['valid'].sum(-1)>=2, values[...,0]-values[...,1], 0.)
            elif key == 'entropy':
                value = -(item['prob']*item['prob'].clamp_min(1e-8).log()).sum(-1)/np.log(item['prob'].shape[-1])
            else:
                value = item['valid'].to(raw.dtype).mean(-1)
            evidence.append(value)
    evidence.extend([(result['first']-clean).norm(dim=-1)/8,
                     (result['refined']-result['residual']-result['first']).norm(dim=-1)/8,
                     result['residual'].norm(dim=-1)/2, result['probability'], refine_valid.to(raw.dtype)])
    evidence = torch.stack(evidence,-1)*valid[...,None]
    if evidence.shape[-1] != 13 or not torch.isfinite(evidence).all():
        raise FloatingPointError('Invalid actual locator evidence')
    return dict(**result, evidence=evidence, refine_valid=refine_valid,
                candidate_xy_refined=result['refined'], candidate_xy_active=active,
                active_from_refined=refine_valid, initial_centers=clean,
                requested_valid_candidate_queries=int(valid.sum()), actual_candidate_queries=query_count,
                dense_candidate_slots_evaluated=sum(0 if p is None else p['valid'].numel() for p in outputs),
                shared_affine_prior=None, complete_locator_passes=1,
                evidence_names=['peak4','peak2','gap4','gap2','entropy4','entropy2','fraction4','fraction2',
                                'stage4_displacement_div8','stage2_displacement_div8','residual_div2','quality','refine_valid'])


def mechanism_forward(generator, inputs, *, semantic_fields=None, refiner=None, maps=None,
                      pyramid=None, source_support=None, target_support=None, chunk=32):
    """GT-free common entry; returns output, active inputs, immutable raw bank, evidence."""
    cfg = generator.mechanism_config
    active = dict(inputs)
    local = None
    if cfg['method'] == 'refine_before_select' and not cfg['bypass']:
        # Same input validation as B0; no bogus center allowed to enter sampler.
        clean = prepare_inputs(**inputs, module_config=generator.config['module'])
        local = review_candidates(refiner,maps,clean,source_support,target_support,chunk)
        active['candidate_xy'] = local['candidate_xy_active']
        # Original frozen retrieval logits remain raw provenance. Resample the
        # actual stride8 descriptor at the active location for consistent nodes.
        active['candidate_features'] = sample_map(pyramid['sar8'].detach(), active['candidate_xy']).detach()
    output = generator(**active, semantic_fields=semantic_fields, mechanism_context=local)
    return output, active, local


def mechanism_loss(output, active_inputs, *args, method, label_policy=None, **kwargs):
    """Explicit review boundary: B3 labels must be defined on active coordinates.

    No implicit old-coordinate targets. User left this protocol pending review.
    This interface is prepared, not an authorization to train.
    """
    if method == 'refine_before_select' and label_policy != 'active_8_12_explicitly_reviewed':
        raise PermissionError('B3 active-coordinate 8/12px label protocol awaits code review')
    return cardinality_loss(output, active_inputs, *args, **kwargs)


@torch.inference_mode()
def terminal_once(method, output, inputs, raw_inputs, local, index, refiner, maps,
                  source_support, target_support, foundation, *, bypass=False):
    """One singleton original backend; B3 reuses endpoints, no second locator."""
    coarse = output['affine_hard'][index,0]
    valid = bool(output['hard_valid'][index,0])
    if not valid:
        return dict(localized=None, selected=None, final=None, inliers=None, backend_calls=0,
                    failure_stage='hard_affine_invalid')
    source = inputs['source_xy'][index:index+1]
    if method != 'refine_before_select' or bypass:
        value = refine_and_fit_single(refiner,{k:v[index:index+1] for k,v in maps.items()},source,
            coarse,valid,output['selected_valid'][index,0],inputs['source_valid'][index:index+1],
            source_support[index:index+1],target_support[index:index+1],foundation)
        return dict(**value, backend_calls=1, failure_stage=None if value['final']['valid'] else 'terminal_filter_or_fit')
    choice = output['selected_candidate'][index,0].clamp_min(0)
    rows = torch.arange(source.shape[1],device=source.device)
    targets = inputs['candidate_xy'][index,rows,choice]
    eligible = output['selected_valid'][index,0] & local['refine_valid'][index,rows,choice]
    quality = local['probability'][index,rows,choice]
    selected, final, inliers = filter_and_fit(source[0].cpu().numpy(),targets.cpu().numpy(),
        eligible.cpu().numpy(),quality.cpu().numpy(),coarse.cpu().numpy(),foundation)
    return dict(localized=dict(refined=targets.cpu().numpy(),valid=eligible.cpu().numpy(),probability=quality.cpu().numpy()),
                selected=selected,final=final,inliers=inliers,backend_calls=1,
                failure_stage=None if final['valid'] else 'terminal_filter_or_fit')
