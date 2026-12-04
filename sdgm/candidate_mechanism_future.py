"""Future experiment state contract; execution remains locked for code review.

No optimizer is constructed. A later reviewed training driver may pass its own
fresh optimizer to save/restore, after explicit authorization and label locking.
"""
import copy

import torch

from .four_branch_smoke_audit import object_digest


def require_training_protocol(config):
    if not config.get('training_authorized'):
        raise PermissionError('Explicit post-review training authorization required')
    future=config['future_training']
    if future['status']!='locked_after_review' or config['label_policy']['status']!='locked_after_review':
        raise PermissionError('Optimizer settings and label protocol must be locked after review')
    if future['learning_rate'] is None or future['weight_decay'] is None:
        raise ValueError('No implicit reuse of historical learning rate')


def continuation_state(config, model, sar_adapter, optimizer_state, scheduler_state,
                       rng_state, sampler_state, counts, coverage, frozen_hashes):
    require_training_protocol(config)
    return dict(protocol=copy.deepcopy(config),protocol_digest=object_digest(config),
        model=copy.deepcopy(model.state_dict()),sar_adapter=copy.deepcopy(sar_adapter.state_dict()),
        optimizer=copy.deepcopy(optimizer_state),scheduler=copy.deepcopy(scheduler_state),
        rng=copy.deepcopy(rng_state),sampler=copy.deepcopy(sampler_state),counts=copy.deepcopy(counts),
        coverage=copy.deepcopy(coverage),frozen_hashes=copy.deepcopy(frozen_hashes),
        endpoint_sha256=config['endpoint']['sha256'],schema='candidate_mechanisms_v1')


def validate_resume(state, config, frozen_hashes):
    require_training_protocol(config)
    if state['schema']!='candidate_mechanisms_v1' or state['protocol_digest']!=object_digest(config):
        raise ValueError('Resume protocol identity differs')
    if state['endpoint_sha256']!=config['endpoint']['sha256'] or state['frozen_hashes']!=frozen_hashes:
        raise ValueError('Resume endpoint/frozen identity differs')
    return state


def evaluation_eligibility(config):
    require_training_protocol(config)
    if not config.get('development_evaluation_authorized'):
        raise PermissionError('Full development evaluation requires explicit authorization')
    return copy.deepcopy(config['future_evaluation'])
