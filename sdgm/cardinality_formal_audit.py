"""Formal-run authorization normalization; no model or supervision changes."""
import copy


def validate_formal(config,prepared,single):
    if not config.get('training_authorized') or not config.get('development_evaluation_authorized'):
        raise PermissionError('Both fixed-budget training and development evaluation must be authorized')
    normalized=copy.deepcopy(config)
    for key in ['stage','authorization','training_authorized','development_evaluation_authorized','output']:
        normalized[key]=prepared[key]
    normalized['evaluation']['prepared_only']=prepared['evaluation']['prepared_only']
    if normalized!=prepared:raise ValueError('Formal configuration changes the reviewed prepared protocol')
    for key in ['training','data','execution','candidate_policy','initialization_seed','monitor','checkpoints']:
        if config[key]!=single[key]:raise ValueError('Unreviewed difference from independent1x1: '+key)
    t=config['training']
    if (t['target_actual_updates'],t['max_loops'],t['batch_size'],t['gradient_accumulation'],t['amp'])!=(5000,7500,2,1,False):
        raise ValueError('Only existing5000/7500 nonaccumulated FP32 protocol is supported')
    if config['ablation']['candidate_count']!=4 or config['ablation']['hypothesis_count']!=1:
        raise ValueError('K4/H1 required')
    return prepared
