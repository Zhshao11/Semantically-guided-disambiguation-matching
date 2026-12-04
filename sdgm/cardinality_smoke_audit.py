"""Budget/configuration/optimizer clocks for the controlled H1 update check."""
import torch


def validate_smoke(cfg,prepared,single):
    if not cfg['training_authorized'] or cfg['optimizer_updates']!=100:
        raise ValueError('Only the explicitly bounded100 update smoke is supported')
    s=cfg['smoke'];p=cfg['sample_policy']
    if s['target_actual_updates']!=100 or s['max_main_loops']!=150 or s['restore_replay_updates']!=2:
        raise ValueError('Main/replay budgets differ from locked protocol')
    if s['monitor_updates']!=[0,100] or s['save_at_update']!=50:
        raise ValueError('Fixed monitor/restore schedule required')
    if (p['split'],p['families'],p['pairs_per_family'],p['batch_size'],p['epoch'])!=('train',8,1,2,1):
        raise ValueError('Exactly the same train8/four fixed batches required')
    for key in ['optimizer','gradient_accumulation','amp']:
        if prepared['training'][key]!=single['training'][key]:
            raise ValueError('Unreviewed difference from independent1x1: '+key)
    if prepared['training']['gradient_accumulation']!=1 or prepared['training']['amp']:
        raise ValueError('This checked runner supports the existing FP32 nonaccumulated configuration')
    if prepared['candidate_policy']!=single['candidate_policy'] or prepared['execution']!=single['execution']:
        raise ValueError('Candidate/numeric protocol changed')
    return prepared['training']['optimizer']


def assert_update_clock(optimizer,scheduler,progress,step_hooks):
    assert progress.loops==progress.actual_updates+progress.natural_skips
    assert scheduler.last_epoch==progress.actual_updates==step_hooks
    for state in optimizer.state.values():
        step=state.get('step')
        if step is not None:
            assert torch.isfinite(step) and 0<int(step)<=progress.actual_updates
    assert all(group['lr']==.001 for group in optimizer.param_groups)


def parameter_group_changes(changes,names):
    result={}
    for name in names:
        prefix='sar_adapter' if name=='sar_adapter' else 'generator.'+name
        values=[v['l2'] for k,v in changes['parameters'].items() if k==prefix or k.startswith(prefix+'.')]
        if not values:raise ValueError('No parameters matched audit group: '+name)
        result[name]=sum(v*v for v in values)**.5
    return result
