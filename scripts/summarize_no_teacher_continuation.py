"""Delivery of contracted curves/budgets and already-recorded mechanism rates.

No image/model inference, checkpoint selection reruns or new offline mechanism
investigation. Verifies the authorized presentation ledger and saved selection.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import torch

from sdgm.module_protocol import ProtocolBundle,ParentStream,digest
from sdgm.four_branch_smoke_audit import object_digest


def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csv_write(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);args=p.parse_args()
    root=Path(args.root);out=Path(args.output);out.mkdir(exist_ok=True,parents=True)
    bundle=ProtocolBundle('artifacts/candidate_module_v3_20261204/frozen');members={r['pair_id'] for r in bundle.roles['module_train']}
    stream=ParentStream(bundle.parent_plan['train'],members,epochs=4)
    for epoch in range(2):
        while stream.position<8044:stream.next_microbatch(4)
        stream.finish_epoch()
    expected=[]
    for epoch in range(2,4):
        while stream.position<8044:expected+=stream.next_microbatch(4)
        stream.finish_epoch()
    assert len(expected)==3000
    curves=[];budgets=[];rates=[];rate_rows=[];selections=[];audits=[]
    for m in ['B0','B1','B2','B3']:
        r=root/m;completion=read(r/'completion.json');config=read(r/'continuation_config.json');restore=read(r/'restore_audit.json')
        assert completion['status']=='complete' and completion['added_presentations']==3000 and completion['presentations']==6000
        assert completion['coverage_min']==completion['coverage_max']==4 and completion['epochs']==4
        assert restore['passed'] and restore['scheduler_last_epoch']==750 and restore['learning_rates']==[.0003,.001]
        assert read(r/'parent_immutability.json')['unchanged']
        access=read(r/'continuation_access.json')
        assert access['unique_pairs']==dict(training=1500,module_val=176) and not access['module_test']
        assert not access['official_val_test'] and not access['unused_train']
        logs=[json.loads(x) for x in (r/'continuation_training.jsonl').read_text().splitlines()]
        actual=[e for w in logs for b in w['logs'] for e in b['presentations']]
        assert actual==expected
        assert all(w['epoch'] in [3,4] and w['lrs']==[.0003,.001] and w['scheduler_last_epoch']==w['actual_updates'] for w in logs)
        assert len(logs)==completion['windows']-config['inherited_counters']['windows']
        assert len(logs)==completion['added_actual_updates']+completion['added_natural_skips']
        assert Counter(e['pair_id'] for e in actual)==Counter({k:2 for k in members})
        selected=read(r/'selection.json');assert [x['epoch'] for x in selected['observations']]==[1,2,3,4]
        assert selected['completed_epochs']==4 and not selected['test_consumed']
        # Validate an existing decision, do not call a selector/validation action.
        obs=selected['observations'];maximum=max(x['SR5'] for x in obs);earliest=next(x for x in obs if x['SR5']==maximum)
        assert selected['best']==earliest
        assert selected['selected_file_sha256']==digest(r/selected['selected_file'])==digest(r/'best.pt')
        state=torch.load(r/'endpoint.pt',map_location='cpu',weights_only=False)
        assert state['filtered_presentations']==6000 and state['parent_stream']['epoch']==4 and state['parent_stream']['full_parent_cursor']==0
        assert state['actual_updates']==completion['ledger']['actual_updates']==state['scheduler']['last_epoch']
        assert state['scaler'] is None and not state['accumulated_gradients']
        assert state['identity']['parent_identity']==config['parent_identity']
        assert state['identity']['parent_endpoint_sha256']==config['source_files']['endpoint.pt']
        assert [g['lr'] for g in state['optimizer']['param_groups']]==[.0003,.001]
        expected_groups={g:0 for g in ['structure','router','locator','generator']}
        zero_groups=expected_groups.copy()
        for w in logs:
            for g in expected_groups:
                expected_groups[g]+=w['gradients'][g]['tensors']==0;zero_groups[g]+=w['gradients'][g]['L2']==0
        audit=dict(method=m,presentation_stream_exact=True,source_unchanged=True,complete_state_restored=True,
            endpoint_optimizer_step_range=[min(int(v['step']) for v in state['optimizer']['state'].values()),max(int(v['step']) for v in state['optimizer']['state'].values())],
            missing_gradient_windows=expected_groups,zero_gradient_windows=zero_groups,
            endpoint_state_digest=object_digest(state),endpoint_sha256=digest(r/'endpoint.pt'),
            scheduler_last_epoch=state['scheduler']['last_epoch'],source_endpoint_sha256=config['source_files']['endpoint.pt'],
            inherited_selection_observations_unchanged=obs[:2]==read(r/'parent_endpoint_selection.json')['observations'] if (r/'parent_endpoint_selection.json').exists() else obs[:2]==restore_selection(r),
            new_val_passes=[3,4],module_test=False)
        assert audit['inherited_selection_observations_unchanged']
        audits.append(audit)
        for epoch in range(1,5):
            val=read(r/f'val_epoch{epoch:02d}.summary.json');loss=completion['epoch_losses'][str(epoch)]
            assert val['N']==176 and val['complete']
            record=dict(method=m,epoch=epoch,training_samples=loss['samples'],train_loss=loss['loss_sum']/loss['samples'],
                **{'loss_'+k:v/loss['samples'] for k,v in loss['terms'].items()},
                SR5_percent=100*val['SR5'],SR5_successes=val['SR5_successes'],SR3_percent=100*val['SR3'],
                N=176,valid=val['valid_count'],RMSE_mean=val['RMSE_pixel'],RMSE_median=val['rmse_median'],RMSE_P90=val['rmse_P90'],
                NCM3=val['matching']['NCM3'],NCM5=val['matching']['NCM5'],
                Recall3_pct=val['matching']['Recall3_pct'],Recall_defined_pairs=val['matching']['Recall_defined_pairs'],
                Precision3_pct=val['matching']['Precision3_pct'],Precision5_pct=val['matching']['Precision5_pct'],
                Params_M=val['Params']/1e6,FLOPs=val['FLOPs'],Speed=val['Speed'],
                selected=epoch==selected['best']['epoch'],SR5_CI95=val['SR5_CI95'])
            curves.append(record)
            rr=read(r/f'val_epoch{epoch:02d}.mechanism_rates.json');assert rr['pairs']==176;rates.append(dict(epoch=epoch,**rr))
            rrflat=dict(method=m,epoch=epoch)
            wanted=['B1_nonwinner_favorable','B1_correct_nonwinner_favorable'] if m=='B1' else [x for x in rr if x.startswith('B2_correct_')] if m=='B2' else []
            for k in wanted:
                for field,value in rr[k].items():rrflat[k+'_'+field]=value
            if m=='B3':
                for stage,metrics in rr['B3_stages'].items():
                    for metric,ratio in metrics.items():
                        for field,value in ratio.items():rrflat[stage+'_'+metric+'_'+field]=value
            rate_rows.append(rrflat)
        budgets.append(dict(method=m,added_epochs=2,added_presentations=completion['added_presentations'],
            added_microbatches=completion['ledger']['microbatches_seen']-config['inherited_counters']['microbatches'],
            added_updates=completion['added_actual_updates'],added_skips=completion['added_natural_skips'],
            cumulative_presentations=6000,cumulative_updates=completion['ledger']['actual_updates'],
            continuation_seconds=completion['continuation_seconds'],peak_allocated_MiB=completion['peak_allocated_MiB'],
            peak_reserved_MiB=completion['peak_reserved_MiB'],new_val_passes=2,module_test=False))
        selections.append(dict(method=m,**selected))
    csv_write(out/'learning_curves.csv',curves);csv_write(out/'main_table.csv',[r for r in curves if r['selected']]);csv_write(out/'budget.csv',budgets);csv_write(out/'mechanism_rates.csv',rate_rows)
    write(out/'mechanism_rates.json',rates);write(out/'selection_summary.json',selections);write(out/'continuation_audit.json',dict(passed=True,methods=audits,no_additional_mechanism_investigation=True))
    write(out/'summary.json',dict(curves=curves,budgets=budgets,selections=selections,module_test=False,training_finished=True))
    print(json.dumps(dict(passed=True,groups=4,curves=len(curves),additional_presentations_per_group=3000,module_test=False),indent=2))


def restore_selection(r):
    # The copied parent checkpoint is the exact same-run endpoint, metadata only.
    return torch.load(r/'parent_endpoint.pt',map_location='cpu',weights_only=False)['selection']['observations']


if __name__=='__main__':main()
