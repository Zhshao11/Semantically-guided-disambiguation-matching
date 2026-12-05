"""Offline completed-run audit. Reads saved records/checkpoints, never images."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from sdgm.module_protocol import ProtocolBundle, ParentStream
from sdgm.eight_metric_reporting import registration_columns, matching_from_checkpoint, summarize_matching
from sdgm.module_evaluation import summarize, paired_change
from sdgm.four_branch_smoke_audit import object_digest
from sdgm.module_lifecycle import REQUIRED_RESUME


def read(p):return json.loads(Path(p).read_text())
def lines(p):return [json.loads(s) for s in Path(p).read_text().splitlines()]


def audit(run_root,bundle_root,methods=None):
    root=Path(run_root);bundle=ProtocolBundle(bundle_root)
    expected_ids=[r['pair_id'] for r in bundle.roles['module_train']]
    stream=ParentStream(bundle.parent_plan['train'],set(expected_ids));expected=[]
    for epoch in range(2):
        while stream.position<8044:
            expected+=stream.next_microbatch(4)
        stream.finish_epoch()
    results={};common=None;candidate_hashes={};selected_rows={}
    for tag in (methods or ['B0','B1','B2','B3']):
        p=root/tag;complete=read(p/'completion.json');logs=lines(p/'training.jsonl')
        presented=[e for w in logs for m in w['logs'] for e in m['presentations']]
        candidate_hashes[tag]=[m['candidates']['raw_candidate_hash'] for w in logs for m in w['logs']]
        assert presented==expected and len(presented)==3000,tag
        assert len(logs)==complete['windows']
        assert logs[-1]['actual_updates']==complete['ledger']['actual_updates']
        assert complete['ledger']['presentations']==3000 and complete['ledger']['microbatches_seen']==1500
        assert complete['windows']==complete['ledger']['actual_updates']+complete['ledger']['natural_skipped_windows']
        assert complete['coverage_min']==complete['coverage_max']==2 and not complete['module_test_run']
        for action in ['engineering','train']:
            access=read(p/f'{action}_access.json')
            assert not access['module_test'] and not access['official_val_test'] and not access['unused_train']
            expected_roles={'engineering_zero'} if action=='engineering' else {'training','module_val'}
            assert set(access['unique_pairs'])<=expected_roles
            if action=='engineering':assert access['pair_ids']['engineering_zero']==sorted(r['pair_id'] for r in bundle.engineering)
            else:
                assert access['unique_pairs']==dict(training=1500,module_val=176)
        zero=torch.load(p/'initial.pt',map_location='cpu',weights_only=False)
        current_common={k:v for k,v in zero['model'].items() if not k.startswith('generator.correction.')}
        if common is None:common={k:v.clone() for k,v in current_common.items()}
        else:
            assert set(common)==set(current_common)
            assert all(torch.equal(common[k],v) for k,v in current_common.items())
        ep_results=[]
        for epoch in [1,2]:
            row=lines(p/f'val_epoch{epoch:02d}.jsonl');stored=read(p/f'val_epoch{epoch:02d}.summary.json')
            expected_pairs={r['pair_id']:bundle.groups[r['pair_id']] for r in bundle.roles['module_val']}
            independent=summarize(row,expected_pairs,expected_groups=44)
            for k,v in independent.items():assert stored[k]==v,(tag,epoch,k)
            independent_rmse=registration_columns(row,expected_pairs)
            for k,v in independent_rmse.items():assert stored[k]==v,(tag,epoch,k)
            matches=[];dcounts={};raw_correct_sources=0;active_correct_sources=0;raw_valid=0;active_valid=0;review_loss=0;new_correct_edges=0;moved_wrong_edges=0
            with gzip.open(p/f'val_epoch{epoch:02d}_traces.jsonl.gz','rt') as f:
                for trace_row in f:
                    rec=json.loads(trace_row);trace=rec['trace'];pid=trace['pair_id']
                    matrix=np.asarray(bundle.saved_instance('module_val',pid)['A_forward'])
                    match=matching_from_checkpoint(trace,matrix)
                    assert match==rec['matching']
                    matches.append(match)
                    for name,n in rec['offline_diagnostic']['counts'].items():dcounts[name]=dcounts.get(name,0)+n
                    for src in trace['records']:
                        gt=np.asarray(src['source_xy'])@matrix[:,:2].T+matrix[:,2]
                        raw_good=[];active_good=[]
                        for c in src['candidates']:
                            raw_valid+=c['raw_valid'];active_valid+=c['active_valid']
                            rgood=c['raw_valid'] and np.linalg.norm(np.asarray(c['raw_xy'],float)-gt)<=2
                            agood=c['active_valid'] and np.linalg.norm(np.asarray(c['active_xy'],float)-gt)<=2
                            raw_good.append(rgood);active_good.append(agood)
                            review_loss+=bool(rgood and not c['active_valid'])
                            new_correct_edges+=bool(not rgood and agood)
                            moved_wrong_edges+=bool(rgood and c['active_valid'] and not agood)
                        raw_correct_sources+=any(raw_good);active_correct_sources+=any(active_good)
            match_summary=summarize_matching(matches,expected_pairs)
            assert match_summary==stored['matching'] and dcounts==stored['mechanism_counts']
            ep_state=torch.load(p/f'epoch{epoch:02d}.pt',map_location='cpu',weights_only=False)
            assert REQUIRED_RESUME<=set(ep_state) and ep_state['selection']['completed_epochs']==epoch
            assert ep_state['filtered_presentations']==epoch*1500
            ep_results.append(dict(epoch=epoch,SR5=stored['SR5'],SR3=stored['SR3'],SR5_CI95=stored['SR5_CI95'],
                RMSE_mean=stored['RMSE_pixel'],RMSE_median=stored['rmse_median'],RMSE_P90=stored['rmse_P90'],
                valid_count=stored['valid_count'],N=176,failure_counts=stored['failure_counts'],matching=match_summary,
                mechanism_counts=dcounts,raw_correct_sources2px=raw_correct_sources,active_correct_sources2px=active_correct_sources,
                raw_valid_candidates=raw_valid,active_valid_candidates=active_valid,
                raw_correct_review_eligibility_loss=review_loss,new_correct_active_edges=new_correct_edges,
                raw_correct_moved_wrong_edges=moved_wrong_edges,own_candidate_pool=True))
        winner=1 if ep_results[0]['SR5']>=ep_results[1]['SR5'] else 2
        assert complete['best']['epoch']==winner
        selected_rows[tag]=lines(p/f'val_epoch{winner:02d}.jsonl')
        endpoint=torch.load(p/'endpoint.pt',map_location='cpu',weights_only=False)
        best=torch.load(p/'best.pt',map_location='cpu',weights_only=False)
        assert endpoint['parent_stream']['epoch']==2 and best['parent_stream']['epoch']==winner
        assert all(not n.startswith('semantics.') for n in best['model'])
        all_states_changed={}
        for group in ['structure','router','locator','generator']:
            prefix=group+'.';all_states_changed[group]=sum(not torch.equal(v,zero['model'][k]) for k,v in endpoint['model'].items() if k.startswith(prefix))
            assert all_states_changed[group]>0
        correction=dict(first_window=logs[0]['gradients'].get('correction'),last_window=logs[-1]['gradients'].get('correction'))
        group_gradient_audit={name:dict(missing_windows=sum(w['gradients'][name]['tensors']==0 for w in logs),zero_L2_windows=sum(w['gradients'][name]['L2']==0 for w in logs)) for name in ['structure','router','locator','generator']}
        if tag!='B0':
            correction['first_upstream_nonzero_update']=next((w['actual_updates'] for w in logs if (w['gradients']['correction'].get('network.0.weight') or 0)>0),None)
            assert correction['first_upstream_nonzero_update'] is not None
        epoch_loss={}
        for epoch,v in complete['epoch_losses'].items():
            epoch_loss[epoch]=dict(samples=v['samples'],loss=v['loss_sum']/v['samples'],terms={k:n/v['samples'] for k,n in v['terms'].items()})
        results[tag]=dict(complete=complete,selected_epoch=winner,epochs=ep_results,epoch_average_loss=epoch_loss,
            changed_state_tensors=all_states_changed,correction_gradients=correction,
            common_initial_digest=object_digest(current_common),parent_sequence_exact=True,group_gradient_audit=group_gradient_audit,
            engineering_zero_restored=read(p/'engineering_zero.json')['zero_parameters_buffers_gradients_RNG_restored'])
        del ep_state,endpoint,best,zero
    return dict(status='passed',methods=results,all_initial_common_tensors_equal=True,
        selected_val_paired_changes={tag:paired_change(rows,selected_rows['B0'],{r['pair_id']:bundle.groups[r['pair_id']] for r in bundle.roles['module_val']}) for tag,rows in selected_rows.items()} if 'B0' in selected_rows else {},
        paired_CI_scope='descriptive same validation set used for checkpoint selection; not a held-out/test guarantee or training-seed stability',
        own_pool_hash_equality_to_B0={tag:dict(equal_microbatches=sum(a==b for a,b in zip(candidate_hashes['B0'],values)),total_microbatches=len(values),interpretation='incidental own-pool equality, not a controlled shared-pool replay') for tag,values in candidate_hashes.items()} if 'B0' in candidate_hashes else {},
        raw_presentations_per_method=3000,schedule_and_tokens_exactly_match_v3=True,
        module_test_run=False,teacher_or_external_weights_used=False,
        audit_scope='offline logs/traces/NPZ-free checkpoint records; no image reads or additional forwards/updates')


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',required=True);p.add_argument('--frozen',default='artifacts/candidate_module_v3_20261204/frozen');p.add_argument('--output',required=True);p.add_argument('--methods',nargs='+')
    a=p.parse_args();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    result=audit(a.runs,a.frozen,a.methods);out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({tag:dict(selected=v['selected_epoch'],val_SR5=[e['SR5'] for e in v['epochs']],updates=v['complete']['ledger']['actual_updates']) for tag,v in result['methods'].items()},indent=2))


if __name__=='__main__':main()
