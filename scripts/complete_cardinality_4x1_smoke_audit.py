"""Finish audit/replay after the recorded post100 prefix-aggregation exception.

Never execute main-chain training or repeat endpoint monitoring.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts.smoke_cardinality_4x1_100 import (read,write,append,setup,forward,checkpoint,restore)
from scripts.smoke_four_branch_100 import (model_state,optimizer_for,module_groups,parameter_changes,trainables,save_pack,rng_state)
from scripts.check_four_branch_zero_update import state_sha
from sdgm.cardinality_control import sha256
from sdgm.cardinality_zero_update import TrainOnlyAccess,verify_sources
from sdgm.cardinality_smoke_audit import validate_smoke,parameter_group_changes,assert_update_clock
from sdgm.four_branch_smoke_audit import object_digest,audited_step,compare_states


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--original-run',required=True);p.add_argument('--source-manifest',required=True)
    args=p.parse_args();original=Path(args.original_run);out=Path('recovery')
    if out.exists():raise FileExistsError('No implicit replay restart')
    cfg=read(original/'locked_config.json');prepared=read(cfg['training_config']);single=read(prepared['ablation']['reference_single_config'])
    optcfg=validate_smoke(cfg,prepared,single);failure=read(original/'failure.json')
    assert failure['error']=="AssertionError('sar_adapter')" and failure['phase']=='main'
    assert failure['progress']==dict(loops=100,actual_updates=100,natural_skips=0)
    assert failure['counts']['main_step_hooks']==100 and failure['counts']['replay_actual_updates']==0
    assert not (original/'completion.json').exists() and not (original/'replay_052.pt').exists()
    assert len((original/'main.jsonl').read_text().splitlines())==100
    original_hashes={str(path):sha256(path) for path in sorted(original.rglob('*')) if path.is_file()}
    out.mkdir();write(out/'original_result_hashes.json',original_hashes)
    access=TrainOnlyAccess(cfg['family_root'])
    def guard(event,a):
        if event=='open' and isinstance(a[0],(str,bytes,os.PathLike)):access.check(os.fsdecode(a[0]))
    sys.addaudithook(guard)
    calls=dict(teacher_forward=0,legacy_locator_chunk_forward=0,legacy_projection_batches=0,legacy_backend_calls=0,stage256_calls=0)
    counts=copy.deepcopy(failure['counts']);state=None;optimizer=None;scheduler=None;started=time.perf_counter()
    try:
        state=setup(cfg,out,args.source_manifest,access,calls);wrapper=state['wrapper'];device=state['device']
        state['initial']=copy.deepcopy(model_state(wrapper))
        initial_file=torch.load(original/'initial.pt',map_location=device,weights_only=False)
        assert object_digest(initial_file['model'])==object_digest(state['initial'])
        endpoint=torch.load(original/'endpoint_100.pt',map_location=device,weights_only=False)
        failure_state=torch.load(original/'failure_state.pt',map_location=device,weights_only=False)
        for key in ['model','optimizer','scheduler','rng','progress','data_schedule']:
            assert object_digest(endpoint[key])==object_digest(failure_state[key]),key
        assert endpoint['progress']==failure['progress']
        state['candidate_hashes']=endpoint['data_schedule']['candidate_hashes'];state['monitor_domain_hashes']=endpoint['monitor_domain_hashes']
        optimizer=optimizer_for(wrapper,optcfg);scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.)
        optimizer.register_step_post_hook(lambda *a:counts.__setitem__('replay_step_hooks',counts['replay_step_hooks']+1))
        restore(state,optimizer,scheduler,endpoint,cfg)
        changes=parameter_changes(wrapper,state['initial'])
        assert changes==read(original/'parameter_changes.json')
        delta=parameter_group_changes(changes,module_groups(wrapper));assert all(d>0 for d in delta.values())
        write(out/'module_parameter_changes.json',delta)
        main_rows=[json.loads(v) for v in (original/'main.jsonl').read_text().splitlines()]
        for name in delta:assert any(r['gradient_groups'].get(name,{}).get('norm',0)>0 for r in main_rows),name
        saved=torch.load(original/'main_050.pt',map_location=device,weights_only=False)
        replay_progress=restore(state,optimizer,scheduler,saved,cfg);replay_rows=[]
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True);index=replay_progress.loops%4
            rr,rx,rl,rd,rc,rv,rm=forward(state,index)
            rs=audited_step(rl,rd,trainables(wrapper),optimizer,state['runtime'].generator_cfg['loss'],replay_progress,optcfg['gradient_clip'],state['assert_frozen'])
            if not rs['skipped']:scheduler.step()
            counts['replay_loops']+=1;counts['replay_actual_updates']+=int(not rs['skipped']);counts['replay_skips']+=int(rs['skipped'])
            assert_update_clock(optimizer,scheduler,replay_progress,50+counts['replay_step_hooks'])
            row=dict(**rs,batch_index=index,**rm,loss=float(rl.detach()));append(out/'replay.jsonl',row);replay_rows.append(row)
            state['assert_frozen']();del rr,rx,rl,rd,rc,rv
        replay_checkpoint=checkpoint(state,optimizer,scheduler,replay_progress,counts,cfg);save_pack(out/'replay_052.pt',replay_checkpoint)
        continuous=torch.load(original/'main_052.pt',map_location=device,weights_only=False);tol=cfg['smoke']['replay_comparison']
        comparisons={k:compare_states(continuous[k],replay_checkpoint[k],tol['atol'],tol['rtol']) for k in ['model','optimizer','scheduler']}
        for key in ['progress','data_schedule','rng']:assert object_digest(continuous[key])==object_digest(replay_checkpoint[key]),key
        for expected,actual in zip(main_rows[50:52],replay_rows):
            for key in ['batch_index','sample_ids','candidate_methods','candidate_fingerprint']:assert expected[key]==actual[key]
            np.testing.assert_allclose(expected['loss'],actual['loss'],atol=tol['loss_atol'],rtol=tol['loss_rtol'])
        write(out/'restore_comparison.json',dict(passed=True,comparisons=comparisons,tolerance=tol,bitwise_claim=False,
            checkpoint='run/main_050.pt',continuous='run/main_052.pt',replay='recovery/replay_052.pt',same_subsequent_batches=True,
            rng_equal=True,main_actual_updates=100,replay_actual_updates=2,note='CUDA reductions not guaranteed bitwise deterministic'))
        main_progress=restore(state,optimizer,scheduler,endpoint,cfg)
        assert_update_clock(optimizer,scheduler,main_progress,counts['main_step_hooks'])
        wrapper.zero_grad(set_to_none=True);state['assert_frozen']();assert all(p.grad is None for p in wrapper.parameters())
        assert counts['main_step_hooks']==100 and counts['replay_step_hooks']==counts['replay_actual_updates']==2
        assert counts['manual_probe_updates']==0 and counts['manual_probe_skips']==1 and calls['stage256_calls']==0
        assert not access.denied and len(access.opened_images)==16
        verify_sources(state['sources']);verify_sources(state['source_manifest']['files']);verify_sources(original_hashes)
        save_pack(out/'final_main.pt',checkpoint(state,optimizer,scheduler,main_progress,counts,cfg))
        total_calls={k:failure['calls'][k]+calls[k] for k in calls}
        write(out/'completion.json',dict(status='complete_and_stopped_for_review',main_execution_commit=read(original/'execution_source.json')['execution_commit'],
            continuation_execution_commit=state['source_manifest']['execution_commit'],main_progress=main_progress.state_dict(),counts=counts,
            total_real_optimizer_updates=102,additional_main_updates=0,repeated_monitor_evaluations=0,
            frozen_before=state['frozen_before'],frozen_after={k:state_sha(v) for k,v in state['frozen'].items()},
            frozen_eval_no_grad=True,all_gradients_cleared=True,original_projection_unchanged=True,source_files_unchanged=True,
            original_result_files_unchanged=True,calls=total_calls,continuation_calls=calls,
            opened_training_images=sorted(access.opened_images),denied_reads=access.denied,development_or_sealed_images_read=0,
            query_parameter_delta_l2=changes['queries_row_delta_l2'],main_endpoint_restored_after_separate_replay=True,
            post100_audit_exception_preserved=True,post100_audit_fix='remove extra dot from sar_adapter group prefix; actual per-parameter deltas already nonzero',
            formal_training_started=False,seconds_continuation=time.perf_counter()-started,
            formal_initialization_requirement='fresh locked zero, new optimizer and formal schedule; never resume smoke'))
        print(json.dumps(read(out/'completion.json')),flush=True)
    except BaseException as exc:
        write(out/'failure.json',dict(error=repr(exc),counts=counts,calls=calls,additional_main_updates=0,stop=True))
        if state is not None and optimizer is not None and scheduler is not None:
            save_pack(out/'failure_state.pt',checkpoint(state,optimizer,scheduler,replay_progress,counts,cfg))
        raise


if __name__=='__main__':main()
