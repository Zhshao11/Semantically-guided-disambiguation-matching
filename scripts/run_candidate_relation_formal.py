"""Instrumentation-only runner for the explicitly pinned abdd363 training code.

Run this script from a checkout of abdd363 with the delivery code available
through --extension-root. No trained-network/loss/sampling/optimizer change.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import time

import torch

PIN='abdd3631777b4c7cfb2a6777925f91a0504d575d'


def run(cfg_path,extension_root,resume=False):
    from sdgm.continuation_diagnostics import state_digest
    from sdgm.io import save_json
    from sdgm.raw_lineage import sha256_file
    import sdgm.relation_training_diagnostics as diagnostics
    import scripts.train_candidate_relation as training
    cfg=json.loads(Path(cfg_path).read_text());root=Path(cfg['training_entry']['output'])
    if subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()!=PIN:raise ValueError('Training checkout must be exact abdd363')
    if subprocess.check_output(['git','diff',PIN,'--','sdgm','scripts/train_candidate_relation.py'],text=True):raise ValueError('Pinned train/network files modified')
    assert cfg['training_entry']['budget']['unit']=='optimizer_updates' and cfg['training_entry']['budget']['target']==5000
    assert cfg['training_entry']['budget']['max_iterations']==10000
    extension=Path(extension_root)
    spec=importlib.util.spec_from_file_location('quality_observer',extension/'sdgm/relation_quality_diagnostics.py')
    quality=importlib.util.module_from_spec(spec);spec.loader.exec_module(quality)
    active={};original_batch=training.shared_training_batch;original_step=diagnostics.optimization_step
    before_sources={str(p):sha256_file(p) for pattern in ['sdgm/*.py','scripts/train_candidate_relation.py'] for p in Path('.').glob(pattern)}
    clock=time.perf_counter();last={}
    def observed_batch(*args,**kwargs):
        result=original_batch(*args,**kwargs)
        active['generators']=['A' if v else 'R' for v in result[-1].tolist()]
        return result
    def observed_step(module,optimizer,output,detail,loss,progress,gradient_clip,threshold):
        if progress.iterations==0:
            assert not optimizer.state
            torch.save(dict(module=module.state_dict(),optimizer=optimizer.state_dict(),**progress.state_dict(),config=cfg),root/'fresh_initial.pt')
            save_json(root/'initialization_receipt.json',dict(initial_digest=state_digest(module.state_dict()),optimizer_state_empty=True,
                sampler_seed=cfg['training_entry']['sampler_seed'],seed=cfg['training_entry']['seed'],fresh_no_smoke_weights=True,
                pinned_commit=PIN,source_sha256=before_sources,observer_sha256=sha256_file(Path(__file__)),quality_observer_sha256=sha256_file(extension/'sdgm/relation_quality_diagnostics.py')))
        row=original_step(module,optimizer,output,detail,loss,progress,gradient_clip,threshold)
        records=quality.quality_records(output,detail,threshold,active['generators'])
        row['A_R_quality_records']=records;row['by_generator']=quality.summarize_quality(records)
        last.clear();last.update(row)
        if progress.iterations%100==0:
            save_json(root/'progress.json',dict(elapsed_seconds=time.perf_counter()-clock,**row))
            print(json.dumps(dict(stage='formal_training',iterations=progress.iterations,optimizer_updates=progress.optimizer_updates,skipped_updates=progress.skipped_updates,loss=row['loss'],elapsed_seconds=time.perf_counter()-clock)),flush=True)
        return row
    training.shared_training_batch=observed_batch;diagnostics.optimization_step=observed_step
    try:
        training.train(cfg,resume)
    except Exception as exc:
        if root.exists():save_json(root/'incomplete.json',dict(completed=False,budget_completed=False,exception_type=type(exc).__name__,reason=str(exc),
            iterations=last.get('iterations',0),optimizer_updates=last.get('optimizer_updates',0),skipped_updates=last.get('skipped_updates',0),pinned_commit=PIN))
        raise
    finally:
        training.shared_training_batch=original_batch;diagnostics.optimization_step=original_step
    assert before_sources=={p:sha256_file(p) for p in before_sources}
    checkpoint=torch.load(root/'last.pt',map_location='cpu',weights_only=False)
    assert checkpoint['optimizer_updates']==5000
    save_json(root/'endpoint_receipt.json',dict(completed=True,pinned_commit=PIN,optimizer_updates=checkpoint['optimizer_updates'],iterations=checkpoint['iterations'],
        skipped_updates=checkpoint['skipped_updates'],checkpoint_sha256=sha256_file(root/'last.pt'),
        training_source_unchanged=True,training_source_sha256=before_sources,wall_seconds_this_invocation=time.perf_counter()-clock,
        smoke_updates_counted=0,validation_used_for_training=False,OS_test_evaluated=False,UBC_evaluated=False))
    print('Fixed5000 actual updates completed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--extension-root',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.config,a.extension_root,a.resume)
