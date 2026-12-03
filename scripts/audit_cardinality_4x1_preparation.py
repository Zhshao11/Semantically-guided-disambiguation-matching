"""Independent zero-state/config audit; no forward, optimizer, or image reads."""
import json
from pathlib import Path

import torch

from sdgm.cardinality_control import load_single_zero,prepared_reference,sha256
from sdgm.four_branch_smoke_audit import object_digest


root=Path('artifacts/cardinality_4x1_20261203')
cfg=json.loads(Path('configs/cardinality_4x1_20261203.json').read_text())
single_cfg=json.loads(Path('configs/cardinality_1x1_20261203.json').read_text())
zero=load_single_zero(cfg['ablation']['zero_initialization_path'],cfg['ablation']['zero_initialization_sha256'])
prepared=prepared_reference(cfg,zero)
assert not cfg['training_authorized'] and not cfg['development_evaluation_authorized']
for key in ['training','data','candidate_policy','execution','monitor','checkpoints']:
    assert cfg[key]==single_cfg[key],key
for key in ['rng','sampler','progress','optimizer','scheduler','counts','frozen_state_hashes']:
    assert object_digest(prepared[key])==object_digest(zero[key]),key
for name,checkpoint in cfg['checkpoints'].items():
    assert checkpoint['sha256']==zero['sources'][checkpoint['path']],name
mapping=json.loads((root/'initialization_mapping.json').read_text())
assert not mapping['shape_changes'] and not mapping['new_parameters'] and not mapping['removed_parameters']
assert len(mapping['tensors'])==74 and mapping['trainable_numel']==627434 and mapping['trainable_tensors']==73
for entry in mapping['tensors']:
    part,name=entry['name'].split('.',1)
    assert entry['source_sha256']==object_digest(zero['model'][part][name])
    assert entry['target_sha256']==object_digest(prepared['model'][part][name])
    assert torch.equal(prepared['model'][part][name],zero['model'][part][name])
receipt=dict(passed=True,optimizer_updates=0,model_forward_calls=0,initial_checkpoint_sha256=sha256(root/'initial.pt'),
    exact_tensor_pairs=74,parameters=73,fixed_preference_buffers=1,trainable_numel=627434,
    configurations_and_frozen_checkpoint_identities_match_single_zero=True,all_saved_rng_sampler_counts_equal_single_zero=True,
    training_authorized=False,complete_evaluation_authorized=False,
    note='This independent audit verifies stored tensors and frozen source identities. Actual real-teacher backward and synthetic legacy-locator regression have separate receipts.')
(root/'tests/independent_initialization_audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
