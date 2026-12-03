"""Fixed reviewed-code replay of synthetic input; no backward or optimizer."""
from pathlib import Path
import json,subprocess
import torch
from sdgm.cardinality_control import generator_from_single_zero,sha256
from sdgm.deferred_contracts import FeatureGeometry
from sdgm.four_branch_semantics import SemanticProvider
from sdgm.four_branch_smoke_audit import object_digest
from scripts.check_four_branch_zero_update import output_sha
root=Path('artifacts/cardinality_4x1_20261203')
torch.set_num_threads(1)
def forbidden(*args,**kwargs):raise RuntimeError('No optimizer permitted')
torch.optim.Optimizer.__init__=forbidden
receipt=json.loads((root/'real_teacher_zero_update_check.json').read_text())
assert sha256(root/'initial.pt')==receipt['initial_checkpoint_sha256']
state=torch.load(root/'initial.pt',map_location='cpu',weights_only=False)
fixture=torch.load(root/'synthetic_fixed_input.pt',map_location='cpu',weights_only=False)
assert state['progress']['actual_updates']==0 and not state['optimizer']['state']
model=generator_from_single_zero(state['generator_config'],state).eval()
provider=SemanticProvider(state['generator_config']['semantics']).eval()
provider.sar_adapter.load_state_dict(state['model']['sar_adapter'],strict=True)
before=object_digest(dict(generator=model.state_dict(),provider=provider.state_dict()))
with torch.no_grad():
    fields=provider(fixture['optical'],fixture['sar_structure'],fixture['support'],fixture['support'],
                    FeatureGeometry((256,256),(32,32),(8.,8.),(3.5,3.5)))
    result=model(**fixture['inputs'],semantic_fields=fields)
assert output_sha(result)==fixture['expected_output_sha256']==receipt['output_sha256']
assert before==object_digest(dict(generator=model.state_dict(),provider=provider.state_dict()))
report=dict(passed=True,verification_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            command_source_sha256=sha256(__file__),real_teacher_forwards=1,synthetic_pairs=1,model_K=4,model_H=1,
            expected_output_sha256=output_sha(result),optimizer_objects=0,optimizer_updates=0,
            weights_and_buffers_unchanged=True,all_gradients_none=all(p.grad is None for p in list(model.parameters())+list(provider.parameters())),
            dataset_image_reads=0,complete_development_evaluation=False)
(root/'tests/fixed_review_commit_replay.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
