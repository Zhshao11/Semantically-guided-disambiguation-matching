"""Metadata/strict-load audit only. No images, model forward or optimizer."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import torch

from sdgm.no_teacher_mechanism_scratch import NoTeacherMechanismScratch
from sdgm.four_branch_smoke_audit import object_digest


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',required=True);p.add_argument('--output',required=True);args=p.parse_args()
    root=Path(args.runs).resolve();out=Path(args.output).resolve();out.mkdir(exist_ok=True,parents=True)
    def forbidden(*a,**k):raise PermissionError('No optimizer or model forward in compatibility audit')
    torch.optim.Optimizer.__init__=forbidden
    # Prevent any model forward even if assembly code unexpectedly calls one.
    torch.nn.Module._call_impl=forbidden
    def guard(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)) and str(args[0]).lower().endswith(('.png','.jpg','.jpeg','.tif','.tiff')):
            raise PermissionError('No real image reads')
    sys.addaudithook(guard)
    keys=[];checkpoints={};states={};configs={}
    for tag in ['B1','B2','B3']:
        r=root/tag;selected=read(r/'selection.json');assert selected['best']['epoch']==4
        expected=selected['selected_file_sha256'];assert sha(r/'epoch04.pt')==expected
        state=torch.load(r/'epoch04.pt',map_location='cpu',weights_only=False)
        configs[tag]=read(r/'locked_config.json');states[tag]=state['model']
        recorded_test=Path('../outputs/module_test_e4_eight_metrics_20261205/remote_results/results')/tag/'test/test_completion.json'
        test=read(recorded_test)
        assert test['checkpoint_sha256']==expected and test['status']=='completed' and test['model_forwards']==316
        checkpoints[tag]=dict(path=str(r/'epoch04.pt'),sha256=expected,model_state_digest=object_digest(state['model']),
            config_sha256=sha(r/'locked_config.json'),source_selection_sha256=sha(r/'selection.json'),
            epoch=4,consumed_module_test=True,test_completion_sha256=sha(recorded_test),loaded_into_B2=(tag=='B2'),
            use='source metadata only; not loaded into the B2 system' if tag!='B2' else 'strict CPU loading, no forward')
        assert checkpoints[tag]['model_state_digest']==selected['best']['checkpoint_sha']
        for key,value in state['model'].items():
            keys.append(dict(method=tag,key=key,shape=list(value.shape),dtype=str(value.dtype),numel=value.numel()))
    # No new model class/parameters; inspect exact existing B2 architecture.
    with torch.random.fork_rng(devices=[]):
        model=NoTeacherMechanismScratch(configs['B2'])
    result=model.load_state_dict(states['B2'],strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    assert set(model.state_dict())==set(states['B2'])
    model.eval().requires_grad_(False)
    before=object_digest(model.state_dict())
    for name,expected in states['B2'].items():assert torch.equal(model.state_dict()[name],expected),name
    after=object_digest(model.state_dict());assert before==after==checkpoints['B2']['model_state_digest']
    locator_keys=[k for k in states['B2'] if k.startswith('locator.')]
    support_keys=[k for k in states['B2'] if k.startswith('generator.relations.1.') and any('.'+part+'.' in k for part in ['left','right','relative','support_score'])]
    def compare(keys,tag):
        return dict(keys=len(keys),same_keys=all(k in states[tag] for k in keys),
            same_shapes=all(k in states[tag] and states[tag][k].shape==states['B2'][k].shape for k in keys),
            equal_values=sum(k in states[tag] and torch.equal(states[tag][k],states['B2'][k]) for k in keys),
            different_values=[k for k in keys if k not in states[tag] or not torch.equal(states[tag][k],states['B2'][k])])
    report=dict(passed=True,checkpoints=checkpoints,B2_strict_load=True,missing_keys=[],unexpected_keys=[],new_parameter_keys=[],
        B2_tensors=len(states['B2']),B2_total_parameters=sum(p.numel() for p in model.parameters()),
        B2_model_state_unchanged=True,frozen_read_model_all_eval=all(not m.training for m in model.modules()),
        frozen_read_model_all_requires_grad_false=all(not p.requires_grad for p in model.parameters()),
        frozen_read_model_all_grad_none=all(p.grad is None for p in model.parameters()),
        B3_locator_comparison=compare(locator_keys,'B3'),B1_support_relation_comparison=compare(support_keys,'B1'),
        same_locator_configs=configs['B2']['foundation']['refiner']==configs['B3']['foundation']['refiner'],
        feature_semantics=dict(B2='own trained encoder stride4/stride2 maps, same B2 locator projections; original A*x terminal query',
            B3='same architecture/physical pixel centers, but own independently trained encoder/locator and preselection raw candidate centers',
            shape_match_proves_semantics=False,cross_system_weights_transferred=False,
            B2_own_locator_available=True,placement_and_quality_policy_approved=False),
        support=dict(formula='joint_support reuses learned left/right/relative/support_score of last relation',
            no_parameter_free_equivalent_present=True,B2_own_relation_keys=support_keys,
            B1_weights_not_loaded=True,B2_weights_same_shapes_different_values=compare(support_keys,'B1'),
            existing_support_to_acceptance_mapping=None),
        optimizer_constructed=False,model_forward=False,real_images_read=False,updates=0,
        no_initialization_exposure_reaudit=True)
    with (out/'weight_key_shapes.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['method','key','shape','dtype','numel']);w.writeheader()
        for r in keys:w.writerow(dict(r,shape=json.dumps(r['shape'])))
    (out/'weight_compatibility.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
