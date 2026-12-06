"""Read saved B2 parameter/Adam metadata only: never instantiate an optimizer/forward."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
from sdgm.no_teacher_mechanism_scratch import NoTeacherMechanismScratch
from sdgm.four_branch_smoke_audit import object_digest

BASE='53b8d562dd3dc12cefd8c59766ba169b76afed3a'
PARTS=('left','right','relative','support_score')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--initial',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--first-manifest',default='../outputs/no_teacher_four_group_20261205/audit_work/execution_manifest.json')
    parser.add_argument('--continued-manifest',default='artifacts/no_teacher_continuation_20261205/execution_manifest.json');a=parser.parse_args()
    run=Path(a.run).resolve();initial=Path(a.initial).resolve();dest=Path(a.output);dest.mkdir(parents=True,exist_ok=True)
    def forbidden(*a,**k):raise PermissionError('No model forward or optimizer in saved-state audit')
    torch.nn.Module._call_impl=forbidden;torch.optim.Optimizer.__init__=forbidden
    def guard(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)) and str(args[0]).lower().endswith(('.png','.jpg','.jpeg','.tif','.tiff')):raise PermissionError('Images prohibited')
    sys.addaudithook(guard)
    c=read(run/'locked_config.json');selected=read(run/'selection.json');prior=read('artifacts/b2_node_interventions_review_20261206/weight_compatibility.json')
    assert selected['best']['epoch']==4 and sha(run/'epoch04.pt')==selected['selected_file_sha256']==prior['checkpoints']['B2']['sha256']
    with torch.random.fork_rng(devices=[]):model=NoTeacherMechanismScratch(c)
    names={id(p):n for n,p in model.named_parameters()}
    groups=[list(model.structure.parameters()),list(model.router.parameters())+list(model.locator.parameters())+list(model.generator.parameters())]
    group_names=[[names[id(p)] for p in group] for group in groups]
    keys=[n for n in dict(model.named_parameters()) if n.startswith('generator.relations.1.') and n.split('.')[3] in PARTS]
    assert len(keys)==6
    start=torch.load(initial,map_location='cpu',weights_only=False)
    previous={k:start['model'][k].clone() for k in keys};rows=[];checkpoints=[]
    for epoch in range(1,5):
        path=run/f'epoch{epoch:02d}.pt';s=torch.load(path,map_location='cpu',weights_only=False)
        # Exact name order is the source-defined optimizer group order, no optimizer constructed.
        pg=s['optimizer']['param_groups'];assert len(pg)==len(group_names)
        lookup={}
        for group,named in zip(pg,group_names):
            assert len(group['params'])==len(named)
            lookup.update(zip(named,group['params']))
        model.load_state_dict(s['model'],strict=True)
        assert object_digest(model.state_dict())==object_digest(s['model'])
        checkpoints.append(dict(epoch=epoch,path=str(path),sha256=sha(path),model_digest=object_digest(s['model']),actual_updates=s['actual_updates'],identity=s['identity']))
        for key in keys:
            v=s['model'][key];state=s['optimizer']['state'][lookup[key]];moment=state['exp_avg'];second=state['exp_avg_sq']
            row=dict(epoch=epoch,key=key,shape=list(v.shape),optimizer_parameter_id=lookup[key],optimizer_group=1,
                parameter_digest=object_digest(v),initial_parameter_digest=object_digest(start['model'][key]),
                delta_from_initial_L2=float((v-start['model'][key]).double().norm()),
                delta_from_previous_epoch_L2=float((v-previous[key]).double().norm()),
                adam_step=int(state['step']),exp_avg_L2=float(moment.double().norm()),exp_avg_sq_sum=float(second.double().sum()),
                exp_avg_nonzero=int(torch.count_nonzero(moment)),exp_avg_sq_nonzero=int(torch.count_nonzero(second)))
            assert row['adam_step']==s['actual_updates'] and row['exp_avg_L2']>0 and row['exp_avg_sq_sum']>0 and row['delta_from_initial_L2']>0 and row['delta_from_previous_epoch_L2']>0
            rows.append(row);previous[key]=v.clone()
    assert sha(initial)==checkpoints[-1]['identity']['parent_identity']['initial_sha256']
    logs=[]
    for path in [initial.parent/'training.jsonl',run/'continuation_training.jsonl']:
        windows=[json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        logs.append(dict(path=str(path),sha256=sha(path),windows=len(windows),
            generator_nonzero_gradient_windows=sum(w['gradients']['generator']['L2']>0 for w in windows),
            generator_gradient_tensor_counts=sorted({w['gradients']['generator']['tensors'] for w in windows}),
            individual_relation_gradients_recorded=False))
    # Actual training source is historical, not inferred just from today's class.
    sources=[];manifests=[]
    for label,mp in [('first_two_epochs',a.first_manifest),('continuation',a.continued_manifest)]:
        manifest=read(mp);revision=manifest['execution_commit'];mh=sha(mp)
        identity=checkpoints[-1]['identity']
        assert mh==(identity['parent_identity']['code_manifest_sha256'] if label=='first_two_epochs' else identity['code_manifest_sha256'])
        manifests.append(dict(stage=label,path=str(Path(mp).resolve()),sha256=mh,execution_commit=revision,checkpoint_identity_matched=True))
        paths=['sdgm/four_branch_affine.py','sdgm/cardinality_ablation.py','sdgm/no_teacher_mechanism_scratch.py','sdgm/candidate_mechanisms.py',
               'scripts/run_no_teacher_four_group.py' if label=='first_two_epochs' else 'scripts/continue_no_teacher_four_group.py']
        for path in paths:
            data=subprocess.check_output(['git','show',revision+':'+path]);h=hashlib.sha256(data).hexdigest()
            assert h==manifest['files'][path]
            sources.append(dict(stage=label,revision=revision,path=path,sha256=h,execution_manifest_matched=True))
    report=dict(passed=True,base_commit=BASE,initial_checkpoint=dict(path=str(initial),sha256=sha(initial)),checkpoints=checkpoints,relation_keys=keys,parameter_epoch_evidence=rows,training_log_evidence=logs,historical_sources=sources,execution_manifests=manifests,
        conclusion='All six B2 own last-relation compatibility parameters participated in the original relation computation and have nonzero saved Adam moments, steps and epoch-to-epoch changes. This is not support-to-acceptance calibration evidence.',
        limits=['No individual per-step relation gradients were logged; cannot assert nonzero at every update.','Weight changes alone could include AdamW decay; nonzero first/second moments separately substantiate gradient history.','The B1 sigmoid/max/neighbor-mean recombination was not the B2 training objective. Its utility, calibration and acceptance mapping remain unverified.'],
        optimizer_constructed=False,model_forward=False,real_images_read=False,parameter_updates=0,B1_or_B3_weights_loaded=False,
        final_strict_load=True,missing_keys=[],unexpected_keys=[],new_parameter_keys=[],
        support_mapping='design_only_pending_review',all_real_permissions=False)
    (dest/'support_parameter_training_evidence.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(passed=True,relation_parameters=len(keys),epoch_parameter_records=len(rows),logs=logs,optimizer_constructed=False,model_forward=False),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
