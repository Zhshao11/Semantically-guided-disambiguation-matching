"""Create reviewable configs from registered scratch values, no image/weight IO."""
import copy
import json
from pathlib import Path
from sdgm.module_protocol import ProtocolBundle, canonical
from sdgm.module_method_adapter import METHODS


def main():
    root=Path('artifacts/no_teacher_four_group_20261205');root.mkdir(exist_ok=True)
    bundle=ProtocolBundle('artifacts/candidate_module_v3_20261204/frozen')
    source=json.loads(Path('configs/k4h1_scratch_module_20261204.json').read_text())
    table=[]
    for tag,name in METHODS.items():
        prior=json.loads(Path(f'configs/candidate_mechanism_{name}_20261204.json').read_text())
        c={k:copy.deepcopy(source[k]) for k in ['seed','generator','router','foundation','locator_training','data','training_contract']}
        c.update(schema='no_teacher_four_group_scratch.v1',method_id=tag,teacher_enabled=False,epochs=2,
            train_pairs=1500,val_pairs=176,total_presentations=3000,
            frozen_package='artifacts/candidate_module_v3_20261204/frozen',
            dataset_root='/mnt/sda/zhushihao/data/vis_sar/OSDataset2.0',
            mechanism=prior['mechanism'],paired_seed=20261204,
            permissions=dict(training=True,engineering_zero=True,module_val=True,optimizer=True,
                module_test=False,official_val=False,official_test=False,timing=False,external_weights=False),
            loss_weights=dict(structure=1.,router=1.,locator=1.,method=1.),
            source_values='configs/k4h1_scratch_module_20261204.json training_contract / locator_training; existing four-objective equal sum',
            locator_review_mode='scratch_current_locator',
            locator_supervision='all groups same pre-review A4/R4 and24 source query rule, original shared_refinement_loss(A)/2+(R)/2',
            counters='3000 presentations fixed; actual updates, natural skips and windows separate; no top-up',
            validation='exactly epoch1/2 full176; common affine SR5 strict max; ties earlier; test forbidden',
            checkpoints='new initial, every200 actual updates, everyepoch, best, endpoint; emergency on failure; full RNG/stream/ledger/grad state',
            diagnostics='all epoch-val pairs original candidate-ID traces saved compressed; training per-microbatch numeric coverage and query counts; no fixed-pool efficacy claim',
            resource='training wall time, memory and query counts only; inference FLOPs/Speed not_measured',
            recovery='same-run state only; no extra updates/probes; CPU serialization roundtrip verified, no GPU bitwise-resume claim',
            parameter_groups='structure lr3e-4; router+locator+generator incl correction lr1e-3; all weights bias norm decay1e-4',
            freeze_scope='no learned project parameter frozen between calls; deterministic buffers only; B3 temporary stopgrad view',
            no_teacher=True)
        c['foundation']={k:c['foundation'][k] for k in ['geometry','refiner']}
        c['locator_training']={k:c['locator_training'][k] for k in ['capture_radius_px','heatmap_sigma_px','coordinate_weight','confidence_weight','correct_local_px']}
        c['generator']['semantics']={k:v for k,v in c['generator']['semantics'].items() if k!='teacher'}
        c['generator']['semantics']['enabled']=False
        c['training_contract']['active_modules']=['structure','router','locator','generator']
        c['training_contract']['teacher_frozen']=False
        c['training_contract']['teacher_present']=False
        c['training_contract']['input']='gray uint8/255, no semantic input'
        c['training_contract']['test']='forbidden this run'
        c['training_contract']['initialization']='all active project components fresh random; no external or old weights'
        c['effective_distillation']='disabled by existing semantics.enabled=False; no target/cache/adapter instantiated; old mathematical zero term preserved'
        c['configuration_locked']=True
        p=root/f'{tag}.json';p.write_text(json.dumps(c,ensure_ascii=False,indent=2)+'\n')
        table.append(dict(method=tag,mechanism=name,configuration_sha256=canonical(c),
            exclusive_head_input={'B0':0,'B1':129,'B2':131,'B3':141}[tag],
            extra_candidate_queries='all raw validK4 review' if tag=='B3' else 'none before model selection',
            direct_locator_supervision='same A4/R4,24source, equal existing losses'))
    (root/'configuration_difference.json').write_text(json.dumps(table,ensure_ascii=False,indent=2)+'\n')
    (root/'data_binding.json').write_text(json.dumps(dict(counts=bundle.counts,hashes=bundle.hashes,
        engineering_zero=[r['pair_id'] for r in bundle.engineering],no_reselection=True),ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
