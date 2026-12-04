"""Materialize a REVIEW-ONLY common smoke plan and exact parameter inventory.

No optimizer, forward, backward, image loading, or remote execution. Runtime
construction is deliberately absent: human must lock this proposal first.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess

import torch
from torch import nn

from sdgm.candidate_mechanisms import MechanismAffine
from sdgm.cardinality_control import sha256
from sdgm.four_branch_smoke_audit import object_digest

BASE='2fad43040379b10c7a00617e5122a19505248264'
METHODS=[('B0','baseline_continue'),('B1','candidate_joint_support'),
         ('B2','affine_higher_order_support'),('B3','refine_before_select')]
DRAFT='configs/candidate_mechanisms_smoke100_review_20261204.json'
ARTIFACT='artifacts/candidate_smoke100_config_review_20261204'


def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    text=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if path.exists() and path.read_text()!=text:
        raise FileExistsError('Review output differs; use a new version: '+str(path))
    path.write_text(text)


def base_sha(path):
    raw=subprocess.check_output(['git','show',BASE+':'+str(path)])
    if raw!=Path(path).read_bytes():raise ValueError('Reviewed mechanism source differs: '+str(path))
    return hashlib.sha256(raw).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['prepare','run'],default='prepare')
    args=parser.parse_args()
    if args.phase=='run':
        raise PermissionError('Optimizer proposal is not locked. This review tool has no training execution path.')
    attempts={'optimizer_constructions':0}
    def forbidden(*a,**kw):
        attempts['optimizer_constructions']+=1
        raise RuntimeError('Optimizer construction forbidden during config review')
    torch.optim.Optimizer.__init__=forbidden
    config_sources={tag:'configs/candidate_mechanism_'+method+'_20261204.json' for tag,method in METHODS}
    audited={tag:read(path) for tag,path in config_sources.items()}
    reference=read(audited['B0']['reference_config'])
    endpoint=audited['B0']['endpoint']
    assert all(c['endpoint']==endpoint for c in audited.values())
    assert sha256(endpoint['path'])==endpoint['sha256']
    pack=torch.load(endpoint['path'],map_location='cpu',weights_only=False)
    assert pack['progress']==dict(loops=5000,actual_updates=5000,natural_skips=0)
    common=pack['model'];generator_cfg=read(reference['generator_config'])
    assert pack['generator_config']==generator_cfg
    zero=read(audited['B0']['zero_check'])
    assert sha256(zero['reference_eight'])==zero['reference_eight_sha256']
    samples=read(zero['reference_eight']);assert len(samples['records'])==8
    scope_sources=['sdgm/candidate_mechanisms.py','sdgm/candidate_support.py',
        'sdgm/candidate_mechanism_diagnostics.py','sdgm/cardinality_ablation.py',
        'sdgm/cardinality_ablation_loss.py','sdgm/four_branch_loss.py','sdgm/local_refinement.py',
        'sdgm/four_branch_localization.py',reference['generator_config'],*config_sources.values()]
    source_hashes={path:base_sha(path) for path in scope_sources}
    # Read audited states, but never inherit their optimizer/sampler/RNG. Their
    # model digest is an independent check of per-method zero-head initialization.
    previous={tag:'artifacts/candidate_mechanisms_review_20261204/evidence/checks_v2/'+tag+'/review_initial.pt'
              for tag in ['B0','B1','B2']}
    previous['B3']='artifacts/b3_active_eligibility_review_20261204/evidence/check_B3/review_initial.pt'
    inventories={};method_entries=[]
    rng=torch.random.get_rng_state().clone()
    for tag,method in METHODS:
        mechanism=audited[tag]['mechanism']
        model=MechanismAffine(generator_cfg,mechanism)
        model.load_endpoint(common['generator'])
        s=generator_cfg['semantics']
        with torch.random.fork_rng(devices=[]):
            adapter=nn.Sequential(nn.Conv2d(s['sar_structure_dim'],s['adapter_hidden'],1),nn.GELU(),
                                  nn.Conv2d(s['adapter_hidden'],s['dimension'],1))
        adapter.load_state_dict(common['sar_adapter'],strict=True)
        train_state=dict(generator=model.state_dict(),sar_adapter=adapter.state_dict())
        prior=torch.load(previous[tag],map_location='cpu',weights_only=False)
        assert object_digest(train_state)==object_digest(prior['model']),tag
        inventory=[]
        for prefix,module in [('generator',model),('sar_adapter',adapter)]:
            for name,p in module.named_parameters():
                assert p.requires_grad
                group='new_correction' if prefix=='generator' and name.startswith('correction.') else 'common_generator' if prefix=='generator' else 'common_sar_adapter'
                inventory.append(dict(name=prefix+'.'+name,shape=list(p.shape),dtype=str(p.dtype),numel=p.numel(),
                    group=group,requires_grad=True,weight_decay=.0001,learning_rate=.001))
        by_group={key:sum(r['numel'] for r in inventory if r['group']==key) for key in ['common_generator','common_sar_adapter','new_correction']}
        inventories[tag]=dict(method=method,parameters=inventory,parameter_tensors=len(inventory),
            trainable_numel=sum(r['numel'] for r in inventory),by_group=by_group,
            optimizer_group_order=[r['name'] for r in inventory],
            initial_trainable_state_digest=object_digest(train_state),
            common_generator_digest=object_digest(common['generator']),sar_adapter_digest=object_digest(adapter.state_dict()),
            audited_initial_model=previous[tag],audited_initial_sha256=sha256(previous[tag]),matches_audited_initial=True)
        method_entries.append(dict(id=tag,method=method,reviewed_config=config_sources[tag],reviewed_config_sha256=source_hashes[config_sources[tag]],
            initial_endpoint=endpoint,independent_run=True,inherit_previous_method_state=False,
            trainable_parameters=len(inventory),trainable_numel=inventories[tag]['trainable_numel'],
            label_policy=copy.deepcopy(audited[tag]['label_policy']),
            mechanism=copy.deepcopy(mechanism),output='runs/'+tag,
            target_actual_updates=100,formal_training_authorized=False))
    assert torch.equal(rng,torch.random.get_rng_state())
    inventory_path=ARTIFACT+'/trainable_parameters.json';write(inventory_path,inventories)
    cfg=dict(schema='candidate_mechanisms_smoke100_optimizer_review.v1',status='proposal_not_locked',
        review_base_commit=BASE,scope='configuration review only; no optimizer construction, no smoke or formal training',
        authorization=dict(configuration_preparation=True,optimizer_settings_locked=False,smoke_execution_authorized=False,
            formal_training_authorized=False,optimizer_construction_authorized=False,
            source='user: 先提交统一优化器配置；尚未锁定则停在配置审查，不自行猜测开跑。'),
        shared_optimizer_proposal=dict(type='AdamW',learning_rate=.001,weight_decay=.0001,betas=[.9,.999],eps=1e-8,
            gradient_clip=dict(kind='global_L2',max_norm=1.,error_if_nonfinite=True,when='after backward before step'),
            foreach=False,fused=False,amsgrad=False,maximize=False,
            parameter_groups='one ordered group: generator.named_parameters then SAR adapter.named_parameters; includes new correction if present',
            decay_policy='all trainable tensors including bias and normalization; matches audited historical optimizer, no implicit no-decay groups',
            scheduler=dict(type='constant',multiplier=1.,warmup_updates=0,clock='actual_optimizer_updates_only'),
            batch_size=2,gradient_accumulation=1,
            basis=dict(kind='proposal copied from audited historical K4H1 configuration; NOT approval for these four methods',
                file='configs/cardinality_4x1_formal_20261204.json',field='training.optimizer',requires_user_lock=True)),
        update_budget=dict(per_method_target_actual_updates=100,per_method_max_main_loops=150,
            main_loop_clock='advance after every presented batch, even a natural skip; do not replace/resample skipped batch',
            natural_skip_rule='reuse sdgm.four_branch_smoke_audit.has_supervision with unchanged loss flags/weights',
            all_invalid_active_pool='not an automatic skip: native GT-location distillation can still be supervised',
            nonfinite='stop and preserve failure; not a natural skip; never adapt precision/rules/budget',
            artificial_probe_updates=0,artificial_supervision_changes=0,
            on_cap='save incomplete and stop below100; no relaxation/extra main updates'),
        initialization=dict(endpoint=endpoint,independent_model_and_empty_optimizer_per_method=True,
            historical_optimizer_scheduler_sampler_not_loaded=True,
            common_generator_and_sar_state_identical=True,
            new_module_initialization='exactly reviewed per-method initialization; zero final layer only; digest must match inventory',
            new_module_cpu_rng='MechanismAffine independent fork_rng/default_generator seed2026120401; no common RNG advancement',
            common_rng='restore only saved endpoint RNG as common starting stream, separately per run; no optimizer/sampler inheritance',
            inventory_file=inventory_path,inventory_sha256=sha256(inventory_path)),
        data=dict(reference_eight=zero['reference_eight'],reference_eight_sha256=zero['reference_eight_sha256'],
            family_root=zero['family_root'],sample_policy=zero['sample_policy'],pairs=8,images=16,split='historical_fixed_train8',
            batch_indices=[[0,1],[2,3],[4,5],[6,7]],batch_selection='index=(main_loops_before_presenting_batch)%4',
            augmentation='exact saved epoch1 transforms, never redraw',
            candidates='same frozen A/R generator and unchanged context from reference config, fixed per-pair choice',
            candidate_config='configs/cardinality_4x1_formal_20261204.json:candidate_policy',
            paired_schedule='all methods same source IDs, raw candidates and fingerprints at same LOOP index; no forced alignment after differing natural skips',
            no_development_or_test_images=True,no_new_sampling=True,
            limitation='historical train8 engineering smoke with trained base; not new module1500 held-out or full-method evaluation'),
        frozen=dict(modules=['structure','context','region_generator','teacher','locator128_256','mature_legacy_eval'],
            B3_locator_always_frozen=True,expected_tensor_audit_entries=264,
            parameters_and_buffers='exact hashes and values before/after; check each actual update',
            mode='all frozen submodules remain eval even when trainable wrapper.train()',
            gradients='requires_grad=False and grad=None throughout; no optimizer references to frozen parameters',
            scope_exclusion='do not use ScratchK4H1 or full/module from-scratch optimizer for this smoke'),
        parameter_audit=dict(all_tensors='record gradient presence/norm/finite and actual delta by parameter/module',
            fixed_update_checks=[1,2,5,10,25,50,75,100],
            correction_first_update='zero last layer may give only final-layer data gradients; report this explicitly',
            correction_later='check upstream gradients after step1 and actual learned parameter changes at scheduled checks and endpoint; absence => engineering finding, do not tune',
            weight_decay_caveat='zero-gradient upstream tensors may still change via AdamW weight decay at first step; change alone is not evidence of data-gradient learning'),
        restore_check_proposal=dict(enabled_after_lock=True,checks_per_method=1,checkpoint_at_main_actual_update=50,
            main_reference_after_actual_update=52,run_after_main100=True,
            extra_actual_updates_target=2,max_extra_loops=8,max_restore_attempts=1,
            procedure='save main100 endpoint; fresh isolated replay process restores50 and executes original continuation to52; compare with saved main52; never overwrite main100 or use replay as endpoint',
            restore=['model','optimizer_moments_and_steps','scheduler','Python_NumPy_CPU_CUDA_RNG','next_batch_loop_position','main_counters','coverage','train_eval_modes','frozen_identity'],
            comparison=dict(model_optimizer_scheduler_atol=1e-6,model_optimizer_scheduler_rtol=1e-4,loss_atol=1e-5,loss_rtol=1e-4,
                inputs_ids_candidates_rng_counters='exact; cannot be hidden by numeric tolerance'),
            counter_ledger=['main_loops','main_actual_updates','main_natural_skips','artificial_probe_actual_updates',
                'recovery_extra_loops','recovery_extra_actual_updates','recovery_extra_natural_skips','failures'],
            maximum_actual_updates_per_method=102,maximum_actual_updates_all_methods=408,
            on_failure_or_cap='preserve evidence; mark restore check incomplete/failed; no repeated attempt or increased tolerances'),
        checkpoints=dict(full_state_at_actual_updates=[0,25,50,52,75,100],
            last_every_main_loops=10,all_saves_roundtrip_digest_verified=True,
            full_node_exports_actual_updates=[0,100],
            compact_monitors_actual_updates=[25,50,75],
            monitors='eval/no_grad; same8 only; restore prior mode/RNG/data cursor; no best checkpoint selection',
            compact='aggregates only: all five losses, gradient/update counters, soft/hard validity and RMSE/gap, candidate correctness counts/support deltas/conflicts/coverage; no full candidate arrays or terminal backend at intermediate checks',
            initial_final='export all reviewed per-method nodes and fixed8 arrays; terminal at most once per pair'),
        diagnostics=dict(candidate_radius_px=2.,candidate_threshold_boundary='<= historical engineering diagnostic',
            training_positive_px=8.,training_negative_px=12.,weights='unchanged generator.loss',
            controls='same historical17x17 common support controls; retain labels and semantics from reviewed train8 audit',
            final_diagnostic_rmse_px=3.,final_diagnostic_boundary='<= historical engineering diagnostic; NOT official16x16 strict SR5 table',
            B0=['raw bank','first choice/null and affine','geometry feedback','mature64to128','terminal'],
            B1=['per-neighbor support spread','score delta and rank recovery/loss','feedback cancellation','unique source/grid8 coverage','terminal retention'],
            B2=['triangle eligibility and normalized residuals','factor max/mean support','score delta','shared-anchor candidate conflicts','grid8 coverage','terminal retention'],
            B3=['refined new-correct/moved/failed-eligibility/mixed loss','active set and rescore','feedback retention','terminal qualification/inlier retention'],
            all=['soft_hard_validity','soft_GT_projection_RMSE','hard_GT_projection_RMSE','soft_hard_projection_gap','final_RMSE','known_failure_stage_or_unknown'],
            no_success_rate_acceptance_target=True,no_tuning_or_method_switching=True),
        execution=dict(device='cuda:6',physical_GPU_uuid=reference['execution']['gpu_uuid'],
            interpreter='zzvr:/mnt/sda/zhushihao/Semantically-guided-disambiguation-matching/.venv/bin/python',
            expected_environment='Python3.10.20/PyTorch2.11.0+cu128/RTX5090; verify and record actual environment before admitting run',
            dtype='FP32',affine_solver_dtype='float64',amp=False,tf32=False,CPU_threads=2,
            cudnn_benchmark=False,cudnn_deterministic=True,deterministic_algorithms=False,
            CUBLAS_WORKSPACE_CONFIG=':4096:8',method_order=['B0','B1','B2','B3'],separate_processes=True,
            bitwise_cuda_resume_claim=False,determinism='same device/UUID/config and exact restored RNG; compare floats only at preregistered tolerance; CUDA reductions can differ',
            resource_scope='engineering counters only, shared-device wall time not a fair speed benchmark; never terminate other jobs'),
        reviewed_source_hashes=source_hashes,methods=method_entries,
        stop='await explicit optimizer/config lock; no runtime is implemented by this preparation command, and no phase may create an optimizer here')
    write(DRAFT,cfg)
    receipt=dict(status='configuration_review_only',review_base=BASE,
        optimizer_constructions=attempts['optimizer_constructions'],optimizer_updates=0,
        forwards=0,backwards=0,images_opened=0,remote_executions=0,
        parameter_inventory_totals={k:v['trainable_numel'] for k,v in inventories.items()},
        initial_models_match_audited_states=True,common_rng_unchanged=True,
        proposal_sha256=sha256(DRAFT),inventory_sha256=sha256(inventory_path),
        not_locked_fields=['shared_optimizer_proposal','update_budget','restore_check_proposal','parameter_scope_and_execution_plan'],
        runtime_remains_unimplemented_and_blocked=True)
    write(ARTIFACT+'/preparation_receipt.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
