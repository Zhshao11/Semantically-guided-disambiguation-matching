"""Metadata-only module-v3 binding and exposure audit; no execution entry."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from sdgm.module_protocol import ProtocolBundle, REGISTERED, Permissions, digest, read

PACKAGE = 'artifacts/candidate_module_v3_20261204'
BASE = '6c53b2bc47f33cc6fc943e684becaa3bfe0d89f6'


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def role_intersections(rows, bundle):
    ids = {r.get('pair_id', r.get('sample_id', '')).lower() for r in rows}
    optical = {r['optical_sha256'] for r in rows}
    sar = {r['sar_sha256'] for r in rows}
    return {role: dict(pair_ids=sum(r['pair_id'].lower() in ids for r in records),
        optical_file_SHA=sum(r['optical_sha256'] in optical for r in records),
        SAR_file_SHA=sum(r['sar_sha256'] in sar for r in records),
        parent_groups_at_risk=len({bundle.groups[r['pair_id']] for r in records if r['pair_id'].lower() in ids or r['optical_sha256'] in optical or r['sar_sha256'] in sar}))
        for role, records in bundle.roles.items()}


def intersection_details(rows, bundle):
    ids = {r.get('pair_id', r.get('sample_id', '')).lower() for r in rows}
    optical, sar = {r['optical_sha256'] for r in rows}, {r['sar_sha256'] for r in rows}
    return {role: dict(pair_ids=[r['pair_id'] for r in records if r['pair_id'].lower() in ids],
        optical_file_SHA_matching_pair_ids=[r['pair_id'] for r in records if r['optical_sha256'] in optical],
        SAR_file_SHA_matching_pair_ids=[r['pair_id'] for r in records if r['sar_sha256'] in sar],
        parent_groups=sorted({bundle.groups[r['pair_id']] for r in records if r['pair_id'].lower() in ids or r['optical_sha256'] in optical or r['sar_sha256'] in sar}))
        for role, records in bundle.roles.items()}


def exposure_audit(bundle, folder):
    old_path = Path('artifacts/os_family_baseline_20261126/native256_train.jsonl')
    old = [json.loads(line) for line in old_path.read_text().splitlines()]
    assert len(old) == 7912
    old8_path = Path('artifacts/four_branch_selection_patch_20261203/run/samples_and_transforms.json')
    old8 = read(old8_path)['records']
    old_overlap, smoke_overlap = role_intersections(old, bundle), role_intersections(old8, bundle)
    write(folder/'exposure_intersections.json', dict(metadata_only=True,
        old7912_training_pool=intersection_details(old, bundle), historical_train8=intersection_details(old8, bundle)))
    manifest_overlap = {role: {key: value for key, value in item.items()} for role, item in old_overlap.items()}
    history = read('configs/cardinality_4x1_formal_20261204.json')
    inventor = read('artifacts/candidate_smoke100_config_review_20261204/trainable_parameters.json')
    smoke_index = read('artifacts/candidate_smoke100_20261204/evidence_index.json')
    evidence = {}
    evidence_paths = [str(old_path), str(old8_path), 'configs/cardinality_4x1_formal_20261204.json',
        'configs/os_family_baseline.json', 'configs/os_context_descriptor.json', 'configs/structure_region_routing.json',
        'configs/matching_foundation.json', 'artifacts/os_continuation_diagnostic_20261126/run/completion.json',
        'artifacts/os_context_formal_20261127/locked_protocol.json', 'artifacts/matching_foundation_20261129/locked_protocol.json',
        'reports/shared_locator_formal_20261201/seed2026120101/start_receipt.json',
        'reports/shared_locator_formal_20261201/seed2026120101/completion.json',
        'artifacts/os_semantic_routing_20261126/routing_calibration.json',
        'artifacts/candidate_smoke100_20261204/evidence_index.json', 'sdgm/coarse.py', 'sdgm/four_branch_semantics.py',
        'sdgm/candidate_mechanisms.py', 'sdgm/structure_region_routing.py', 'sdgm/local_refinement.py']
    for p in evidence_paths:
        evidence[p] = dict(sha256=digest(p), metadata_read=True)
    def weight(path, expected, section=None):
        p = Path(path)
        actual = digest(p) if p.is_file() else None
        if actual is not None and actual != expected:
            raise ValueError('Weight bytes mismatch: '+path)
        return dict(path=path, registered_file_sha256=expected, local_file_sha256=actual,
                    local_bytes_verified=actual is not None, component_section=section, deserialized=False)
    components = []
    def add(name, weights, direct, parents, fitting, calibration, selection, overlap, conclusion, unknown, refs):
        components.append(dict(component=name, weights=weights, direct_origin=direct, inherited_components=parents,
            training_data=fitting, statistics_fit_data=calibration, calibration_data=calibration,
            checkpoint_selection_history=selection, intersection_by_role=overlap, evidence=refs,
            unknowns=unknown, strict_admission=conclusion, frozen_does_not_erase_exposure=True))
    cp = history['checkpoints']
    legacy_selection = 'Historical module design used original952 development feedback; fixed endpoints are not module_val-isolation evidence. Exact design/selection lineage not fully enumerated.'
    for name, key, parents in [('encoder_and_optical_SAR_input_adapters', 'structure', []),
                               ('context_descriptors', 'context', ['encoder_and_optical_SAR_input_adapters']),
                               ('region_candidate_generator_R', 'region', ['encoder_and_optical_SAR_input_adapters', 'router_score_calibration']),
                               ('mature64to128_locator_including_B3_frozen', 'legacy_refiner', ['encoder_and_optical_SAR_input_adapters', 'context_descriptors']),
                               ('old128to256_holder_not_executed', 'locator128_256', ['encoder_and_optical_SAR_input_adapters', 'mature64to128_locator_including_B3_frozen'])]:
        spec = cp[key]
        add(name, [weight(spec['path'], spec['sha256'])], 'historical project trained checkpoint', parents,
            'old7912 train manifest; component training contracts use that pool; encoder completed full epochs. Some per-component actual-presentation logs not fully reconstructed.',
            'No extra statistics fit proven clean; upstream inherited exposure applies.', legacy_selection,
            dict(training_pool_or_inherited=manifest_overlap), 'blocked_known_exposed',
            ['Exact per-component consumed-record subset may be narrower than training pool; unknown does not establish no overlap.', 'Complete early pretraining/design feedback lineage not proven clean.'],
            [str(old_path), 'configs/cardinality_4x1_formal_20261204.json'])
    endpoint = 'artifacts/cardinality_4x1_formal_20261204/run/endpoint_5000.pt'
    endpoint_sha = '1ddeb5b8f88f5978edef98d53a04c6bb6d858a4fc1c1db4dc619e9c32cd7ae6b'
    for name, section in [('K4H1_common_trainable_generator', 'generator'), ('DINO_SAR_teacher_adapter', 'sar_adapter')]:
        add(name, [weight(endpoint, endpoint_sha, section)], 'historical4x1 formal5000 endpoint',
            ['encoder_and_optical_SAR_input_adapters', 'region_candidate_generator_R', 'public_DINO_teacher'],
            'old7912 shuffled training stream,5000 actual updates; exact seen subset requires training schedule, and inherited encoder already exposed.',
            'No separately clean prototype/statistics stage documented.', 'fixed5000 endpoint, original952 evaluation and prior method feedback; NOT v3 epoch-end module_val selection',
            dict(training_pool_or_inherited=manifest_overlap), 'blocked_known_exposed',
            ['Do not equate training pool intersection to exact generator presentation count; inherited exposure is sufficient to block.'],
            ['artifacts/cardinality_4x1_formal_20261204/protocol.json', str(old_path)])
    for tag in ['B1', 'B2', 'B3']:
        entry = smoke_index[f'run/{tag}/main/update_100.pt']
        add(tag+'_new_correction_current_checkpoint', [dict(path=f'zzvr:.../candidate_smoke100_20261204_5218844/run/{tag}/main/update_100.pt',
            registered_file_sha256=entry['sha256'], component_section='generator.correction.*', local_bytes_verified=False,
            initialization_digest=inventor[tag]['initial_trainable_state_digest'])],
            'isolated seed2026120401, zero-final layer, then100 actual train8 updates',
            ['K4H1_common_trainable_generator', 'encoder_and_optical_SAR_input_adapters', 'mature64to128_locator_including_B3_frozen'] if tag == 'B3' else ['K4H1_common_trainable_generator', 'encoder_and_optical_SAR_input_adapters'],
            'historical fixed8 direct update data', 'none separately fitted', 'fixed100 engineering endpoint; no v3 selection',
            dict(direct_train8=smoke_overlap, inherited_pool=manifest_overlap), 'blocked_inherited_exposed',
            ['Resetting only correction would remove its direct updates, not exposed upstream features and generator.'], [str(old8_path), 'artifacts/candidate_smoke100_20261204/evidence_index.json'])
    for tag in ['B0', 'B1', 'B2', 'B3']:
        entry = smoke_index[f'run/{tag}/main/update_100.pt']
        add('current_'+tag+'_common_generator_and_SAR_adapter',
            [dict(path=f'zzvr:.../candidate_smoke100_20261204_5218844/run/{tag}/main/update_100.pt',
                registered_file_sha256=entry['sha256'], component_section=['generator_except_correction', 'sar_adapter'], local_bytes_verified=False)],
            'independent old4x1 endpoint then100 historical train8 actual updates, plus isolated2-update recovery not used as endpoint',
            ['K4H1_common_trainable_generator', 'DINO_SAR_teacher_adapter', 'encoder_and_optical_SAR_input_adapters'],
            'historical fixed8 direct updates; old7912 inherited state', 'no new separate statistics/calibration',
            'fixed100 engineering endpoint; monitored fixed8 only, not v3 module_val selection; no checkpoint efficacy tuning',
            dict(direct_train8=smoke_overlap, inherited_old7912=manifest_overlap), 'blocked_inherited_exposed',
            ['Current per-method common weights are no longer identical after smoke; none is a permitted strict shared initialization.'],
            [str(old8_path), 'artifacts/candidate_smoke100_20261204/evidence_index.json'])
    teacher = read('configs/cardinality_4x1_generator.json')['semantics']['teacher']
    add('public_DINO_teacher', [weight(teacher['weights_path'], teacher['weights_sha256'])],
        dict(kind='public_external_pretraining', revision=teacher['source_revision'], architecture=teacher['architecture'], url=teacher['weights_url']), [],
        'Public DINOv2 pretraining corpus; sample-level corpus/OSdataset correspondence unavailable in supplied evidence.',
        'Teacher preprocessing fixed; external learned normalization/teacher weights inherit public pretraining exposure.',
        'Public release selection, no project teacher fine-tuning documented.',
        {role: 'unknown_external_pretraining_overlap' for role in bundle.roles}, 'blocked_unknown_provenance',
        ['Cannot prove module_val/module_test absent from external pretraining corpus; public/frozen does not imply zero overlap.', 'Retaining public DINO as a future exception requires explicit documented policy review.'], ['configs/cardinality_4x1_generator.json', 'sdgm/four_branch_semantics.py'])
    calibration_path = 'artifacts/os_semantic_routing_20261126/routing_calibration.json'
    add('router_score_calibration', [dict(path=calibration_path, registered_file_sha256=digest(calibration_path),
        field='structural_within_query_rms_std', value=read(calibration_path)['structural_within_query_rms_std'])],
        'historical train monitor empirical scale', ['encoder_and_optical_SAR_input_adapters'],
        'fixed train monitor116953 queries; exact record membership not reconstructed',
        'reference_structural_std=1.4346930859021165 enters router alpha_max buffer',
        'train-only does not mean module_train-only', dict(inherited=manifest_overlap, direct_monitor='unknown'),
        'blocked_inherited_exposed_and_unknown_direct', ['No module_train-only calibration provenance.'], [calibration_path, 'configs/structure_region_routing.json'])
    add('normalization_and_prototypes', [], 'source review: GroupNorm/LayerNorm and L2 per sample; no explicit active prototype bank',
        ['encoder_and_optical_SAR_input_adapters', 'public_DINO_teacher'],
        'Learned normalization affine parameters inherit component training; no separate active BatchNorm running fit found in local project source.',
        'Source/candidate grid and local offsets deterministic; fixed_preferences deterministic. No local prototype bank identified; cannot certify unspecified external states.',
        'same inherited checkpoint/design selection', dict(inherited=manifest_overlap), 'blocked_inherited_exposed',
        ['No state-dict tensor loading this round; external teacher empirical preprocessing/corpus not exhaustively audited.'],
        ['sdgm/coarse.py', 'sdgm/local_refinement.py', 'sdgm/four_branch_semantics.py'])
    add('deterministic_context_projection_and_grid_buffers', [], 'seeded Gaussian QR projection; pixel centers and offsets from code', [],
        'none; no statistical fit for these deterministic buffers', 'none', 'engineering constants from existing code',
        {role: dict(pair_ids=0, data_fitted=False) for role in bundle.roles}, 'component_only_no_data_fit', [],
        ['configs/os_context_descriptor.json', 'sdgm/coarse.py', 'sdgm/local_refinement.py'])
    audit = dict(default_track='strict_module_holdout', strict_experiment_executable=False,
        exact_intersection_lists='exposure_intersections.json',
        methods={tag: dict(admitted=False, reason='Exposed/unknown shared dependencies; no approved clean shared initialization', automatic_seen_base_fallback=False) for tag in ['B0', 'B1', 'B2', 'B3']},
        old7912_manifest=dict(path=str(old_path), sha256=digest(old_path), records=7912, intersections=old_overlap),
        full8044_parent_plan=dict(sha256=REGISTERED['references/plan.json'], records=8044, never_substitute_legacy=True),
        components=components, evidence=evidence,
        proposal=dict(selected_initialization=None, random_new_modules='data-free reset possible, not sufficient to clear upstream exposure',
            all_project_random='architecturally complete candidate/locator chain can instantiate but untrained frozen front/locator is not an audited usable shared base; teacher overlap still unknown',
            external_or_module_train_checkpoint='requires exact manifests, inherited lineage/calibration/selection and byte hashes; none admitted here',
            rebuild_shared_base='separate training scope, budget and authorization required; no training requested/started, not inside two epochs',
            seen_base_module_diagnostic='requires separate explicit request; not selected',
            existing_scratch_configs='Different all-component-training objective; prior permissions not inherited, no auto rebuild or reuse'))
    write(folder/'initialization_exposure_audit.json', audit)
    with (folder/'initialization_exposure_audit.csv').open('w') as file:
        w = csv.DictWriter(file, fieldnames=['component', 'strict_admission', 'training_data', 'checkpoint_selection_history', 'intersection_by_role', 'unknowns'], lineterminator='\n')
        w.writeheader()
        for c in components:
            w.writerow({k: json.dumps(c[k], ensure_ascii=False) if isinstance(c[k], (dict, list)) else c[k] for k in w.fieldnames})
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    args = parser.parse_args()
    # Deny every real image open before verifying/copying any metadata.
    image_attempts = []
    def guard(event, arguments):
        if event == 'open' and isinstance(arguments[0], (str, bytes)):
            path = Path(arguments[0].decode() if isinstance(arguments[0], bytes) else arguments[0])
            if path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}:
                image_attempts.append(str(path)); raise PermissionError('Images forbidden during metadata preparation')
    sys.addaudithook(guard)
    bundle = ProtocolBundle(args.source)
    folder = Path(PACKAGE); folder.mkdir(parents=True, exist_ok=False)
    frozen = folder/'frozen'; frozen.mkdir()
    # Carry every indexed frozen/reference file BYTE-FOR-BYTE, including tools;
    # never call the historical generation tools.
    for relative in [*bundle.hashes, 'files.sha256.json']:
        target = frozen/relative; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(args.source)/relative, target)
    bundle = ProtocolBundle(frozen)
    for path in ['sdgm/candidate_mechanisms.py', 'sdgm/cardinality_ablation.py', 'sdgm/cardinality_ablation_loss.py', 'sdgm/candidate_support.py']:
        if Path(path).read_bytes() != subprocess.check_output(['git', 'show', BASE+':'+path]):
            raise ValueError('Method changed during migration: '+path)
    official = Path('/Users/shihao/Documents/ChatGPT/实验对比/outputs/可迁移评价协议与OSdataset配置')
    for name in ['OSdataset_256实验配置_v1.json', '光学SAR配准评价协议_v1.1.md']:
        if digest(official/name) != REGISTERED['references/'+name]:
            raise ValueError('User registered source differs from carried reference')
    audit = exposure_audit(bundle, folder)
    binding = dict(schema='candidate_module_v3_binding.v1', method_delivery_base=BASE,
        registered_four_SHA256=REGISTERED, all_registered_hashes_verified=True,
        source_package=str(Path(args.source).resolve()), carried_package=str(frozen),
        carried_files={**bundle.hashes, 'files.sha256.json': digest(frozen/'files.sha256.json')},
        frozen_subset_counts=bundle.counts, evaluation_instances_sha256=bundle.hashes['subsets/evaluation_instances.json'],
        engineering_zero_ids=[r['pair_id'] for r in bundle.engineering], all_access_closed=True,
        no_reselection_no_matrix_regeneration=True, metadata_only=True,
        verified_isolation='provided512parent IDs, pair IDs, optical file SHA and SAR file SHA; no decoded-pixel/near-duplicate/geographic scene audit',
        parent8044_vs_legacy7912='separate identities; no substitution', strict_initialization_admitted=False)
    write(folder/'protocol_binding.json', binding)
    inventory = read('artifacts/candidate_smoke100_config_review_20261204/trainable_parameters.json')
    generator = read('configs/cardinality_4x1_generator.json')
    history = read('configs/cardinality_4x1_formal_20261204.json')
    methods = []
    for tag, name in [('B0', 'baseline_continue'), ('B1', 'candidate_joint_support'), ('B2', 'affine_higher_order_support'), ('B3', 'refine_before_select')]:
        file = f'configs/candidate_mechanism_{name}_20261204.json'; old = read(file)
        methods.append(dict(id=tag, method=name, actual_entry='sdgm.module_method_adapter.ModuleMethodAdapter.predict_tensors',
            mechanism_entry='sdgm.candidate_mechanisms.mechanism_forward', loss_entry='sdgm.candidate_mechanisms.mechanism_loss',
            reviewed_config=file, reviewed_config_sha256=digest(file), mechanism=old['mechanism'],
            mechanism_source_sha256=digest('sdgm/candidate_mechanisms.py'),
            output_stage='real reviewed/localized corresponding endpoints after native eligibility, before common fit',
            common_initialization=None, strict_admitted=False, initialization_exposure_track='strict_module_holdout',
            new_component_initialization=old['mechanism']['initialization_seed'] if tag != 'B0' else None,
            initialization_rule='independent CPU fork_rng, zero only final correction layer; common state identical across methods',
            trainable_inventory=inventory[tag]['parameters'], trainable_numel=inventory[tag]['trainable_numel'],
            new_numel=inventory[tag]['by_group']['new_correction'],
            frozen=['structure', 'context', 'region_generator', 'teacher', 'mature64to128_locator', 'old128to256_holder_unused'],
            evaluation_mode='all eval/no_grad; training freezes original modules and teacher',
            losses=generator['loss'], labels=old['label_policy'], B3_label_authorization='retained reviewed implementation, not newly approved by v3',
            supervision='existing has_supervision; distillation may supervise empty candidate pools; no synthetic GT candidates',
            candidate_policy=history['candidate_policy'], source_budget=144, max_configured_sources=256, K=4, H=1,
            B2_budget=dict(max_triangles=4, max_candidate_combinations_per_factor=64, anchor_pool=10) if tag == 'B2' else None,
            locator_query_budget=dict(review_queries_per_native_pair_max=576, extra_complete_locator_passes=0, postselection_reuses_active=True) if tag == 'B3' else dict(postselection_queries_per_native_pair_max=144),
            normalization='base uint8/255 then explicit native2*x-1; public teacher uses registered minus_one_to_one conversion',
            coordinates=dict(source='native256 integer pixel frame', stride8_centers='8*i+3.5', stride4_centers='4*i+1.5', stride2_centers='2*i+0.5', extra_uniform_half_pixel=False),
            primary_track='predicted_correspondences_then_common_full_affine',
            native_track='native_system only if terminal_once/old robust_affine retained; separate table, never main',
            resource_proxy='not_measured', actual_compute_comparison='B1 support readout; B2 CPU triangle and64combination factors; B3 dense4candidate frozen locator; not equal compute'))
    for method in methods:
        method['training_entry'] = 'sdgm.module_method_adapter.ModuleMethodAdapter.training_loss'
        method['context_descriptor_usage'] = 'historical wrapper loads context; A/R candidate code does not call context head'
        method['learning_rate_scaling_proposal'] = 'none; pending lock for effective_batch4'
        method['configuration_locked'] = False
        method['real_execution_authorized'] = False
    write(folder/'method_registry.json', methods)
    config = dict(schema='candidate_module_v3_preparation.v1', status='proposal_not_locked_strict_initialization_blocked',
        track='strict_module_holdout', configuration_locked=False, strict_initialization_admitted=False,
        permissions={**vars(Permissions()), 'real_image_loading': False, 'real_forward': False, 'real_backward': False,
            'base_rebuild': False, 'seen_base_module_diagnostic': False, 'official_val': False, 'official_test': False},
        protocol_binding=str(folder/'protocol_binding.json'), frozen_package=str(frozen), initialization=None,
        training=dict(seed=20261204, epochs=2, presentations_per_epoch=1500, total_presentations=3000,
            parent_plan_size=8044, permutation='torch.randperm8044(seed+epoch), full parent position then filter role then microbatch',
            microbatch_proposal=2, gradient_accumulation_proposal=2, effective_batch_reference=4,
            conditional_reference_updates=750, hard_update_target=None, max_presentations=3000,
            learning_rate_scaling_proposal='none; fixed1e-3 pending new initialization review, no automatic scaling from old smoke batch2',
            stages='unchanged frozen original front/teacher/locator; train generator+SAR semantic adapter+correction only',
            accumulation='native microbatch reduced loss /2; ineligible microbatch zero; one step/window with any supervised microbatch; entirely unsupervised windows naturally skip; no added presentations; flush actual-size epoch tail',
            optimizer_proposal=dict(type='AdamW', lr=.001, weight_decay=.0001, betas=[.9,.999], eps=1e-8,
                foreach=False, fused=False, amsgrad=False, gradient_clip_global_L2=1., scheduler='constant', warmup=0,
                weight_decay_scope='all whitelist tensors including bias/norm'),
            optimizer_status='pending new initialization and explicit user lock; smoke authorization not inherited',
            precision_proposal=dict(parameters='FP32', affine='float64', AMP=False, TF32=False),
            finite_policy='stop and record nonfinite loss/gradient; no silent skip or precision change',
            candidate_policy=history['candidate_policy'], loss_config=generator['loss'], random_streams='new correction fork_rng separate from local data/augmentation and public model streams'),
        selection=dict(each_epoch_module_val=176, epochs=[1,2], metric='SR5_strict', direction='maximize', tie='keep_earlier_checkpoint', no_early_stop_no_extension=True),
        testing=dict(pairs=316, maximum_passes=1, enabled=False, gate='two epochs completed, val selection, method/threshold/budget/checkpoint/deployment frozen AND separate explicit authorization'),
        retired_legacy_rules=['5000actual_update_target/max_loops', 'fixed_endpoint_instead_of_val_selection', 'official_val952_module_evaluation',
            'default_old4x1_endpoint_initialization', '17x17_grid_and_<=3_native_results_in_main_table'],
        evaluation=dict(track='predicted_correspondences_then_common_full_affine', geometry=bundle.config['common_geometry'],
            probes=bundle.config['evaluation_points'], metrics=['SR5_strict', 'SR3_strict', 'SR5_parent_CI95', 'finite_RMSE_median_P90_valid_N', 'failure_integrity', 'paired_B0_changes_CI'],
            bootstrap=bundle.config['metrics']['SR5_CI95'], reference_instances='frozen/subsets/evaluation_instances.json',
            inference_GT=False, diagnostics_separate=True, candidate_correct_px=2., label_positive_negative_px=[8.,12.], resources='not_measured'),
        resume_required='sdgm.module_lifecycle.REQUIRED_RESUME; includes accumulated gradients and all RNG, parent cursor, filtered count, accumulation, actual updates, identity/selection/frozen modes',
        no_runtime_runner=True, stop='review only; no permission to read images, optimize, evaluate or time')
    for method in methods:
        method['optimizer_proposal'] = config['training']['optimizer_proposal']
        method['precision_proposal'] = config['training']['precision_proposal']
        method['microbatch_proposal'], method['accumulation_proposal'] = 2, 2
        method['native_candidate_grid'] = dict(targets=1024, source_queries=144, source_nms_px=24, per_source_candidates=4)
    write(folder/'method_registry.json', methods)
    write(folder/'proposed_training_config.json', config)
    write('configs/candidate_mechanisms_module_v3_review_20261204.json', config)
    write(folder/'preparation_receipt.json', dict(status='metadata_binding_complete_strict_execution_blocked',
        image_open_attempts=image_attempts, images_loaded=0, images_decoded=0, optimizers_constructed=0,
        real_forwards=0, backwards=0, updates=0, evaluations=0, timings=0, weight_deserializations=0,
        learned_weight_files_byte_hash_only=True, copied_frozen_files=len(bundle.hashes)+1, strict_initialization_admitted=False,
        no_legacy_authorization_inherited=True, no_base_rebuild=True, no_diagnostic_fallback=True))
    print(json.dumps(dict(status='prepared_metadata_only', counts=bundle.counts, exposure=audit['old7912_manifest']['intersections'], strict_execution=False), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
