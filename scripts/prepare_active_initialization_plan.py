"""Prepare a source/metadata-only initialization plan. No model libraries or runner.

Reads selected .py/.json/.md files only. Never deserializes weights, opens
images, imports Torch/OpenCV, constructs optimizers, or executes experiments.
"""
import ast
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

BASE = '8fe0c2313ae6b9ee64c192cbcb4b5ffa62d7f1f1'
OUT = Path('artifacts/candidate_initialization_plan_20261205')
PREVIOUS = Path('artifacts/candidate_module_v3_20261204')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def main():
    attempted = []
    def guard(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes)):
            path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0])
            if path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.pt', '.pth', '.npz'}:
                attempted.append(str(path))
                raise PermissionError('This plan reads source/metadata only: '+str(path))
    sys.addaudithook(guard)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = read('configs/candidate_mechanisms_module_v3_review_20261204.json')
    assert not cfg['configuration_locked'] and not any(cfg['permissions'].values())
    previous_audit = read(PREVIOUS/'initialization_exposure_audit.json')
    previous_binding = read(PREVIOUS/'protocol_binding.json')
    assert previous_audit['strict_experiment_executable'] is False
    evidence_files = {
        'sdgm/module_method_adapter.py': ['extract_for_common_fit', 'ModuleMethodAdapter._forward_tensors', 'ModuleMethodAdapter.training_loss'],
        'sdgm/matching_foundation.py': ['generate_candidates'],
        'sdgm/relation_foundation.py': ['frozen_relation_inputs'],
        'sdgm/local_refinement.py': ['frozen_pyramid', 'LocalEvidenceRefiner.project', 'LocalEvidenceRefiner.forward', 'shared_refinement_loss'],
        'sdgm/four_branch_semantics.py': ['FrozenDinoTeacher.forward', 'SemanticProvider.forward'],
        'sdgm/semantic_teacher.py': ['load_teacher', 'teacher_preprocess'],
        'sdgm/cardinality_ablation.py': ['CardinalityAffine.__init__', 'CardinalityAffine.forward'],
        'sdgm/cardinality_ablation_loss.py': ['cardinality_loss'],
        'sdgm/candidate_mechanisms.py': ['MechanismAffine._prefit_adjustment', 'review_candidates', 'mechanism_forward'],
        'sdgm/structure_region_routing.py': ['StructuralRegionRouter.__init__', 'retrieval_mass_loss'],
        'sdgm/coarse.py': ['StructuralRetriever', 'neighborhood_mass_loss', 'spatial_candidates'],
        'sdgm/four_branch_entry.py': ['FrozenFourBranchMatching.__init__', 'FrozenFourBranchMatching._freeze_originals'],
        'sdgm/context_descriptor_data.py': ['group_maps'],
        'sdgm/context_descriptors.py': ['orthogonal_projection', 'full_grid_pair_mass_loss'],
        'sdgm/semantic_evaluation.py': ['calibrate_lambda'],
        'scripts/run_matching_foundation.py': ['training_inputs', 'batch_loss', 'train_shared'],
        'sdgm/k4h1_scratch.py': ['ScratchK4H1.loss', 'ScratchK4H1.inputs'],
    }
    evidence = {}
    for file, symbols in evidence_files.items():
        text = Path(file).read_text()
        assert Path(file).read_bytes() == subprocess.check_output(['git', 'show', BASE+':'+file]), file
        tree = ast.parse(text)
        found = {}
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                found[node.name] = node
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        found[node.name+'.'+child.name] = child
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found[node.name] = node
        evidence[file] = dict(sha256=sha(file), matches_preparation_base=True,
            symbols={s:dict(line=found[s].lineno, end_line=found[s].end_lineno) for s in symbols})
    write('source_evidence.json', dict(preparation_base=BASE, verification='static source branch/call inspection; no runtime tracing',
        files=evidence, previous_exposure_audit=dict(path=str(PREVIOUS/'initialization_exposure_audit.json'), sha256=sha(PREVIOUS/'initialization_exposure_audit.json'),
            handling='reuse established rejection/unknown verdicts; no repeated legacy data intersections or weight auditing'),
        previous_binding_sha256=sha(PREVIOUS/'protocol_binding.json')))

    deps = []
    def dep(key, component, category, train, infer, state, sources, note):
        deps.append(dict(id=key, component=component, classification=category,
            module_training_by_method=train, inference_by_method=infer, persistent_state=state,
            source_evidence=sources, note=note))
    all_run = {m:'executed' for m in ['B0','B1','B2','B3']}
    dep('encoder', '双模态输入adapter＋共享encoder＋结构描述子', 'active_learned', all_run, all_run,
        'convolution and GroupNorm affine weights; no population running statistics',
        ['sdgm/local_refinement.py:frozen_pyramid','sdgm/coarse.py:StructuralRetriever'],
        'Module phase frozen/eval. Stride8 feeds candidates/SAR semantics/K4H1; stride4/2 feeds locator. No separate learned structural descriptor checkpoint.')
    dep('A', 'A空间候选生成', 'active_deterministic_algorithm', all_run, all_run,
        'no learned weights; fixedK4/NMS24; depends on learned encoder scores', ['sdgm/matching_foundation.py:generate_candidates'],
        'Both A and R banks are computed before per-pair selection; A is not independent of encoder exposure.')
    dep('R', 'R区域候选路由器', 'active_learned_and_calibrated', all_run, all_run,
        'region assignment/features/compatibility/raw_strength; alpha_max', ['sdgm/matching_foundation.py:generate_candidates','sdgm/structure_region_routing.py:StructuralRegionRouter.__init__'],
        'All four methods execute R even for pairs whose selected bank is A; freeze does not erase fitted state.')
    dep('teacher', '公开DINO教师', 'active_external_learned', all_run, all_run,
        'publicbackbone weights and learned LayerNorm; fixed external preprocessing constants',
        ['sdgm/four_branch_semantics.py:SemanticProvider.forward','sdgm/four_branch_semantics.py:FrozenDinoTeacher.forward'],
        'Active for BOTH forward semantic evidence and training distillation. Unknown provenance is retained separately, not automatically accepted or removed.')
    dep('semantic_adapter', 'SAR语义adapter', 'active_learned', all_run, all_run,
        '1x1 conv128→128→384', ['sdgm/four_branch_semantics.py:SemanticProvider.forward'],
        'Consumes detached SAR stride8 feature; jointly trained with commonK4H1 in module phase; inherits encoder and teacher/distillation provenance.')
    dep('G', '公共K4/H1及其投影/关系/评分/拒绝/反馈头', 'active_learned', all_run, all_run,
        'generator parameters plus fixed_preferences buffer', ['sdgm/cardinality_ablation.py:CardinalityAffine.forward','sdgm/cardinality_ablation_loss.py:cardinality_loss'],
        'Common relation weights also supply B1support. Internal soft/hard affine feedback remains, not the common final RANSAC.')
    for tag, title in [('B1','支持读出correction'),('B2','仿射因子读出correction'),('B3','复核证据读出correction')]:
        by = {m:('executed' if m==tag else 'not_instantiated') for m in all_run}
        dep(tag, title, 'active_method_specific_learned', by, by,
            'new correction MLP; zero final layer, upstream seeded random', ['sdgm/candidate_mechanisms.py:MechanismAffine._prefit_adjustment'],
            'No need to pretrain correction in common base. Fresh new head only cures its own provenance; never upstream exposure.')
    dep('locator_projection', '成熟64→128定位器两模态stride4/2投影', 'active_learned',
        {m:('executed_and_consumed' if m=='B3' else 'executed_but_output_not_consumed_by_training_loss') for m in all_run},all_run,
        'four1x1conv heads', ['sdgm/module_method_adapter.py:ModuleMethodAdapter._forward_tensors','sdgm/local_refinement.py:LocalEvidenceRefiner.project'],
        'Current adapter projects maps unconditionally. B0/B1/B2 module-training loss does not consume these maps; do not call this no execution.')
    dep('locator_core', '成熟64→128定位器local_cost/residual/quality', 'active_learned',
        {m:('preselection_four_candidates' if m=='B3' else 'not_called_by_training_loss') for m in all_run},
        {m:('preselection_four_candidates_reused_at_terminal' if m=='B3' else 'postselection_single_center_conditional_on_hard_valid') for m in all_run},
        'shared residual MLP and quality MLP', ['sdgm/module_method_adapter.py:extract_for_common_fit','sdgm/candidate_mechanisms.py:review_candidates'],
        'One common locator for all four methods; frozen throughout module phase. B3 has no second locator pass.')
    dep('scale', '路由结构分数RMS标定/alpha_max', 'active_data_fitted_statistics', all_run, all_run,
        'reference_structural_std and alpha_max=0.1*std; raw_strength is learned separately',
        ['sdgm/structure_region_routing.py:StructuralRegionRouter.__init__','sdgm/semantic_evaluation.py:calibrate_lambda'],
        'Historical1.434693... rejected by prior audit. Refit on module_train only after clean encoder frozen; do not replace silently with arbitrary1.0.')
    dep('norm', '归一化状态', 'active_mixed', all_run, all_run,
        'GroupNorm/LayerNorm affine parameters plus per-input computed statistics; no localBatchNorm running_mean/var found',
        ['sdgm/coarse.py:StructuralRetriever','sdgm/cardinality_ablation.py:CardinalityAffine.__init__','sdgm/semantic_teacher.py:teacher_preprocess'],
        'Per-input L2/GN/LN moments are transient, not a fitted dataset cache. Affine parameters inherit learned origin. ImageNet mean/std are external fixed preprocessing, not claimed globally data-free.')
    none = {m:'no_data_forward; historical holder/mode/serialization only' for m in all_run}
    dep('context', '旧ContextDescriptorHead', 'inactive_runtime_checkpoint_state', none, none,
        'old contexthead checkpoint', ['sdgm/matching_foundation.py:generate_candidates'],
        'Only candidateB branch calls context; currentA/R does not. It may become a TRAINING-ONLY dependency if preserving locator historicalA/B training recipe.')
    dep('old_locator', '旧128→256定位器持有器', 'inactive_runtime_checkpoint_state', none, none,
        'wrapper.refiner/old locator projections and copied legacy state', ['sdgm/module_method_adapter.py:ModuleMethodAdapter._forward_tensors'],
        'Current module adapter uses separately supplied mature_locator. Not a source blocker for a minimal active initialization; never load old weights merely to satisfy historical loader checks.')
    dep('prototype', '历史语义原型库/SARPrototypeHead/教师cache', 'inactive_not_consumed', none, none,
        'not read by SemanticProvider current path', ['sdgm/four_branch_semantics.py:FrozenDinoTeacher.forward','sdgm/semantic_teacher.py:load_teacher'],
        'Loader metadata may hash prototype_math source; it does not fit or consume a prototype bank. Do not request oldprototype retraining or inherit it into new base.')
    dep('QR', '结构context的seededQR投影', 'inactive_runtime_deterministic_state', none, none,
        'seed2026112709 and32x128 orthogonal matrix if instantiated', ['sdgm/context_descriptor_data.py:group_maps','sdgm/matching_foundation.py:generate_candidates'],
        'A/R ignores projection. R1 locator-training-only context uses it; deterministic initialization is not dataset calibration.')
    dep('geometry_constants', '网格/offset/fixed_preferences/B2源三角形/局部RNG规则', 'deterministic_no_dataset_fit', all_run, all_run,
        'code/config constants and per-input geometric computation', ['sdgm/cardinality_ablation.py:CardinalityAffine.__init__','sdgm/local_refinement.py:LocalEvidenceRefiner'],
        'No separate learned initialization; preserve existing values. Source-only triangle construction depends on input coordinates but is not persistent fitting. This does not certify absence of historical method-design feedback.')
    write('active_dependencies.json', dict(preparation_base=BASE, scope='current8fe0c23 branches, source-inspected not dynamically executed', components=deps,
        obsolete_final_backend='native robust_affine is not executed by common correspondence track; internal choose_after_refinement local fits are active'))
    with (OUT/'active_dependencies.csv').open('w') as f:
        fields=['id','component','classification','module_training_by_method','inference_by_method','persistent_state','note']
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
        for d in deps:w.writerow({k:json.dumps(d[k],ensure_ascii=False) if isinstance(d[k],dict) else d[k] for k in fields})

    legacy = dict(status='already_rejected_do_not_reaudit', evidence=str(PREVIOUS/'initialization_exposure_audit.json'),
        handling='No rescanning old images, no recomputation of old overlap counts, no legacy-weight deserialization or hash rerun')
    sources=[]
    def source(key, available, preferred, training, inherited, admission, missing):
        sources.append(dict(component=key, currently_available_source=available, proposed_source_not_selected=preferred,
            training_history_or_proposal=training, inherited_origins=inherited, strict_admission_evidence_needed=admission,
            outstanding_information=missing, current_strict_admission=False, legacy_verdict_reference=legacy if key not in ['teacher','B1','B2','B3','deterministic'] else None))
    source('encoder','Native architecture initializer available; no admitted trained checkpoint identified',
        'Fresh same-architecture encoder, trained on module_train in separateS stage; or fully evidenced compatible external/module_traincheckpoint',
        'Random all conv/GN affine; module_train20 epochs proposed, fixed endpoint',[],
        'source revision+fresh init identity+train-only every-presentation manifest+no external inherited weights+fixed checkpoint rule',
        ['No new initialization created this round','Budget/optimizer/stage recipe not locked','Train-only usability not measured'])
    source('candidate_R','Native router initializer available; no admitted trained router/state',
        'Fresh router on frozen clean encoder plus newly calibrated alpha_max; separateR stage',
        'module_train4 epochs proposed', ['clean_encoder','clean_structural_RMS'],
        'per-component weights/schema+training stream/calibration manifest+same encoder hash at fit and deployment',
        ['Clean encoder unavailable','Calibration result does not yet exist'])
    source('semantic_adapter','Native adapter initializer available; prior trained adapter rejected',
        'Fresh nativeSAR adapter trained jointly with B0commonK4H1 on module_train only',
        'separateG4-epoch base stage, then own module2epochs if later authorized',['clean_encoder','qualified_DINO_teacher'],
        'fresh initializer/no old moments+teacher admission+train-only distillation/selection lineage',
        ['Teacher strict provenance unresolved','G stage not implemented or authorized'])
    source('K4H1_common','Native CardinalityAffine initializer available; no admitted trained common endpoint',
        'Fresh B0/H1 base generator; one separately trained endpoint cloned into allfour methods',
        'separateG4 epochs proposed, existing five losses and8/12px labels unchanged',['clean_encoder','clean_router','clean_SARadapter','qualified_DINO_teacher'],
        'one exact common model digest+all inherited sources qualified+fixed train-only endpoint; no val selection',
        ['No clean shared endpoint','Cannot transplant old relation/scoring heads or distill old contaminated generator'])
    for tag in ['B1','B2','B3']:
        source(tag,'Existing data-free constructor and zero-final-layer initialization scheme available',
            'fresh correction only AFTER one qualified shared base is frozen; existingseed2026120401 in independentfork_rng',
            'no common-base pretraining; learn only in separately approvedmodule2epochs',['same cleancommonK4H1','same cleanfront/teacher; plus locator forB3'],
            'source/config digest+isolatedRNG+zero-final state metadata+clean upstream manifest',
            ['No instantiated initialization this round','New head alone never removes upstream exposure'])
    source('locator','Native LocalEvidenceRefiner architecture/initializer available; historicaltrainedhead rejected',
        'Same architecture, retrained once on module_train; R1 preservesA/B training recipe, R2A/R alternative unselected',
        'separateL4epochs proposed; one shared endpoint, frozen for allfourmodule runs',
        ['clean_encoder','R1:cleantraining-onlycontext; R2:cleanrouter'],
        'complete training candidate/sourcequery schedule+loss/quality-head metadata+fixedendpoint+matching encoder hash',
        ['R1 vs R2 candidate-pool decision pending','Random frozen locator is not a usable trained base','GTcapture/quality/residual usability unmeasured'])
    source('calibration_and_normalization','Code formula/constants available; historical empiricalrouterstd rejected',
        'Fit onlystructuralRMS on module_train once after encoderfreeze; GN/LN learnables come with cleanparent weights',
        'one1500pair statistics pass, nooptimizer; no prototypefit orBNrefit added',['clean_encoder'],
        'per-presentation IDs/tokens/support+RMS accumulator+encoderhash+fitmanifest+alpha_maxbufferhash',
        ['No cleanRMS fitted','Externalteacherlearnednormalization provenance remains unknown'])
    teacher = read('configs/cardinality_4x1_generator.json')['semantics']['teacher']
    source('teacher', dict(registered_public_artifact=teacher, weights_loaded_this_round=False, status='exists_by_previous_audit_identity_but_not_strict_admitted'),
        'Keep samepublicteacher pending provenance proof or explicit separately reviewedprotocol policy; no automatic exception',
        'Externalpretraining; sample-level training/curation/selection overlapunknown',[],
        'evidence that module_val/module_test were excluded from pretraining and inheritedselection; alternatively explicit approvedprotocolrevision with changedclaim',
        ['Public release/hash does not prove no overlap','Not deleted, replaced, or accepted thisround','Allcompletebase options remain conditional on resolution'])
    source('deterministic','Nativegrid/offset/preferences and seedrules available without learnedweights',
        'Recreate exactly from pinned code/config; no datasetfit', 'none',[],
        'code/config/version/seed and future state equality; externalImageNetconstants stay separately underteacherpreprocess provenance',
        ['No fullbase instantiated; byte/numerical equivalence of a minimalcontainer needs future review'])
    write('initialization_source_plan.json',dict(preparation_base=BASE, actual_active_dependencies_only=True, sources=sources,
        nonactive_state_policy='Do not train/admit/load oldcontext, old128to256 or oldprototype just because historicalcheckpoint stored them. IfR1 trainscontext, recordit as base-training-only ancestor of locator.',
        teacher_policy=dict(accepted=False, removed=False, loss_changed=False, automatic_random_teacher=False),
        feasibility=dict(current_strict_initialization=False, architecture_preserving_rebuild='conditional feasible; not yet usable or authorized',
            source_only_random_frozen_front='not accepted as automatically usable', new_compatible_external_checkpoint='not yet identified',
            seen_base_fallback=False)))

    frozen = str(PREVIOUS/'frozen')
    shared_optimizer=dict(type='AdamW',betas=[.9,.999],eps=1e-8,weight_decay=.0001,
        foreach=False,fused=False,gradient_clip_global_L2=1.,scheduler='constant',warmup=0,AMP=False,TF32=False,
        precision='FP32; nativeaffinesolverfloat64',microbatch=2,gradient_accumulation=2,effective_batch=4,
        accumulation='native loss mean per microbatch weighted1/2, no-supervision microbatch0; entirely unsupervisedwindow skips; no compensationpresentations',
        lr_scaling='none; these are review proposals, not accepted optimalvalues')
    def stage(key,epochs,offset,trainable,ancestors,loss,lr,freeze):
        return dict(id=key,enabled=False,epochs=epochs,first_parent_epoch=offset,last_parent_epoch=offset+epochs-1,
            training_pair_presentations=epochs*1500,conditional_updates_if_all_windows_supervised=epochs*375,
            hard_actual_update_target=None,trainable=trainable,frozen_ancestors=ancestors,loss=loss,
            optimizer_proposal=dict(shared_optimizer,learning_rate=lr),initialization='freshnativeparameters in isolatedcomponentRNG, not oldcheckpoint/moments',
            checkpoint_rule='fixedfinalepochonly; periodicrecovery and epochstates are not competing endpoints; no besttrainloss or val selection',freeze_at=freeze)
    encoder=stage('S_encoder',20,0,['structure.optical_adapter','structure.sar_adapter','structure.encoder'],[],
        'sdgm.coarse.neighborhood_mass_loss; originalpositive8px; original source144,target1024,temperature0.1',.0003,'endS; freezeallfourmodulemethods')
    encoder['gradient_entry']='StructuralRetriever.forward withgrad; never frozen_pyramid@no_grad for encodertraining'
    encoder['supervision_eligibility']='geometry.supervised.any(); zero-valued supervised loss still eligible'
    context=stage('C_context_training_only',4,20,['ContextDescriptorHead.optical_head','ContextDescriptorHead.sar_head'],['S_encoder','deterministicQR'],
        'structure_context group_maps+full_grid_pair_mass_loss temperature0.1 positive8px; no SARPrototypeHead,semanticQ or publicteacher required',.001,'endC; only used togenerate locatortrainingcandidateB, notmoduleinference')
    context['supervision_eligibility']='full_grid_pair_mass_loss detail.valid_pair.any()'
    router_r1=stage('R_router',4,24,['StructuralRegionRouter learnedassignment/phi/compatibility/raw_strength'],['S_encoder','C0_structural_RMS'],
        'retrieval_mass_loss, originaldenseGT8px positive mass, same sourcevalid reduction',.001,'endR; frozenallmodulemethods')
    router_r1['supervision_eligibility']='retrieval_mass_loss detail.skip_update is false'
    locator_r1=stage('L_shared_locator_AB',4,28,['LocalEvidenceRefiner.optical','LocalEvidenceRefiner.sar','LocalEvidenceRefiner.residual','LocalEvidenceRefiner.quality'],['S_encoder','C_context_training_only'],
        'shared_refinement_loss(A)+shared_refinement_loss(B), each1/2; originalcapture12px,heatmapsigma2/.75,coordinateweight.25,qualityweight.5 andcorrect_local3px',.001,'endL; freezeALLmodulemethods includingB3')
    locator_r1['queries']=dict(source_queries_per_pair=24,source_query_policy='torch.randperm144 withseparatequeryRNG, noGTselection',native_candidates_per_source_per_pool=4,
        candidate_pools=['A','B_structure_context'],equal_pool_weight=True,candidate_query_slots_per_pair_max=192,
        no_GT_injected_centers=True,query_rng_namespace='base_locator_queries/20261204',query_schedule_saved=True)
    locator_r1['gradient_entry']='frozenencoderpyramid, then LocalEvidenceRefiner.project+forward+shared_refinement_loss WITH headgrad; never review_candidates@no_grad or frozenmodulewrapper forLtraining'
    locator_r1['supervision_eligibility']='any pool has positive stage4/stage2/capture count OR positive+negative quality eligible count; zero loss is not no-supervision'
    locator_r1['usability_evidence_required']='record positive capture/stage reachability and quality-positive/negative coverage separately; negative-only quality updates do not prove a working locator'
    generator_r1=stage('G_common_K4H1_and_SARadapter',4,32,['CardinalityAffine completeH1generator','SemanticProvider.sar_adapter'],['S_encoder','R_router','qualified_publicDINO'],
        'unchangedcardinality_loss fiveexistingterms/allweights1; same8/12pxlabels and17x17TRAININGlosscontrols; no additionalstructure/router/locatorloss',.001,'endGcloneonecommonendpoint; gen/SARadapter become trainableagain onlyinapprovedmodulebudget')
    generator_r1['base_method']='B0CardinalityAffine; noB1/B2/B3correction or B3preselectionlocator inbaseG stage'
    generator_r1['supervision_eligibility']='unchanged sdgm.four_branch_smoke_audit.has_supervision(detail,loss_config); empty candidate pool need not remove GT-location distillation'
    calibration=dict(id='C0_structural_RMS',after='S_encoder',before='R_router',image_pair_presentations=1500,optimizer_updates=0,
        data_role='module_train_only',stream='full8044parentpermutationepoch0_thenfiltertrain; exacttokenretained; onepass, recordedseparatelyfromtraining',
        input='native grayunit255then2*x-1, exactparentonlineaffine andsupport',
        statistic='For each supervised sourcequery, use validtargetslots tocompute populationwithinqueryvariance ofstructuralscores; s=sqrt(sum_queryvariance/numkeptqueries)',
        formula_reference='sdgm.semantic_evaluation.calibrate_lambda structural s branch only; no teacher/prototype/head/bias/lambda fit',
        output='reference_structural_std=s; alpha_max=0.1*s, max_residual_std_ratio=.1 andinitial_strength_fraction=.1 unchanged',
        zero_or_nonfinite='stopunusable; no arbitrary1.0 fallback, no candidatebudget or thresholdchange')
    r1=[encoder,context,router_r1,locator_r1,generator_r1]
    router_r2=json.loads(json.dumps(router_r1));router_r2.update(first_parent_epoch=20,last_parent_epoch=23)
    locator_r2=json.loads(json.dumps(locator_r1));locator_r2.update(id='L_shared_locator_AR',first_parent_epoch=24,last_parent_epoch=27,
        frozen_ancestors=['S_encoder','R_router'],loss=locator_r1['loss'].replace('(B)','(R)'),
        method_impact='Same locatorarchitecture/loss, but trainingpoolB_context→R_router; a deliberate sharedbase trainingrecipe change awaitingdecision')
    locator_r2['queries']['candidate_pools']=['A','R_learned_region']
    generator_r2=json.loads(json.dumps(generator_r1));generator_r2.update(first_parent_epoch=28,last_parent_epoch=31)
    r2=[encoder,router_r2,locator_r2,generator_r2]
    def summarize(stages):
        return dict(training_epochs=sum(s['epochs'] for s in stages),training_presentations=sum(s['training_pair_presentations'] for s in stages),
            conditional_training_updates=sum(s['conditional_updates_if_all_windows_supervised'] for s in stages),
            calibration_presentations=1500,calibration_updates=0,additional_monitor_or_smoke_image_presentations=0,
            maximum_training_presentations=sum(s['training_pair_presentations'] for s in stages),hard_update_target=None)
    proposal=dict(schema='shared_active_base_rebuild_proposal.v1',preparation_base=BASE,status='proposal_not_locked_not_authorized',selected_variant=None,
        configuration_locked=False,strict_initialization_admitted=False,training_authorized=False,
        execution_permissions={**cfg['permissions'],'shared_base_training':False,'shared_base_statistics':False,'train_only_diagnostics':False},
        strict_admission_blockers=['No qualifiedactiveprojectweights','PublicDINOunknownexposure','Baserecipe/optimizer/budgetnotlocked','No minimalcleanconstruction/trainerimplementedoraudited'],
        frozen_data=dict(module_train_records=1500,module_train_parent_groups=372,frozen_package=frozen,
            module_train_sha256=previous_binding['carried_files']['subsets/module_train.jsonl'],
            parent_plan_sha256=previous_binding['registered_four_SHA256']['references/plan.json'],
            module_val_test='noimage/noevaluation/nobasecheckpointselection',unused6052='forbidden',official_val_test='forbidden'),
        teacher_resolution_required_before_any_automatic_stage=True,
        initialization=dict(project_components='Freshnativearchitecturealllearnedweights; independentcomponentseed=int(SHA256(base_active_v1/20261204/component)[:8],little)%2**63',
            old_project_weights=False,old_optimizer_states=False,distillation_from_old_project_base=False,
            DINO='samepinnedpublicweightsunchangedIFstrictprovenance/policydecisionapproved; currentlyNOTadmitted',
            deterministic='samegeometry/NMS/preferences/offsets/QRcodevalues; alpha_maxmustbecleanrefitnotlegacybuffer',
            inactive='notloadedinminimalbase; R1freshcontexttraining-only, noold128to256holderorprototypebank'),
        data_stream=dict(base_seed=20261204,parent_size=8044,filter_size=1500,
            permutation='localtorch.randperm8044(seed+global_parent_epoch)thenfilter1500,thenmicrobatch; presentation_token=global_parent_epoch*8044+fullposition',
            online_affine='exactparentdraw_training_affine localSHAseed/order; noevalmatrix regeneration',
            separate_rngs=['initializationeachcomponent','parentpermutation','perpresentationaugmentation','locatorqueryselection'],
            module_phase='remainsv3epoch0,1 / seed20261204; donotshiftmoduleepochsto32/36,donotmixbasecountswithmodulecounts'),
        calibration=calibration,
        variants=dict(R1_preserve_locator_AB=dict(stages=r1,budget=summarize(r1),
            recommendation='conservativeproposalifpreservinghistoricalA/Blocatortrainingdistributionisrequired; extrafreshcontextisatraining-onlyancestor',
            method_changes='No change to fourmodulemechanisms/locatorarchitecture/locatorloss; newcleanbase trainingdata, fixedbudget andparentaugmentationareexplicitexperimentalrecipe',
            training_scaffold='newtrain-onlystructure_context pathmustavoidoldruntimewhichloadsSARPrototypeHead/teachercache unnecessarily'),
            R2_active_only_locator_AR=dict(stages=r2,budget=summarize(r2),
            recommendation='alternativeonly; notautoselected',
            method_changes='LocatortrainingcandidatepoolA/B→A/R; samearchitectureandloss butcouldchangeB3reviewvsB0postselectioncomparisons; separatedecisionandversionrequired')),
        shared_base_checkpoint=dict(selection='solefixedstageendpoints, no module_val, noearliertrainbestloss selection',
            recovery='savefullmodel/optimizer/scheduler/allRNG/parentcursor/presentationandaccumulation/actualupdates/gradients/frozenancestry; resumeonlyremainingpresentations; noprobereplayupdates',
            engineering_requirements='finiteallstates/loss/grads,scopeclean,frozenancestorsunchanged, intendedheadsgetactualupdates,locatorsupervisionnonempty; nobudgetextensionsonfailure',
            usefulness='Randomfrozenfront/locatornotdeclaredusable; trainedendpointalsohasnoaccuracyguarantee. No val-basedbasequalityselectionundercurrentterms.',
            payload='activeencoder/router/calibration/locator/G/SARadapter/teacheridentity/deterministicstate; R1contextrecordedastrainingancestorbutnotrequiredatinference'),
        module_handoff=dict(sharedbase_trained_once=True,four_independent_clones=True,base_optimizer_not_inherited=True,
            module_trainable=['generator','SARsemanticadapter','method-specificcorrection'],module_frozen=['encoder','router','locator','publicteacher','calibration'],
            B1_B2_B3_init='existingisolatedseed2026120401zero-finallayer; noheadpretraininginbase',
            twoepoch_budget_per_method=3000,conditional_updates_per_method=750,total_four_method_presentations=12000,
            no_update_topup=True,base_budget_excluded_from_module_twoepochs=True),
        optimizer_status='allnumericvaluesareexplicitproposals,notlocked,noconstructororcalls',runner_implemented=False,
        no_method_or_loss_change_this_round=True,no_protocol_revision_adopted=True,no_seen_base_fallback=True)
    assert proposal['variants']['R1_preserve_locator_AB']['budget']['training_presentations']==54000
    assert proposal['variants']['R1_preserve_locator_AB']['budget']['conditional_training_updates']==13500
    assert proposal['variants']['R2_active_only_locator_AR']['budget']['training_presentations']==48000
    assert proposal['variants']['R2_active_only_locator_AR']['budget']['conditional_training_updates']==12000
    write('shared_base_rebuild_proposal.json',proposal)
    write('review_metadata_checks.json',dict(preparation_base=BASE,status='source_and_metadata_review_only',
        code_execution_kind='stdlibAST/source/hash/JSON/CSV andbudgetarithmetic; noexperiment',
        sources_match_base=True,prior_real_permissions_all_closed=True,new_real_permissions_all_closed=True,
        dependency_categories_present=sorted({d['classification'] for d in deps}),components=len(deps),source_plans=len(sources),
        budget_arithmetic_checked=True,legacy_overlap_audit_repeated=False,images_opened=0,weights_loaded_or_rehashed=0,
        optimizer_constructions=0,forwards=0,backwards=0,updates=0,validation=0,test=0,timing=0,smoke=0,
        model_libraries_imported=any(k in sys.modules for k in ['torch','cv2']),
        prohibited_access_attempts=attempted,synthetic_tests_run_this_round=0,
        prior75synthetic_tests='prior8fe0c23evidenceonly; notrepeatedorclaimedasnewruntimevalidation'))
    assert not attempted and not any(k in sys.modules for k in ['torch','cv2'])
    print(json.dumps(dict(preparation_base=BASE,active_dependency_records=len(deps),source_plans=len(sources),
        R1=proposal['variants']['R1_preserve_locator_AB']['budget'],R2=proposal['variants']['R2_active_only_locator_AR']['budget'],
        all_permissions_closed=True,real_experiments=0),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
