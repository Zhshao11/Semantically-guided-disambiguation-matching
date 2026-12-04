"""Resolve a standalone module configuration from pinned full-method rules."""
from pathlib import Path
import copy
import hashlib
import json
import importlib.util

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('builder',ROOT/'tools/build_module_subsets.py')
builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
parent,active,resource,freeze=builder.build(ROOT)
c=copy.deepcopy(parent)
c.update(schema='optical_sar_registration_module_experiment.v3',
 configuration_id='OSdataset256_train1500_val176_test316_v3',date='2026-12-04',
 purpose='模块开发的低成本受控验证；module_train/val/test全部取自官方train，官方val/test均不用于模块实验；不是完整方法成绩。',
 status='draft_materialized_metadata_not_executed',training_authorized=False,
 development_evaluation_authorized=False,module_test_authorized=False,
 evaluation_protocol_file='OSdataset_256模块评价协议_v3.md')
c['parent_protocol']=dict(experiment_file='references/OSdataset_256实验配置_v1.json',
 experiment_sha256=builder.sha(ROOT/'references/OSdataset_256实验配置_v1.json'),
 evaluation_file='references/光学SAR配准评价协议_v1.1.md',evaluation_sha256=builder.sha(ROOT/'references/光学SAR配准评价协议_v1.1.md'),
 precedence='完整方法按父配置/通用协议；本文件只为模块划定数据、预算和指标子集；不能回写或取代完整方法协议。',
 portable_package='携带本目录全部references/subsets和freeze记录；相同ID和保存矩阵，不以种子重新生成评价实例。')
c['portable_paths']['reference_directory_variable']='FULL_REFERENCE_DIR'
c['portable_paths']['module_reference_directory_variable']='MODULE_REFERENCE_DIR'
c['portable_paths']['module_reference_directory']='subsets'
c['official_split_access_policy']=dict(
 full_train='仅为模块抽样来源，官方8044条记录的原始身份、重复与父组保留；模块角色在独立sidecar登记。',
 full_val='模块不使用；留给完整方法开发/选模。',
 full_test='1696对全部封存；只在完整方法预算完成、官方val选模和部署形态冻结后一次性最终评价。',
 module_test='来自官方train的内部留出，只评冻结的模块方案；不是官方test成绩。',
 any_image_read_this_delivery=False,metadata_access_note='本次只读取冻结计划/分组/配置并生成新清单与矩阵，没有解码任何影像或运行实验。')
c['module_subsets']=dict(active=active,parent_source_split='train',seed=builder.SEED,
 parent_ratio={'train':8044,'val':952,'test':1696},all8044_train_records_used=False,training_target_pairs=1500,total_selected_pairs=1992,unused_original_train_pairs=6052,
 rounding='训练1500对；验证1500*952/8044约177.524，测试1500*1696/8044约316.261；按最近4条取整为176/316，再整父组分配；不拆父组。',
 selection_rule=freeze['selection'],whole_parent_groups=True,retain_all_raw_records_within_selected_parent=True,
 never_use_legacy_dedup7912_view=True,subset_plan='subsets/subset_plan.json',membership='subsets/membership.json',
 groups='subsets/groups.json',freeze='subsets/freeze.json',evaluation_instances='subsets/evaluation_instances.json',
 official_val_selected=0,official_test_selected=0,
 unused_manifest='subsets/unused_original_train.json',
 reuse_policy='所有模块与基座对照复用同一套冻结划分；禁止按表现换组或调抽样种子。')
c['dataset']['roles']=dict(train='本模块仅从其中再划分1500/176/316三角色，原split字段仍为train。',
 val='仅完整方法开发和选模',test='仅完整方法冻结后的最终评价')
c['frozen_references']['module_evaluation']=dict(file='subsets/evaluation_instances.json',sha256=builder.sha(ROOT/'subsets/evaluation_instances.json'),
 source='原官方train记录无固定验证变换；本模块新建一次冻结合成实例，分布与父协议相同，矩阵与实例属于本模块协议版本。',
 one_instance_per_evaluation_pair=True,seed=2026120402,
 seed_token='2026120402/{pair_id}/{module_role}/OS8044-module-fixed-v2',
 local_seed='int.from_bytes(SHA256(seed_token.encode()).digest()[:8],little)',
 sampling='numpy.random.default_rng(local_seed)，完全沿父配置角度/scale/translation/shear抽取顺序与组合。',
 consume_saved_matrices=True,resample_at_evaluation=False,double_warp_forbidden=True)
c['training_data_stream']['subset_execution']=dict(
 module_train_pairs=active['module_train']['pairs'],original_train_records=8044,
 parent_epoch_permutation='torch.randperm(8044, generator=torch.Generator().manual_seed(20261204+epoch))',
 filter='先给完整8044置乱序列编号，再保留module_train成员；不重新置乱1500条或重排原plan。',
 augmentation_token='epoch*8044+原完整置乱序列position；不得用过滤后的rank替代。',
 batching='过滤之后组成microbatch；position仍指完整父序列；不读被过滤影像。',
 resume='保存epoch、完整父置乱游标、过滤后呈现计数、累积状态、模型/优化器/调度器和各RNG。')
train_count=active['module_train']['pairs']
c['training_comparison'].update(initialization_default='严格模块留出：随机初始化，或可证实没有见过module_val/module_test的外部/模块训练权重。',
 observation_budget_epochs=2,effective_batch_size_reference=4,samples_per_epoch=train_count,
 optimizer_updates_per_epoch_if_effective_batch4=train_count//4,
 total_updates_if_2epochs_effective_batch4=2*train_count//4,
 validation_pairs_per_pass=active['module_val']['pairs'],
 test_policy='仅在2轮预算完成并按module_val的SR@5选择最早并列最优checkpoint、冻结方案后，对316对module_test评价一次；不可用官方test。')
c['training_comparison'].pop('total_updates_if_30epochs_effective_batch4',None)
c['training_comparison']['budget_status']='建议模块v3预算，未执行；非充分收敛声明；正式运行前锁定可训练范围/loss/optimizer/LR/precision。'
c['initialization_exposure_policy']=dict(default_track='strict_module_holdout',
 strict_module_holdout='任何学习权重、教师适配、归一化统计拟合、原型、阈值/校准均不能用module_val/module_test；模块训练只用module_train。',
 pretrained_checkpoint_required_metadata=['weights_sha256','training_pair_or_parent_manifest','teacher_or_distillation_data','calibration_data','selection_data','exposure_intersection_by_role'],
 known_legacy='现有K4/H1终点在旧7912训练记录上学习且看过旧952开发评价；本次train内留出不能使其成为未见数据。',
 allow_legacy_seen_base_as_strict=False,
 alternative_track='seen_base_module_diagnostic：可另外登记复用旧基座，但不得标严格未见模块测试，不与strict主表混排；完整方法最终test仍封存。',
 unknown_provenance='标未知并禁止未见泛化声明；不能把未提供清单当无重叠证明。')
c['module_stage_plan']=dict(
 engineering_zero=dict(enabled=False,records='subsets/smoke_train8.json',pairs=8,split='module_train',optimizer_objects=0,parameter_updates=0,purpose='接口/坐标/数值/梯度入口检查，不能作效果结论。'),
 training=dict(enabled=False,epochs=2,presentations=2*train_count,effective_batch=4,reference_updates=2*train_count//4),
 validation=dict(role='module_val',pairs=active['module_val']['pairs'],every_epochs=1,selection_metric='SR@5px',tie_rule='keep_earlier_checkpoint'),
 testing=dict(role='module_test',pairs=active['module_test']['pairs'],enabled=False,when='完成预定预算且方法/权重/阈值/部署链冻结后一次',post_feedback='若反馈用于后续设计，此子集降为开发审计，披露使用历史，不再声称独立留出。'))
c['metrics']['denominators']={role:a['pairs'] for role,a in active.items() if role!='module_train'}|dict(failures_included=True)
c['metrics']['enabled']=['SR@5px','SR@3px','SR5_CI95','RMSE_median','RMSE_P90','valid_pairs/total_pairs','failure_counts']
c['metrics']['AUC_RMSE_at_10']['enabled']=False
c['metrics']['AUC_RMSE_at_10']['note']='低成本模块主表不必报告；若开启必须完全沿父公式/上限/失败处理，不改原RMSE。'
c['metrics']['SR5_CI95']['group_file']='subsets/groups.json'
c['metrics']['SR5_CI95']['scope']='模块val/test分别44/78个已知父组的条件样本区间，不是官方完整test或跨训练种子/地理泛化。'
c['metrics']['optional_auxiliary_policy']='默认关闭；若启用须先登记对应阶段、严格阈值、宏/微平均、重复/空输出规则；候选2px/训练8-12px标签不等于最终配准SR。'
c['metrics']['optional_auxiliary_enabled']=False
c['metrics']['candidate_label_policy']='模块内部损失阈值由实现审查锁定；原B3标签仍待审查，本协议不自动批准其active坐标8/12px标签。'
r=c['resource_measurement']
r.update(enabled=False,profile_id='module_train_partition_quick8_v3',purpose='低成本工程资源代理，不等同完整方法24对3轮正式测速。',
 inputs='module_val内固定8对（均来自官方train），用subsets/evaluation_instances.json保存矩阵；CPU uint8预载。',
 pair_ids=resource,rounds=1,warmup_per_pair_per_round=1,repeats_per_pair_per_round=3,
 measured_E2E_runs=24,measured_network_runs=24,
 order='按固定8个pair_id顺序；每对预热1次，之后交替E2E和驻留输入network各3次；方法顺序预登记，不挑最好结果。',
 pair_ids_override_reason='用户要求模块所有角色仅用官方train，因此不使用父配置的24个官方val测速输入；这是一条单独命名的工程资源proxy。')
c['implementation_registration_required_before_run'].update(module_trainable_and_frozen_scope=None,
 initialization_exposure_audit=None,loss_coordinate_and_label_protocol=None,
 module_test_freeze_receipt=None,comparison_reference_and_controlled_difference=None)
c['acceptance_checks'] += [
 '所有模块记录原split=train，按父组与单边文件SHA核验三角色互斥；组内全部原记录保留，父plan顺序不改。',
 'module_val/test保存矩阵固定，不重新抽样或二次warp；参考与探针不得进入推理/筛点/拟合。',
 '初值、教师、基座、归一化统计/原型/校准训练来源交集已登记；历史全train基座不可宣称本次train内留出未见。',
 'train流先8044置乱再过滤，继承原presentation token；同一模块比较完全相同日程、初值、更新预算和选模规则。',
 '官方val/test均未被模块训练、验证、测试、测速或选参使用；模块test也不得用于checkpoint选择。']
c['acceptance_checks'][0]='父引用SHA及8044/952/1696数量正确；实际模块数量1500/176/316；原始train内重复仍保留，不切换7912视图。'
c['output_records']['summary']='模块val或module_test的SR5及CI、SR3、RMSE中位/P90(有效/全数)、分阶段失败；AUC/匹配/资源如未启用填not_measured，不能填0。'
c['output_records']['per_pair'] += ['module_role','parent_original_split','module_subset_hash','initialization_exposure_track']
c['full_method_migration_note']='旧7912/952实验的17x17、RMSE<=3和原robust_affine后端不自动符合本16x16、严格<阈值与公共cv2几何链。重评价须新配置/adapter并登记，旧结果保留历史口径。'
# Verify all scientific definitions that this module version does NOT alter.
for key in ['coordinates','image_generation','common_geometry','evaluation_points','comparison']:
 assert c[key]==parent[key],key
for key in ['primary','secondary','threshold_boundary','RMSE_summary','failure_error_storage']:
 assert c['metrics'][key]==parent['metrics'][key],key
assert c['metrics']['primary']=='SR@5px' and c['metrics']['threshold_boundary']=='strict_less_than'
assert c['module_subsets']['official_test_selected']==0
builder.write(ROOT/'OSdataset_256模块验证配置_v3.json',c)
print('written standalone module configuration; no training, validation, test or resource measurement run')
