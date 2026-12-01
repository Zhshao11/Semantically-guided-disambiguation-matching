# 回放完整性与纯结构三路径：工程审查交付

审查起点：`1a5074bf71c86c13575516399f38a069885ae2da`。开始时本地与zzvr的HEAD均为此提交，工作区干净；未发现需保留的后续用户修改。起点观察及旧文件内容摘要见 `artifacts/deferred_integrity_review_20261201/workspace_receipt.json`。本交付只修复身份校验、输出语义和测试/资源材料，**无优化器创建、无参数更新、无训练、无完整验证集评价、无OS最终测试或UBCv2**。完成后停止等待审查。

旧文档 `docs/deferred_refinement_review.md` 是起点交付记录，保持原样；其中v1回放接口、旧资源数字及全量pytest命令不适用于本轮。本轮应使用本文及禁止创建优化器的专项测试入口。配置文件未改，其reference_commit保留上一轮设计基线；本轮审查起点以本文和workspace_receipt为准。

## 1. 已有／缺失／需修复清单

下表“起点状态”来自源码核实，不把已有正确流程重新实现。测试文件缩写：P=`tests/test_deferred_pipeline.py`，G=`tests/test_deferred_geometry.py`，L=`tests/test_deferred_refinement.py`，R=`tests/test_deferred_replay.py`。函数名是可搜索定位入口。

| 需求 | 实现位置 | 现有/本轮测试位置 | 起点状态 | 本轮处理与交付状态 |
|---|---|---|---|---|
| 三条新路径共用纯结构A池 | deferred_pipeline.prepare_matching/run_prepared | P:test_one_encoding_for_new_paths_no_gt_inference_and_no_optimizer | 已完成 | 保留；一次prepare可供三条路径复用，独立计时各自完整prepare |
| 单候选来自同池，不采样多假设 | deferred_geometry.highest_structure；run_prepared单候选分支 | P:test_single_and_early_select_before128_late_only_selects_after256；G:test_selector_exact_ties_use_local_then_structure_then_stable_id | 已完成 | 保留分数降序、稳定ID升序规则；H槽仅全无效占位，无多假设生成 |
| 早/晚消费同一初始假设池 | deferred_geometry.uniform_hypothesis_pool(replay=pool) | P:test_single_and_early_select_before128_late_only_selects_after256；G:test_uniform_pool_budget_private_seed_unique_votes_and_replay_exact | 已完成 | 保留传入pool；不改采样/排序/去重规则 |
| 128和256真实重新查询 | deferred_refinement.exposed_pyramid/refine_stage | L:test_actual_adapter256_and_encoder128_exposed_without_changing_old_pyramid；test_two_levels_use_real_new_evidence_accumulate_pixel_deltas_and_fixed_source | 已完成 | 保留真128/256，不增加插值图或占位增量 |
| 晚选保留到256后 | run_prepared、update_support | P:test_absent_coarse_support_never_silently_removes_late_branch；test_late_refinement_count_independent_of_number_of_supported_hypotheses | 已完成 | 支持变化不删粗解释，每候选每级只定位一次 |
| 受控细证据可改变竞争 | run_prepared | P:test_controlled_locator_preserves_explanations_until256_and_can_change_competition | 缺失 | 新增受控替身流程测试；不是实图有效性证据 |
| 候选槽重排后稳定身份 | deferred_contracts；deferred_geometry选择器 | P:test_candidate_reordering_identity_final_geometry_and_chunking；G:test_candidate_permutation_preserves_physical_uniform_draws_and_hypotheses | 已完成 | 保留，继续覆盖chunk和几何结果 |
| 重复候选不能增加源票数 | update_support/support_tuple | G:test_duplicate_candidates_do_not_increase_unique_votes_and_rank_formula | 已完成 | 保留每源最多一票 |
| 单候选独立与批内定位一致 | SharedTwoScaleLocator.refine_stage | L:test_chunking_and_single_candidate_vs_bank_same_evidence | 已完成 | 保留，连续坐标/图外/孔洞继续验证 |
| 回放统一覆盖数组和旁置JSON | deferred_identity；deferred_replay.save_replay/load_replay | R:test_v2_roundtrip_exact_arrays_and_metadata_key_order；test_array_mutation_cannot_be_hidden_by_updating_archive_hash；test_metadata_only_tampering_fails_unified_integrity | 需修复 | v2摘要同时绑定数组manifest、上下文、辅助JSON及压缩文件摘要 |
| 当前运行独立生成预期上下文 | deferred_identity.build_runtime_context；run_images；replay_path | R:test_runtime_entry_checks_current_inputs_config_weights_without_fallback；test_internally_self_consistent_archive_still_requires_current_context | 需修复 | 两个正式入口由当前输入/实际模块/配置构造；不从归档复制预期值 |
| 实际编码器/旧定位/新定位/256权重身份 | deferred_identity.actual_weights | R:test_new_untrained_projection_actual_initializations_have_distinct_identities；test_wrong_runtime_weights_rejected_by_explicit_replay_path | 需修复 | 实际state_dict内容SHA256，不以路径或UNTRAINED文字代替 |
| 配置绑定含链接数值配置 | deferred_identity.effective_config | R:test_internally_self_consistent_archive_still_requires_current_context；test_runtime_entry_checks_current_inputs_config_weights_without_fallback | 需修复 | 读取实际hypotheses与geometry数值；明确排除项 |
| 旧格式、缺字段、非有限几何 | deferred_replay；FeatureGeometry.__post_init__ | R:test_old_format_missing_fields_and_nonfinite_geometry_explicit_errors；test_metadata_float_policy_no_rounding_and_invalid_valid_distinction | 需修复 | 字段级失败；v1不自动迁移；直接几何构造也拒绝NaN/Inf |
| 无效槽/非连续ID原样回放、不采样/排序/去重 | deferred_replay；uniform_hypothesis_pool固定分支 | R:test_invalid_slots_noncontiguous_ids_and_pool_order_preserved_no_resampling | 已完成 | 新增逐数组一致与禁止采样/提案排序/去重的替身断言 |
| 拟合资格不等于鲁棒内点 | run_prepared、save_trace | P:test_output_distinguishes_fit_eligibility_and_robust_inliers；test_winner_backend_inliers_not_last_branch_and_failed_selection_diagnostics | 需修复 | 新增fit_eligible、后端内点映射/可用性；selected_valid明确为资格别名 |
| 候选有效数、置信度筛除、失败阶段 | run_prepared分支记录/全局counts | 同上；P:test_no_hypothesis_and_all_wrong_correspondences_fail_explicitly | 缺失 | 分阶段数量、逐假设资格/内点/失败及全局阶段；保留0.5门槛 |
| 固定K/H及B/N资源边界 | CandidateBank.validate；run_prepared；uniform_hypothesis_pool | P:test_resource_limits_fail_without_truncation；G:test_batch_and_source_bounds_explicitly_reject_overflow | 需修复 | 池入口也拒绝K/H/提案超限，不截断 |
| 全无效、支持不足、退化、拟合失败不伪成功 | CandidateBank/定位器/原后端 | G:test_collinear_duplicate_and_near_singular_proposals_consume_budget；P:test_zero_valid_slots_not_sampled_scored_or_fitted_and_invalid_padding_stays_empty；test_zero_source_queries_explicit_failure_not_identity_success | 已完成 | 保留，并补失败分支的已选身份/资格诊断 |
| 真实旧系统数学不变 | legacy_reference→matching_foundation.run_matching(A) | P:test_old_legacy_reference_exact_real_modules_irregular_masks；test_legacy_regression_with_valid_identity_estimate | 已完成 | 旧源文件/配置哈希与审查起点完全一致，未重命名为单候选 |
| 无GT进入推理 | run_images/run_prepared/定位器 | P:test_modified_diagnostic_gt_cannot_change_inference_or_saved_states；test_one_encoding_for_new_paths_no_gt_inference_and_no_optimizer | 已完成 | 保留；GT只可进入独立离线diagnose_result |
| 冻结、零更新、独立完整资源记录 | scripts/test_deferred_review.py；scripts/audit_deferred_refinement.py | 专项71项及cpu_final/cuda_final/audit.json | 需修复 | 禁止Optimizer构造；实际参数/统计摘要不变；3次预热/3次测量、同步与独立buffer范围明确 |
| 任意K/H/B/N、完整非256输入、仿射条件定位 | 明确入口错误 | 对应边界/NotImplemented测试 | 当前不支持 | 不扩展；不是用占位结果掩盖 |
| 已训练256匹配投影 | projection256 | L:test_new_projection_is_explicitly_untrained_and_existing_copies_are_frozen | 当前不支持 | 真实投影存在、1088参数未训练；本轮不训练，不认证其定位适用性 |

## 2. v2回放格式与完整性规则

格式：`deferred_shared_replay_v2`，无pickle的同名 `.npz` 与 `.json`。只修改旁置JSON也会失败，不能只更新压缩包摘要掩盖数组变化。

1. 每个算法数组记录名称、shape、NumPy `dtype.str`（含字节序）及C顺序原始字节SHA256；`content_sha256`对整个数组manifest的规范JSON计算SHA256。
2. `archive_sha256`覆盖压缩文件字节；`integrity_sha256`覆盖**除自身以外的全部元数据**，包括schema、context、array_manifest、content_sha256、archive_sha256、辅助诊断及完整性说明。
3. JSON规范化为UTF-8、键排序、紧凑分隔符、不转义中文。有限浮点采用Python round-trip表示、不取整/舍入；`-0.0`与`0.0`不同。拒绝NaN/Inf元数据和几何。无运行时`hash()`。
4. 数组摘要保留dtype/shape及原始IEEE字节，包括**无效槽**NaN/Inf；有效坐标、有效结构分数、支持内特征、编码器原图输入必须有限。mask外padding可原样存取，不能据此变为有效槽。拒绝object数组。
5. 这是损坏与误配检测，**不是带密钥/签名的恶意篡改认证**。测试故意重算内部摘要后，仍须通过独立当前上下文匹配。

`context`绑定：样本ID、两侧原图/源目标mask的实际内容摘要、尺寸；source→target、原像素、零起始像素中心、双线性/align_corners=False/zero-padding；128/256两侧真实feature_hw/stride/offset；当前源点内容身份；有效配置；实际参数身份；编码器尺寸/温度；采样seed及context。source稳定身份为 `(sample_id, source_row_id)`，归档有`bank_source_id`并验证固定行顺序；候选身份为每源稳定candidate_id，假设身份为提案ID，槽位/顺序单独保留，不强制ID连续。

配置身份包含当前pipeline算法字段、实际链接的假设数值配置及最终geometry配置、固定A候选规则。排除字段列于`deferred_identity.EXCLUDED_CONFIG_FIELDS`：`pool_replay_path`、`pipeline_mode`、`paths`、`stage`、`reference_commit`、`weights_and_freeze_manifest`、`hypothesis_numerics_from`、`final_estimator_config`、`output`、`output_dir`、`report_path`。排除模式是为了同一池运行不同路径；链接文件名由实际数值替代，权重说明路径由实际state_dict摘要替代。其它字段保守纳入，输出字段的排除清单也写入归档。

权重身份为现有确定性`state_digest`：排序state_dict键，并纳入tensor dtype、shape、原始参数/buffer内容。编码器、真实旧定位器、新共享定位器、两侧新256投影分别摘要。因此新256虽未训练，不同实际随机初始化仍有不同身份。`build_runtime_context`还核对传入定位配置与真实locator.config，不仅核对归档配置文字。

正式入口：

- `run_images(..., optical, sar, source_support, target_support, sample_ids, config, ...)`设置`config['pool_replay_path']`。入口以这些**当前输入**、当前三个模型及链接配置构造上下文，调用`load_verified_replay`，跳过重新编码。
- `replay_path(..., current_images=..., sample_ids=...)`同样在函数内部构造预期上下文。调用者不能只把归档的context作为expected_context传回。
- `load_verified_replay(path, expected_context, device)`是低层验证器；外部直接使用时，expected_context应由`build_runtime_context`从独立当前输入生成。
- `load_replay`仅作完整性检查/显式低层检查；`save_replay`不提供runtime_context时，标为`inspection_only_not_formal_comparison`，不能成为正式配对入口输入。

不支持的版本、缺字段、实际参数/图像/坐标/配置不匹配均抛`ReplayContractError`（ValueError子类）并包含字段路径，不重建池、不回退。v1文件明确判为旧格式，本实现连低层load也拒绝；如需查看历史文件，应使用固定旧版工具，不将它转成已满足新契约的材料。

加载只验证，不修复：不重新采样、不重排pool或候选、不去重、不压缩槽。固定有效仿射只作数值退化核验；早选仍需按既定规则决定使用哪个解释，这不改变归档池的槽位/顺序。

## 3. 三条新路径与独立旧参考

```text
prepare_matching → exposed_pyramid（每对各模态一遍编码）
  → 原A spatial_candidates（4槽，原结构logit，NMS24px）
  → CandidateBank + 真实128/256投影特征

single_candidate
  同池最高分有效候选 → 128 → 围绕更新坐标256 → 一次robust_affine
  无多假设生成；为统一trace只分配全无效H槽。

multi_early
  非学习uniform_hypothesis_pool（256尝试、H≤4）
  → 粗支持/覆盖/中位残差/稳定ID决定唯一解释
  → 每源该解释下选一个候选（128前）→ 128 → 256 → 一次robust_affine

multi_late_shared
  完全相同A池和初始pool
  → 所有有效候选共享128 → 更新[N,K,H]支持
  → 所有仍有效候选共享256 → 更新支持
  → 各原粗解释每源最多一候选 → 各一次robust_affine（最多4次）→ 固定竞争

legacy_reference
  原matching_foundation.run_matching(method='A')
  原4候选、真实64→128局部定位、原多解释选择/拒配及最终后端。
```

单候选是人为机制对照，**不是真实旧系统**。旧源代码、原后端数学、阈值/种子/拟合预算没有修改。晚选不按中间支持隐藏删解释，不中途重拟合粗矩阵，不平均候选，不按H重复定位。选择、粗排序与最终竞争仍是起点规则。

契约固定：候选坐标`[B,N,4,2]`，候选/假设支持`[B,N,4,4]`；共享坐标，不存在`[B,N,K,H,2]`。外部坐标/增量/残差均为原图像素，源→目标。128真实stride2/offset(.5,.5)，256真实stride1/offset(0,0)；特征索引`(xy-offset)/stride`，归一化grid为`2*(index+.5)/(Wf,Hf)-1`。256围绕128更新的目标查询，最终`y=y_coarse+delta128+delta256`（后者含冻结旧残差头的±.5px增量）。

128原图查询半径16px、间隔4px；256半径4px、间隔1px；每级81位置。图外/不完整feature-mask支持/native支持屏蔽；不将掩码解释成SAR物理可见性。

边界：K=4，H_max=4，1≤B≤4，0≤N≤256，提案1..256，定位chunk=48；超限报错，不截断。完整基座只支持native256（旧后端面积归一化仍是255²），独立几何/采样函数另有非方形测试。非shared模式和非None仿射条件context明确不支持。

## 4. 输出掩码与失败语义

| 字段 | 语义 |
|---|---|
| `refined_valid[B,N,4]` | 最终256及残差后采样支持有效性，不是内点 |
| `selected_candidate_id[B,N]` | 选中候选的稳定ID，独立于是否通过0.5资格门；没有选中为-1 |
| `fit_eligible[B,N]` | 选中、source有效、精细化有效、local confidence≥0.5，送入拟合的资格 |
| `selected_valid[B,N]` | 兼容别名，**等于fit_eligible，不是鲁棒内点**；有机器可读semantics字段 |
| `robust_inlier_mask[B,N]` | 后端真实compact输入inliers按fit_eligible映射到源点；不是重投影替代掩码 |
| `robust_inlier_available[B]` | 后端是否返回了可映射内点；False时全False只是占位，不能解释为0个内点 |
| `final_valid[B]` | 最终变换是否可用；False时安全身份矩阵只是占位，不能当配准成功 |
| `failure_reason` / `failure_stage` | 顶层原因/阶段；详细后端原因在逐分支记录 |
| `hypothesis_affine_coarse` / `hypothesis_affine_final` | 原始粗矩阵/各分支最终矩阵，分别有valid，绝不覆盖粗矩阵 |

真实后端有`inliers`时使用它；本轮没有伪造后端内点，没有另造重投影阈值掩码。获胜分支的内点必须随获胜记录一起选取，不从最后一次拟合取值。新增专项测试覆盖二者不同的情形。

单候选/早选即使最终拟合失败，也保留其确定的选中身份和资格诊断。晚选多个分支均失败时没有全局赢家，顶层选择为无效，各分支完整记录仍保留；若仅一分支，则可提供该唯一分支的诊断。此行为不构成失败回退。

`counts`记录粗候选数、128/256后有效候选数、全局送入拟合对应数、实际后端内点数（不可用为-1）。`support_coarse/support128/support256.unique_source_support[B,H]`记录每假设唯一源票数。`branch_results`保留各分支所选ID、资格掩码、真实内点/可用性、选中/定位有效数量、`confidence_rejected_count`、拟合输入数、后端失败原因和最终排序信息。0.5阈值保持不变，仅增加观察。没有有效粗解释明确在`coarse_hypothesis`失败；后端失败在`final_fit`，其支持不足/退化/内点不足/空间覆盖不足等原因为后端原始字段。

## 5. 参数来源和冻结验收

仅加载两个既有checkpoint：

- 结构epoch30：`reports/os_continuation_diagnostic_20261126/run/last.pt`，文件SHA256 `40aefd473566fa5c14557b9d9198bf26e8b2b753b35cb435bda589b28b6f19bc`。
- 原共享local refiner：`reports/matching_foundation_20261129/training/shared_refiner.pt`，文件SHA256 `67c97608d8251a22435ebfd1c83ae0f2fa566a0ae38f6e9658cfc1657ffd3b68`。

已有预训练模块：结构adapter/encoder及真实旧64/128定位器。迁移旧模块：新128投影来自旧stride2投影，旧residual/local quality复制冻结。新增未训练模块：两侧256的16→32投影，共1088参数，固定私有seed2026113013；不会污染全局CPU RNG。三条新路径用同一locator实例/同一参数，不分别初始化。

**旧残差/局部quality头迁移到新128/256证据的适用性未验证；新增256投影尚未训练。** 这是后续正式精度实验前的明确缺口，不在本轮通过训练解决，不以合成精度评价范式。

CPU/GPU最终审计均确认全部参数/buffer state_dict前后摘要相同、冻结旧模块无梯度；仅在真实新256光学投影上作合成有限反向，无optimizer。CPU/GPU反向范数约0.72648/0.73371（设备数值差异，不是训练效果）。全局Optimizer基类构造已被禁止，实际更新次数0，没有新.pt输出。

实际参数内容摘要（CPU/GPU相同；不同于checkpoint压缩文件摘要）：

| 模块 | state_dict SHA256 |
|---|---|
| encoder_state_sha256 | `5dd7c5eef06d1eff95d19bbebc13ddf0bf0bf65b76d991b678d787c373cde6a2` |
| legacy_locator_state_sha256 | `890d9bade7fb8af27f060bcfbd5336067a76bd961d3dd61f329fba21e7a01fa0` |
| locator_state_sha256 | `6688c1b6635d12c0652960310415f85e705c74cac7c7637f0dbd87a321cccb4e` |
| projection256_state_sha256 | `384bac8560c7982ac372c2a8713466affaaab009e7ba54c6d020123624ba2273` |

## 6. 测试命令、真实日志与修复记录

在zzvr仓库根目录，使用现有`.venv`：

```bash
PYTHONPATH=. .venv/bin/python scripts/test_deferred_review.py
PYTHONPATH=. .venv/bin/python scripts/audit_deferred_refinement.py --device cpu --output reports/NEW_REVIEW/cpu --repetitions 3
PYTHONPATH=. .venv/bin/python scripts/audit_deferred_refinement.py --device cuda:6 --output reports/NEW_REVIEW/cuda --repetitions 3
```

输出目录必须不存在；不覆盖原证据。测试入口只选`test_deferred_*.py`四个文件，禁止Optimizer构造，不运行会创建优化器的历史全量测试。审计入口同样强制禁止Optimizer构造，只读取两个既有checkpoint和合成输入，不含数据集读取器。

**最终：71 passed，1个第三方pytest插件弃用警告，12.33秒。** 真实日志为`artifacts/deferred_integrity_review_20261201/targeted_tests_final.log`；CPU/GPU审计均passed。不是方法有效性证明。

开发过程原样保留：

- 早期远端错误目录同步导致一次旧代码测试结果，不能作为新代码证据；本轮最终专项测试的审计SHA与本地当前代码逐一核对。错放根目录的四个本任务生成文件已移动保存到远端reports下`accidental_sync_root`，未删除用户内容；SHA及处置见`sync_cleanup_receipt.json`。
- `development_attempts/replay_and_pipeline_final*.log`保留v2草稿/诊断开发失败：新增资格变量未初始化、被冻结dataclass误赋值、旧错误消息断言等。逐项修复，未改候选/阈值/拟合预算。新增内点导出开发中发现“最后拟合不等于赢家”的绑定风险，已将内点与其分支一起竞争；起点本来没有导出robust_inlier_mask，不能误称旧后端数学有此错误。
- attempt1为63通过；补受控定位/赢家内点测试后attempt2为68通过；改为正式replay_path内部读取当前输入生成身份后attempt3为68通过；补B/N资源边界后70通过；最后修复run_images的legacy模式忽略回放文件的问题，增加“旧路径也先核验当前上下文”的测试，最终71通过。不是反复按验证收益改配置。
- 资源初稿成功，但内存范围曾保留共享回放buffer，后定点改为独立推理前释放共享/归档buffer、每轮释放输出。`cpu_final`/`cuda_final`为最终资源材料；早期材料仍在服务器reports中，不混用其数字。

## 7. 合成轨迹、回放及资源记录

版本化材料根目录：`artifacts/deferred_integrity_review_20261201`。`cpu_final`、`cuda_final`均包含三路径随机影像trace、三路径解析合成trace、分支/状态JSON、hypothesis支持和分析图。`*_trace.npz`保存coarse/128/256候选xy/delta/valid/score/ID、各阶段[N,K,H]残差/支持/唯一源票数、粗/最终仿射、资格/真实内点及最终状态。图的改善仅是构造的流程机会，不代表实图有效性。`cpu_final/candidate_trajectories_support.png`展示同一源点四候选的coarse→128→256轨迹及每假设三个阶段的唯一源支持；由`scripts/render_deferred_review.py`仅从保存的trace渲染。

CPU完整`synthetic_input_pool.npz`及其v2 JSON纳入固定提交，可直接检查/回放；GPU完整归档保留zzvr及本地outputs，Git中保留其v2 JSON、摘要和完整trace。存储位置/压缩归档SHA见`workspace_receipt.json`；不存在用旧格式冒充v2的转换。`artifact_sha256.json`覆盖已交付证据文件，不把自身纳入自身摘要。

资源输入：合成随机256×256单波段，两侧不规则孔洞/边缘mask，B=1，N=144，K=4，H≤4；2 CPU线程；NVIDIA GeForce RTX 5090（cuda:6）。CPU、GPU串行测量，每路径3次预热、3次完整独立推理，GPU在计时起止/阶段边界同步。完整时间含编码、A候选、CPU提案采样、两级定位、全部后端尝试、竞争和可用时重采样；失败也计时间。不把共享编码后的trace增量时间当作完整成本。

| 路径 | CPU完整均值 ms | GPU完整均值 ms | GPU绝对peak MiB | 相对常驻增量 MiB | 128/256定位候选量 | 后端调用 |
|---|---:|---:|---:|---:|---|---:|
| legacy_reference | 185.575 | 114.153 | 29.222 | 17.427 | 旧64/128流程 | 1 |
| single_candidate | 155.441 | 40.818 | 55.722 | 43.927 | 141/141 | 1 |
| multi_early | 236.155 | 141.068 | 55.722 | 43.927 | 141/141 | 1 |
| multi_late_shared | 394.071 | 172.391 | 55.722 | 43.927 | 564/564 | 4 |

本次141有效源，故单/早141、晚564；上限仍是N/N/4N和1/1/4次后端。后端调用包括输入不足时返回失败的尝试，不等于每次均产生有效模型。实际各重复时间、baseline和RSS见audit.json。

GPU常驻baseline约11.794 MiB，绝对peak含同时驻留的既有编码器、旧定位器和新定位器及原始输入；共享/归档buffer在独立资源测量前释放，每次输出在下次测量前释放；统计PyTorch allocated峰值，不是nvidia-smi保留显存/整卡进程显存。CPU RSS为整审计进程highwater，不作为每路径独立内存。共享准备状态的增量时间单列在trace JSON/timings，不能与上述完整时间混用。合成随机影像可能快速失败，所测不是成功配准样本分布下的吞吐；窗口/提案/最终拟合预算不同，不能宣称严格计算公平或实图速度收益。

## 8. 未完成事项、偏差与停止

无阻断本轮源码/测试审查的已知项。以下仍未认证/不支持：

1. 新256投影未训练；旧残差/质量头的新尺度适用性未验证。本轮不据当前精度判断范式成败，也不启动训练。
2. 三条新路径固定K/H/B/N/native256边界；无仿射条件独立坐标、无新区域/语义/图网络、无学习型整对质量门。
3. 三条新路径局部feature支持比真实旧locator更严格，分辨率也不同；旧参考与新路径的差值不能全部归因于早/晚选择。真正机制对照应在共享新底座的三条路径中解释，尚未开展正式实验。
4. 最终完整RMSE、成功率、拒配率及family区间属于后续按审查授权的实图实验，本轮没有进行，也不补占位指标。
5. 测试证明工程契约/构造流程，不证明晚选更有效、256定位器可用或计算预算最优。全部拒配/退化/失败均需看final_valid及具体原因，不能将占位矩阵当作成功。

本轮交付完整代码、定点修复、专项测试及资源证据，**无训练、优化器更新0、无完整验证或封存测试**。固定提交后停止，等待代码审查。

## 9. 审查入口及改动文件

配置入口仍为`configs/deferred_refinement_review.json`（内容未改）；正式入口为`deferred_pipeline.run_images`与`deferred_replay.replay_path`；具体CPU回放归档见`artifacts/deferred_integrity_review_20261201/cpu_final/synthetic_input_pool.{npz,json}`。

源码改动：`sdgm/deferred_identity.py`（新增）、`sdgm/deferred_replay.py`、`sdgm/deferred_pipeline.py`、`sdgm/deferred_contracts.py`、`sdgm/deferred_geometry.py`；测试为`tests/deferred_test_helpers.py`、`tests/test_deferred_geometry.py`、`tests/test_deferred_pipeline.py`、新增`tests/test_deferred_replay.py`；入口为`scripts/audit_deferred_refinement.py`、新增`scripts/test_deferred_review.py`与`scripts/render_deferred_review.py`。另增本文及本轮artifact材料。**deferred_refinement.py和全部真实旧路径文件未改。**

最终完整提交哈希及完整改动文件清单在本地outputs的`release_receipt.json`与交付消息中；不将提交的自身哈希递归写入该提交内的文件。`review_source_sha256.json`用于与实际已测源码逐一核对，`workspace_receipt.json`用于核验基线及未改旧系统。
