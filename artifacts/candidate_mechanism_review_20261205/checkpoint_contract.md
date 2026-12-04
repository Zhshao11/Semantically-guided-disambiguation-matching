# 检查点与身份契约 v1

入口：`sdgm/candidate_mechanism_checkpoints.py:58` `mechanism_checkpoints`。只读取已存在的raw/active/output/local/packet；不调用模型、定位器、随机数或几何求解器，不接收GT。默认enabled=False，立即返回None（不解引用输入）；export_arrays=False默认不导出dense数组。真实适配器predict_tensors新增可选checkpoint_sink=None；未提供时保留原包返回。提供sink只追加JSON友好trace，不改变方法结果。门禁仍在原_forward_tensors内。

## 身份与坐标

- pair_id来自外部固定ID；source_id及candidate_id来自原输入身份数组。shape分别[B,N]、[B,N,4]；索引i导出一对，源行重排和每源候选重排必须连同ID重排。
- input_slot仅表示本次输入位置，不能作为跨次身份。调用方须提供稳定身份；原生通过网格中心生成，不能从细化坐标重新生成ID。trace拒绝重复source_id，以免把同一身份伪装成独立支持。
- 所有xy为原256像素中心[x,y]，单位px。raw_xy、active_xy、B3 refined_xy分别保留；失败回退raw仅作来源，不恢复active_valid。
- 无效项分数/非有限数写JSON null；有效性必须看布尔mask；rank无效=-1，同分同rank。option_kind显式candidate/reject；同分argmax遵循既有输入顺序，不新增tie策略。

## 字段和形状

| 字段 | 单对形状／类型 | 含义 |
|---|---|---|
| records | N个源记录 | source_id、source_xy[2]、source_valid |
| records[].candidates | 4个候选 | candidate_id、input_slot、raw/active_xy[2]、raw/active_valid、raw_retrieval_score、delta、方法前后rank/score、feedback_score、review_failure_reasons |
| stages.raw_retrieval | 每源4分数/排名+选项 | 冻结候选生成分数，null=-inf；不代表原模型在复核前做过一次score前向 |
| stages.before_correction | 同上 | encoder/relation/H1后的未加delta分数；B3这里已经完成复核，不能声称是复核前learned score |
| stages.after_correction | 同上 | initial_logits的K候选+null；diagnostic argmax，不是推理动作 |
| stages.after_feedback | 同上 | final_logits，actual_hard_selection=True；与模型selected_candidate核对 |
| model_selected_slot/id | 单值／null | 最终硬模型选择，null/无效不生成候选身份 |
| B1 neighbor_source_ids | L | 原邻居源身份，与每候选neighbor_support[L]、neighbor_vote_valid[L]及valid_neighbor_count配对 |
| B1/B2 support及support_usable | 每候选标量及bool | 支持观测值与实际可用于修正的资格分开；无效query不能因几何中间量非零被认作有支持 |
| B2_factors | N*T个记录（T≤4） | query_source_id、factor_slot、geometry valid、anchor_source_ids[3]、λ[3]、area_px2、condition、valid_combination_count（≤64） |
| B2 factor.candidate_support | 每因子4条 | query candidate_id、实际支持、最佳组合的3个anchor candidate_id；无合法组合时最佳身份null；几何有效不等于候选组合存在 |
| B2 shared_anchor_* | 每候选计数 | conflict_count与comparison_count；不假装相关因子独立 |
| B3 refined_xy/probability/evidence | 每候选[2]/标量/[13] | 实际局部观测；失败理由含locator_valid、stage4_active、stage2_active、finite_endpoint_and_quality、endpoint_inside、endpoint_support |
| queries | batch计数+单对请求数 | requested/actual_candidate_queries、dense_candidate_slots_evaluated、complete_locator_passes；counts_scope=batch_aggregate，pair_requested_valid_queries区分当前对 |
| internal_geometry | 3个拟合+gap | first_soft/final_soft/hard_selected的[2,3]、valid与原fit_status；soft_hard_gap使用原生内部control grid，**不是v3评价网格** |
| final_correspondence | 每源一个对象 | present、eligible、source/candidate_id、真实source/target_xy、quality、stage、coordinate_lineage、failure_reasons、可选actual_query_center_xy、common_filter_kept/common_ransac_inlier |
| native_selection_status | string | 原生choose_after_refinement状态；无硬仿射时显式internal_hard_affine_invalid |
| common_geometry | 可选status/success | 只接受已经算好的公共estimate，不主动拟合、不带GT |
| arrays | 默认null | 显式export_arrays=True才复制raw/active/logits/机制/local的完整数组 |

B3 evidence_names顺序：peak4、peak2、gap4、gap2、entropy4、entropy2、fraction4、fraction2、stage4_displacement_div8、stage2_displacement_div8、residual_div2、quality、refine_valid。前三组概率/分差/熵/有效比例；位移分别按既有8/8/2尺度归一化；不改阈值或loss。

## 导出与接线

```python
sink = []
# 只在未来另行获准的调用中使用；本轮不运行真实入口。
packets = adapter.predict_tensors(..., execution_config=closed_config,
                                 checkpoint_sink=sink)  # 原许可检查仍会拒绝真实执行
# 对已有estimate需要时单独附着；observer自身不求解。
trace = mechanism_checkpoints(method, output, raw, active, local, meta,
                              packet=packet, postselection=details,
                              common_estimate=existing_estimate, enabled=True)
export_checkpoints(new_directory, trace)
```

export_checkpoints只在显式调用时创建新目录，已有目录拒绝覆盖。默认仅checkpoints.json，dense开启才有arrays.npz。JSON per-source/per-factor记录也有开销，所以适配器默认整个sink关闭；本轮没有测速。资源填not_measured。

## GT离线诊断

`sdgm/candidate_mechanism_diagnostics.py:219` `checkpoint_correctness`接收trace副本视图与参考矩阵，纯NumPy，不调用推理。候选correct定义≤2px（可显式传诊断半径），独立于训练≤8/>12标签和最终SR严格<3/<5。分别记录：

1. raw/active候选池是否存在正确项与正确身份；
2. 纠正前后选项改变（不判断正确）与已有正确非赢家提升（必须raw/active均正确）；
3. 原错误、细化后正确身份提升，不能混记已有正确候选恢复；
4. feedback是否抵消正确提升；选中活动候选是否正确；
5. 实际最终端点是否正确及恢复身份是否到终端；
6. 可选registration_result的逐对SR3/SR5；不传则null、registration_observed=False。

未附packet的终端present=False/端点正确性逐源null；计数的0表示未观测到，不代表终端机制失败；final_endpoint_observed_sources显式给出观测数量。未附registration_result不能由候选恢复数推断配准成功。完整复核覆盖新增/移离/资格损失已有review_coverage_nodes和pair_diagnostics，沿用不重写，本轮回归覆盖其失败原因区分。
