# 逐对表与身份契约

所有ID来自原轨迹。`pair_id`是原官方train路径下的v3 module_val成员，不表示本轮用于训练；`parent_group`沿冻结映射。`source_id`是源网格身份，`candidate_id`是该源下的原候选身份；须联合pair/source使用。`input_slot`仅为当次槽位，不能代替身份。

- `B0/B1/B2/B3_all176_pairs.csv`：各组全部原176对。`first_soft/final_soft/hard_selected_rmse_px`是只将保存矩阵投影到冻结16×16共同有效探针后的离线误差；`final_rmse_px`从原结果原样读取。soft_hard_gap是原内部网格指标，不能冒充公共探针误差。`filtered_correspondences`与`terminal_inliers`直接核对原mask；内点可以是失败估计的暂定内点。
- `B2_vs_B0_27_changed_pairs.csv`：只取原SR5状态不同的16新增/11丢失对，不选新模型。B0/B2前缀字段沿上表。`same_raw_candidate_pool`比较原候选ID、坐标、资格，27对均false；`causal_status`均unknown。
- `B2_27pairs_promotion_events.csv`：27对中154个源级非赢家晋升事件，包含候选前/后分数、delta、支持、反馈去向、实际终端坐标/质量/资格/过滤/内点，以及原失败理由。B0–B2的终端目标由内部粗仿射query center定位得到，candidate_id只是祖先，不能把坐标精度继承给该ID。`saved_trace_line`为解压原jsonl后1起始行号。
- `B1_correct_nonwinner_candidates.csv`：248个正确非赢家，正确为活动端点误差≤2px。winner包含null；相对winner delta为candidate_delta−winner_delta，null的delta=0但support=None。`score_gap_before`=winner_before−candidate_before；`deficit_vs_original_winner_after`=gap−relative_delta。`deficit_vs_best_other_after`额外考虑其他候选的新排名。分类用保存浮点数的严格正/非正，不加科学阈值。`relative_support_vs_best_other_candidate`另外比较非自身最高分候选，避免把null赋虚假支持。`candidate_gap_vs_null`单列拒配差距。
- `B1_176_pair_score_audit.csv`：每对汇总正确非赢家数、相对修正分类、差距与支持统计。统计字段以JSON单元格存储N/min/median/mean/P90/max，空集合为null；`B1_all_source_score_gaps.csv.gz`保留25344源查询的修正前top1/top2间隔和候选修正幅度。
- `B3_41_failure_chains.csv`：41对逐级计数及source/target空间分布。raw/active为候选池，selected为最终反馈后硬选择，native_eligible为旧原生接纳及其原门槛之后，common_filtered为公共有效性过滤后，terminal_inliers为保存的公共RANSAC返回mask（未必达到有效输出）。各阶段correct_sources沿候选诊断≤2px，不是3pxRANSAC或5pxSR。
- `B3_41_failure_sources.csv`：全部5904源查询的原/活动正确ID、选中坐标、原坐标、最终坐标、第一次观察到的损失节点、原失败理由及公共过滤复核原因。对未选中项，原trace可能包含安全gather占位目标，但eligible=false且selected=false；不得把它当真实被选对应。
- `B3_41_failure_candidate_coordinates.jsonl.gz`：23616候选的原/活动坐标、位移、资格、GT诊断误差和正确性、是否选中。`B3_all176_chains.json`另保留全176对以便比较而不追加评价。

坐标均为原256×256、(x,y)、零起始整数像素中心，浮点坐标不取整。空间bbox面积除255²；occupied_16x16_cells按floor(x/16),floor(y/16)统计，仅作描述，不是新的空间过滤器。空空间bbox/rank/centroid为null，空格数0。GT只用于离线正确性与保存矩阵的误差，未输入任何模型或求解器。
