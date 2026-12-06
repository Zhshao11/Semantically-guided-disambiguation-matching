# 等预算定位中心检查点契约

沿用`mechanism_checkpoints.v1`及`b2_node_interventions.v1`，只添加`records[s].node_observations.selected_center_localization`，不另建身份体系；`record=False`不导出大数组。

| 字段 | 形状／含义 |
|---|---|
| source_id／model_selected_id | 原meta稳定ID，候选槽位只用于gather；不按邻近坐标重建 |
| affine_center | [2]，原内部hard affine作用于源查询的中心 |
| selected_candidate_center | [2]，原池中同一选中身份的坐标 |
| actual_center | [2]，本次实际传入定位器的中心 |
| endpoint | [2]，本次两级定位器输出；无效也不替换成原坐标 |
| quality／valid | 标量，本次定位器输出；没有参考路径旧值 |
| query_eligible | bool，原selected_valid & source_valid & finite(source) & finite(Ax) |
| stage4_active／stage2_active | 本次定位两级窗口有效性 |
| native_accepted | 原choose_after_refinement产生的本次接纳结果 |
| policy／quality_source | selected_candidate／this_localization_pass |
| coordinate_frame／units | original256_pixelcenters_xy／pixels；没有额外加半像素 |
| coordinate_fallback | 固定false；无效按原native规则拒绝 |

逐对details中的未查询行数组是既有helper的占位值；逐源trace显式标为not_queried，实际中心／端点／quality／valid／stage字段为null，不能称为实际观测。候选中心在选中ID不存在时也是null。coarse hard invalid则根本不调用定位，节点status=not_executed，值null；不会补成候选中心或矩阵对应。

trace扩展的localization_budget保留query_count、locator_forward_calls和extra_localization_passes=0。逐对`details.localization_center`还包含[N,2]中心／端点数组、[N]mask/quality、query_count与locator_forward_calls。调用数沿原chunk_queries计算，不运行计时器。只记录实际启用的中心替换，不为记录比较额外跑参考定位。

native_acceptance、common_filter和terminal复用原检查点字段。没有实际调用公共求解时，公共过滤及终端状态是not_executed/null；不把它写成失败false。独立工具包下游结果可以另附，必须注明索引是原源查询行、native子集还是公共过滤后子集，不能把终端mask错绑到候选排序。

反馈仍记录完整候选／null学习残差；support记录仍仅为观察／合成接口，production_mapping=pending_review。旧coordinate_refinement节点是已退役追加查询算子的历史接口，不参与新中心替换路径。

GT仅由`offline_label_flows`在独立层附加；更换GT不改变output、packet、排序或随机数状态。候选诊断≤2px不替代训练8/12px、匹配严格<3px或SR严格<5px。
