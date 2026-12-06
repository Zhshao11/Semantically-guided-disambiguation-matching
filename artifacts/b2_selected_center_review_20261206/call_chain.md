# 本轮实际调用链与审查位置

起点`53b8d562dd3dc12cefd8c59766ba169b76afed3a`，起始工作区干净，未覆盖或回退用户修改。本轮在`codex/b2-selected-center-review`新增最小适配；完整前序编码器／候选生成链保留在上一份交付call_chain.md，本轮不重复机制或暴露审查。

B=批大小、N=实际源查询数（部署144，合成测试16）、K=4、H=1。全部坐标为原256像素中心(x,y)，位移单位pixel。定位器使用本组B2投影后的stride4/2特征（[B,32,64,64]／[B,32,128,128]），没有跨系统迁移。

| 实际顺序 | 文件／函数／位置 | 输入输出及干预范围 |
|---|---|---|
| 原候选池与稳定身份 | no_teacher_mechanism_scratch.py assemble/method；cardinality_control.py native_grid_identity | 原raw candidate_xy[B,N,4,2]、source_xy[B,N,2]、candidate_valid[B,N,4]；ID来自原meta，不重新计算或按距离关联 |
| B2评分／共识／反馈 | b2_node_interventions.py:47 b2_forward → cardinality_ablation.py:148 forward → candidate_mechanisms.py _prefit_adjustment | 所有上游原B2计算原样；final_logits[B,1,N,5]、selected_candidate/valid/weight[B,1,N]、hard affine[B,1,2,3] |
| 参考／feedback出口 | b2_node_interventions.py:66 reference_export；:72 prepared_b2_path | 原generator输出→原extract_for_common_fit默认affine中心。feedback仅原候选+null残差共同缩放，表达式未改 |
| 中心替换装配 | b2_node_interventions.py:85（selected_center分支）→:153 frozen_read | 原generator结果不变；只在终端读定位器时临时eval/no_grad，恢复模式／requires_grad／RNG并检查buffer不变；不复制B3方法 |
| 参考资格与两种中心 | module_method_adapter.py:86 extract_for_common_fit，:120—139 | 原centers=source@A[:,:2].T+A[:,2]；原query_mask=selected_valid & source_valid & finite(source) & finite(Ax)。按原选中槽gather raw candidate_xy。enabled仅把centers换为它，mask不换；资格下候选身份/坐标不一致时报错，不增删查询 |
| 一次原定位调用 | module_method_adapter.py:140 → four_branch_localization.py:16 refine_one_branch | compact相同源行，沿原chunk_queries（部署48）只调用同一个两级定位器一次；stage4/2窗口、采样、权重和features不变。返回[N,2]真实端点及[N]本次quality/valid |
| 原生接纳 | module_method_adapter.py:143 → multicandidate_geometry.py:67 choose_after_refinement | 新端点／quality／valid，原hard matrix；原质量阈值、8px geometry gate及3次局部仿射迭代不变。此为内部接纳，不是最终公共RANSAC；不重选粗候选身份 |
| 真实端点导出 | module_method_adapter.py:38 predicted_endpoint_export | 每源最多一个endpoint，score=本次quality，eligible=本次valid & 原chosen/source valid & 本次native accepted，保留原candidate ID；无效无坐标回退，更不会因回退被接纳 |
| 既有公共链（本轮仅合成输入） | 独立registration_metrics.py:156 filter_initial_matches → :41 common_affine_output | 先取packet.eligible子集，再公共有限性／score／bounds／support过滤；full-affine RANSAC3/5000/.999/refine10/seed20261125，至少6内点。没有修改工具包；没有真实重跑 |

首次硬选择仍是原反馈后的argmax；从此未选身份不参加终端定位。内部硬仿射完全不受center变体改写。更换中心后native局部拟合与最终公共拟合可以因真实端点／quality／valid变化而变化，这是允许的下游结果，不是“上游内部仿射改变”。

## 四路径状态

- b2_reference：原B2，默认出口逐位回归。
- b2_feedback_scale：原实现未扩大；缩放完整学习残差（含node/state/geometry），不能将效果直接解释成几何反馈有害。
- b2_selected_center_localize：只比较仿射中心与原候选中心，等次数的原定位；不是额外精化，也不是已经验证的B3互补收益。
- b2_support_accept：B2自身关系参数训练证据已补齐，映射与pre-hard-fit装配仍阻断。旧late-delta接口不改概率／硬拟合，不能作为完整方法运行。

旧b2_postselect_refine只保留历史接口兼容；enabled仍显式拒绝，不生成其新执行配置。三个当前干预及旧flag均不能组合。

## 关键文件

- `sdgm/module_method_adapter.py:86`：中心替换唯一共享执行改动、当次quality/valid及原生下游。
- `sdgm/b2_node_interventions.py:26/:47/:72/:153`：互斥、阻断、装配、临时冻结读；原scale数学实现没有变化。
- `sdgm/b2_node_checkpoints.py:75`：新增selected_center_localization节点，公共／终端未执行保持null。
- `tests/test_b2_selected_center.py`：新中心／完整下游／独立工具包／冻结／原loss反向等24项参数化测试。
- `scripts/audit_b2_support_training.py`：只读CPU checkpoint和Adam字典，禁止模型forward/优化器构造。
- `scripts/build_b2_selected_center_review.py`：核对25份冻结文件，生成四个权限全关配置。
