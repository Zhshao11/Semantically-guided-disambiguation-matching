# 四组真实调用链（本轮源码，未调用真实影像入口）

B=批大小，N=源点数（已登记原生预算144，配置上限256），K=4，H=1，D=节点维度（正式配置128，部分合成fixture32），C=结构描述子维度128，S=语义上下文样本数。所有公开xy均为未扰动optical→SAR_aug的原256像素中心坐标，位移为原像素；内部归一化不会额外平移半像素。下面行号绑定代码SHA清单及交付代码提交，完整可机读位置见code_locations.json。

## 实际上游入口（四组共用）

| 顺序 | 文件／函数 | 输入→输出及mask | 梯度／冻结 |
|---|---|---|---|
| 1 | `sdgm/module_method_adapter.py:145` `ModuleMethodAdapter._forward_tensors` | unit灰度[B,1,256,256]、两侧support、pair_id→原生2*x-1；先检查真实运行许可，后检查模式 | 本轮没有执行此真实入口；不能因诊断开关绕开门禁 |
| 2 | `sdgm/local_refinement.py:11` `frozen_pyramid` | 原生两侧输入→optical/SAR stride2/4/8金字塔，stride s真实中心s*i+(s-1)/2；scores[B,N,1024] | 原编码器/输入适配冻结no_grad |
| 3 | `sdgm/relation_foundation.py:24` `frozen_relation_inputs`；`sdgm/matching_foundation.py:16` `generate_candidates` | 分别建立A、R两个K4 bank；A=原结构分数spatial_candidates，R=区域router；使用既定pair级A/R选择选一个完整bank，不混拼8候选 | 生成器上游冻结no_grad；A/R不执行context head；没有调用旧多假设提案搜索 |
| 4 | 同上及`sdgm/cardinality_control.py:56` `native_grid_identity` | source_xy[B,N,2]、candidate_xy[B,N,4,2]、logits[B,N,4]、source/candidate features[B,N,C]/[B,N,4,C]、source_valid[B,N]和candidate_valid[B,N,4]；生成稳定原网格身份 | 采样特征detach；身份随输入携带，不用槽号代替身份 |
| 5 | _forward_tensors内w.semantics，再`sdgm/candidate_mechanisms.py:200` `mechanism_forward` | optical教师场、SAR语义适配场及几何元数据；B0/B1/B2直接用原bank，B3先复核 | 教师冻结；SAR语义适配器是既定可训练公共部分；本轮只读源码，没有加载教师权重 |

## 公共K4/H1核心的准确先后顺序

`sdgm/cardinality_ablation.py:148` `CardinalityAffine.forward`，输入source、candidate与mask后：

1. `sdgm/cardinality_ablation.py:13` `prepare_inputs`：形状、坐标边界、类型检查；cv=candidate_valid & source_valid；所有结构输入与坐标detach；无效项清零，**有效项非有限直接拒绝**。
2. 所有有效候选编码→nodes[B,N,4,D]；语义在当前坐标采样；`sdgm/cardinality_ablation.py:57` `geometry_knn`产生独立源行邻居[B,N,L]（最多8）；`sdgm/four_branch_affine.py:68` `SparseRelationLayer.forward`逐层做跨点消息和同源竞争。每个邻居源给一个K+null分布，按有效源数归一化。
3. H1 query对全部有效node做attention（有null token）→state[B,1,D]；score+既有显式偏好→未加机制修正的scores[B,1,N,4]。
4. `sdgm/candidate_mechanisms.py:80` `MechanismAffine._prefit_adjustment`：B0恒等；B1/B2/B3按下表加delta[B,N,4]。此时**尚无硬选择、尚无模型仿射拟合**。
5. 拼null并屏蔽无效项→initial_logits[B,1,N,5]→softmax→**第一次软加权仿射**A_first[B,1,2,3]。
6. 按既定feedback_detach_affine使用A_first（当前登记为detach），形成每条候选的残差/长度/有效性4维几何特征；B3对非活动候选几何特征清零；feedback与null_feedback→final_logits[B,1,N,5]。
7. final_prob→**第二次软加权仿射**A_soft；再argmax(K+null)产生**第一次实际硬选择**selected_candidate[B,1,N]和selected_valid[B,1,N]；非选择slot=-1；hard one-hot×selected probability→A_hard。
8. 软硬矩阵、有效性、拟合原因及内部control grid上的soft-hard gap一起输出；auxiliary logits[B,N,5]是辅助监督读出，不是再次推理选择。

`sdgm/four_branch_geometry.py:27` `weighted_affine`将NK加权目标等价折叠到每源点均值，float64 QR/三角求解，通过权重回传梯度；坐标detach。rank/覆盖/有效性等门限非可导；硬argmax/one-hot没有straight-through替代。软路径保留候选权重梯度，硬路径的已选权重仍可导，不对离散身份求导。无效矩阵为零，必须看mask。H1只有一个全局仿射解释；B2三角因子不会另增模型假设。

## B0／B1／B2／B3差异阶段

| 组别 | 真实阶段位置与函数 | 形状、坐标及资格 | 参数／梯度／选择依赖 |
|---|---|---|---|
| B0 | mechanism_forward→公共核心→_prefit_adjustment恒等 | 原K4；无新增delta、无提前定位 | 原公共generator与SAR语义适配器；无新增参数。下游定位保持旧行为 |
| B1 | 公共核心第4步→`sdgm/candidate_support.py:32` `joint_support`→BoundedScoreHead | 对每条cv有效候选，与每个邻居源的所有有效4项计算sigmoid兼容性；同一邻居内max，再按有效邻居数mean；support[B,N,4]、每源投票[B,N,4,L]；相对dx/dy为归一化坐标 | 复用**最后一层relation的输入与兼容性权重**，并与最终nodes拼接送新增head；不使用选中赢家、选择概率或初始仿射门控。支持计算可导，max只有当前获胜分支梯度 |
| B2 | 公共核心第4步→`sdgm/candidate_support.py:69` `source_triangles`→`sdgm/candidate_support.py:156` `affine_support`→BoundedScoreHead | source-only近/远pool10，最多T=4个三锚点因子；每因子遍历4³=64组合，query每个有效候选均参与；lambda[B,N,T,3]、support[B,N,T,4]；残差为像素 | 三角构造no_grad、确定性、无GT/赢家/随机采样依赖；数值支持统计+最终nodes送head；输入坐标原本detach，几何支持本身不训练坐标。不是先拟合赢家矩阵再筛组合 |
| B3 | **在公共核心第1步前**→`sdgm/candidate_mechanisms.py:108` `review_candidates`→活动坐标重采样stride8描述子→公共核心；第4步读local evidence | 原有效K4均复核；每项stride4窗口→stride2窗口→连续残差/quality；evidence[B,N,4,13]；active_cv=原mask & locator_valid & 两stage_active & finite & inside & endpoint_support | 冻结/eval定位器no_grad；evidence.detach；活动坐标与特征detach，但语义SAR场在活动坐标采样仍可训练。失败项保留原坐标作来源记录，同时**彻底失去资格**。新增head读13维证据；不是仅查询赢家 |

B2公式：解x_query=Σλ_j*x_anchor_j、Σλ=1；预测y_query=Σλ_j*y_anchor_j。每候选取64组合最小残差除sqrt(1+Σλ²)，sigma8高斯核。每源候选的head附加3项为：有效因子mean support、support平方的mean（第二原点矩，**不是跨因子max**）、共享锚点最佳候选组合冲突比例。有效源三角面积≥64px²、condition≤100、|λ|max≤4；排除query本身、重复锚点坐标及近共线。每因子内部max等价于最小残差组合，不改变K4预算。重心关系在仿射下保持，但非零欧氏残差核不具有任意各向异性仿射不变性；B1的dx/dy学习兼容也不能称为仿射不变量。

B3的13项顺序见checkpoint_contract.md。窗口offset本就为原像素，不乘错stride；预复核不接收模型仿射或GT。查询计数是合格候选数量；底层chunk里仍会密集计算无效槽占位，单独记录dense_candidate_slots_evaluated，不能将有效查询数冒充全部成本。

## 硬选择之后与两个终端的边界

四组共同：`sdgm/module_method_adapter.py:86` `extract_for_common_fit`→`sdgm/multicandidate_geometry.py:67` `choose_after_refinement`→`sdgm/module_method_adapter.py:38` `predicted_endpoint_export`→Correspondences→`sdgm/module_evaluation.py:99` `estimate_common`→`sdgm/module_evaluation.py:148` `evaluate_pair`。

- B0/B1/B2：若A_hard有效，**query center=A_hard*x_source**；`sdgm/four_branch_localization.py:16` `refine_one_branch`只对selected_valid源行作K=1成熟定位器查询。选中的原候选ID是粗选祖先；实际局部端点不是简单copy该原候选，也不是把A*x伪装成对应。trace分别保留raw候选、actual_query_center_xy及实际target_xy。若A_hard无效，不定位、导出空对应。
- B3：gather已选活动端点及local probability/valid；不再调用完整定位器。资格沿选择、软硬拟合、feedback、标签和终端一致；`sdgm/module_method_adapter.py:20` `validate_b3_contract`强制核对。
- choose_after_refinement收到单一A_hard和每源单一端点，最多3次临时门控/加权仿射refit，最后重算accepted；循环中临时未接受的**行**可以重新被考虑；此时其他3个原候选已不在输入。quality和geometry门限保持旧配置。
- 公共轨保留上述原生accepted mask，导出实际端点后进行公共有限性/边界/support/score过滤；cv2 full affine RANSAC每对固定seed20261125，3px、5000、0.999、10，至少3对应才尝试，至少6内点。GT仅在evaluate_pair选择公共参考探针和计算误差；不进入推理、原生门控或公共拟合。
- 独立原生轨`sdgm/candidate_mechanisms.py:252` `terminal_once`→B0/B1/B2 refine_and_fit_single，B3 filter_and_fit→旧robust_affine；这条终端不是公共OpenCV结果，不混表。本轮未改该分支。未调用带测速的旧run_matching/run_relation_matching。

## 真正不可逆的候选淘汰时点

原始bank外的正确项无从恢复；输入无效项在prepare_inputs后无法参与；B3复核失败项在活动资格建立时退出；**final_prob argmax**后其他槽不再进入定位或终端。机制前/后诊断的argmax只是离线选项对照，不能写成已经发生的不可逆“首次硬选择”。后续原生最终accepted、公共过滤与RANSAC只处理实际导出的单端点，不会复活被淘汰的K4候选。

## 参数与冻结登记（原登记，不是新增训练授权）

四组公共generator、SAR语义adapter为既定可训练范围；B1/B2/B3各加correction；编码器/原候选router/公开教师/成熟定位器冻结。B3必须eval且requires_grad=False，梯度不回定位器。完整参数名、形状沿用既有method_registry.json，本轮没有重建权重或重复来源审计；parameter_scope.json给出该清单引用摘要。合成小维度fixture的参数量不同，不能当正式模型参数量。所有真实许可关闭。
