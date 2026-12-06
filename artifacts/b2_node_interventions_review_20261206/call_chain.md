# 实际调用链与干预位置

审计起点 `d495c20a8484d6d7e96e375c15d4f36973dea227`，工作区起始干净。历史定位：首轮 `70bc7322ce44812a25b8136b18b2e0c7b94470d2`；第2轮离线 `5a1c33c`；续训 `7871df8`；一次性测试 `647ff70`；配对统计 `d495c20`。本轮不按第2轮事件数推断第4轮瓶颈。

下表B=批大小，N=144源查询，K≤4（张量槽固定4），H=1，D=128；原生导出每次处理一对。坐标都是原256像素中心、(x,y)、像素单位；32×32粗特征中心是8i+3.5，不额外统一加半像素。

| 顺序 | 文件、函数及实际调用位置 | 输入→输出 | mask、软硬路径和状态 |
|---|---|---|---|
| 1 | `sdgm/no_teacher_mechanism_scratch.py:126 predict_item`→`:51 assemble`；原测试入口 `scripts/module_test_eight_metrics_adapter.py:36 export_native` | 单通道[B,1,256,256]及[B,256,256]支持→pyramid/raw/maps | 本轮未调用真实输入；第4轮无教师部署原入口；训练loss不参与推理 |
| 2 | `sdgm/k4h1_scratch.py:47 pyramid`；assemble:52调用 | 编码器光学/SAR→stride2/4/8特征，32/64/128通道；scores[B,144,1024] | stride8 source grid144；归一化特征，无DINO/语义分支。项目结构/编码器权重来自本组B2 |
| 3 | `sdgm/k4h1_scratch.py:59 banks`；assemble:55 | scores与region router→A原结构4候选、R区域4候选 | 候选预算/24px顺序NMS沿原设置；目标/源支持mask；不注入GT |
| 4 | `sdgm/k4h1_scratch.py:71 inputs`；assemble:56 | A/R→raw candidate_xy[B,N,4,2]、logits[B,N,4]、source_features[B,N,128]、candidate_features[B,N,4,128] | `SHA256(K4H1-AR-v1/pair_id)`固定选A或R，非跨池拼8个；输入证据detach；有效性由source/target支持及生成器mask决定 |
| 5 | `sdgm/cardinality_control.py:56 native_grid_identity`；原export_native:39 | 原source/candidate坐标→稳定网格ID[B,N]、[B,N,4] | 在原始池上先记录ID；invalid为-1。排序槽不是ID；精化后不能用坐标再算粗网格ID |
| 6 | `sdgm/no_teacher_mechanism_scratch.py:61 method`→`sdgm/candidate_mechanisms.py:226 mechanism_forward`→`MechanismAffine.forward:58` | raw→B2 output、active=raw、local=None | B2不走B3预选择复核；有效候选不在此硬淘汰 |
| 7 | `sdgm/cardinality_ablation.py:148 forward`，其中`:216`基础分数→`sdgm/candidate_mechanisms.py:80 _prefit_adjustment` | nodes[B,N,4,128]、评分[B,1,N,4]→B2共识修正、initial_logits[B,1,N,5] | `candidate_support.py:156 affine_support`：source-only deterministic triangles，最多4因子，每因子≤4³=64锚点候选组合；不按已选赢家或GT选组合。支持统计3维+node输入B2 correction head；拒配initial由reject网络给出，未加B2因子delta |
| 8 | `cardinality_ablation.py:221 weighted_affine`，`:224`feedback_matrix | initial softmax候选权重[B,1,N,4]→首次软仿射[B,1,2,3] | null概率也影响总候选权重；首次软拟合不是不可逆硬淘汰。反馈矩阵按原`feedback_detach_affine=true` detach |
| 9 | `cardinality_ablation.py:232 feedback`、`:233 feedback_reject`、`:234`加性合并 | 初始分数+concat(candidate_update[B,1,N,4],null_update[B,1,N,1])→final_logits[B,1,N,5] | 原反馈同时改变候选和拒配分数；不改候选坐标或特征。update依赖node/state/几何，缩放整个update不等于只屏蔽几何输入 |
| 10 | `cardinality_ablation.py:236`概率与软拟合，`:239`argmax、`:244`硬拟合 | final_prob→selected_candidate[B,1,N]、selected_valid、selected_weight、soft/hard仿射 | 第一次实际硬选择在反馈后，null竞争存在。raw池一直保留；只有此后选中有效源进入原生定位，其余身份不再重新竞争。诊断before/after_correction argmax只是观察 |
| 11 | `sdgm/module_method_adapter.py:86 extract_for_common_fit`，`:108`B0–B2分支 | B2内部hard affine、source→`centers=A_hard*x`[N,2]→`four_branch_localization.py:16 refine_one_branch` | **现有B2已在选择后定位**，实际查询中心不是所选候选坐标。只对selected_valid∧source_valid且中心有限的源查询；chunk48、最多144源，每个只1候选。定位目标是实际特征观测，不是把A*x伪造为最终对应 |
| 12 | `module_method_adapter.py:118`→`multicandidate_geometry.py:67 choose_after_refinement` | refined[N,2]、local valid、quality[N]、原内部hard matrix→native accepted[N] | 原质量≥0.5、几何gate≤8px，保持3次原生迭代局部仿射规则；不是最终公共RANSAC。所选候选ID不重新竞争，native接纳可进一步拒绝 |
| 13 | `module_method_adapter.py:38 predicted_endpoint_export`、原export_native→forward_fn:47 | 每源最多1个真实端点，保留原source/candidate ID；原生eligible筛选→I前输入 | B2 candidate_id仅为粗选择祖先，终端坐标来自A*x中心的实际定位，不能声称该端点仍等于原候选坐标 |
| 14 | 新独立工具包`registration_metrics.py:156 filter_initial_matches`→`:41 common_affine_output` | 原生端点→公共I→被接受RANSAC的O及最终矩阵 | finite/score≥0/闭域0..255/双线性支持>0.999；无统一topK。full affine RANSAC3px/5000/.999/refine10/seed20261125每对reset，至少6内点接受。此次没有运行任何真实公共过滤或拟合；表仅描述已部署链 |
| 15 | 独立工具包固定探针与registration_error | 冻结A_forward/预测矩阵→独立16×16探针RMSE，SR严格<5px | GT只在任务生成/事后评价。训练标签8/12、候选诊断≤2、对应正确严格<3分开；内部17×17控制网格仅为旧内部诊断，不混入公共评价 |

## B1可复用支持的实际定义

`sdgm/candidate_support.py:32 joint_support`使用**最后一个既有SparseRelationLayer的学习权重**：left/right/relative/support_score；输入是最后关系层**输入**hidden（不是输出nodes）及归一化源/目标坐标。sigmoid兼容值→每个其他源的有效候选取max→在有效邻居源上求均值。原geometry_knn以源坐标建最多8邻居，自行排除同源行；同源4个候选不是4个独立票。valid邻居和候选在兼容/聚合/分母中屏蔽，没有已选赢家概率门控。重复候选不将单源票放大4倍。不同源ID是不同源；现有算法不提供新的地理/像素重复源去重，本轮不增加此规则。归一化值就是原[0,1]邻居均值，不新增校准。

B1原实现把support与node拼成129维，再由学习型BoundedScoreHead加到**所有候选分数**；本仓库没有“只对已选候选接纳”的现成映射。B2也有同形关系权重，但独立训练后6个相关张量全部与B1不同。用B2现有关系权重计算相同公式是一个明确命名的学习证据观察，不是无参数支持，也不是加载B1权重。本轮只提供此显式观测和synthetic delta接纳接口，不替用户确定真实映射/尺度/权重来源。

## B3定位器与B2兼容性

两者均`LocalEvidenceRefiner`，project采样stride4的64通道、stride2的32通道，1×1投影到32维。采样`sample_map`用`2*(xy+.5)/256-1`，grid_sample bilinear/align_corners=False：特征中心4i+1.5、2i+0.5。stage4：半径16px、间距4px、81点；stage2：半径4px、间距1px、81点；残差tanh界0.5px；质量head输入166维。所有位移直接是原像素单位。

B3预选择复核以每个raw候选为中心查询所有有效4候选，保持活动资格和失败坐标规则，然后重采样stride8 descriptor并重新评分。**本轮postselect接口不调用此整套B3逻辑**。B2自己的定位器已直接接受同定义的公共定位监督，结构/尺度可用。B2/B3的18个locator状态键同形，其中2个固定offset buffer相等，16个学习张量不同；上游编码器也是独立训练，形状匹配不能证明跨系统特征语义兼容。本轮没有把B3状态装入B2。

## 干预位置及冲突

1. `b2_reference`直接调用原B2 generator与extract_for_common_fit；不维护第二份近似方法。
2. `b2_feedback_scale`只在第9节点合并时乘强度，同时缩放候选和null的原始加性update。scale1保留原加法表达式，scale0仍执行并记录原反馈计算，但不贡献到final logits；first fit、提案、raw池、坐标和base评分不改。第10节点以后因分数改变，概率、拒配、软/硬拟合与最终原生定位结果可以改变，不能宣称它们固定。
3. `b2_support_accept`需决定在第10节点的候选/null竞争或更晚native接纳如何接入。当前core的硬拟合和终端locator查询覆盖都依赖原selected_valid；若新接纳原null源，是否加入拟合、如何获得端点/权重不是自动明确的。接口保留null前最佳有效候选及稳定ID，不用坐标重建；真实装配抛PendingResearchDecision。零/非零delta只在人工张量接口测试，不通过改候选分数重新排序。
4. `b2_postselect_refine`存在两种不同研究定义：把第11节点的A*x查询替换为raw所选候选中心，会同时改变原定位quality/valid；在原定位输出上再精化，会额外增加一次查询，违反当前未修改公共预算的要求。当前合成操作器支持显式坐标来源，保留旧quality，不自动选择任何方案；完整路径被阻断。

没有重复初始化暴露审计、没有运行数据验证，也没有因第2轮诊断数量选择第4轮方案或强度。
