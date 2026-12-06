# B2节点级互补优化：代码审查交付

**本轮交付为实现与合成审查，不包含真实实验。`b2_reference`与`b2_feedback_scale`已接到原B2的生成器和原生导出；`b2_support_accept`、`b2_postselect_refine`已实现节点接口、记录和合成测试，但完整真实装配仍明确阻断，未擅自决定支持映射或精化位置/预算。四条路径所有真实执行许可均为false。**

## 交付状态

| 路径 | 已完成 | 完整装配状态/剩余事项 |
|---|---|---|
| b2_reference | 原B2 forward、原终端定位/原生接纳导出直接复用；默认输出/RNG、参数、记录关闭行为回归 | 特征输入接口已完成；未运行真实影像 |
| b2_feedback_scale | 真实加性反馈原位缩放，候选和null一起缩放；0/1合成断言；与原生导出串接；无新增学习参数 | 接口完成；配置暂为中性scale1，未选取真实干预强度、未搜索 |
| b2_support_accept | 复用原joint_support公式的显式观测；null前稳定最佳候选身份记录；接受人工delta的已绑定候选/null竞争接口；零增量与身份隔离测试 | **仅接口**。原支持依赖学习关系权重，且仓库没有只作用接纳的现成映射。来源/映射/尺度、新接纳源的硬拟合和定位规则待决定；完整入口报PendingResearchDecision |
| b2_postselect_refine | 只查询已选行、仅返回坐标、保留旧评分/quality/身份的合成操作器；非有限/越界/无效采样回退；冻结模式/RNG恢复；坐标与失败检查点 | **仅接口**。原B2已在A*x中心做终端定位；替换中心与额外精化是不同方法/预算选择。真实位置、锚点、quality及预算契约待决定；完整入口报PendingResearchDecision |

三个变体互斥。全部关闭时各路径均回到原B2，不静默叠加或回退到另一个研究因素。没有新loss、标签、温度、拒配偏置、阈值、采样器或训练策略。

## 真实调用链审计

[完整调用链及形状/坐标/mask/梯度表](call_chain.md)逐步定位到实际第4轮无教师B2的`NoTeacherMechanismScratch.predict_item → assemble → method → MechanismAffine → extract_for_common_fit → 原生接纳 → 独立公共后端`，不是用老的冻结教师adapter代替。

关键结论：

1. raw池来自B2自己的结构A/R两种4候选池，按pair_id固定hash选其中一个；每源最多4候选，原source144查询。粗网格ID在任何精化前记录，slot/rank不代替身份。
2. B2因子支持先修正所有有效候选，再和null形成initial_logits、首次软仿射；随后候选feedback和null feedback分别产生加性update。首次actual hard choice在反馈之后，之前argmax仅诊断，不是淘汰。
3. feedback只直接改变分数，不直接更新候选坐标。缩放的是完整`feedback(node,state,geometry)`学习残差，**不是仅删除几何特征的贡献**。scale0仍计算原模块并留下证据，不删除模块；first soft affine、候选池、坐标、base scores和提案不改。final概率、拒配、后续软/硬拟合及最终输出可以因此改变。
4. 原B2已有选择后locator：对选中源，以内部hard affine的A*x为局部查询中心。终端candidate ID是粗选择祖先，最终坐标是实际图像特征定位的结果。因此不能把“保住候选身份”直接当最终端点正确。
5. B1的共同支持是学习型兼容，不是纯几何不变量。现有公式为最后关系层输入hidden上的left/right/relative/support_score→sigmoid→每邻居源max有效候选→有效邻居均值。没有winner概率门控；单源多候选不当多票，self被原KNN排除。无额外归一化或GT输入。
6. B3是选择前对全部合格候选复核、更新活动坐标/资格并重新评分；本轮不会调用整套B3逻辑。选后坐标算子只读显式传入的本组locator，不加载B3权重。

第2轮的事件仅为假设来源，本轮没有用16/11或其他旧数量断言第4轮瓶颈；未重新开展数据机制排查。

## 已有第4轮B2权重与参数审计

固定B2 checkpoint：`epoch04.pt`，SHA256：

```text
4dfe84eefd14fe671b14305986e4532e83955298ef4a9704b1091e6f2d02e808
```

模型state摘要：`20c7f46b72fca7a38d81de9aaffb104e92214bc47cc657940cd37b732b658c83`；原锁定配置文件SHA：`2233870e2f7279041b6a38af5ab7217aa30a5f9a7a2b2158a9f5b87efada0854`。

[权重兼容性与冻结审计](weight_compatibility.json)、[全部参数/buffer键及形状CSV](weight_key_shapes.csv)、[审计原日志](weight_audit.log)：

- B2全模型137个状态张量，1,027,599个参数；当前架构`strict=True`装载无missing/unexpected keys；没有新参数、buffer或state_dict键。读取的是原第4轮状态，不重新选模型。CPU实例只做装载/相等性检查，禁止Module forward和优化器构造。
- 审计实例显式eval/requires_grad=false、grad=None，参数和buffer摘要保持原值。B2真实权重没有用于任何前向/反向；所有前向与梯度测试用人工权重/数据。
- B1支持依赖的6个关系张量与B2键/形状相同，但数值全部不同。B1原correction输入129维、B2为131维，不能直接用B2 head解释成B1接纳映射，也不能自动拼入B1 head。
- B2/B3定位器18个状态键同形、config相同；2个固定offset buffer相等，16个学习张量不同。stride4/2的通道、像素尺度和采样方式兼容不代表两个独立训练encoder的特征语义或权重可无条件交换。没有把B1/B3状态装入B2。
- 第4轮checkpoint对应的316对测试已完成且被消费，有完成记录SHA证明。不能把它重新称为未触及测试。没有重复初始化暴露审计。

## 待审查的研究选择

**共同支持接纳**：可以研究“用B2现有关系权重计算B1同一支持公式”，也可以另提跨系统B1权重迁移，但两者证据语义不同。本轮不替用户选来源。还须定义支持到接纳增量的可解释映射和尺度；B1原做法是学习head同时读取node+support并修正全部候选，没有可直接复用的纯支持接纳映射。新接纳一个原null源时，原hard-fit mask、权重以及终端locator覆盖怎样处理也不能自动改变；接口只保留null前最佳有效身份，不按坐标重建或另选候选。

**选择后精化**：

- 若把原A*x定位查询改为raw所选候选坐标，保持一次查询，但改变定位中心、输出quality/valid；而零位移会返回raw候选坐标，未必等于原B2已有定位端点，不能冒充只加坐标残差的中性退化。
- 若在原定位端点上再调用本组定位器，零位移可以保留原B2，但增加一次selected-query pass，需单独批准预算；新local quality是否只观察也须明确。

所以算子要求显式`coordinate_origin`，只在`synthetic_only=True`下接收人工输入；真实装配抛阻断，未选择默认方案。任何未来B3已训练locator迁移必须单列跨系统诊断。若后来新增训练，需另设公共起点与同新增预算B2对照，不将额外预算收益归给互补机制。

## 检查点与GT隔离

[检查点字段/形状/身份/坐标/失败契约](checkpoint_contract.md)。扩展原`candidate_mechanism_checkpoints.v1`，保持原source/candidate/stages/B2_factors布局；大数组默认关闭。新增：

- 路径、代码版本、配置摘要、checkpoint来源；原候选稳定ID及原坐标/有效性/评分。
- 候选/null反馈前后分数、原增量、强度及margin；null前最佳有效候选身份。
- 支持原值、原均值归一化值、权重来源、实际辅助delta（未决定时null）。
- 精化原/proposed/output坐标、位移px、attempted/工程有效性、明确回退原因。
- 原生接纳、公共过滤和终端拟合/内点状态。没有运行的节点一律`null/not_executed`；扩展也修正旧未执行占位，不把未知写成false。实际观察到拒绝才为false；缺失逐条过滤原因明确写未知。

独立`offline_label_flows`对称保留正确晋升、错误晋升、各自反馈/终端保留及原正确项损失。候选正确阈值沿旧≤2px诊断；匹配严格<3px、SR严格<5px不改。替换GT只改变离线附加标签，推理输出及RNG不变。

提供5个[合成轨迹示例](synthetic_examples/)：reference、feedback1、feedback0、support_interface、refine_interface。里面的权重是合成随机权重，不冒充第4轮B2真实预测；下游未执行状态保持null。

## 实际测试证据

最终[原始日志](combined_tests.log)与[JUnit](combined_tests.xml)：**126项通过，其中31项本轮新增、95项既有回归**。未构造优化器、无参数更新。覆盖：

| 用户验收项 | 实际证据/边界 |
|---|---|
| 原B2、新参考入口、反馈1 | 与起点真实旧源码相同参数/合成输入对照；默认B0/B1/B2评分/矩阵/选择逐位相同，B0完整输出摘要/RNG回归；参考/反馈1原生packet及记录开关逐位相同 |
| 反馈0 | final_logits精确等于原initial_logits；候选和null原update非零仍被计算；首次拟合/geometry/base评分精确不变，未宣称后续拟合固定 |
| 支持零增量/非零隔离 | 仅人工接纳节点：零增量等于原selected_valid，非零可改变accept，但绑定的null前最佳身份、池、评分、排序和原output都不改；无效池不被复活。**不宣称完整支持路径装配通过** |
| 精化关闭/零/非零 | 全关闭回归原B2；节点disabled不查locator，零位移精确回原坐标；非零只修改选中行；未选中行/旧评分/quality无修改。**真实精化位置仍未决定** |
| 工程回退 | NaN端点、NaN局部probability、越界、locator无效、stage无采样均回原坐标并写原因，不删除源、不按GT选坐标 |
| 身份/边界 | 候选重排仍按ID关联；重复源ID拒绝；全无效/全拒配、空对应、3点不足最终6内点、批内2/1个选中有效数均有断言 |
| GT/无副作用 | 更换/移除离线GT不影响原output；捕获关/开剔除显式新增记录后完整输出相同、RNG相同；状态hash不变 |
| 梯度/冻结/权重 | 合成无更新反向：scale0仍有原基础评分梯度，反馈参数梯度为0；局部读不向原坐标/locator反传，模式/flags/RNG恢复。严格装载及缺失键报错，无strict=False掩盖 |
| 互斥/权限 | 多干预同时开、路径不一致、非法强度及真实许可为true均报错；未决完整路径明确阻断 |

主要等价断言atol=rtol=0，最大差0。实际采样器在对称常量特征上的零位移断言预设atol=1e-5px、rtol=0（bilinear/softmax求和浮点归约）；示例实测最大差**0px**，见[示例审计](synthetic_examples/audit.json)。原既有排列等变测试保留原数值容差，不把其近似性质声称为新旧逐位相等。

开发中两个问题已修复：默认新增诊断字段会改变B0旧输出摘要，现改为显式开启；测试代码对带梯度非叶张量deepcopy不被PyTorch支持，现只复制记录容器；另补足无事件时的离线raw正确ID以验证GT隔离。早期日志保存在development_logs；验收以最终126通过为准，没有据真实效果修改方法。

## 代码审查入口与版本

[代码行索引与源文件SHA](code_review_index.json)由AST生成。优先审查：

1. `sdgm/cardinality_ablation.py:148 forward`：唯一已有实现改动，默认恒等反馈强度、原加法表达式、可选诊断捕获；无新状态键。
2. `sdgm/b2_node_interventions.py`：`validate_config`、`b2_forward`、`reference_export`、`prepared_b2_path`、`joint_support_observation`、`acceptance_competition`、`refine_selected_coordinates`。
3. `sdgm/b2_node_checkpoints.py`：`b2_checkpoints`、独立`offline_label_flows`。
4. `tests/test_b2_node_interventions.py`：31项新合成断言；回归用例见JUnit与原日志。
5. `scripts/prepare_b2_node_review.py`：四路径关闭配置；`scripts/audit_b2_node_review_weights.py`：仅元数据/严格装载；`scripts/export_b2_node_synthetic_examples.py`：纯合成记录。

起始完整提交：`d495c20a8484d6d7e96e375c15d4f36973dea227`，起始工作区干净。实现与合成检查点固定提交：`b90e285cc3a27073f9030338553dd344f9d5cfb7`；最终交付完整SHA见外部`delivery_receipt.json`，避免提交自引用。

[源与冻结数据完整性](source_integrity.json)确认：除`cardinality_ablation.py`的最小扩展外，原模型/损失/候选/定位/adapter/原生和公共几何代码未变；冻结membership/groups/matrices摘要通过，原第4轮checkpoint未变。

**尚未执行：所有真实影像适配/等价性检查、176对验证、316对测试、测速或任何训练。本轮合成通过不代表真实效果有效。全部真实运行许可关闭；交付后停止，等待代码审查。**
