# 四分支实现前接口审计（2026-12-02）

基线提交：`d28a74d4d7ed10b9f018d82bd492ff1ed20c10cf`；实现前工作树干净。

## 已确认的真实接口

- `StructuralRetriever`：光学为源、SAR 为目标；像素中心为 `8*i+3.5`，结构特征 128 维。`frozen_pyramid` 提供 optical8/sar8/scores。
- `matching_foundation.generate_candidates`：冻结 A/R 等已有生成策略，四候选坐标、分数和掩码；A 使用 24px NMS。新模块不得改变这些值。
- `relation_foundation.frozen_relation_inputs`：`source_xy[B,N,2]`、`candidate_xy[B,N,4,2]`、`candidate_logits[B,N,4]`、source/candidate_features（128维）、原生有效掩码、图像 HW；特征采样复用原有 border 约定。
- `CandidateRelationDisambiguation` + `AffineHypothesisPool`：随机三点池、排序去重、rank/quality、单假设选择。与本规格冲突，完整保留为旧路径，不复用其中的生成或选择算法。
- `deferred_pipeline.prepare_matching`：冻结 A 候选银行及 128/256 特征；`run_prepared` 包含早选或晚选及最终竞争。不能直接承接本规格四槽结果，故本次新增外部假设阶段入口，不改此路径。
- `SharedTwoScaleLocator.refine_stage`：源坐标、四候选、mask、两侧特征及 FeatureGeometry；没有可直接承接四分支的接口。本次不连接可选精定位包装器。
- `semantic_teacher.load_teacher`：本地 DINOv2 ViT-S/14、源码 revision/权重校验、冻结 eval；原预处理要求原生 256 单通道 uint8 标度，缩放到252。复用加载及预处理，不对SAR运行教师。
- 原仓库模型/数据入口实际使用 `uint8/127.5-1`，与教师预处理不同；新提供器显式配置 `minus_one_to_one`，先逆变换 `(x+1)*127.5`，再调用原教师预处理。禁止猜测标度或直接将归一化结构输入除以255。
- `candidate_relation_loss`：正例半径8px、控制网格17×17；旧质量口径3px。新增独立损失，不改旧损失或精定位损失。
- `locator_validation_metrics.registration_rmse`：有效区域内公共控制点映射 RMSE，原图px；成功 <=3px。新增直接针对生成仿射的四分支统计，沿用此定义，不能称作精定位后性能。

## 修改清单与公开设计选择

只新增四分支生成、稳定加权拟合、语义提供器、损失、评估/日志、外部冻结入口、独立配置及合成测试；原主干、候选、精定位、后端、旧训练入口保持文件原样。

尚无现成模糊区阈值：保留正例 <=8px，建议明确负例 >12px，(8,12]px 忽略；12px 是待审查工程建议，不是已验证阈值。同样公开覆盖/条件数/支持阈值，绝不通过验证集选择。

本地配置所指 ViT-S 权重尚未确认可用：完整语义模式必须失败报错；合成测试显式关闭语义，或注入明确标注的合成教师。均不能当作完整方案实证。

邻域距离只用于源端 KNN，不以目标端等距或等角作为一致性约束。KNN 距离并列采用几何坐标字典序稳定破同；源坐标完全重复时，以候选无序集合及源描述子的完整冻结证据破同，仍最多8邻点，避免源重排改变邻域。四分支查询独立于候选槽编号，无候选编号嵌入。

本阶段禁止优化器更新、真实数据训练、验证集选参。只执行合成前反向及单元测试，交付即停止。
