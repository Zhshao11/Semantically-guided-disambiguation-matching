# 独立训练1候选×1假设：联合消融结果

**独立1×1模型完成5000次实际更新并停止。开发集粗成功506/952（53.15%），同一成熟64→128与原几何后端后成功517/952（54.31%）。** 它高于原4×4分支1的407/952，但低于原分支2的572/952与分支3的542/952。不能概括为“四个分支都优于1×1”，也不能由此单独证明4候选、4假设各自必要。

## 成功率主表

固定952对、238来源组，同一17×17公共有效域控制点、原生像素GT投影RMSE **≤3px**。无效、非有限或定位／拟合失败全部在952分母记失败，未回退粗仿射。原4×4数值直接读取已交付档案，没有重训或重跑旧模型。

| 设置 | 粗成功数／率 | 64→128＋原几何后端成功数／率 | 性质 |
| --- | --- | --- | --- |
| **独立1候选×1假设** | **506/952（53.15%）** | **517/952（54.31%）** | 真实单输出，本轮新训练 |
| 原4候选×4假设：分支1 | 337/952（35.40%） | 407/952（42.75%） | 预指定同初始查询／同偏好参考 |
| 原4候选×4假设：分支2 | 536/952（56.30%） | 572/952（60.08%） | 描述性最佳固定槽，未据此改推理 |
| 原4候选×4假设：分支3 | 500/952（52.52%） | 542/952（56.93%） | 原固定槽 |
| 原4候选×4假设：分支4 | 445/952（46.74%） | 496/952（52.10%） | 原固定槽 |
| 原4×4任一成功（离线上界） | 601/952（63.13%） | 657/952（69.01%） | 集合上界，不是单输出性能 |

单查询预先固定为原第1查询，偏好[结构.6、语义.1、邻域.3]；没有按开发集选择更好的原第2/3查询。相同初始查询／偏好这一最直接参考下，1×1优于原分支1；第2/3槽的偏好不同，其更高成绩是上下文比较。4×4四槽集合没有最终选择器，不能将657与517的差直接称为部署单输出收益。

## 逐对配对比较和区间

下表以原4×4各固定槽为旧、1×1为新；“新增／丢失”是同一图像对的成功状态变化。按238完整来源组配对重采样，seed2026112904、2000次、2.5／97.5百分位95%区间，同一抽样用于四个对照。区间未做多重比较校正，仅反映这一个模型种子下的条件样本不确定性。

| 阶段 | 原4×4槽 | 共同成功 | 新增成功 | 丢失成功 | 共同失败 | 净增 | 成功率差pp（1×1−原槽） | 95%区间pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| coarse | 1 | 297 | 209 | 40 | 406 | 169 | +17.752 | [14.601, 20.693] |
| coarse | 2 | 447 | 59 | 89 | 357 | -30 | -3.151 | [-5.567, -0.630] |
| coarse | 3 | 437 | 69 | 63 | 383 | 6 | +0.630 | [-1.681, 2.839] |
| coarse | 4 | 398 | 108 | 47 | 399 | 61 | +6.408 | [3.992, 8.718] |
| final | 1 | 346 | 171 | 61 | 374 | 110 | +11.555 | [8.611, 14.601] |
| final | 2 | 458 | 59 | 114 | 321 | -55 | -5.777 | [-8.403, -3.149] |
| final | 3 | 451 | 66 | 91 | 344 | -25 | -2.626 | [-5.042, -0.105] |
| final | 4 | 426 | 91 | 70 | 365 | 21 | +2.206 | [-0.420, 4.727] |

处理后相对预指定原分支1净多110对（+11.55个百分点）；相对原分支2少55对（−5.78个百分点），相对分支3少25对，分支4多21对。差异方向不一致，不能简单宣称更多分支对所有单槽都更好。

原4×4集合覆盖与1×1也不是包含关系：原集合成功且1×1成功492对，原集合失败但1×1成功25对，原集合成功但1×1失败165对，共同失败270对。该统计是离线覆盖描述，不设计融合或选择器。

## 1×1本身的精定位响应与误差

| 粗→精共同成功 | 失败→成功 | 成功→失败 | 共同失败 | 净增 | 来源组95%变化区间pp |
| --- | --- | --- | --- | --- | --- |
| 454 | 63 | 52 | 383 | 11 | [-1.155, 3.361] |

精定位／拟合对1×1净增加11对（+1.16个百分点），但区间跨0，且损坏52个原粗成功样本，不能声称该步骤对1×1有稳定改善。

| 阶段 | 有效数／总数 | 可用误差均值px | 总体均值px（无效为+∞） | 总体中位px | 总体P90px | 总体P95px |
| --- | --- | --- | --- | --- | --- | --- |
| 粗 | 952/952 | 3.218 | 3.218 | 2.875 | 5.289 | 6.039 |
| 精＋拟合 | 939/952 | 3.190 | +inf | 2.750 | 5.633 | 6.976 |

最终13个无效输出：6个`insufficient_selected_correspondences`、7个`insufficient_robust_inliers`；均计失败。其余939个结果有效，422个有效但误差>3px。13个无效中2个来自原粗成功样本。无效占位矩阵只配合valid=false存储，不当作粗变换fallback。最终P90/P95变差，也不能用成功数微增替代尾部误差分析。

## 本轮具体改变和保持不变的内容

- 真实K=1：原冻结A/R池按既定每样本日程生成，出接口只保留原有效结构分数最高者，同分按物理目标网格ID。进入图关系、注意力和选边的candidate_xy形状为[B,N,1,2]，不是4个复制点或先看四候选再按GT挑点。底层A/R构池仍复用原实现，未声称底层候选提案计算减少为四分之一。
- 真实H=1：网络只保留一行查询和一行固定偏好，最终概率为“1候选＋空项”两类，输出一个粗仿射；没有从原已训练四分支输出中挑一个。每源仍可拒配，不强迫唯一候选成为匹配。
- 独立训练：新模型／优化器从零更新状态出发。复用的是原正式**零步初始化数值**，确认原actual_updates=0、optimizer空；所有共享层和SAR适配器初值完全相同，仅queries/fixed_preferences取首行。没有使用原5000步新增模块或优化器，没有从冒烟继续。
- 原四分支及损失源文件未编辑。新独立适配将K/H常量变为维度；默认4×4下与原模型前向／损失／所有参数梯度逐元素相同。损失仅将null索引推广为K。温度、其余偏好、网络宽深、各损失权重、8／12px正负及模糊区、有效性和拟合阈值都保留。
- ε仍为0.1，H1时唯一分支的选边监督权重按原式自然变成(.9+.1/1)=1；几何只监督唯一有效假设，恢复规则不重复加权。职责分配与单查询监督覆盖随H1必然变化，未额外加入均衡、排斥或一致性项。
- 同一完整7912对／1976训练来源组、952对／238开发来源组、同增强、采样、固定单种子、batch2及训练监测8对。5000实际更新／7500循环上限，AdamW lr.001、wd.0001、betas(.9,.999)、eps1e-8、clip1、恒定日程、FP32／无AMP／不累积、foreach/fused=false均不变。
- 原冻结编码器、上下文、区域候选、DINO保持冻结，SAR适配器可训练范围不变。精定位使用同一已训练成熟64→128，而非后来共享128→256；原窗口16px/4px再4px/1px、温度.1、残差.5px、quality≥.5、分支内几何gate8px、后端2048提案、3px内点阈值、至少6内点和seed2026112902等不变。
- “一个假设”指学习生成器只输出一个全局粗槽；后端原RANSAC预算保持2048，没有把后端拟合也改成一次随机尝试。GT仅用于训练监督和离线评价，未进入推理查询／筛选／拟合。

## 工程与复现审计

| 检查项 | 结果 |
| --- | --- |
| 实际执行提交 | 18b15d5b2edd7d8c4ddd3944ee10d4378fb0ec8f |
| 主链循环／实际更新／自然跳过 | 5000 / 5000 / 0 |
| 独立新训练初始来源 | 原正式零步initial.pt SHA 88a67390bf46bd4be37c1bfc116898c725cae9f8ff59e6bc09284ec294fd35e1 |
| 采样与候选日程 | 5000条新日程与原4×4的样本ID、epoch、采样索引、A/R身份及完整4候选输入摘要逐条一致 |
| 训练覆盖 | 10000对呈现；7912/7912独立样本，1976/1976来源组；未访问列表为空 |
| 真实参数规模 | 627434个可训练标量，73个张量；只比原4×4少384个查询标量 |
| 查询梯度 | 5000/5000批有限非零 |
| 查询实际参数变化L2 | [0.8527074936848031] |
| 主要模块梯度 | 16组每组5000批有限非零；参数变化已逐项重算 |
| AdamW状态step | 73个状态，范围5000—5000；scheduler.last_epoch=5000 |
| 冻结与来源 | 原模块、教师及成熟定位器参数/缓冲完整摘要前后相同；权重来源和源码SHA不变 |
| 开发访问 | 只在零步、固定终点；同8对训练监测0/1000/2500/5000，无过程调参/选点 |
| 单元测试 | 6项模型/损失/语义/无效/置换回归通过；没有测试优化器更新。初始argsort参数拼写错误在0更新前修复，原失败日志以gzip无损保留 |
| 额外训练／回放／人工更新 | 0；无100次冒烟重复 |
| 保存与停止 | 零步/每500更新/固定5000终点/last均保存；每次保存重载完整状态摘要核对；服务器进程已退出，原仓库干净 |

独立只读核验还检查了所有952份开发阶段NPZ的真实K1形状与SHA，并利用既有4×4公共控制点／GT元数据重新计算粗／精误差和成功。此过程不构建优化器或运行模型。已有4×4开发结果只读复用，没有额外推理其他生成器。

运行时长为1477.901秒，包含零步评价、训练监测、保存与终点精定位评价，不等同纯训练kernel时间。单输出完整推理测得均值63.689ms/对，中位60.288、P95 96.791ms/对；峰值CUDA allocated 282.197MiB。批2按对摊销，共享编码，含原A/R构池、语义、1×1生成、旧投影及单分支定位/拟合，排除解码/GT/落盘。开发前已有固定训练监测8对完成细化；未另加开发预热对。原4槽总推理约142.683ms/对，但预热/时段/共享GPU负载不同，因此不作严格硬件加速比结论。 1×1终点评价在训练进程内执行，峰值显存包含仍驻留的优化器／训练状态，不与原独立冻结评价的显存直接作大小比较。

## 对“4候选和4假设是否必要”的判断

1. 1×1并未失去工作能力，精阶段54.31%，而且明显高于同查询/同偏好的原分支1。当前数据不支持“减少到1×1必然导致所有分支都更差”。
2. 原4×4的第2、第3固定槽仍高于1×1；第2槽高5.78个百分点（配对区间对应1×1−第2槽为[−8.40,−3.15]pp）。这表明原联合设计存在更强的固定输出，但第2/3槽偏好也不同，不能把该差值独立归因于候选数或假设数。
3. 4×4集合69.01%比1×1的54.31%更高，说明离线覆盖潜力更大；它不是实际最终单输出性能，不能作为已部署融合收益。
4. 本轮同时改变K和H，只能称联合删减消融。若要分别验证两项，需要独立的K4/H1与K1/H4对照；本轮没有自动运行这些实验，也没有额外训练选择器。

这些结论仅来自一个固定初始化/5000更新预算和同一开发集，不代表充分收敛或跨种子普遍必要性。名义共注册加人工扰动GT的残差精度限制、来源组不等于地理独立的限制沿用原协议。所有授权训练、评价、审计已结束，未继续增加更新或种子。

## 文件与命令

- [启动前锁定联合消融协议](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/docs/cardinality_1x1_protocol_20261203.md)
- [完整训练配置](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/configs/cardinality_1x1_20261203.json)
- [真实K1/H1模型配置](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/configs/cardinality_1x1_generator.json)
- [实际提交及源码SHA](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/run/execution_source.json)
- [零步来源及可训练参数](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/run/initialization_receipt.json)
- [独立零步检查点](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/run/initial.pt)
- [固定5000步检查点](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/run/endpoint_5000.pt)
- [完整最后状态](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/run/last.pt)
- [原始损失／梯度／计数日志](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/run/training.jsonl)
- [样本／候选日程与原top1索引](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/run/schedule.jsonl)
- [完整数据覆盖](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/run/data_coverage.json)
- [952对粗／精结果](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/run/evaluation/development_5000.jsonl)
- [逐对阶段坐标／mask／内点](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/run/evaluation/arrays)
- [独立核验、配对区间与主统计](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/analysis/summary.json)
- [与原4×4逐对对照](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/analysis/paired_results.jsonl)
- [通过的6项回归日志](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/checks/model_tests.log)
- [完整只读审计日志](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/checks/completed_audit.log)
- [服务器SHA、停止与10份远端过程检查点索引](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/remote_output_hashes.json)
- [979份下载文件一致性](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/download_verification.json)
- [原始控制台日志](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/cardinality_1x1_20261203/training.log)

实际服务器目录：`/mnt/sda/zhushihao/cardinality_1x1_20261203_18b15d5`。原reports/external和正式零步参考以既定只读来源连接。已执行命令：

```sh
/mnt/sda/zhushihao/Semantically-guided-disambiguation-matching/.venv/bin/python -u -m scripts.train_cardinality_1x1 --source-manifest execution_source.json
```

只读重算命令（不训练、不前向）：

```sh
.venv/bin/python -m scripts.audit_cardinality_1x1 --root artifacts/cardinality_1x1_20261203
```
