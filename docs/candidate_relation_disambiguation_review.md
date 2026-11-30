# 模块二代码审查包：候选关系消歧与多仿射假设

> 本文保留首版静态审查阶段的记录；后续获授权的更新计数／日志补丁及真实训练冒烟见 `docs/candidate_relation_smoke.md`。首版“零更新”只对应原审查交付，不代表后续冒烟状态。完整训练仍未启动。

**状态：仅实现、合成前向／反向、单测和训练入口；没有创建优化器、没有参数更新、没有生成训练权重。等待用户代码审查，通过后才允许训练。** 本文描述的是待验证工程方案，不是有效性或创新性结论。

## 1. 已核实的原始调用链与冻结身份

本轮基于提交 `04d86aa687fe18e6423713aad88d943e6d02c9e5`。原有 `sdgm/matching_foundation.py`、`local_refinement.py`、`multicandidate_geometry.py`、`coarse.py` 及数据／评价脚本未改动。

原链路（`sdgm/matching_foundation.py::run_matching`，整个入口有 `@torch.no_grad()`）：

```text
frozen_pyramid
  ├ optical/sar实际stride2/4/8特征；coarse128通道、32×32
  └ scores[B,144,1024]，L2描述子点积/0.1
       ↓ generate_candidates
A: spatial_candidates(count=4,NMS=24px)
R: StructuralRegionRouter → first2结构+2融合；候选分数仍为基础结构logit
       ↓ 原diverse_hypotheses：4096提案，最多8个几何解释
全部4候选经共享LocalEvidenceRefiner
       ↓ 原choose_after_refinement：局部证据+几何选择／拒配
robust_affine：2048次、3px内点门槛、3轮重拟合、seed+1
       ↓ SAR逆向查询重采样 → 原评价脚本的17×17探针RMSE
```

结构前端：epoch30，SHA256 `40aefd473566fa5c14557b9d9198bf26e8b2b753b35cb435bda589b28b6f19bc`。

R固定为已训练学习区域5000步终点：`reports/structure_region_training_20261129/training/region_learned_step05000.pt`，SHA256 `02c4969d0219b4cc8fb169f68d515fc0c4bd1e4c41f14fdf69f15f4f2cf34ee3`。R中间分区、区域兼容、融合分数和候选来源均不输入模块二。

共享基础定位器：`reports/matching_foundation_20261129/training/shared_refiner.pt`，SHA256 `67c97608d8251a22435ebfd1c83ae0f2fa566a0ae38f6e9658cfc1657ffd3b68`。真实stride4/2特征，查询窗口、残差和质量头不变。原始上下文模型仍由foundation配置核验；本轮不使用B候选，但原关闭路径可原样调用它。

开发评价仍是952对／238个来源family、固定扰动和有效任务域，相对合成标签；OS最终测试和UBCv2封存。本轮完全没有运行数据集评价或选参。

## 2. 新调用链与适配位置

`sdgm/relation_foundation.py::run_relation_matching`：

```text
关闭 enabled=False → 直接return原run_matching（没有重新实现原路径）

开启，A/R任选但模块二共用一个实例：
冻结frozen_pyramid → 原generate_candidates（候选坐标／顺序／基础logit保留）
  ↓ frozen_relation_inputs（只取共同结构证据）
共享节点编码 → 一段2层候选图 → 4候选+null初始logit
  ↓ detach初始logit → 私有显式RNG → 最多256次三点仿射
支持／退化／去重 → 最多4个竞争全局假设
  ↓ 同一个几何条件头 → rank和quality
quality≥.5的有效假设中选一个rank最大项
  ↓ 仅该假设下，每源点5类argmax，null或无效即拒配
选定的候选坐标输入原LocalEvidenceRefiner（K=1，按原chunk拆分内存）
  ↓ 保留原native支持与local confidence≥.5门槛
一次原robust_affine（数学、阈值、seed+1完全不变）
  ↓ 原SAR重采样数学
```

模块二替代原 `diverse_hypotheses` 和 `choose_after_refinement` 位置，不重复原选择流程。临时仿射不作为最终结果；没有对4个假设分别运行后端再择优。基础定位只在已选对应上运行，沿用原公式；逻辑后端至多一次，内存chunk不是重复尝试假设。

拟合权重使用模块二所选候选在5类条件softmax中的概率，**不与局部质量、结构分数或区域分数相乘**；局部质量仅沿用原0.5资格门槛。原始结构logit另存 `candidate_structural_logits`。局部定位后不重新比较旧4候选或其他假设。

无数值有效假设／全部未过质量／全部选null分别有明确reason，`final.valid=False,matrix=None`，不把安全占位身份矩阵作为结果。若局部定位或最终拟合失败，使用原后端失败reason。

## 3. 接口、坐标和有效性

入口 `CandidateRelationDisambiguation.forward` 无GT参数：

| 输入 | 形状／含义 |
|---|---|
| source_xy | B,N,2，源原图像素中心 |
| candidate_xy | B,N,4,2，目标原图像素中心 |
| candidate_logits | B,N,4，原基础结构logit |
| source/candidate_features | B,N,128 / B,N,4,128，冻结结构特征 |
| source/candidate_valid | B,N / B,N,4，native有效域权威掩码 |
| source/target_image_hw | H,W或B,2；两侧可不同尺寸 |
| sample_ids | B个稳定样本ID |
| sampling_context | 明确的JSON对象，或长度B的逐样本JSON对象列表 |
| hypothesis_replay | 可选固定池：affine[B,4,2,3]与valid[B,4] |

`frozen_relation_inputs` 通过现有 `sample_native_map` 查询stride8两侧结构特征，采用原半像素／align_corners=False／border扩展约定，再L2归一化。源有效性是 `sample_support(original_source_mask,source_pixel_xy)`；目标候选valid由原候选生成器决定。**图邻域不足、无候选的邻点或粗特征支持不足都不额外拒绝源点。** 声明有效的非有限／越界坐标是输入契约错误并抛异常，不静默收窄任务域；无效占位值可为NaN，会在前向中清理。

坐标特征归一化为 `2*(xy+.5)/(W,H)-1`；节点和图边使用各自图像归一化坐标，几何残差、支持、正候选、去重和误差标签一律为原图像素单位。临时矩阵方向是**源→目标**。

输出包含要求的 `relation_features[B,N,4,128]`、`initial_logits[B,N,5]`、`hypothesis_affine[B,4,2,3]`、valid/rank/quality[B,4]、`conditional_logits[B,N,4,5]`、全局selected_hypothesis[B]、逐点selected_candidate[B,N]和selected_valid[B,N]。另外返回所选条件概率、固定池支持统计／采样索引／诊断。

无效候选logit是`-inf`；每个查询的null始终有限。无效假设rank／quality为`-inf`，其条件分布安全退化为四个`-inf`加null=0。矩阵占位为身份变换但valid=False。不会对全无效集合做softmax。

**K=4与H≤4没有编号对应。** 单个仿射允许各源点选择不同候选编号，四个假设是同一全局仿射的竞争解释，不是四个运动区域。

## 4. 图结构与评分

两侧独立线性投影128→32后归一化，节点输入为两投影、差、乘积（共128维），基础logit/10、同源有效候选平均分差/10、两侧归一化坐标4维及valid标记，共135维，再MLP→128与LayerNorm。没有候选编号／假设编号嵌入，没有候选专用打分器，没有BatchNorm。

在原像素源坐标上对有效源点建立最多8邻点kNN，不含自身，距离并列使用稳定排序。只构建源邻接，每条源边上的候选组合最多4×4。边输入为归一化Δsource、Δtarget，不用刚体距离／角度相等硬门控。

每层先汇总同源候选竞争上下文；跨源消息先在单个邻源点的有效候选中平均，再在有候选消息的邻源点中平均，避免邻源点候选数量隐式改变权重。最后MLP残差+逐节点LayerNorm。两层构成唯一图阶段，后面是共享MLP条件头，不是第二个图网络。

初始候选共享Linear评分，null由同源集合上下文评分。null仅表示“这4候选中无满足正确性标准的项”，不表示不可见或假设错误。

条件头输入关系节点、初始logit、残差向量／范数的固定尺度裁剪项及tanh项、8维假设统计；残差尺度8px，裁剪±32（范数0..32）。候选logit残差更新；null输入同源条件集合均值、初始集合上下文／null和假设统计。假设级头聚合候选再聚合源点，产生不同的rank和quality；没有假设槽位特征。quality≥0.5仅为固定未校准决策，不解释成校准概率。

## 5. 离散假设组件与固定默认值

配置完整保存在 `configs/candidate_relation_disambiguation.json`；以下是待验证工程初值，不由本轮验证集选择。

| 项 | 默认与依据 |
|---|---|
| Hmax / 尝试上限 | 4 / 256，用户固定首版预算；退化尝试也消耗预算 |
| 探索混合 | 0.25，分别混入源点非空概率和候选条件概率 |
| 支持门槛 | 8px，与当前候选正确性口径相同，独立于最终3px成功阈值 |
| 最小唯一源支持 | 4；不额外强制跨多个覆盖格 |
| 覆盖格／每格cap | 两图4×4，cap4；固定计数尺度，不要求等面积 |
| 去重锚点／距离 | 源图3×3全图固定锚点，投影RMS距离<2px判重复 |
| 重复点阈值 | 归一化欧氏距离≤1e-6 |
| 近共线阈值 | 归一化三角形面积<1e-5，两侧均检查 |
| 秩／条件数 | 最小设计奇异值≤最大值×1e-8，或cond>1e6拒绝；两侧均检查 |
| 线性近奇异 | 归一化线性部分min singular<1e-6或cond>1e6拒绝 |
| 比例／旋转先验 | 不设强尺度／旋转上下限；只做数值退化检查 |
| 质量／排序标签 | control投影RMSE，τ_quality=3px、τ_rank=3px |

源／目标各用自己的半像素归一化矩阵，三点求解后 `inverse(N_target) @ A_normalized @ N_source` 转回像素仿射。检查非有限、重复、近共线、秩、条件数、线性近奇异。对外float32矩阵会先量化，再以同一精度转double进行支持／去重统计，保证固定池保存回放一致。

随机种子为规范JSON `[global_seed,str(sample_id),explicit_context]` 的SHA256前8字节小端整数；建立私有NumPy PCG64。不依赖Python hash、批次号、全局NumPy／Torch随机状态。全局种子2026113001。源码明确detach初始概率；离散采样、解算、统计、排序、去重均无梯度。

支持残差为每源点4个有效候选的最小残差，≤8px最多计1票。可用源格集合为存在至少一个有效候选的native有效源所占格；可用目标格集合为这些源的全部有效候选所占格。每个支持源在源格计一次，并在最近有效候选的目标格计一次。

若两图可用格分别为Gs、Gt，支持计数n_s(c)、n_t(c)：

```text
coverage_m = count(available cells with ≥1 supported source) / count(available cells)
balance_m  = mean_{c in Gm}(min(n_m(c),4)/4)
balanced_support = (balance_source + balance_target)/2
```

分母为空时为0。支持在同源多个候选之间不重复计票；目标重复副本不扩张格集合。统计另含支持分数、平均／中位残差的tanh、soft-support和可用源比例。

排序固定为：balanced_support降序 → 唯一源支持数降序 → 支持残差中位数升序 → 原尝试序号升序。按固定源锚点投影RMS距离贪心去重，最多4个，不复制凑满。不用参数距离或三点索引去重。

## 6. GT损失、归一化与梯度

GT只进入 `sdgm/candidate_relation_loss.py::relation_loss`。独立传入GT affine、query_supervised、固定control_xy及其native源／GT目标支持掩码。损失再次检查源／GT目标图内及有限性。

候选GT距离≤8px且valid形成多正集合；非空时监督该集合概率之和，为空时监督null；GT无效／图外／原任务监督不成立时忽略，不改成null。

初始、条件分数用相同候选正集合。条件查询先平均，再对该样本有效假设平均，最后样本平均；rank／quality也按有效样本平均。初始项先查询平均再样本平均，防止查询／假设数多的样本被放大。

控制点默认全源图17×17，再按GT定义的有效任务域裁去不合法支持。误差计算使用所有剩余固定控制点，不用生成假设的3点。rank target是softmax(-RMSE/3)，quality target是RMSE≤3。仅1个有效假设跳rank仍保留quality；全坏假设quality标签全0，无假设只跳几何项、保留初始监督。该质量标签不是最终后端成功标签。

总损失：`L_init + L_cond + 0.5 L_rank + 0.5 L_quality`。权重固定未搜索。无任何查询或控制几何监督时返回可微0和skip_update=True。

网络节点／图／初始头／条件头／假设头可反传；条件头能回到关系特征和初始logit。输入冻结证据全部detach。假设矩阵、索引、采样概率进入离散路径前detach。**rank损失不通过普通反传训练离散采样器**；初始评分主要靠直接候选监督。

## 7. 准备但不执行的入口与消融

```bash
# 无数据读取、无优化器、无权重写入；默认也是plan
PYTHONPATH=. .venv/bin/python scripts/train_candidate_relation.py --phase plan
# 仅展示所选消融配置，不执行实验
PYTHONPATH=. .venv/bin/python scripts/train_candidate_relation.py --phase plan --ablation no_neighbor_graph
PYTHONPATH=. .venv/bin/python scripts/train_candidate_relation.py --phase plan --ablation no_geometry_conditioning
PYTHONPATH=. .venv/bin/python scripts/train_candidate_relation.py --phase plan --ablation nonlearning_multi_affine
```

`--phase train`仅准备代码，当前配置 `training_authorized=false`；授权检查位于加载数据、创建优化器、创建目录之前。本轮不执行训练。待审查通过另行明确授权／锁定正式训练预算；当前5000步、batch8、AdamW1e-3等只是入口工程默认，不表示已批准执行。

未来训练只更新同一个模块二；每样本按稳定私有种子以固定0.5概率取A或R候选，原样共用数据顺序／epoch增强。训练上下文含显式epoch/update，与sampler完整游标／permutation、Python／NumPy／Torch／CUDA状态共同存档并可恢复；已有R／结构／定位器不入优化器。未来训练直接调用模块二和损失，不调用no_grad完整推理入口。

`prepared_four_way` 提供A原选择、R原选择、A共享模块二、R同一共享模块二的可调用入口，不自动读取数据或调度实验。

消融通过统一配置overrides：

- no_neighbor_graph：保留节点编码、同源集合更新，两层不取邻点消息。
- no_geometry_conditioning：条件logit精确等于初始logit，假设聚合不读条件节点；rank／quality仍可读统计，明确只关闭几何条件候选重评分。
- nonlearning_multi_affine：基础结构分数引导同样256次采样，固定几何支持排序；8px几何支持内用原结构分数选择，外侧null。支持有效池视为基线合格（quality logit0，即0.5），这是启发式资格而非学习概率；一次相同后端预算。

`hypothesis_replay` 接口在学习／非学习两条路径均可用：固定池不重采样／不改槽序，重新核验数值与支持、重算统计。保存方负责记录sample_ids、候选／mask版本、sampling_context和affine/valid，禁止将GT假设作为推理池。置换测试固定物理池；不声称相同随机数作用于置换索引产生相同物理抽样。

## 8. 测试、审计和失败修复记录

实际在zzvr现有Python3.10 / PyTorch2.11.0+cu128环境执行。CPU和GPU合成审计只读取已有权重，不读取实际数据集；随机影像检验实际A/R冻结候选接口，人工连贯候选／固定池检验各网络头梯度。它们不是性能验证。

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python -m pytest \
  tests/test_affine_hypothesis_pool.py tests/test_candidate_relation_disambiguation.py \
  tests/test_relation_foundation.py -q
# 56 passed
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python -m pytest -q
# 179 passed；28条环境／既有rasterio警告
PYTHONPATH=. .venv/bin/python scripts/audit_candidate_relation.py \
  --device cuda:6 --output reports/candidate_relation_review_20261130/final_cuda
PYTHONPATH=. .venv/bin/python scripts/audit_candidate_relation.py \
  --device cpu --output reports/candidate_relation_review_20261130/final_cpu
```

输出目录若已存在会拒绝覆盖；复测需新目录。测试包含空批次／空点、<3源、全／部分无效、不规则孔洞边界、无邻域／假设／质量过关项、独立仿射与非等尺寸归一化、唯一计票／覆盖cap、锚点RMS去重、混合候选槽的多解释、采样预算、批次隔离、置换、回放、保存重载、多正集合／null、无GT监督、全坏质量、单H跳rank、梯度边界、原A/R完整关闭回归与一次／零次后端调用。

真实开发失败均保留日志，不省略：

1. 早期合成前向中PyTorch stable argsort要求关键字`dim`；已改为`argsort(dim=-1,stable=True)`，未改变kNN数学。
2. `tests_attempt1.log`：44通过、1失败。回放统计误差约1.4e-7，原因是支持统计基于双精度原矩阵而输出池保存float32。已统一到公开矩阵精度再统计，固定池回放精确一致。
3. `tests_attempt2.log`：47通过、5失败。集成测试夹具误尝试给只读property `source_pixel_xy`赋值；改为只设置原有 `source_feature_xy` buffer，由现有property推导原图坐标。生产基座未修改。
4. `tests_attempt3.log`：56通过。全仓回归179通过。以上均无优化器或参数更新。

审计JSON记录新模块state_dict前后哈希、已有结构／上下文／R／定位器参数与buffer前后哈希、文件哈希、所有新组件梯度范数、采样数／保留池和资源测量。已有参数梯度全部None，新模块state_dict未变。参数与统计量冻结不靠requires_grad标记猜测，而用完整state_dict和实际梯度检查；原context／locator推理flags保持基座约定以免改变CUDA舍入路径。

## 9. 资源与已知限制

明确上限B≤16、N≤256、K=4、邻点≤8、H=4、尝试≤256。源kNN按最多32源chunk计算[B,chunk,N]距离；候选边逐邻源处理[B,chunk,4,4,D]。不存在[NK,NK]候选注意力矩阵。条件特征最多[B,N,4,4,128]，所有循环和临时形状有显式界限。训练autograd仍会保存消息激活，不声称显存与源数无关。

审计入口提供2次warmup、5次完整模块推理（含CPU离散采样）耗时，CUDA同步及峰值allocator，另记录进程RSS high-water。CUDA峰值包含常驻冻结权重、输入和现存梯度buffer，不是纯增量临时显存，也不是训练峰值；CPU RSS含权重加载。逐次真实值见审计JSON和本轮REPORT，不能拿随机影像耗时当完整匹配或数据集评价耗时。

当前明确限制：

- 新模块未训练，rank／quality／null随机初始化，输出不能用于性能结论；0.5质量阈值未校准。
- CPU NumPy离散解算引入CPU/GPU同步，首版优先可复现性和可审计性，未做向量化优化。
- 固定256次随机搜索可能漏掉合理解释；只保留4个是固定预算，不保证保留正确全局解。
- 源kNN与候选集合均值没有一般仿射不变性的保证，也没有区域语义或物理可见性建模。
- 平分数argmax与排序用稳定槽顺序解决并列；评分网络的候选等变／假设不变不等于并列最终选择的唯一物理不变性。
- 回放矩阵可核验数值／支持，但仅凭矩阵不能证明其未由GT构造；实验记录仍需绑定生成池来源。
- 当前冻结基础定位器原由A/B候选训练，本轮不适配它。启用模块二后先选后局部定位，是本次指定的首版流程，不复刻旧路径的“全部候选精定位后再选”。
- 没有改动基座数学主体、候选接口或监督协议；新增的模块二候选集合／几何控制点损失独立存在。无其它规格偏离；固定空间门控及研究型精定位均未加入。

完成本次审查交付后停止；不自动进入训练或验证实验。
