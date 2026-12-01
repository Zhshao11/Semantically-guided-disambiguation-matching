# 共享候选级128→256定位器训练适配：代码审查材料

基线提交：`974bb8c421e3b5bb2a8547c9518e2012d7d38cba`。本轮开始时本地HEAD为此版本、工作区干净；zzvr在同步提交前再次核验版本及改动，不覆盖额外用户修改。只实现适配模块、监督、受限训练入口和合成前后向审计；**没有创建优化器、没有参数更新、没有启动训练、没有读取训练/验证/封存数据集**。训练脚本默认`--phase plan`，配置`training_authorized=false`，`--phase train`也会在读取数据或创建optimizer前明确报错。固定版本后等待用户code review。

## 1. 审查入口与变更范围

| 位置 | 职责 |
|---|---|
| `configs/deferred_locator_training.json` | 两种适配状态、建议预算/损失、训练关闭、质量仅诊断等协议 |
| `sdgm/deferred_locator_adaptation.py:AdaptableSharedLocator` | 原共享定位器的独立子类；真实128/256查询、可训练参数集合、候选级forward |
| `sdgm/deferred_locator_training.py:stage_targets/supervised_loss` | 按当前真实查询窗口定义可达性、多正候选局部似然和连续坐标监督 |
| 同文件`candidate_diagnostics` | 每尺度覆盖、误差、改善/恶化、正候选集合及质量/误差分箱 |
| `sdgm/deferred_locator_protocol.py:frozen_inputs` | 冻结编码器一次导出真实raw特征，生成原A4候选；GT单独返回给loss |
| 同文件`evidence_control/compare_three_paths/comparison_diagnostics` | 证据置平/打乱、同locator与同池三路径接口、离线诊断，均不启动数据集评价 |
| `scripts/train_deferred_locator.py` | 默认关闭的A/B配对训练入口；显式实际更新/跳过计数、可恢复采样器、共同初值/日程 |
| `scripts/audit_deferred_locator_adaptation.py` | 仅加载既有结构/旧定位权重，在合成输入作有限反向，禁止optimizer构造 |
| `tests/test_deferred_locator_adaptation.py` | 新适配专项测试；由既有禁止optimizer的`test_deferred_review.py`自动纳入 |
| `sdgm/deferred_identity.py` | 仅增加适配策略身份核对，防止相同权重却混用质量策略/适配配置 |

既有`deferred_refinement.py`、`deferred_pipeline.py`、`deferred_geometry.py`、真实旧路径及其配置数学不变。新类继承原模块参数布局，初值可与原locator逐tensor核验。需要可微局部查询时，新类提供autograd-safe实现：不在softmax/where已经保存的bool张量上做原地修改。没有增加语义、关系图、仿射条件定位或整对拒配头。

## 2. 接口、特征和坐标链

```python
locator(F_o128, F_s128, F_o256, F_s256,
        source_xy, candidate_xy, candidate_valid,
        feature_geometry, source_context)
```

输入是冻结编码器实际输出：128的32通道层输出、256的16通道adapter输出。模块内部各自1×1投影到32维并L2归一化。不能先缓存新投影后的特征再训练投影。raw输入detach以保证梯度不会进入编码器。

- `source_xy[B,N,2]`、`candidate_xy[B,N,4,2]`，全为原图像素、xy顺序。
- `source_context`**只能**含`source_support`、`target_support`（原图bool[B,1,256,256]）及`source_valid[B,N]`；不接受GT、hypothesis或其他上下文字段。没有假设编号输入。
- `feature_geometry`必须是两尺度/两模态的真实几何。128：128×128、stride2、offset(.5,.5)；256：256×256、stride1、offset(0,0)。错误尺寸、通道、非有限有效坐标显式失败。
- 1≤B≤4，0≤N≤256，K=4；几何后端H≤4沿用既有边界。没有[B,N,K,H,2]。

```text
candidate_xy
  → 128真实局部查询：半径16原图px、间隔4px、81位置
  → 点积/固定温度.1 → masked softmax加权delta128
  → xy128 = candidate_xy + delta128
  → 围绕xy128重新查询256：半径4原图px、间隔1px、81位置
  → 加权软位移 + 旧残差头tanh×.5px
  → delta256，refined_xy = xy128 + delta256
```

返回`delta128/xy128/delta256/refined_xy[B,N,4,2]`、`refined_valid[B,N,4]`、`local_evidence`（两级cost/probability/查询中心/offset/采样掩码/几何）、`local_quality[B,N,4]`；另保留stage/final字段供现有流水线与监督读取。**delta256包含最终残差**，不是只返回软位移。输出无效时为安全0坐标但必须看valid；它不作为误差0的样本。原图/特征mask均要求完整双线性支持；未把图内解释成SAR物理可见。

128源位置不变，256目标查询中心来自真实128输出；不采用GT teacher forcing、不用GT搬运/对齐feature、不按假设重复定位。每候选每尺度只查询一次，chunk=48；顺序/身份/掩码保留。

## 3. 两种适配状态与公平性

| 状态 | 256两侧投影 | 128投影/估计 | 复制来的残差头 | 局部质量头 | 可训练参数数 |
|---|---|---|---|---|---:|
| A `projection256_only` | 训练 | 冻结 | 冻结 | 冻结，仅诊断 | 1088 |
| B `projection256_and_residual` | 训练 | 冻结 | 训练 | 冻结，仅诊断 | 6466 |

B允许**坐标定位头**适配新证据，第一版具体开放的是旧residual MLP；没有一并解冻128投影或质量头。这是范围明确的首版，不等同于“所有定位相关模块全部适配”。A/B state_dict初始值相同、参数存储独立，使用相同新256私有seed2026113013、相同原定位checkpoint；不会从冒烟或另一模式继承优化器状态。

A可以回答“只适配新增256投影、保留旧残差头，是否足够”；B与A比较残差头适配的增量。**128在两组均冻结**，其损失/误差是监测项；它不提供本轮可训练梯度。若仅有128可达、256无可达监督，必须跳过更新，不能把它算作一次优化器更新。

每模式训练一个共享定位器，之后用同一checkpoint比较single/early/late；不是每路径训练一套。A/B配对训练也不是结构/区域候选A/R训练，本轮无R、模块二或语义权重。

### 质量的明确策略差异

本轮`quality_policy=diagnostic_only_neutral_fit_weight`：保留冻结旧质量输出作分析，但它既不决定候选valid，也不进入局部loss、候选选择排序或鲁棒权重。为兼容既有三路径`local_score`接口，新适配器对有效候选返回1，对无效返回0。既有pipeline中的0.5检查仍在原处，但不会过滤任何支持有效的新适配候选；后端采用统一中性权重。这个策略对三条新路径及两个适配模式都相同。

这是**新适配协议与上轮冻结定位器协议的明确差异**，不能将相对旧版本的所有差值归因于训练。真实`legacy_reference`与原冻结类的0.5数学未改。正式对照必须用新adapter同协议的未训练起点作为诊断参考，不能混用旧质量门结果。适配策略被写入locator.config，并在回放构造期核对，避免同参数/不同策略混用。

## 4. 候选独立监督与可达性

每尺度使用当前输入候选中心`x_l`，标签位移为`y* - x_l`。128用原候选中心，256用实际xy128（仅生成标签时detach，不改前向查询中心）。从不根据“哪个槽最好”强制其它可达槽为负；一个源点多个局部候选窗口覆盖GT时，全都作为该尺度正候选独立监督。

`stage_targets`的可达掩码必须同时满足：

1. 输入候选/源有效，GT监督有效且有限；
2. GT在该候选**实际查询方形窗口的闭边界**内；不是按欧氏半径另造capture标准；
3. GT处原图mask和投影feature-mask具有完整双线性支持；
4. GT在当前局部查询格点上的双线性插值stencil，所有非零权重顶点都真实有效查询。

仅“窗口存在某个有效点”不能代替第3/4项。GT窗口外记为当前尺度不可达、跳过该尺度损失；**不会因此使推理candidate_valid失效**，也不永久标错。128不可达但256窗口可达时，256仍可独立监督，不要求两尺度mask相与。预测坐标自身变无效也不能让模型逃掉本尺度监督：可达性不看预测误差/输出valid，坐标loss使用安全保存的未mask预测坐标；下一级前向仍依真实支持valid决定能否查询。

局部分类采用GT在实际离散查询方格上的**双线性概率标签**（最多4个非零顶点），既精确描述当前网格量化，又允许连续GT。不是将窗口外GT截到边缘，不扩大正半径。局部NLL用真实cost/固定温度重算稳定log_softmax，不能用`clamp(prob,1e-8)`造成极低GT分数的梯度饱和。辅助连续坐标损失为SmoothL1(beta=1原图px)，分别监督128实际预测以及256含残差的最终预测。

```text
L_l = mean_pair(mean_all_reachable_candidates(NLL_l + .25*coordinate_l))
L = L_128 + L_256
```

每对先对所有可达查询/候选平均，再对有监督影像对平均；无监督pair不占零权重，空批返回有限零并跳过更新。参数更新资格只由256可达数决定。GT无效/NaN padding在运算前安全清理，不让`NaN*0`污染loss。teacher/GT/目标位置均停止梯度。质量没有额外BCE。

双线性GT似然只是本轮可审查的设计选择；用户引用的多假设粗到细/TAR工作可支持设计方向，本文未联网核验原文页码，也不据此声称等同实现、有效或新颖。

## 5. 训练入口（本轮未执行）

`train_deferred_locator.py --phase plan`只打印协议，默认配置关闭。只有后续审查通过、显式修改授权配置并传`--phase train`才会读取数据/创建优化器。本轮没有执行该分支，也没有创建optimizer来做“测试”。

建议起点（**待审查，不是调优结论**）：每组5000次实际更新、循环安全上限7500；batch2、每对从原144源点私有采样24点；两组共同日程；AdamW lr3e-4、weight_decay1e-4、betas(.9,.999)、clip1、恒定学习率。与旧原生256 OS训练增强完全一致；候选是冻结原结构A4全池，不注入GT位置、不根据路径筛训练候选。假设池及拟合器不在定位训练梯度图中，也不在训练时调用。

训练前只读OS train family清单并核验freeze_receipt、原始影像摘要；无val/test入口。输入底图的细精度仍未认证，生成的GT是**名义底图关系+合成扰动**，不能解释成真实光学–SAR精度监督已经达到1px。正式数据/论文评价协议仍待确认。

- 每批只执行一次冻结编码/A候选生成，两个模式使用完全相同的raw特征、源点、候选、增强与GT。
- 两组均完成forward并检查共同skip资格后，才允许各自backward；全部梯度检查通过后才执行两个optimizer.step。若两组skip分歧，明确失败，不各自改变更新预算。
- 日志/检查点保存`iterations`、`optimizer_updates`、`skipped_updates`；这里optimizer_updates是**每组各自已执行的更新数**，两组同时推进；真实step成功后才计数。上限未完成预算则保存completed=false，不改阈值或预算。恒定LR，不含按循环误推进的scheduler。
- `Schedule`用私有generator保存epoch、数据顺序/cursor、查询采样state；checkpoint保存两组模型/optimizer、Python/NumPy/Torch/CUDA RNG、原始配置、初值/冻结摘要、实际来源文件SHA及日程链式SHA256。
- 恢复严格核对配置/来源/冻结初值，日志必须连续到检查点iteration，截掉中断后尾部；不根据验证恢复最佳点。checkpoint临时写入后原子replace。
- 运行中审计encoder/原legacy/两组各自冻结参数和buffers未变、冻结梯度None，源文件未变。

**尚未用真实optimizer更新核验连续训练 vs 保存重载续训的一致性**；本轮禁止更新，因此只测模型forward/backward重载及采样器重放。正式训练前应另行授权小样本真实更新冒烟，验收resume、数值和峰值资源；不能拿本轮只读测试代替。

## 6. 三路径/证据消融与离线指标接口

`compare_three_paths(prepared,pool,locator,locator.config,...)`对三条路径使用一个locator、同一个CandidateBank和同一个早/晚初始pool；对完整config做精确比较，所有候选/矩阵/ID/阈值/预算沿用原协议。

- single只激活同A池最高结构候选；early在128前按固定粗规则选唯一解释/每源候选；late保留原假设到256后竞争。
- `evidence_control`提供`unaltered`、`flat`、`spatial_shuffle`。置平保留相同单位向量；打乱仅在每图每尺度**有效SAR格点**内独立置换，使用私有固定seed。原图、mask、CandidateBank、ID及pool不变。不按GT对齐或筛位置。
- `candidate_diagnostics`报告两级可达候选数/分母与率、至少一个候选可达源点覆盖、outside_window与无效支持、候选误差中位/P95/均值、改善/恶化/不变计数及共同有效分母；保存多正候选bool集合，不把无效输出当0误差。
- `comparison_diagnostics`只在完成推理后读取GT：分路径/逐pair记录资格率、失败原因、quality/error/reachability分箱与拟合成败。最终配准RMSE由外部已固定完整协议传入，不用训练源点误差冒充；不传则成功率保持None。全部拒配计入分母，不能只算quality通过子集。
- 完整独立计时使用原`run_images`并传同adapter；`run_prepared`中的增量timings明确不含编码，不与完整成本混用。本轮只做合成工程诊断，不运行实图三路径精度比较。

## 7. 验收命令与证据

在zzvr仓库根目录：

```bash
PYTHONPATH=. .venv/bin/python scripts/train_deferred_locator.py --phase plan
PYTHONPATH=. .venv/bin/python scripts/test_deferred_review.py
PYTHONPATH=. .venv/bin/python scripts/audit_deferred_locator_adaptation.py \
  --device cpu --output reports/NEW_REVIEW/cpu
PYTHONPATH=. .venv/bin/python scripts/audit_deferred_locator_adaptation.py \
  --device cuda:6 --output reports/NEW_REVIEW/cuda
```

专项入口/审计入口均对`torch.optim.Optimizer.__init__`设置硬禁止；不运行会创建优化器的全量历史测试。测试临时序列化的是未更新的随机fixture state，并非训练权重；实际审计只在内存BytesIO重载state，不写.pt文件。

覆盖：真实两级特征、连续坐标与位移累计、GT在方窗边/角、孔洞/stencil缺口、非法shape/几何、无效NaN、多个正槽、不永久删除不可达候选、独立尺度可达、只128监督不能算更新、稳定NLL低分梯度、两组梯度集合、参数/buffer零变化、chunk/槽重排/单有效槽一致、模型重载前后forward/backward一致、私有sampler续接、GT不进推理、原A池逐位一致、低quality不再硬拒、三路径复用、证据对照改变局部坐标，以及原回放/旧系统完整回归。

真实权重审计只加载原结构epoch30与原shared_refiner文件，各SHA沿用上轮已审查值；输入为随机图+已知roll，候选是**明确人工构造的局部训练fixture**，不可声称A候选覆盖性能或实图配准结果。两模式相同初值、相同16源×4候选，只有forward/backward；对新256梯度及B残差梯度作有限性检查，实际state_dict前后不变。另用解析随机平移特征测试置平/打乱的响应，仅证明读取了证据，不证明它改善了精度。

证据路径：`artifacts/shared_locator_adaptation_review_20261201`。最终通过数量、实际参数摘要、CPU/GPU可达数及证据变化值见下方交付记录；逐参数梯度和候选NPZ保留原值，不以定性描述替代。

## 8. 审查重点与未完成边界

1. 检查`stage_targets`的闭方窗、双线性格点顺序/非零支持和逐尺度独立mask；它与概率分布loss的对应比单纯shape检查更重要。
2. 检查256位移含残差、累计原图单位、第二级中心来自真实xy128；GT只进标签。
3. 检查A/B仅差residual解冻、参数初值/输入/更新日程一致；128完全冻结和质量仅诊断是明确首版限制。
4. 检查`local_score=valid.float()`对候选排序/拟合权重的中性兼容语义，并确保与原冻结版本比较时不混淆质量策略差异。
5. 训练入口的真实optimizer/恢复分支尚未运行；仅源码实现和不更新测试，不承诺已经可完成5000次真实更新。
6. 新256投影仍未训练，旧头适配也未完成；合成反向通过不是定位精度/收敛/晚选有效性证据。训练/验证底图精度与正式论文协议未确认。
7. 没有真实训练后checkpoint、验证成功率、family区间或完整实图耗时，本轮不补占位数。没有新语义/图/仿射条件/整对拒配模块。

**完成固定提交后停止，等待代码审查；不自动启动冒烟更新或正式训练。**

## 9. 最终工程验收记录（固定版本配套证据）

- `tests_delivery_fixed.log`：**101 passed，1个第三方pytest插件弃用警告，17.83秒**。原71项回放/旧路径/基座回归继续通过，新增30项定位适配与训练入口数值测试。
- `delivery_cpu/audit.json`和`delivery_cuda/audit.json`均passed；两组各23个256可达监督候选，梯度有限，实际权重/统计量前后摘要一致，optimizer_created=false、optimizer_updates=0。
- A、B初始state_dict摘要相同：`6688c1b6635d12c0652960310415f85e705c74cac7c7637f0dbd87a321cccb4e`；新256投影仍是初始未训练版本。A1088参数、B6466参数；实际B残差层权重和bias均获得有限非零梯度（见逐参数原始norm）。
- CPU合成loss12.46537，GPU13.02883。CPU/GPU分别生成设备随机输入，**不是同一输入跨设备数值一致性测试**；每个设备内A/B输入/参数相同、loss相同。这个loss不是训练收益或注册精度。
- 证据对照在同一64个有效解析候选上：置平相对原证据的坐标变化均值3.63548px、最大7.92301px；空间打乱均值4.74933px、最大10.48252px。仅表示推理坐标响应证据，不能解释为置平前真实配准更准；完整配准成功率未开展。
- 保存了每模式两级位移、坐标/valid、可达mask、局部质量与合成GT到`synthetic_candidates.npz`；冻结外部参数摘要、两组完整参数契约、逐参数梯度、单次前向/反向计时在audit.json。计时明确只覆盖单次合成forward+loss/backward，无预热，**不能当完整推理成本**。
- `review_source_sha256.json`和各device的`source_sha256.json`与实际源码逐一核对；`workspace_and_freeze_receipt.json`核对原共享定位器、旧系统/后端及配置均未改。`artifact_sha256.json`覆盖证据文件；不包含自身摘要。

失败/修补记录保留：首轮92通过，加入回放策略绑定后93通过，稳定log-softmax/离线评价记录后95通过，证据响应/契约边界等后98通过，未屏蔽预测梯度后99通过；最后加入两batch与空query时，一条测试错误地要求“GT不可达就应使所有候选失效”，实际第四候选仍在mask孔洞外、应保持有效。仅修正该断言，不改网络或阈值；失败日志`tests_delivery.log`（100通过1失败）和修复后101通过日志均原样保存。

审查状态：实现与本轮允许的零更新验收完成；**真实优化器更新冒烟、完整续训一致性、实际收敛、正式实图评价尚未执行**。完整固定提交哈希和改动文件以outputs中的`release_receipt.json`及交付消息为准。停止等待审查。
