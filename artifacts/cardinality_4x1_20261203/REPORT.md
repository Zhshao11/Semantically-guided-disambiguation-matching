# 4候选×1假设受控消融：实现及零更新审查交付

已实现真实K=4、H=1，保存未训练初始化，并完成工程回归。**优化器对象0、更新0、真实训练循环0、完整开发集评价0、封存测试/UBCv2读取或运行0。** 当前训练及完整评价配置均关闭，交付后停止等待代码审查；没有4×1成功率或效果结论。

审查代码提交：`ba0fcc2992ffaa04f4db1fcf5560c8e67fa7eb4a`；起点：`c912dfc220f5fd8cf2b4cedb22e2b90e882290fa`。最终交付提交见Git及独立输出目录的DELIVERY.json。目录沿用本轮启动时的20261203命名。

| 设置 | K | H | 本轮状态 |
|---|---:|---:|---|
| 独立1×1 | 1 | 1 | 只读审计其零步、源码、历史日程与报告；未继续训练 |
| 本轮4×1 | 4 | 1 | 真实单查询、五类选边含null、单槽仿射；零更新准备 |
| 原4×4 | 4 | 4 | 数学源文件不变，原前向/损失/梯度回归；未重训 |

## 源码审计表

已阅读实际`outputs/cardinality_1x1_20261203/REPORT.md`、`docs/cardinality_1x1_protocol_20261203.md`、关联配置、零步包及5000行历史日程。历史独立1×1执行提交为`18b15d5b2edd7d8c4ddd3944ee10d4378fb0ec8f`，不是其交付提交。原4×4正式执行为`975e9de449b2a24202ba8ff7da6a7d2a922acd8a`。本轮没有把这些历史效果重新当成新实验结果。

| 审计项 | 1×1实际行为及文件/函数 | 4×4实际行为及文件/函数 | 4×1复用方式 | 必要修改及不可消除差异 |
|---|---|---|---|---|
| 四候选生成 | `Runtime.inputs`先调用`frozen_relation_inputs`得到完整A/R池，再`top_one_inputs`截取 | `FormalRuntime`输入沿用同A/R四候选池 | 完整复用`matching_foundation.generate_candidates`与`relation_foundation.frozen_relation_inputs` | 不改生成、排序、NMS或有效性；只取消top1截取 |
| 排序、去重及有效性 | top1按原有效结构分数最高选；同分按物理目标网格(y,x)ID，不保证是原槽0 | A为原结构分数逐次argmax、24px NMS；R保留2个结构前缀再以结构区域路由全网格补2个，返回分数仍为原结构分数 | 保留原列表顺序、掩码、坐标、特征、分数和物理ID，不再次排序 | R四槽并非简单全局分数降序；不足四个有效槽时原无效槽保持无效，不复制补足 |
| 纯结构的实际含义 | A只看原结构分数；R含已训练、冻结的结构区域路由 | 同左；候选生成不接收DINO或SAR语义适配器输出 | 同左，未换检索器 | “纯结构”不等于只允许A；若改成A-only将破坏与独立1×1的对照，本轮没有这样改 |
| 源点、候选身份 | 原生32×32目标网格、stride8、offset3.5；144个稀疏源点；top1保留物理点 | 原四槽身份由输入列表及坐标决定，没有候选ID嵌入 | `native_grid_identity`按确定原网格索引恢复ID；无效ID=-1，元数据单独保存 | 不做最近邻拼接；ID不参与网络评分，不给候选编号额外含义 |
| 关系交互、查询与条件评分 | `CardinalityAffine`使用K1/H1，复用`SparseRelationLayer`、单行查询、共享score/reject/feedback头 | `FourBranchAffine`同结构，K4/H4；8邻居、2关系层，各邻居对候选与null归一化 | 原`CardinalityAffine`已经原生支持K4/H1；没有新复制数学实现 | K4增加同源竞争、邻域K×K关系及全局NK注意力的有效项；归一化和激活会改变 |
| 单查询和固定偏好 | 独立1×1零步包的`queries[1,128]`、`fixed_preferences[1,3]=[.6,.1,.3]` | 原零步的四行查询与四组固定偏好；历史1×1曾保留首行 | 直接逐元素复用独立1×1零步全部状态，不再次从训练后4×4裁分支 | 无新增参数；语义/邻域不可用时，原可用模态偏好重新归一化，规则不变 |
| 初始选边及反馈 | 初始候选/null logits→初始软仿射→一次几何反馈→最终softmax→软/硬仿射 | 同顺序，四槽分别维护 | 同数学，全部拟合权重张量H维为1 | 实际有初始软、最终软、最终硬三次加权求解；这是同一槽的不同阶段/训练诊断，不是四套解释后挑一个 |
| 软/硬与梯度 | 训练几何损失使用`affine_soft`；硬选择argmax，硬拟合每源最多一边 | 同左 | 原`weighted_affine`复用；反馈初始仿射按原开关detach | **源码没有直通梯度替代器。** 不增加ST，也不把软拟合改成硬拟合；硬无效与软无效分别记录 |
| 损失及ε | `cardinality_loss`：H1正常/恢复选边权重均为1；multi-positive、模糊区、null监督 | `four_branch_loss`：正常赢家.925，其余各.025；全软无效按原恢复 | 直接复用H1损失；ε=.1仍只沿假设维度生效 | 不是四候选平滑权重；K4可出现多个正候选和不同监督覆盖，不能强制唯一正确槽 |
| 可训练与冻结 | 生成器＋SAR语义适配器；结构、上下文、区域模块、教师与定位器冻结 | 同范围，额外3行查询 | 73个可训练张量、627434标量，和独立1×1相同 | 训练参数未扩容；冻结源文件及配置身份逐项对应，真实重载限制见下文 |
| 精定位与最终拟合 | 独立1×1终点评价：`A*x`及生成器接受源点→`refine_one_branch`成熟64→128→`filter_and_fit` | 原四分支外部包装逐槽执行同成熟链 | 抽取`refine_and_fit_single`共享调用旧函数；直接接一个槽，不补造其它槽 | 既有流程已经用粗仿射作查询初始化；没有新增条件网络。不是原`run_matching`同时细化全部K候选的另一条路径 |

候选与源点有效性有一处需要区分：A候选接口先给目标有效性，可能在源点无效时仍有候选valid=true；原模型入口随后使用`candidate_valid & source_valid[...,None]`。本轮保留这两个层次，1×1的top1同样叠加源有效性。无效候选在网络中的节点、关系允许集合、注意力、候选softmax与拟合权重均被原掩码排除；全空时使用null，不制造有效边。

## 实现和相对起点的修改

- 新增`configs/cardinality_4x1_generator.json`：相对1×1生成器配置只改阶段标识与K=4；H=1、偏好、语义、温度、层数、拟合与损失参数不变。
- 新增`sdgm/cardinality_control.py`：严格零步加载、原四候选透传、物理网格ID、初始化包和单槽定位调用适配；不定义新估计器。
- 新增`train_cardinality_4x1.Runtime`，复用原1×1运行器，只替换初始化来源与候选视图；所有候选进入单查询，未先top1后声称K4。
- 对`train_cardinality_1x1.py`作运行器重构：提供初始化/候选视图hook、共享训练驱动与授权检查、调用共享单槽定位包装，并使新增K4诊断字段正确。默认1×1的实际输入已与历史18b15d5源码逐项比对；单槽定位返回与重构前直接调用逐字段精确一致。
- 准备独立评价入口和配对汇总入口；4×4参照固定保留槽1—4，没有GT最优槽、集合成功率或最终选择器。

`source_scope.json`核验13份原数学文件与起点逐字节相同：原4×4、基数生成器/损失、几何、语义、候选生成/路由、成熟定位器、最终后端等均未编辑。完整代码差异见`runner_vs_base.patch`（零上下文diff）；不是仅靠报告声称“算法未变”。

复用的历史运行器在构造阶段会临时建立原四槽模块以完成旧初始化收据检查，再替换为严格加载的单查询模块；没有在该临时模块上运行前向、拟合或优化器。最终注册的生成器只有一行query，训练/推理都只计算H1，测试拦截了全部三次加权拟合的H维。历史运行器还加载一个冻结的128→256持有对象，但其定位方法按既定方式被禁止调用；终点评价调用独立成熟64→128对象。本轮没有执行256阶段。

## 初始化映射与零更新证据

唯一新增模块初始化来源：`artifacts/cardinality_1x1_20261203/run/initial.pt`，SHA256：

`abc13cee17c5938033b2e65195552756770f3469287edc89601b8f63d353c2e3`

已检查actual_updates=0、loops=0、optimizer state为空、采样epoch/cursor=0且order为空。没有读取已训练1×1/4×4终点来初始化；准备脚本对训练后检查点及图像/封存数据读取设有拦截。

| 映射类别 | 实际结果 |
|---|---|
| 可逐元素复用 | 生成器70份状态＋SAR适配器4份状态，共74份，名称/形状/dtype/摘要/值全部相同 |
| 参数与缓冲 | 73份可训练参数张量；另1份fixed_preferences缓冲（3个标量） |
| K变化引起形状差异 | 无；网络使用共享候选评分与关系结构，K不决定参数形状 |
| 新增参数及初始化 | 无；构造时临时随机值全部被strict加载覆盖；构造前后CPU RNG不变 |
| 移除参数 | 无；初始化来源已经是单查询零步，不再裁剪已训练模块 |
| 随机/采样/计数状态 | 完整复制该零步包；独立审计确认rng、sampler、progress、空optimizer、初始scheduler与counts相同 |

未训练4×1初始化：`artifacts/cardinality_4x1_20261203/initial.pt`，SHA256：

`a48bd245059163e0a46c6e4a0bdf06ba047a48032921cea5ace7671ed6610133`

文件中optimizer是零步参考的**空状态字典模板**，不是本轮创建过优化器；后续运行器会新建优化器，不从训练后状态恢复。后续加载器同时核验源1×1零步、上述4×1初始化SHA、全部模型键及值、生成器配置和训练协议；缺失/额外状态键报错，不静默忽略。

真实冻结DINO权重与源码可在本机加载，完整teacher状态摘要与1×1零步记录一致（`4d933574…`）。真实teacher＋真实新增模块初值在**1对合成输入、16个源点**上完成前向/反向；query梯度范数0.01314598，SAR适配器及主要生成器层有有限梯度。教师始终eval且无梯度，光学图像及上游SAR结构张量无梯度。参数与缓冲的完整摘要前后相同，反向后梯度已清空。保存/重载后固定输入输出摘要精确相同：`18037608373bce51055a1a38e7f4386d4e325b6352960aabe45ffcdad0731d6e`。

初始化准备发生于起点之后的实现工作树；不是正式训练运行。固定审查提交`ba0fcc2…`下另外重载了保存包并重放同一合成输入，输出摘要完全一致，模型/教师状态不变且所有梯度为空；凭据见`tests/fixed_review_commit_replay.json`。可直接复核该保存物而不覆盖初始化：

```sh
PYTHONPATH=. .venv/bin/python artifacts/cardinality_4x1_20261203/logs/verify_fixed_initial.py
```

初始包遵循旧格式，保存新增生成器/SAR适配器状态及零步随机/采样/计数，原冻结模块通过固定路径、检查点SHA和状态摘要引用；它没有把所有外部冻结权重打包进一个文件。

**真实冻结模块重载限制：**结构、上下文、区域路由及成熟定位器的既定权重文件未在本机找到，远端只读查找未取回。因此本轮对这些模块核对的是1×1零步中的固定来源、SHA及冻结状态摘要，以及源码/配置/合成冻结和定位接口回归；没有重新逐张量加载全部真实冻结骨干或运行完整真实链。完整新参数映射及真实DINO检查不受影响，但不能将103项工程测试写成全套真实权重集成已通过。后续真实运行必须恢复既定文件并通过原严格加载/摘要检查；不会用随机权重替代缺失文件。该项证据边界保存在`logs/frozen_weight_availability.json`。

## 单分支损失、软拟合与失败规则

初始与反馈后选边均沿用集合负对数概率：正候选为≤8px，可多个；>12px为负，(8,12]为模糊区且不进入对应归一化；无正且有模糊候选时不强造null标签。无正且无模糊候选时允许null监督，包括没有有效候选的有效源点。按每图每分支的有效监督源项归一化，再对适用图像对取均值；不是按四个候选各算一票。辅助选边和显式语义蒸馏保持原归一化与权重。

H1下正常有效职责分支仅0，选边权重`(1-.1)+.1/1=1`。无软有效仿射或无控制点时，原恢复权重同样为1，不再次叠加ε；几何项只在唯一有效软仿射及公共有效控制点上监督。ε=0与ε=.1的H1总损失和query梯度已精确回归。不存在给四候选分配.925/.025的机制，也没有新增候选ε平滑、多样性或职责均衡损失。

软拟合按原多候选权重求解，内部每源加权目标均值是该NK边加权最小二乘的等价求解步骤，不输出为“真实匹配”。硬路径则是每源在K候选/null中argmax，拒配权重0，每个源点最多一条采用边。训练几何损失消费软结果，硬结果用于推理/诊断；不存在直通估计器。

加权求解仍按原像素中心坐标归一化，在float64全秩设计上QR/三角求解；独立源数≥4、源质量≥.01、总质量≥1、有效源数≥4、秩/条件数、源/目标覆盖率及输出线性退化检查均不变。失败返回ZERO占位矩阵配合valid=false及原因，不把单位矩阵或粗变换当成功回退。

几何反馈次数为1：初始软仿射默认detach；对全部候选计算原图像素残差，按8px尺度tanh压缩并乘初始有效标记，反馈更新候选与null logits。初始拟合无效时沿用原零几何条件，不新增搜索或GT恢复。

下游严格复用已验收1×1方式：只对原生成器接受源点，以`A*x`初始化一个查询；真实64阶段局部证据更新后进入同一源点128阶段；窗口16/4px和4/1px、81位置、温度.1、残差上限.5px不变。原quality≥.5与8px几何gate、2048最终提案、seed2026112902、3px内点、至少6内点、3轮IRLS及覆盖/退化规则均不变。不同源点可在生成器中选不同候选编号，但定位仍是每个接受源的一条查询；粗有效与最终后端有效分别保存。

## 工程测试及实际失败处理

组合命令实际通过102项，补充的固定四槽汇总专项通过1项，合计103个不同测试用例；不是预设通过数量。另有一次独立零步包审计和真实DINO合成反向/重载凭据。

```sh
PYTHONPATH=tests:. .venv/bin/python -m pytest \
  tests/test_cardinality_4x1.py tests/test_cardinality_ablation.py \
  tests/test_four_branch_affine.py tests/test_four_branch_selection_epsilon.py \
  tests/test_four_branch_localization.py -q
# 最终树包含新增固定槽专项，以上命令会收集103项；原组合102与补充1的实际日志分别保存。
.venv/bin/python -m scripts.audit_cardinality_4x1_preparation
```

覆盖：真实K4/H1及三次拟合H=1拦截、A/R候选逐字段和物理ID一致性、历史18b15d5单候选输入精确回归、结构/语义模式下掩码退化为1×1、混合候选编号与拒配、单源不重复支持、全候选无效/全拒配/支持不足/共线/非有限/软拟合无效、一次反馈的原像素残差、GT接口隔离、H1 ε等价、反向有限性/冻结/清梯度、严格初始化加载/重载和非零更新参考拒绝、成熟定位/原后端精确回归、原4×4前向/损失/全参数梯度、配置关闭时模型/数据/优化器构造前的入口拒绝、配对分母和固定槽汇总。

K4仅保留1×1相同候选、其它槽填NaN并标无效时，结构模式总损失差1.1921e-7、最大参数梯度差2.3842e-7；语义模式总损失差0、最大梯度差1.1921e-7。17×17控制点上的软/硬仿射互投影差均约1e-14px，布尔有效性/拒配完全一致。矩阵元素差与像素投影误差分别保存，未混用单位。容差在首次测试中固定：logits/损失atol=rtol=1e-6、仿射元素atol=3e-5/rtol=1e-6、梯度atol=2e-5/rtol=1e-5；未为失败放宽。

初次测试有两项夹具/断言错误：A候选原valid未叠加source_valid，以及把旧`failure_to_success/success_to_failure`字段误写成added/lost。扩展运行器回归时又漏设合成运行器的CPU device。修复均只涉及测试夹具或字段理解，没有改变候选/模型/损失算法，也未放宽容差。`initial_checks.log`和`corrected_checks.log`保留原失败，`review_checks.log`、`additional_fixed_slots.log`、`masked_projection_units.log`和独立审计为后续实际通过凭据。

## 后续训练及评价协议（仅准备，尚未执行）

与独立1×1配置逐项相同：训练7912对/1976来源组、开发952对/238组；单初始化种子2026120304、采样种子2026113003；batch2；AdamW lr=.001、wd=.0001、betas(.9,.999)、eps1e-8、clip1、恒定学习率按实际更新推进、foreach/fused=false；FP32、无AMP、不累积、TF32关闭；5000实际更新/7500循环上限；同8对训练监测及0/1000/2500/5000日程、每500更新保存、每100循环last。GPU设备/UUID沿用原锁定值，本轮没有使用GPU运行。

已对历史5000条训练日程作**元数据重放核对**：同采样索引、epoch、样本ID及A/R身份，10000次历史呈现全部对应；同8对监测样本的索引、样本ID和记录也已与原参考逐项核对（monitor_audit.json）。不是本轮训练了5000次或看了10000对图像；本轮真实训练循环和图像文件读取均为0。A/R选择按原固定context与sample_id哈希，不擅自改成随epoch重新选。训练/开发样本及来源组隔离、清单摘要也已核验；没有读取测试清单。

未来唯一初始化是本次已保存包；不继承训练后权重、优化器或采样进度。若整批无任何有效监督按旧资格判定跳过优化器，不能只凭loss=0决定；达到7500循环仍不足5000实际更新时停止并报告未完成，不放宽规则。

未来评价沿用原17×17公共控制点、source-native∩GT-target-native有效域、原图像素、RMSE≤3px及952固定分母；零步粗评价、固定5000终点粗/成熟64→128后分别评价，保持与1×1历史协议一致。对1×1逐对新增/丢失、来源组配对bootstrap（238组、seed2026112904、2000次）已准备；原4×4固定槽仅为附加参照，不把其任一成功写成单输出成绩。保存完整推理时间、共享准备/定位投影时间、峰值显存和参数量；同更新数不代表同计算预算，K4的关系和注意力有效项明显更多。

以下命令只是入口说明，**本轮未启动**；当前配置会在模型、图像及优化器构造前拒绝训练/完整评价。后续需另行授权并重新锁定配置、运行提交及source manifest，不能沿用修改配置后失效的旧摘要。

```sh
# 尚未执行；当前两个authorization字段均为false。
.venv/bin/python -m scripts.train_cardinality_4x1 \
  --config configs/cardinality_4x1_20261203.json \
  --source-manifest artifacts/cardinality_4x1_20261203/execution_source.json

# 尚未执行；仅固定5000终点的独立评价备用入口。
.venv/bin/python -m scripts.evaluate_cardinality_4x1 \
  --config configs/cardinality_4x1_20261203.json

# 尚未执行；未来已有端点结果后的纯汇总，不重新前向。
.venv/bin/python -m scripts.summarize_cardinality_4x1 \
  --new artifacts/cardinality_4x1_20261203/run/evaluation/development_5000.jsonl \
  --output artifacts/cardinality_4x1_20261203/paired_results_after_future_training.json
```

完整训练运行器本身已包含约定零步/终点评价；备用评价入口不意味着今后必须重复运行。当前`run/`训练输出目录尚不存在。

## 审查导航与交付索引

以下均为本仓库实际文件和函数起始行：

- [4×1运行器与初始化hook](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/scripts/train_cardinality_4x1.py:10)：严格源1×1零步＋保存的4×1初始化，再透传四候选。
- [原1×1共用运行器](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/scripts/train_cardinality_1x1.py:31)：hook及候选/学习输入；训练驱动`run_training`位于第182行。
- [复用的基数模型](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/sdgm/cardinality_ablation.py:95)：实际单query及K/H前向；此文件未修改。
- [复用的单分支损失](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/sdgm/cardinality_ablation_loss.py:21)：集合标签、职责、ε、恢复和几何；未修改。
- [严格零步加载和初始化映射工具](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/sdgm/cardinality_control.py:22)：`generator_from_single_zero`第33行；`prepared_reference`第101行。
- [单槽成熟定位适配](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/sdgm/cardinality_control.py:66)：调用原`refine_one_branch`、`filter_and_fit`，不新增定位机制。
- [零更新准备与真实教师检查](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/scripts/prepare_cardinality_4x1.py:53)：已执行，仅合成输入；已有初始化时拒绝覆盖。
- [工程测试](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/tests/test_cardinality_4x1.py:1)、[独立初始化审计](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/scripts/audit_cardinality_4x1_preparation.py:1)。
- [完整待执行配置](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/configs/cardinality_4x1_20261203.json:1)、[生成器配置](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/configs/cardinality_4x1_generator.json:1)。
- [评价入口](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/scripts/evaluate_cardinality_4x1.py:12)、[配对和固定槽汇总](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/scripts/summarize_cardinality_4x1.py:10)。

完整初始化名称/形状/摘要见`initialization_mapping.json`；冻结来源限制见`logs/frozen_weight_availability.json`；原图像素/损失/默认参数以所链接原源码和配置为准；实际日志在tests/和logs/，代码/输入摘要在execution_source.json，零更新计数在completion.json。初始包和固定合成输入一并交付。

**工程结果不代表方法有效。** 本轮没有4×1训练或真实成功率，不能推断K4优于K1，也不能据已有四槽覆盖宣称H4必需。新增模块初始化精确配对已通过；完整真实冻结模块重载的证据缺口已单列。完成代码、初始化、测试及配置交付后停止，等待代码审查，不自动启动训练、评价、融合或其它消融。
