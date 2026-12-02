# 候选关系驱动的四分支仿射：实现审查交付

> 本文保留 `06967ec` 初版交付时的状态与历史凭据。后续重叠指标更正、真实教师身份和零更新验收见 `docs/four_branch_acceptance.md`；该后续文档覆盖本文中“边集合Jaccard”和“真实教师未验证”的旧状态。

交付日期：2026-12-03（Asia/Shanghai）。基线 `d28a74d4d7ed10b9f018d82bd492ff1ed20c10cf`，分支 `codex/four-branch-affine`。最终提交号与文件清单记录于工作区 `outputs/four_branch_affine_review_20261203/DELIVERY.json`，避免在提交内自引用其 SHA。未推送远端。

本次完成独立四分支生成、语义提供器、损失/日志、直接仿射评估、冻结外部入口及合成测试。既有算法文件保持原样。没有真实数据训练、优化器更新、验证集选参，也没有接入可选的逐分支精定位包装器。完整语义模式默认开启且要求本地 DINO 权重；没有权重时报错。本地无真实 DINO 权重加载验证，合成凭据明确为关闭语义的消融；开启语义的测试使用明确标注的合成教师，只证明接口和梯度边界。

## 1. 接口与旧实现冲突

实现前审计见 `docs/four_branch_interface_audit.md`。旧关系模块/仿射池包含随机三点、排序去重、rank/quality、单假设选择；旧延迟流程包含最终分支竞争。这些行为不适用于新规格，均保留为原路径。新增入口止于假设输出，不将新四槽送进旧竞争器。

`FrozenFourBranchMatching(..., enabled=False)` 直接调用原 `run_matching`，且不实例化语义提供器，所以不需要 DINO 权重。A/R 两种旧生成策略均做了关闭回归；A/R 启用入口均验证四候选银行与原生成结果一致。enabled=True 仅调用原候选生成，不调用精定位或原鲁棒几何后端；`refinement_calls=backend_calls=0`。

## 2. 修改文件

| 新增文件 | 职责 |
| --- | --- |
| `sdgm/four_branch_affine.py` | 三类边证据、稀疏条件关系更新、四个全局查询、共享评分、一次反馈、四槽输出 |
| `sdgm/four_branch_geometry.py` | 坐标归一化、可微加权 QR 拟合、退化检查、控制网格 |
| `sdgm/four_branch_semantics.py` | 冻结光学 DINO 包装、SAR 适配器、显式输入标度及多尺度采样 |
| `sdgm/four_branch_loss.py` | 蒸馏、共享候选集合、多分支选择及几何监督 |
| `sdgm/four_branch_evaluation.py` | 四分支同分母评估、两两差异、获胜/梯度/拒配/熵日志 |
| `sdgm/four_branch_entry.py` | 冻结所有原模块的外部可选入口；关闭时回原实现 |
| `configs/four_branch_affine.json` | 偏好、损失、拟合和评估阈值集中配置 |
| `scripts/review_four_branch_affine.py` | 仅合成前反向，禁止优化器构造，参数/缓冲哈希核验和格式示例 |
| `tests/test_four_branch_affine.py` | 本次新增的合成单元测试 |
| `docs/four_branch_interface_audit.md` | 实现前接口与修改清单，补充已发现的标度差异 |
| `docs/four_branch_affine_review.md` | 本审查说明 |
| `artifacts/four_branch_affine_review_20261203/` | 实际测试输出、基线复现、合成结果、环境和源文件冻结凭据 |

## 3. 数据流与张量契约

```text
冻结原候选生成（源点、四候选坐标/分数均不变）
    ↓
结构证据 + 光学教师/SAR适配器语义 + 坐标
    ↓
共享边编码 → 两层源KNN稀疏关系（每邻点4候选+无支持）
    ↓
4个全局查询读取全部有效边 → 共享评分 + 分支显式偏好
    ↓
每分支、每源点4候选+拒配独立softmax
    ↓
初次软拟合 → stop-gradient残差 → 一次共享反馈 → 最终软拟合
    ↓
每源点argmax仅取一边或拒配 → 分支分别硬拟合 → 保留4个原槽
```

输入为 `source_xy[B,N,2]`、`candidate_xy[B,N,4,2]`、`candidate_logits[B,N,4]`、两侧128维结构描述子、源/候选布尔掩码、两图 `(H,W)`。启用语义时额外传提供器生成的两侧语义场；GT 不在生成器、提供器或图像入口签名中。

| 输出 | 形状/含义 |
| --- | --- |
| `edge_features` | `[B,N,4,D]`，默认D=128 |
| `explicit_evidence` | `[B,N,4,3]`，结构/语义/邻域支持 |
| `semantic_available` | `[B,N,4]`，两端至少一对有效语义采样 |
| `initial_logits/final_logits/final_prob` | 各 `[B,4,N,5]` |
| `auxiliary_logits` | `[B,N,5]`，共享候选辅助头，不删边 |
| `selected_candidate/valid/weight` | 各 `[B,4,N]`；拒配编号=-1、权重=0 |
| `affine_soft/affine_hard` | 各 `[B,4,2,3]`；硬拟合是主输出 |
| `soft_valid/hard_valid` | 各 `[B,4]` |
| `diagnostics` | 初次拟合、秩/条件数/支持/覆盖、实际偏好、多尺度mask、残差、软硬差等 |

K=4与H=4独立。没有候选编号嵌入；没有跨分支 softmax、推理排序、去重、补位、单分支选择或整对质量门控。允许全部分支选相同边。无效槽为**零矩阵**，使用者必须同时读取有效标记，不得当作变换。

## 4. 坐标、证据与关系

外部坐标均为原图零基像素中心 `(x,y)`，矩阵方向光学源 → SAR目标，与原GT一致；图像尺寸为 `(H,W)`。数值归一化为 `2*(xy+0.5)/[W,H]-1`。结构主干 stride=8、offset=3.5；原候选描述子仍复用原采样策略，不因本模块改变边界约定。

语义场采样使用 `FeatureGeometry`：`index=(pixel-offset)/stride`，`grid=2*(index+0.5)/feature_size-1`，双线性、`align_corners=False`、零padding。要求完整双线性特征及原生图像有效支持；逐采样点记录可用性。中心在图外不意味着所有邻域点都在图外，采样mask逐点判定。原生256光学 → 教师252输入 → 18×18 patch场，其原图stride为256/18，offset为(stride-1)/2。

模型图像入口使用 `uint8/127.5-1`，而复用的教师预处理要求 `[0,255]`。提供器按配置显式逆变换 `(x+1)*127.5`，随后复用原灰度复制RGB、bicubic252和ImageNet标准化。SAR只进入新适配器，不进入光学教师。

显式结构证据为：`0.5 * ((clamp(cos_struct,-1,1)+1)/2 + sigmoid(raw_retrieval/logit_scale))`；默认logit_scale=10。语义证据为两端有效样本的 `(clamp(cos_sem,-1,1)+1)/2` 均值。语义仍保留连续两端上下文经可学习投影后的向量；不是仅保留点积。邻域支持为每邻点条件概率的 `1-P(无支持)` 再跨可用邻点归一化平均。三者均有界于[0,1]，不是任意隐藏通道的别名。

默认最多8个源端KNN邻点、2层关系更新，均可配置；每邻点构造4×4候选组合，对邻点内4候选+无支持做条件softmax，然后跨邻点平均。同源候选经共享均值差交换竞争信息。不以目标距离/角度相等作硬规则。源KNN距离并列按几何坐标破同；完全重复源位置使用完整冻结证据和候选无序集合破同，仍最多8邻点。这只决定图拓扑，不改变候选或输出槽顺序。

## 5. 冻结及梯度路径

| 部分 | 状态/梯度 |
| --- | --- |
| 原结构模型、光学/SAR结构编码器 | `requires_grad=False`、eval、提取在no_grad内 |
| 原context、A/R生成器及router、projection | 冻结eval或detach；原生成数学不改 |
| 原refiner（包括传入的128/256模块） | 冻结eval；启用新入口不调用 |
| 原几何后端 | 文件/配置不改；启用新入口不调用 |
| 光学DINO | 冻结、始终eval；教师输出和蒸馏目标均detach |
| SAR语义适配器 | 新模块可求梯度；输入的SAR结构场先detach |
| 新共享编码、关系层、查询、评分/反馈/辅助头 | 可求梯度 |
| 第一轮仿射 → 反馈残差 | 默认detach，可配置；无效初拟合的几何特征置零且带false标记 |
| 最终概率 → 软拟合 → 几何损失 | 保留可微路径 |
| 最佳分支索引 | detach；仅监督职责，不改变前向四槽 |

`wrapper.train()` 之后仍将所有原模块和教师保持eval。新测试验证源输入无梯度、原参数无梯度、教师BatchNorm及冻结模块缓冲无变化、新参数存在预期梯度。合成脚本前后完整state_dict哈希一致：`662951c05d4c50104c59e241ff8abaad8f0a9447d2675a02876edd7041765442`。此证据来自合成模块及随机初始化原模块，不是已训练权重上的真实数据验证。

## 6. 默认配置与待审查阈值

| 分支 | 结构 | 语义 | 邻域 |
| --- | --- | --- | --- |
| 1 | .60 | .10 | .30 |
| 2 | .25 | .50 | .25 |
| 3 | .25 | .10 | .65 |
| 4 | 1/3 | 1/3 | 1/3 |

默认固定偏好、强度alpha=1。切换 `learnable_preferences=true` 仅将同一起点参数化为三维softmax，不加入额外学习策略。语义或邻域不可用时屏蔽对应维度并在剩余维度重新归一化，记录每边每分支实际权重。关闭语义时不能称为完整方案。

语义上下文为中心+半径8、16原图像素的四轴邻域，共9样本；SAR适配器为128→128→384的1×1卷积/GELU分支。教师复用原本地 ViT-S/14 加载器、revision及权重身份记录，无下载/替代教师回退。无可信对应mask时，蒸馏日志记录“图内有效不等于跨模态可见”；本次只实现中心GT对应蒸馏，前向边特征保留9样本上下文。

| 拟合检查 | 默认值/定义 |
| --- | --- |
| 不同被接受源位置 | 至少4；相同坐标不重复计数 |
| 每源有效权重 | >=.01，拒配不计入 |
| 总权重 | >=1 |
| 有效支持规模ESS | `(sum w_i)^2/sum(w_i^2)`，>=4 |
| 源设计矩阵秩相对容差 | 1e-8，要求rank=3 |
| 源设计条件数 | <=1e4 |
| 两端覆盖 | 归一化坐标包围盒面积/4，即原图宽高面积比例，各>=.01 |
| 输出线性最小奇异值 | >=1e-6（两图各自归一化坐标下） |
| 输出线性条件数 | <=1e6 |

源退化、输出线性近奇异、源/目标覆盖不足分别记录原因。拟合使用float64 QR+三角求解，无显式逆、无正则化认证、无三点随机回退。只有检查通过的源系统才求解。软拟合将每源目标按候选概率加权平均，这是全部NK加权最小二乘的**同一个最优解**；不说明平均位置被真实候选支持。双峰测试明确展示：软解为单位变换，但所有真实候选距软投影24px，硬解与软解也相差24px。

正例半径沿用8px。原仓库没有模糊区定义，本次明确建议负例>12px、(8,12]忽略；12px以及新增覆盖/ESS/条件阈值均为**待审查工程配置**，未使用验证集选取。不能宣称最优或已经解决退化策略。

损失分别返回：蒸馏、共享候选辅助、初始选择、反馈后选择、几何；权重全部为1并集中在配置，几何使用控制点坐标除以3px后的SmoothL1。多正候选使用集合似然；模糊候选不进入监督分母。无正例但存在模糊候选的源点不监督为空项；所有有效候选明确不合格（包括完全没有合法候选）才监督空项。

有效最终软仿射中，在同一有效控制点集合按GT投影RMSE最小分支分配几何和选择监督；职责索引停止梯度。全软拟合无效时跳过几何，对所有4分支等权平均候选集合监督。没有有效控制点时也用这项等权恢复并单独记录no_controls，不伪造几何赢家。

日志包括：分支获胜次数/比例、初始/最终logit与查询行梯度范数、拒配率、软硬有效率、熵、两两选边重叠、控制点变换差异及<=2px重复比例。初版将源点级选边一致率误称为边集合Jaccard，后续已拆成两个不同指标，见后续验收文档。梯度范数是各分支logit/查询行的范数，共享网络参数不能当成四套独立参数范数。示例中获胜次数为 `[2,0,0,0]`，后三分支查询梯度为0，直接暴露最佳分支监督的闲置风险；没有解决该风险或强制变换分离。

## 7. 四分支评估协议与格式

评估止于假设生成的 `affine_hard`。复用既有原图像素、光学→SAR、有效域公共控制点映射RMSE及<=3px成功判据；计算使用float64。调用者提供固定控制点及源/GT目标有效域mask，评估再检查边界和有限GT。不接受用实际选中的源点替代公共控制点。缺控制点单独报告并保留在失败分母中。

4行分别输出分母、有效数/率、匹配及配准成功数/率、有效条件成功率、投影RMSE count/mean/median/p95、接受源点数、两端覆盖、软硬控制点投影差。所有行同一批分母；重复槽仍分别计分。软硬差和两两变换差在传入的同一有效控制点域内计算，不偷换为未mask的前向网格。

独立的“匹配成功”诊断明确新定义为：硬仿射有效，且至少4条被接受边在GT的8px粗容差内；这不是原精定位后的最终匹配率。配准成功的3px阈值及控制域沿用原协议。4分支任一配准成功率只标作集合上界；没有可部署的最终选择器。

格式示例：`artifacts/four_branch_affine_review_20261203/synthetic/synthetic_evaluation_table.md`；完整分布、逐对有效标记及6组两两指标在同目录 `four_branch_evaluation.json`。示例仅为人为易分候选的合成数据、随机未训练网络、语义关闭，表中成功率不提供真实数据性能证据。

## 8. 测试命令及真实输出

环境为本地CPU、Python3.12.14、PyTorch2.15.0；依赖清单见交付凭据。

```bash
.venv/bin/python -m pytest -q tests/test_four_branch_affine.py
# 40 passed（实际耗时见 new_module_tests.txt）

.venv/bin/python -m pytest -q \
  tests/test_four_branch_affine.py tests/test_relation_foundation.py \
  tests/test_candidate_relation_disambiguation.py tests/test_affine_hypothesis_pool.py \
  tests/test_deferred_pipeline.py tests/test_deferred_refinement.py \
  tests/test_deferred_geometry.py tests/test_deferred_locator_adaptation.py \
  tests/test_geometry.py tests/test_coarse.py
# 201 passed, 1 failed（旧基线失败，见下）

.venv/bin/python scripts/review_four_branch_affine.py --disable-semantics \
  --output /tmp/four_branch_review_unique_directory
# state_unchanged=true, optimizer_updates=0, total_loss=5.014223098754883
```

脚本要求新输出目录，显式关闭语义，否则拒绝执行；没有训练选项。前反向构造/使用的候选均为合成数组，不接触数据集和验证集。测试及脚本把优化器构造替换为失败，反向只求梯度。

新增测试覆盖：平移/旋转/缩放/剪切且正确槽逐源打乱；每源最多一边且允许分支共享；候选/源点置换（包含语义和重复源坐标）；全无效/拒配/部分mask/批内不等/空N和空B；共线、近共线、重复/不足支持、双端小覆盖、输出线性退化；双峰软硬差；原参数/教师/缓冲冻结；改变GT只影响损失/离线指标；重复槽保留及缺失槽不补位；A/R关闭回归；合成前反向无参数更新；最佳有效分支职责；语义缺失、可信空mask、真实stride/offset/边界以及有效域软硬差。

扩大回归中唯一失败为原有 `tests/test_deferred_pipeline.py::test_candidate_reordering_identity_final_geometry_and_chunking`：候选重排并改变chunk后，最终候选ID的16/16元素不同。同环境、独立导出的**原基线快照**复现相同失败，见 `baseline_regression.txt`。原文件未修改；没有为了让测试变绿而修改精定位、最终竞争或旧测试。该旧问题原因仍待独立定位，不能声称扩大回归全绿。

实际完整输出在 `artifacts/four_branch_affine_review_20261203/new_module_tests.txt` 与 `pytest_output.txt`；合成state哈希、源文件摘要、分支梯度和实际配置在 `synthetic/synthetic_receipt.json`、`effective_config.json`。

## 9. 仍需审查的限制

1. 尚未验证真实 DINO 权重、本地模型加载与真实光学/SAR语义；默认完整语义缺权重时报错。合成教师不是替代方案。当前蒸馏只按源中心GT位置监督，跨模态可见性需要可信mask。
2. .01覆盖、12px负例边界、ESS/条件数阈值、偏好及强度均未验证；覆盖使用新的包围盒面积诊断，不等同旧池的占用网格覆盖统计。
3. 最佳分支监督会闲置分支；不同偏好不保证不同结果。示例已有重复变换和零梯度分支，均原样记录。
4. 软解可能落在没有真实候选支持的位置；监督不以软重投影低误差冒充选边正确。推理主输出为每源单边的硬拟合。
5. 数值求解依赖float64。只在本地CPU验证，没有GPU吞吐、内存或MPS兼容性证据。无真实数据性能、无验证集超参选择。
6. 新输出协议与旧单分支/延迟竞争流程不兼容；本次外部入口解决假设阶段接入，未改精定位内部，也未实现可选逐分支精定位包装器。若后续接入，必须维持相同冻结流程并分别报告四槽。
7. 一项原精定位基线测试失败仍存在；完整训练仍禁止。配置 `training_authorized=false`，未新增训练入口，交付后停止。
