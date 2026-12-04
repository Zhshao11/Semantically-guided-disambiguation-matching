# 四候选三机制与继续训练对照：代码审查说明

本轮只交付 B0/B1/B2/B3 的代码、合成测试和锁定 train8 的零更新检查。没有创建优化器，没有训练、完整开发评价或读取封存测试。代码通过不表示方法有效，也不表示获得训练许可。

## 版本、起点及真实实现审计

历史交付提交 `be31918c214f8ed1ffa0af7c8158eb4f7db26e09`；历史正式执行提交 `822a791985982a5485a7bc85ee64724c58a346f6`。起点是 `artifacts/cardinality_4x1_formal_20261204/run/endpoint_5000.pt`，SHA256 `1ddeb5b8f88f5978edef98d53a04c6bb6d858a4fc1c1db4dc619e9c32cd7ae6b`，进度 loops=actual_updates=5000、natural_skips=0。

只加载 endpoint 中 `model.generator` 和 `model.sar_adapter`；历史 optimizer/scheduler/sampler 不接入任何本轮模型。旧模型冻结权重仍逐文件核验 SHA，再逐张量 strict load、核验 dtype/shape/值。审计保留六组、264 张量的加载凭据。公共生成器和 SAR adapter 的加载摘要四组完全一致；新评分头使用独立 CPU RNG，公共 CPU/CUDA RNG 不因构造和加载而改变。

| 审计项 | 实际文件／函数 | 形状／单位 | 来源／已有功能 | 本轮必要修改 |
|---|---|---|---|---|
| 四候选 | `relation_foundation.frozen_relation_inputs`、`train_cardinality_4x1.Runtime.inputs`、`matching_foundation.generate_candidates` | source `[B,144,2]`，target `[B,144,4,2]`，descriptor 128；原图像素 | 原 A/R 池、每样本原 stable_seed 日程；保留排序、掩码和 stride8 网格 ID | 原函数不改；ID 只进诊断 |
| 关系交互 | `four_branch_affine.SparseRelationLayer.forward`，`cardinality_ablation.CardinalityAffine.forward` | `[B,N,4,128]`；两层、最多 8 邻居 | 每候选与每邻居全部四候选交互；邻居候选+null softmax，一邻居一份归一化消息；同源竞争 | B1 复用最后一层的输入和兼容性参数，新增 max 支持的直接评分通路 |
| 屏蔽位置 | 同上 `prepare_inputs`／attention／score | invalid mask；无 GT | 所有合法候选进入 encoder/relations/global query；没有提前硬赢家；原 null 概率、全局注意力会衰减其贡献 | B1 不读原选择概率；原掩码保留 |
| 评分与拒配 | `CardinalityAffine.forward` | `[B,1,N,5]`；四候选+null | shared score＋固定偏好 `[.6,.1,.3]`；null 由同源 context＋单 query 预测 | 首次 score 之后、首次拟合之前增加 identity 扩展点；不改变 null 定义 |
| 首次拟合与反馈 | `four_branch_geometry.weighted_affine`，`CardinalityAffine.forward` | 一个 `[B,1,2,3]` 仿射；原图 residual px | softmax 选边→float64 加权拟合→detach affine→一次几何反馈→soft/hard 再拟合 | B1/B2 仅改首次评分；B3 全程使用同一活动坐标 |
| 训练软／硬路径 | `cardinality_ablation_loss.cardinality_loss`、`weighted_affine` | H=1；每源点最多一个 hard winner 或 null | soft 路径可微；硬 argmax 不用伪造直通梯度；数值失败回传原无效状态；loss recovery 不伪造几何赢家 | 不新增直通估计、全局假设或训练规则 |
| 损失与归一化 | `cardinality_loss`、`four_branch_loss.candidate_labels` | 原正≤8px、负>12px、歧义带；geometry scale 3px | distill/aux/initial/final/geometry 权重均1；按有效源点/样本归一化，H1 epsilon 权重为1；全软无效时保留选择恢复、跳过 geometry | B0/B1/B2 沿用原损失；B3 标签协议未审查，显式阻止训练损失 |
| 成熟定位 | `local_refinement.LocalEvidenceRefiner.forward/local_cost/project` | maps 64/128；输入 centers `[B,N,K,2]` | 窗口中心可任意指定；源查询仍是原源点；无需仿射方向/尺度；先 stride4 再 stride2，输出绝对 `refined` | B3 原生 K4 查询；不重写定位器 |
| 坐标换算 | `local_refinement.sample_map/offsets` | 原图像素中心；`align_corners=False` | grid=`2*(xy+.5)/(W,H)-1`；特征中心 `s*i+(s-1)/2`；stage4 offsets、stage2 offsets 和连续 residual 已是原图 px，无需再乘 stride | 合成解析非零位移测试；端点保留原 ID |
| 旧最终链路 | `cardinality_control.refine_and_fit_single` | accepted coarse source 的单个 `A*x` 查询 | 历史定位中心是粗仿射投影，不是直接采候选坐标；定位→单分支 `filter_and_fit` | B0/B1/B2 保持这条原路径；B3 改为复用选前候选端点 |
| 终端资格及内点 | `four_branch_localization.filter_and_fit`、`multicandidate_geometry.choose_after_refinement/robust_affine` | 原 selector 资格 mask 和后端 inlier mask `[N]` | 原 confidence/geometry gate；selector 内部三轮确定性重拟合；终端 robust_affine 一次，内部原 RANSAC 预算保持 | 不增加第二次诊断 refit；记录实际 backend hook 次数，失败仍算失败 |
| 可训练／冻结 | `FrozenFourBranchMatching.train/_freeze_originals`、`SemanticProvider.train` | 生成器＋SAR adapter 公共可训练 | 结构/context/region/teacher/128256 locator/成熟 head 冻结 eval，无梯度；projection 不变 | 新增小评分头；264 张量核对；256 对象仅加载，执行入口禁用 |

## 四组数据流

```mermaid
flowchart TD
    X[原冻结 A/R 四候选与身份] --> B0[原关系网络与首次评分 B0]
    X --> R[原关系网络]
    R --> B1[复用末层兼容性 每邻居 max 后均值 B1]
    X --> B2[源点三角形 64锚候选组合 每因子 max 后均值 B2]
    X --> L[冻结成熟定位器 四个真实中心 B3]
    L --> A[细化活动坐标 重采样描述 共享关系评分]
    B0 --> F[首次软拟合 一轮反馈 单软与硬仿射]
    B1 --> F
    B2 --> F
    A --> F
    F --> OLD[B0 B1 B2 原单中心成熟定位]
    F --> REUSE[B3 直接选择已有细化端点]
    OLD --> END[原单输出资格筛选 终端后端最多一次]
    REUSE --> END
```

各路径独立，不组合机制。soft/initial/hard 是同一个 H1 的计算节点，不是供选择的多套全局假设。B3 不需要临时仿射；没有四套仿射、没有按 GT 选因子／候选／窗口。

| 配置／方法 | 原坐标 | 首次评分改动 | 新模块输入 | 后续定位 | 对照预留 |
|---|---|---|---|---|---|
| B0 baseline_continue | 保持 | 无 | 无新增参数 | 原 `A*x` 单中心 64→128 | 继续训练本身的对照，历史556不能替代 |
| B1 candidate_joint_support | 保持 | `s+bound*tanh(MLP([node,u]))` | 原末层 relation 输入计算的新 max 支持 | 原链 | pointwise_only 显式未实现并抛错 |
| B2 affine_higher_order_support | 保持 | 同类有界残差 | node＋支持均值、二阶矩、共享锚冲突率 | 原链 | shuffled_relation 显式未实现并抛错 |
| B3 refine_before_select | raw 永久保留；active 是有效 refined，否则 raw | 活动坐标重新过原关系网络，再加 evidence 评分残差 | node＋13项真实局部证据 | 直接复用端点；不再完整定位 | independent、winner_only_matched_budget 显式未实现并抛错 |

旁路模式是明确的 `mechanism.bypass=true`，四组逐值回归旧 K4/H1。激活模式的新评分头末层权重／偏置零初始化，无第二个零门。B1/B2 零步分数残差为0；B3 的查询和活动坐标仍已激活。首个 backward 只有末层有非零梯度属预期；另保存、临时填充末层 `.02`、检查上游非零梯度／评分改动、恢复原参数，前后摘要完全一致。临时状态不是初始化、训练更新或正式检查点。

### B1 的实际支持公式

复用原末层 `left/right/relative/support_score`；使用该层**更新前**所有候选特征同步计算：

`c=sigmoid(support_score(GELU(left(h_ik)+right(h_jl)+relative([dx,dy]))))`；`u_ik=mean_j(max_l(c))`。

`j` 只含有效其他源点，一邻居先取一次 max，最多8邻居，按有效邻居数归一化。没有乘原选择概率，没有硬赢家裁剪。无邻居时 usable=false，评分残差严格0。dx/dy 是归一化坐标的学习线索，不声称距离／角度是仿射不变量。新通路与原 softmax+null+message 的特征更新不同：直接将候选支持送到首次评分；保留旧特征通路有利于旁路复现，但它们共享参数，不能将二者解释成独立证据。

### B2 因子构建与计票

每个源点 source-only pool 混合最近5和最远5个其他唯一坐标源点；对 pool 枚举三元组。重复物理源坐标全部不作为锚点，避免依赖输入行号；真实144网格源点无重复。每个三角形面积≥64px²、2×2差分设计条件数≤100、最大绝对重心系数≤4。贪心先减少重复锚点，再优先大面积、低条件数、小系数，最后以物理坐标打破并列，最多4个。

所有候选组合最多4³=64；用 float64 源坐标求重心系数，目标残差在原图px计算并除以 `sqrt(1+sum(lambda²))`。核 sigma=8px，源自原粗候选8px容差，**只是工程初值**。同一三角形取最大核支持；因子间均值，不把64个组合或共享锚点当64票／独立证据。逐因子保留最佳/次佳归一化残差、有效组合数、胜出候选槽及物理ID；逐候选记录共享锚点选择冲突次数/比较次数。无因子残差0。没有全局优化或因子置信度独立性假设，偶然一致仍可能有高支持。

### B3 活动坐标和失败语义

源查询 `[B,N,2]`，目标 raw centers `[B,N,4,2]`，在两级真实地图上分别采样。第一阶段输出 `raw+E[offset4]`，第二阶段再加 `E[offset2]` 和既有 `tanh(residual)*bound`；偏移全是原图px。评分证据为 peak4/2、有效相关 top1-top2 gap4/2、归一化 entropy4/2、有效比例4/2、一级位移范数/8、二级位移范数/8、连续残差范数/2、既有 quality、refine_valid，共13维。未编造正反一致性或不存在的观测。

活动坐标在 encoder 的位置/语义采样、feedback residual、soft fit、hard fit 和终端端点上保持一致。结构 descriptor 重新从冻结 stride8 sar map 采活动位置；**retrieval logit 保留 raw 来源，不冒充新位置检索分数**。失败复核不删候选或改ID：活动坐标回退raw，评分仍可读取 failure flag；终端资格额外要求该选中候选 refine_valid，避免将失败复核当成功端点。评分仍可选中失败候选并导致资格减少，这一风险显式保留，未暗中重选第二赢家。

当前 loss 接口需要 `active_8_12_explicitly_reviewed` 标签策略，否则 B3 抛 PermissionError。用户选择“先保留实现接口，标签协议待审查”：未静默使用旧raw标签。8对检查中 B3 只做无标签非对称梯度探针，**不是训练损失**。原 auxiliary head 在B3下也必须随协议确认后才训练，不能只批准 final head 的标签。

## 阶段诊断契约

完整数组绑定 `pair_id/source_id/candidate_id`、原始输入指纹、实际配置、源码manifest、NPZ SHA 和metadata SHA。source/candidate ID 为原 stride8 物理网格 ID；不是固定语义类别，不进入任何神经网络。invalid ID=-1；raw与active分别保存，禁止原地覆盖。

- B0-C0 为raw bank；C1为 initial logits/affine；C2为final logits、soft/hard；C3为terminal_locator数组；C4为终端资格/内点/矩阵及状态。
- B1-C0为原分数和feature摘要；C1为每候选每邻居支持、源ID和坐标；C2为delta/rank/choice；C3为feedback之后；C4为终端。
- B2-C0为triangle ID、面积、条件数、系数、拒绝计数；C1为最佳/次佳组合；C2为支持和共享冲突；C3为评分及feedback；C4为终端。
- B3-C0为initial_centers和真实窗口positions；C1为两级端点、prob/mask/evidence；C2/C3为重评分/feedback；C4为复用端点的资格/内点。离线附GT在初始窗口内的mask和raw误差分箱2/8/16/32px。

候选离线2px诊断与旧8/12px训练标签明确分开；本轮报告距离和请求的2px统计，不据此改训练协议。最终成功仍是公共17×17有效控制域GT投影RMSE≤3px，无效计失败。保存三阶段相对原基座赢家的恢复/丢失、first_lost_stage_index、唯一正确源点数、8×8原图空间覆盖；first_lost仅指已记录的离散节点，不作未观察内部因果推断。终端保存真实内点数，不以平均数乘积替代。

## 未来入口及本轮边界

四个 `configs/candidate_mechanism_*_20261204.json` 的训练与开发评价许可均为false，lr/wd为null。5000实际更新只是建议草案，采样seed/划分/顺序沿用原协议；future公共优化参数、标签、预算仍需审查锁定。预留状态契约包含 model/SAR adapter/optimizer/scheduler/RNG/sampler/counts/coverage/frozen摘要及协议digest；本轮没有创建optimizer。`plan_candidate_mechanisms` 只能打印草案，train/evaluate/resume 先拒绝授权；即使人工修改许可，也明确提示未来执行driver尚需实现审查，不能将草案当可自动开跑的脚本。

未来对照必须 B1/B2/B3 vs 新B0，同步设备、同pair batch交错、固定train8预热后计时，排除GT/解码/落盘，记录全链成本/峰值显存/真实候选查询数/因子数。当前8对资源只反映工程开销和测量条件，不能证明速度或准确率收益。

完整运行凭据和结果见 `artifacts/candidate_mechanisms_review_20261204` 的报告与 evidence。交付后停止，等待代码审查和独立明确训练授权。
