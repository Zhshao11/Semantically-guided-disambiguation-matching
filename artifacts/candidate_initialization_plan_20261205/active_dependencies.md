# B0／B1／B2／B3 实际活动依赖

准备基点：`8fe0c2313ae6b9ee64c192cbcb4b5ffa62d7f1f1`。本表根据入口和分支进行静态调用链检查，**不是新增真实前向、动态跟踪或测速结果**。逐项结构化记录在`active_dependencies.json/.csv`，代码位置及摘要在`source_evidence.json`。本轮不重做既有历史暴露审计。

## 当前调用链

```text
optical / SAR_aug + 输入支持
  → 原生归一化 → 两模态输入adapter + 共享encoder
  → stride8描述子/结构分数
  → A(K4结构NMS)与R(K4区域路由)都生成 → 固定pair-ID策略选A/R
  + optical DINO特征 / SAR stride8→语义adapter
  → B0: 公共K4/H1
    B1: 公共K4/H1 + 邻域支持读出
    B2: 公共K4/H1 + 源三角形因子读出
    B3: 先对原K4用成熟定位器复核 → 活动坐标/资格/证据 → K4/H1重评分
  → 内部仿射/选择/几何反馈
  → B0/B1/B2: 成熟定位器在预测仿射查询中心上产生真实端点
    B3: 直接复用已复核活动端点，无第二次完整定位
  → 原生GT-free资格筛选 → 公共OpenCV full-affine RANSAC
```

A/R只是候选bank的选择，不是计算分支跳过：当前入口先计算两个bank，R路由器对四组都活动。公共末端RANSAC与模型内部仿射／筛选内的局部拟合分别登记；旧原生`robust_affine`不是新公共对应轨的末端。

## 活动学习组件与拟合状态

| 组件 | 模块训练阶段 | 推理／公共对应阶段 | 必须解决的来源 |
|---|---|---|---|
| 结构双模态输入adapter＋共享encoder | 四组均执行、冻结；输出候选/语义/结构证据 | 四组执行；stride4/2还提供定位特征 | 全部卷积和GN仿射参数；同一新干净encoder，不存在另一个独立“结构描述子checkpoint” |
| R路由器 | 四组执行、冻结 | 四组执行，先于A/R选择 | assignment/region特征/compatibility/raw_strength；继承encoder；`alpha_max`另看标定 |
| 公开DINO教师 | 四组执行，既提供前向语义也监督蒸馏，保持冻结 | 四组执行，不能当成只在训练使用 | 公开权重及其预训练／选模来源仍未知，单列处理 |
| SAR语义adapter | 四组执行并可训练；encoder特征detach不清除来源 | 四组执行 | 自身训练、encoder和教师蒸馏的继承来源 |
| 公共K4/H1 | 四组执行并可训练 | 四组执行 | 投影、图编码、关系、query、评分/拒绝/反馈与辅助头；B1还复用最后关系层的兼容性权重 |
| B1新增correction | 只在B1执行/训练 | 只在B1执行 | 可用原独立随机初始化方案；自身清洁不替代上游准入 |
| B2新增correction | 只在B2执行/训练 | 只在B2执行 | 同上；源三角形构造本身不是拟合权重 |
| B3新增correction | 只在B3执行/训练 | 只在B3执行 | 同上，额外继承成熟定位器产生的活动坐标／证据 |
| 成熟64→128定位器：投影头 | **四组都调用`project()`**；B0/B1/B2的训练loss不消费这些输出，B3消费 | 四组消费 | optical/sar stride4/2共4个1×1投影头；不能把“loss未用”写成“没有执行” |
| 同一成熟定位器：局部匹配/残差/quality头 | B0/B1/B2训练loss不调用其forward；B3先选择前对K4调用，始终冻结 | B0/B1/B2在硬仿射有效时选择后调用；B3复用原端点 | residual和quality权重也要干净；**并非只有B3需要这个定位器** |
| 路由RMS标定／`alpha_max` | 四组R bank使用，冻结 | 四组R bank使用 | 新干净encoder冻结后，仅module_train按原公式重新拟合；不能继承历史经验数值 |
| GN/LN仿射参数 | 随各自组件冻结或训练 | 随组件执行 | 有学习来源；不能因名字是normalization就当成无拟合常数 |

定位器“64→128”指原生成熟stride4/stride2链，和旧128→256定位器持有器是两个对象。B3与其他三组使用**同一份成熟定位器初值**，区别仅在查询时机与查询预算。

## 当前不活动的历史状态

| 状态 | 当前为什么不活动 | 干净初始化方案怎么处理 |
|---|---|---|
| `ContextDescriptorHead` | `generate_candidates`只在候选B分支调用；当前入口只传A/R。作为参数传入不等于执行其forward | 不因旧checkpoint存着它而要求加载或重训；若选择保留定位器历史A/B训练配方，它会成为**基座训练专用祖先**，见R1提案 |
| 旧128→256定位器／`wrapper.refiner` | 只在冻结／模式检查或历史保存载入中出现；实际定位调用单独的`mature_locator` | 不加载旧权重作为占位；新的最小装配及checkpoint schema需要另行审查，不自动改现有工厂 |
| 旧原型库、`SARPrototypeHead`、旧教师cache | 当前`SemanticProvider`直接用DINO patch tokens及连续SAR adapter；没有读取原型bank | 不重建，不继承，不额外增加蒸馏或原型loss |
| 旧原生终端`robust_affine` | 公共对应轨在原生资格筛选后导出实际端点，另走公共OpenCV | 不作为主轨拟合依赖，不借历史native结果证明新公共轨可用 |

教师loader会将`prototype_math_sha256`写入身份元数据，那只是对源代码的摘要；**不等于本路径执行了原型拟合或消费了原型权重**。

这些非活动状态不再作为最小活动基座的重训／准入障碍；历史暴露结论不改写。它们过去若参与过定位器训练，其影响仍会通过定位器继承，不能因此反过来接受旧定位器。新的干净R1方案只训练必要的训练专用context，不读取旧prototype/SARPrototypeHead。

## 无数据集拟合的确定性状态及瞬时统计

- 原生源/目标网格、特征中心、offset窗口、固定preferences、K4/NMS24、B2源三角形构造、候选选择种子和归一化坐标公式，按已有代码／配置重建，不需要数据集统计拟合。它们的历史方法设计反馈不因此被重新认证为“从未观察过数据”。
- seeded Gaussian→QR投影在当前A/R推理不活动；若用于R1训练专用context，它仍由种子2026112709和既有公式生成，不需数据拟合。
- 每次输入的L2、GN/LN样本统计、soft region pooling、routing centering是瞬时计算，不是跨数据集保存的原型或population running statistics。本地活动代码未发现BatchNorm running_mean/running_var。
- GN/LN**仿射权重**是学习状态，仍归各组件来源；router `alpha_max`是持久经验标定，不能与瞬时routing centering混为一谈。
- DINO的ImageNet mean/std是外部固定预处理常数，本项目不重新拟合；不把其外部统计来源宣传成“全球无数据拟合”。教师的整个外部来源问题单列。

本轮只整理作用范围，不删除组件、不修改方法／loss／阈值／数据配置，不执行最小装配、影像检查或任何新冒烟。
