# 公共活动基座重建提案：独立预算，未锁定、未授权

准备基点`8fe0c23`。本提案不更改现有方法、loss、阈值、模块配置或任何许可。本轮没有实现训练入口，没有开始训练／统计拟合，也没有执行影像检查、冒烟、验证或测速。R1和R2均未选定；数值是供审查的有界工程提案，不是“已经足以收敛”的承诺。

## 目的与先决条件

重建一次来源合格的公共encoder、候选路由器、路由RMS、成熟定位器、公共B0/K4/H1及SAR语义adapter，再为B0/B1/B2/B3复制同一公共状态。四组各自的新correction只在后续模块阶段学习，不在基座阶段预训练。**公共基座训练不计入模块两epoch，模块3000次呈现也不能反过来冒充基座重建。**

完整提案仍以教师准入、阶段/优化配置锁定、干净最小装配及独立训练器审查为先决条件。encoder/context/router/locator在算法依赖上可以不调用DINO，但本轮不自动启动任何部分；若未来只批准其中若干阶段，其余阶段及完整严格主线继续关闭。

## 数据、初始化与继承

- 所有训练、统计和校准仅用已冻结module_train1500对／372组。引用`8fe0c23`携带的同一8044父plan、membership和train JSONL，不重新抽子集。unused6052、module_val176、module_test316、官方val952和test1696均不进入基座影像流。
- 每个基座训练epoch先按`torch.randperm(8044, localGenerator(seed20261204+global_parent_epoch))`置乱，再按module_train过滤，再组microbatch。token=`global_parent_epoch*8044+父序列position`，在线仿射完全沿父协议局部种子和抽取顺序。不能改成1500直接置乱或过滤后rank。
- 原始灰度uint8/255，再显式转为原生`2*x-1`；编码器、候选、定位器和教师预处理沿现有约定，不直接照搬输入为[0,1]的旧scratch驱动。
- 项目所有学习参数均原生随机初始化，不导入旧卷积、关系头、质量头、优化器moment、旧teacher adapter或经验buffer。各组件独立种子方案为`int(SHA256('base_active_v1/20261204/{component}')前8字节,little) % 2**63`，在隔离RNG中初始化，不消耗公共数据流。基座运行seed提议20261204；四组模块首轮seed仍按v3为20261204。
- 每个阶段新建各自优化器；只继承前阶段**明确冻结的合格组件**，不继承其优化器或调度状态。此处只是拟议状态规则，本轮没有构造优化器。
- 教师维持同一公开artifact且冻结的方案，必须先解决其严格来源／协议政策；未解决前不能启动G或宣称完整基座已合格。没有取消语义或改蒸馏loss。

## R1：保留成熟定位器历史A/B训练候选配方

| 顺序 | 阶段／新初始化与训练范围 | 已冻结输入依赖 | 训练目标 | 固定预算 | 条件参考更新数 | 冻结时点 |
|---|---|---|---|---:|---:|---|
| 1 | S：两模态输入adapter＋共享encoder随机开始 | 无项目旧权重 | 原`neighborhood_mass_loss`，正半径8px、temperature0.1、144源/1024目标 | 20epoch＝30000呈现 | 7500 | S终点，供后续全部阶段和四组冻结使用 |
| 2 | C0：重新计算结构分数RMS | S终点 | 仅原校准器的structural s统计，不计算语义bias/lambda | 1500对统计pass | **0** | 一次fit后冻结`s`及`alpha_max` |
| 3 | C：训练专用`structure_context`双模态描述子头随机开始 | S、固定seeded QR | 原`group_maps`＋`full_grid_pair_mass_loss`，温度0.1、正半径8px | 4epoch＝6000呈现 | 1500 | C终点；只生成定位器训练候选B，最终A/R推理不需要它 |
| 4 | R：原区域router随机开始 | S、C0 | 原`retrieval_mass_loss`及原valid-query reduction | 4epoch＝6000呈现 | 1500 | R终点，四组模块阶段冻结 |
| 5 | L：原成熟定位器投影/residual/quality随机开始 | S、C | 原`shared_refinement_loss(A)/2 + shared_refinement_loss(B)/2` | 4epoch＝6000呈现 | 1500 | L终点，四组冻结，B3不另训一版 |
| 6 | G：原B0/H1 generator＋SAR语义adapter随机开始 | S、R、合格公开教师 | 原五项cardinality loss、全部原权重和8/12px标签；不加入结构/router/locator联合loss | 4epoch＝6000呈现 | 1500 | G最终共同状态；随后复制到四组 |

S训练必须使用可微的`StructuralRetriever.forward`，不能调用带`@torch.no_grad`的`frozen_pyramid`然后声称encoder已学习。C/R/L训练只冻结上游encoder，分别让自身head保留梯度；L应直接调用`LocalEvidenceRefiner.project/forward`及原loss，不能用要求冻结且no_grad的`review_candidates`训练定位器。这些梯度边界需未来训练器单独审查，当前没有实现或测试。

每个参考更新数只适用于有效batch4、无自然跳过的情况，不是必须补足的目标。S的20epoch沿原生结构训练的首个固定预算数量级提出；C/R/L/G的4epoch为本次1500对有界基座起始预算提案，没有新训练结果支撑充分收敛声明，预算未锁定前不能运行或宣称这些数值最优。

基座训练的global parent epochs固定为S:0–19、C:20–23、R:24–27、L:28–31、G:32–35。C0单独用parent epoch0的训练呈现token完成一次固定统计pass，不消耗／改变训练阶段游标，其1500次读取另计。

R1的C不是“因为checkpoint里存了context所以重训”，而是**为保留定位器A/B训练配方而显式增加的训练专用祖先**。只训练`structure_context`，不训练不活动的semantic-context／prototype分支。历史`train_os_context_formal.py`和`run_matching_foundation.py`驱动会加载旧SARPrototypeHead/teacher cache、旧数据视图或其他无关依赖，不能直接运行它们；只复用原生数学接口，未来需独立实现干净训练器并先审查。

## C0统计定义

对S终点产生的原结构分数`S(q,t)`，沿原校准器的structural分支：每个有监督源query只在有效target集合上取均值和population方差，再对全部保留query平均方差并开平方，`s=sqrt(sum_q variance_q / number_of_kept_queries)`。监督和有效支持只来自module_train的父协议合成几何与输入mask。

设置`reference_structural_std=s`，`alpha_max=0.1*s`；`max_residual_std_ratio=0.1`和`initial_strength_fraction=0.1`不改。这是**原公式在新来源上的重新拟合**，数值预计会变，必须记录为新基座统计，不能沿用历史1.434693…，也不能用任意1.0替代并称“没有改方法”。C0不需要旧原型、语义head、DINO前向或lambda校准。

统计pass按完整8044置乱后过滤1500、parent epoch0 token，逐条记录pair ID、支持、query数、均值／方差累计量和S状态摘要。无有效query、s非有限或非正即停止并标记不可用，不放宽mask或额外加数据。该pass没有优化器／反向，仍明确占1500次额外影像呈现。它不是module_val，也不重生成任何固定评价矩阵。

## L阶段查询与监督

保持原`LocalEvidenceRefiner`架构及原残差末层零初值，capture radius12px、heatmap sigma2/0.75、coordinate权重0.25、quality权重0.5、correct_local≤3px。它们是定位器原有监督参数，不把它们当作v3最终SR阈值或B3的8/12px候选标签。

每pair取24个源query，沿原做法用独立query RNG对144源点randperm后取24；A/B各4真实候选，同一24源，两池等权，最多24×8＝192个候选query slot／pair。保存每次query RNG状态、源索引、候选身份／mask与增强token。不能按GT挑source或注入GT中心以“解决捕获不足”。使用原生可达／有效域／quality监督，无监督窗口自然跳过，呈现预算照常消耗。

训练L不经过待训练G的预测中心，以避免循环依赖；模块推理B0/B1/B2仍按既有预测仿射中心定位，B3仍按四个raw候选先复核。这一原有训练／部署差异如实保留，不在来源修补时顺便改定位器。

## R2：只训练推理活动依赖，定位器候选改A/R

顺序S20epoch→C0统计1500→R4epoch→L4epoch→G4epoch，不训练C。global parent epochs为S:0–19、R:20–23、L:24–27、G:28–31。L使用A/R各4候选和同一24源，其余架构、原loss、等权和查询上限不变。

这会改变成熟定位器的训练候选分布：B的结构context候选换成R区域候选，可能改变召回、可达性、quality校准，进而改变B3复核活动资格和B0/B1/B2终端保留。它不是更换定位器架构，但**是共享基座训练配方变更**，必须单列版本并等待决定；不能作为普通接入小改动静默采用。

若要求尽量保留历史定位器训练配方，应审查R1；若优先最小活动训练依赖，可以审查R2并接受其研究影响。当前`selected_variant=null`，不替用户自动二选一。

## 独立预算账本

| 账本 | R1保留A/B | R2改A/R |
|---|---:|---:|
| 共享基座训练epoch总数（各阶段相加） | 36 | 32 |
| 共享基座训练原始pair呈现 | **54000** | **48000** |
| 无跳过条件参考更新 | 13500 | 12000 |
| 额外统计呈现／更新 | 1500／0 | 1500／0 |
| 基座预算内额外冒烟／监控影像pass | 0 | 0 |
| 后续每组模块预算（独立、未授权） | 3000呈现；条件750更新 | 相同 |
| 后续四组模块总呈现（不含基座） | 12000 | 12000 |

共享基座只重建**一次**，不是给四组各训练54000/48000次。将来完整比较必须同时报告共享基座成本和四组各自模块成本，不能只报模块2epoch掩盖基座投入。所有训练都是呈现上限，不按自然跳过追加epoch或补更新。本提案没有把完整数据集训练、旧7912或官方val作为补充数据。

## 优化、阶段与checkpoint规则

各阶段提议AdamW，S学习率3e-4，C/R/L/G为1e-3，weight_decay1e-4、betas(0.9,0.999)、eps1e-8、全局L2 clip1.0、constant、无warmup；foreach/fused关闭，FP32、内部仿射float64，无AMP/TF32。microbatch2、累积2、有效batch参考4；不做LR自动缩放。每个原生microbatch平均loss乘1/2，空监督microbatch贡献0，全空窗口自然skip，epoch尾按实际窗口flush。每阶段重新建立优化器，不继承上阶段moment。

自然跳过按阶段原生监督登记：S看`geometry.supervised`，C看`valid_pair`，R用原`skip_update`，L看原heatmap/capture及quality正负eligible计数，G复用`has_supervision`。监督loss数值为0不等于没有监督；L只有quality负样本更新时也不能据此证明定位器可用，须另外记录正样本可达与capture。不能通过补GT中心放宽条件。

这些值只是可审查提案，尚未证明适合新初始化和预算。非有限loss／梯度立即停止，不换精度／改mask／增呈现／补更新。实际循环、microbatch、原始呈现、监督／自然跳过、累计位置和实际step分开记录。

- 每stage定期保存恢复状态及每epoch状态，但**只有预定最终epoch endpoint**是后续唯一候选。不能选训练loss最低的早期checkpoint，更不能根据module_val在端点／阶段预算／R1/R2之间挑选。
- 恢复保存模型、优化器、scheduler、Python/NumPy/CPU/CUDA／组件和query RNG、完整父游标、过滤后呈现、累积位置和未step梯度、实际step/skip计数、冻结身份及code/data/config/祖先摘要。只恢复剩余预算，不安排额外优化器replay探针。
- 预算内记录预登记的训练数值及监督覆盖、参数实际变化、零末层后的上游梯度、冻结和来源完整性，不追加train-eval影像pass。没有监督、未出现应有学习或冻结失败则停止并标不可用；不靠更换候选中心或改阈值修复当前版本。
- 固定endpoint训练完成本身仍不保证定位能力或配准精度充分。本轮没有这类证据。后续工程／模块评价也只能在独立授权后进行，不把预算不充分自动转成加训。
- **基座不使用module_val选checkpoint。** 若确需用module_val挑基座版本或决定预算，需要先提交协议修订，说明module_val同时参与共享初始化选择后如何限制“严格未见”声明及后续比较；当前不提供默认豁免或改名放行。

## 向四组模块阶段交付

共同payload包含S encoder、R router、C0统计、L成熟定位器、G/H1和SAR adapter、教师身份及确定性状态；R1训练专用C以独立祖先摘要登记，可以不进入推理装配。旧context、旧128→256持有器、旧原型不从历史checkpoint加载为占位。

未来最小装配／新checkpoint schema需要单独代码审查及合成等价性验证。本轮没有删除当前wrapper字段或改动装配函数。当前源码A/R允许不消费context/projection，但不能把静态分支检查冒充已经完成完整构造／加载验证。

四组从同一payload独立复制公共权重，验证公共状态逐张量相同；B0无新增头，B1/B2/B3保持原seed2026120401隔离初始化和零末层。基座优化器全部丢弃，模块各自新优化器；模块只训练G/SAR adapter/新增correction，S/R/L/教师/统计保持冻结。模块两epoch仍用v3 epoch0、1及原presentation_token规则，**不能把模块epoch改成基座的32/36以后**来悄悄换数据日程。

现有`ScratchK4H1`不是可直接调用的这份分阶段提案：它同时训练所有活动组件，并有不同的A/R种子命名、输入约定、路由参考std及训练loss控制网格。本轮只读其源码作可行性背景，不复用其权限、训练结果、基座或驱动。
