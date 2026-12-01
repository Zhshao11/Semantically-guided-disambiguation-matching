# 共享128→256定位器：首轮正式配对训练锁定协议

本轮用户已明确选择“现在启动正式配对训练；评价作为独立后续阶段”。基线提交`d11dc7f54f6286495ae80b73cb756eab1befb67d`；本地及zzvr初始工作区干净。本轮不设计网络模块、不改定位器或损失数学、不开展验证/封存评价。

入口：`scripts/train_deferred_locator.py --config configs/deferred_locator_formal_20261201.json --phase train --device cuda:6`。保留历史`configs/deferred_locator_training.json`关闭状态；新正式配置显式授权，新的输出目录`reports/shared_locator_formal_20261201/seed2026120101`，已核实此前不存在。不从smoke checkpoint或optimizer恢复。

| 项目 | 锁定设置 |
|---|---|
| 模式A | projection256_only，1088个可训练参数 |
| 模式B | projection256_and_residual，6466个可训练参数 |
| 初始化 | 从既有冻结结构/原legacy refiner构造全新共同初值；两模式实际state_dict摘要相同；AdamW state空 |
| 主预算 | 每模式5000次实际optimizer.step；最多7500次循环，超限标为未完成 |
| 种子 | training2026120101，private sampler2026120102；首轮仅1个配对种子 |
| 数据 | 完整native256 train：7912对、1976个family，无32对subset；原训练增强/有效域/源点/纯结构A4候选 |
| 配对 | 每批一次冻结编码/A候选生成，两模式共用样本、增强、查询和候选；同skip资格、同实际更新数 |
| 冻结 | 编码器、128投影及估计、局部质量头；A残差；候选生成和几何后端不训练 |
| 质量 | 只诊断；有效候选中性权重，不硬拒配、不参与拟合权重或候选排序 |
| batch/query | batch2，每对24个查询；两模式相同 |
| 优化器 | AdamW，lr3e-4，weight_decay1e-4，betas(.9,.999)，clip1.0，恒定LR；foreach=False、fused=False |
| GPU | cuda:6，RTX5090，UUID GPU-c32175d3-7e65-83aa-a3f6-fb85fe6a6c17 |
| 数值 | FP32，AMP关闭，TF32关闭，matmul_precision=highest；cudnn.benchmark=False，cudnn.deterministic=True；全局strict deterministic=False |
| CPU/环境 | 2线程，CUBLAS_WORKSPACE_CONFIG=:4096:8；只存当前GPU RNG，不初始化其它GPU的RNG上下文 |
| 检查点 | 固定5000终点为主；last.pt每100循环用于恢复，不按验证挑选、不临时追加预算 |
| 后续评价 | 本轮不启动。保存同一新适配器零更新初值checkpoint，未来分别与A/B训练终点共用三路径比较 |

启动前额外锁定/验收：

- `configure_execution`在读取训练数据及创建optimizer前核验设备、物理UUID、数值设置及AdamW实现；实际设置写入`start_receipt.json`。PyTorch UUID不带`GPU-`而nvidia-smi带前缀，已仅规范化UUID本体比较；最初预检误差发生于0更新，未改设备。
- 检查完整train对数/family数，训练manifest摘要纳入source身份；不沿用32对smoke视图。
- 零更新`initial_locators.pt`保留两模式初值、source与config、共同初始摘要及optimizer_states_empty=True；未来评价不必重新随机初始化。
- optimizer post-hook独立核验每模式真实step次数与progress一致；保存循环/更新/跳过计数、日程摘要链、每步输出摘要/梯度/训练诊断，沿用已修复的严格历史恢复。
- 检查点/source/config身份、冻结参数/buffer核验继续执行。GPU不保证反向或续训逐位一致；仅外部Schedule/增强/候选严格配对。先前严格CUDA反向限制没有被隐藏。
- 整个训练范围计时包含取批、增强、冻结编码、候选生成、两模式前后向、AdamW、日志和恢复检查点；GPU同步后记录峰值allocated。不是完整配准推理耗时。

预检：124项专项测试通过（含既有117项和7项正式运行设置检查），1个第三方pytest插件弃用警告；设备预检无optimizer、无更新。定位器、监督、候选和几何数学源文件与基线保持不变，新增代码仅运行设置、共同初值归档、计数/资源记录。

训练结果及实际固定提交以本次交付receipt与配套artifact为准。训练结束后停止，不自动开展评价或追加种子；单种子不能证明稳定性，训练日志只相对于当前合成标签解释，不能替代完整配准评价。

## 固定终点结果与独立核验

正式训练已完成，无恢复重跑。每模式**5000次实际更新**，共5001次循环、1次共同自然跳过，optimizer post-hook各记录5000调用；A的4个参数及B的8个参数AdamW state.step均为5000。没有依据验证选点、追加预算或增加种子。

训练数据：7912对、1976个family全部实际出现；共10002次样本呈现，epoch1完整遍历后进入epoch2。重复呈现不能当作额外独立样本。跳过发生于iteration4051，两组该批的256可达监督数均0，因此共同不更新；依协议完成第5001循环后才达到5000次实际更新。详细样本、query、增强seed、候选内容摘要及资格统计完整保留。

`scripts/summarize_deferred_locator_formal.py`为**只读**终点审计：加载零更新初值和last.pt、重算全部5001条日程摘要/计数递推、核对所有来源文件/冻结参数buffer摘要、检查实际权重变化和真实optimizer状态；没有创建optimizer或执行前向评价。核验通过，末日程摘要：

`0b89218561fc43cd6da33227323235fe376c719c78bec4e52ef72d6700a257c2`

| 参数组 | A ΔL2 | B ΔL2 |
|---|---:|---:|
| 光学256投影 | 0.646424395 | 0.646348512 |
| SAR256投影 | 0.970199739 | 0.969757334 |
| 残差头 | 0.000000000 | 0.994134397 |
| 128投影 | 0.000000000 | 0.000000000 |
| 质量头 | 0.000000000 | 0.000000000 |

两模式可训练组均有累计有限非零梯度，冻结组参数/统计量及实际来源文件均未改变。128分支仍冻结；质量仅诊断，不作为hard gate、候选排序或拟合权重。候选生成/几何后端未训练；本轮没有调用完整配准评价。

| 在线训练流诊断 | A | B |
|---|---:|---:|
| 首100循环平均总loss | 11.521578 | 11.521924 |
| 末100循环平均总loss | 11.408978 | 11.408046 |

累计256可达率在两模式均为7.0568%，分母为本训练流该尺度有效候选机会数，包含远离GT的结构候选。逐尺度分母/不可达窗口/GT支持缺口等见endpoint_audit。**这些是不同在线增强样本的训练统计，不是固定监测集结果，不足以证明训练改善、B优于A、收敛或晚选带来配准收益。**

### 数值设置、时间与资源

设备/数值/AdamW实际值均与启动前锁定一致，详见`start_receipt.json`与endpoint_audit中的actual_optimizer_parameter_groups。PyTorch2.11.0+cu128、CUDA12.8、GPU cuda:6；全FP32/无AMP、无TF32，foreach=False/fused=False。AdamW实际eps=1e-8、amsgrad=False、maximize=False、capturable=False、differentiable=False，均原默认数值，未在运行中改变。GPU外部采样/增强/候选日程配对一致，不承诺反向或续训逐位一致；本次没有断点续训。

GPU同步计时训练墙钟482.0273秒（约8.03分钟），allocated峰值408.760742 MiB；范围包括完整训练循环的取批/增强、冻结编码/A候选生成、两个模式真实前后向/AdamW状态、日志和检查点，峰值不代表nvidia-smi整进程保留显存。**不是完整配准推理耗时**。

### 固定权重与后续独立评价起点

| 类型 | state_dict SHA256 |
|---|---|
| 两模式共同零更新初值 | `6688c1b6635d12c0652960310415f85e705c74cac7c7637f0dbd87a321cccb4e` |
| A固定5000终点 | `96a00d8850e89d73cdc282c34be3a5e6b48902e5d858dbeff4ac8f199984bbf3` |
| B固定5000终点 | `49845b253c4b0e32be5a8fc5ebf0c4228e6cf63a9cb6ebf80265ac1a7cf7b090` |

`initial_locators.pt`保留同一新适配器的两种模式零更新state_dict，实际optimizer更新0、状态空；`last.pt`保留两模式固定终点、实际optimizer、日程/RNG/配置/source身份。两个文件的`locators`下键为`projection256_only`、`projection256_and_residual`，不能加载smoke checkpoint或旧质量决策版当初值对照。

下一阶段才独立用该新适配器的未训练初值、A终点、B终点分别共享single_candidate/multi_early/multi_late_shared流程进行比较；质量决策始终取消。**本轮评价未启动**，不能从本轮训练日志直接得出局部纠错改善、B优越或晚选有效性结论。首轮只有1个配对种子，结果稳定性尚未检验。

### 交付证据

`artifacts/shared_locator_formal_20261201`含预检124项测试真实日志、启动配置/环境/共同初值证据、完整固定终点及初值权重、5001条日志的无损gzip、只读endpoint_audit、冻结/source前后摘要、配置及实际参数身份。`training_log_storage.json`记录原32,602,088字节日志与gzip字节数及SHA256；原日志仍保留zzvr与本地outputs，不把压缩文件摘要误称原内容摘要。

训练执行代码固定提交`6e5b59e98d91b06b73eaa88aea86c85d1c8949af`；最终结果交付提交另在receipt/消息提供。源代码/历史审查配置中的数学未改；`release_audit.json`提供基线与当前SHA核验。所有步骤只访问训练划分、训练日志和固定权重，无验证选参、无封存测试、无UBCv2、无精度比较。

本轮目标完成：固定预算训练及材料核验。停止，等待独立评价阶段的后续指令，不自动追加种子、预算或模型模块。
