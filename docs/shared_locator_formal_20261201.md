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
