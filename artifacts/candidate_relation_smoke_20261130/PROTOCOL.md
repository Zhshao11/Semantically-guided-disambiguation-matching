# 模块二：更新计数、假设池／拒配诊断与真实训练冒烟

本轮授权仅为：修补计数和训练日志，然后在训练集固定小样本上做真实参数更新冒烟。完整训练未授权，`configs/candidate_relation_disambiguation.json` 保持 `training_authorized=false`。结构图、假设搜索、损失数学和所有阈值不改；特别保留8px候选正确性与基础定位前3px假设质量标签。

## 预算与计数契约

`sdgm/relation_training_diagnostics.py::UpdateProgress` 明确保存：

- `iterations`：完成的批次循环次数；旧`step`仅作为它的兼容别名。
- `optimizer_updates`：实际成功调用`optimizer.step()`的次数；有更新但某参数无监督／无梯度不代表该参数也更新，梯度另记。
- `skipped_updates`：因完全无有效监督显式跳过优化器的批次数。
- 恒等式：`iterations = optimizer_updates + skipped_updates`。

每轮日志、数据顺序日志、检查点和completion均保存这些计数；恢复时显式恢复，不能从历史`step`推断更新数。缺计数的历史检查点报错，禁止悄悄推断或重置。完整检查点继续保存优化器、sampler epoch／permutation／cursor、随机状态及采样上下文。

预先选定的**正式训练入口预算口径**为实际优化器更新数：target5000，最多10000次循环；达到更新预算才完成，循环上限只负责避免无限跳过，不能被包装成预算完成。该口径已在配置中写明，但完整训练仍未启动／未授权。`budget.unit=iterations`也有明确支持和单测；本次配置采用`optimizer_updates`，不在运行后切换。

采样上下文改为显式`epoch,iteration,optimizer_updates_before,skipped_updates_before`；不再用`update`称呼循环号。A/R选择仍为每样本固定0.5概率、独立稳定种子命名空间，同一共享模块二；所有冻结证据由`shared_training_batch`生成，正式入口和冒烟调用相同函数。

## 训练诊断及分母

每轮记录总损失及initial／conditional／rank／quality四项，主要参数组梯度范数／有限性／对应监督是否存在，以及：

1. 每样本有效假设数、总数、均值；无假设样本数／batch样本数。
2. `pool_has_le3px_samples`：按固定GT控制点，池中至少一个有效假设RMSE≤3px的样本数；同时记录可用GT控制点样本数及分母。`pool_has_le3px_fraction_gt_supervised`使用后者为分母，不因无假设而移除样本。
3. quality正／负假设数，存在≤3px解释但这些解释全部未过预测质量门槛的样本数。
4. “有8px正候选但池中没有≤3px解释”的样本数，仅作风险诊断，不作为阈值失效或基础定位可修正的证明。
5. 三类拒配分别统计：无有效假设；有假设但全部未过quality≥0.5；选定一个全局假设后逐点argmax为null。第三类只在native有效源点且确实选出假设的查询上计算，分母为0返回null，而不是把整对拒配全部算作逐点null。

另记无效源点／无候选源点、逐样本rejection_reason、选中查询数。假设池GT统计只用于训练日志，不进入前向或候选抽样。

## 冒烟固定协议

入口：`scripts/smoke_candidate_relation.py`，配置：`configs/candidate_relation_smoke_20261130.json`。

- 32个训练family，各固定1对，原生256；只加载train，不创建val／test reader。
- batch4，固定现有epoch1仿射增强；结构和R真实冻结候选，不注入GT候选或人工好假设。
- 同一模块二共享A/R，沿用原AdamW1e-3／wd1e-4／betas(.9,.999)／裁剪1.0；所有图、池、正邻域、质量与拒配阈值不变。
- 主链预算100次实际优化器更新，最多120次循环。预先指定在2次更新后插入1次“全部监督掩码关闭”的训练批次探针，只用于验证skip计数，没有optimizer.step。明确区分deliberate probe与natural skips。
- 第50次更新保存检查点；主链再继续3次。独立模块／优化器从磁盘恢复，在完全相同后续样本、A/R选择、增强、上下文和采样游标下继续3次，核验参数／优化器／日志／输出一致。
- 上述3次独立重载更新是额外物理计算，主链100次已经包含不中断参考的3次；会单列`additional_replay_optimizer_updates=3`和`total_optimizer_step_calls_executed=103`，不把它们混成“主链103次”。
- 为核验质量门控整批拒配不截断监督，另对一个临时网络副本强制质量头低值，仅反向、不优化；不改变实际训练头或门槛。也记录自然出现的整批质量拒配但仍更新的真实批次数。
- 使用确定性算法和`CUBLAS_WORKSPACE_CONFIG=:4096:8`，只为可复现核验；冻结模块完整state_dict（含统计buffer）前后哈希及梯度检查不变。
- 保存smoke_last.pt仅为冒烟与恢复诊断，不是正式训练终点；后续完整训练若获授权应重新初始化，不继承冒烟权重。

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=. .venv/bin/python \
  scripts/smoke_candidate_relation.py --config configs/candidate_relation_smoke_20261130.json
```

输出目录拒绝覆盖；复跑必须换输出目录并保留原证据。默认完整训练`--phase train`仍被授权检查阻止。

## 本轮测试与结果入口

新增测试包括真实step与skip计数的检查点恢复、按实际更新／循环预算判断、拒配分母分离、GT池质量统计、质量全拒仍有有效更新，以及无假设时只有初始监督的正确行为。

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python -m pytest \
  tests/test_relation_training_diagnostics.py tests/test_candidate_relation_disambiguation.py \
  tests/test_relation_foundation.py -q
# 34 passed
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python -m pytest -q
# 183 passed，28条既有／环境警告
```

实际结果在 `reports/candidate_relation_smoke_20261130`（zzvr）、本地`outputs/candidate_relation_smoke_20261130`与仓库`artifacts/candidate_relation_smoke_20261130`。逐步日志／schedule、冻结哈希、四项损失、池与拒配统计、重载参考／分支记录和completion保留；大权重留zzvr和本地outputs并记录哈希。

## 结论边界

冒烟通过只说明真实更新、梯度、冻结与恢复链条可用。质量头初期全部拒配也可能只是学习标签分布的结果；8px候选正确性与基础定位前3px质量标签的差异，可能拒绝后续定位能修正的对应，但当前冒烟没有运行最终后端或验证集，不能据此确认发生了这种损害。暂不修改阈值、不宣布模块有效、不验证运行成本适用性，也不自动启动完整训练。
