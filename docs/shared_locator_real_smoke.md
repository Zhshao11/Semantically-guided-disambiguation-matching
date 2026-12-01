# 定位器恢复历史修补与真实更新冒烟验收

审查起点：`8e6e5cb919df474bd652e5731ccd5d562cb28133`。本地/zzvr初始HEAD一致、工作区干净。只修补训练工程和执行本轮明确授权的冒烟；定位器/监督/候选/几何数学不变，没有新网络模块。

## 1. 两处恢复问题的修复

实现：`sdgm/locator_training_history.py:recover_training_history`；正式入口`scripts/train_deferred_locator.py:train`恢复分支直接调用。

1. 从第1条日志开始，用保留的`schedule`重新计算与原写入完全相同的SHA256摘要链：`sha256(previous_chain + canonical_schedule_sha256)`，起始64个0。每条必须与该行`schedule_sha256`一致，最终必须与检查点一致。规范化沿用`deferred_identity.digest_json`，不使用运行时hash。此处绑定的是日程内容与计数，不宣称日志所有诊断字段均获得签名认证。
2. 每行`iterations`必须连续；`skipped_update`必须是bool；`optimizer_updates/skipped_updates`必须与前行按是否跳过递推，且二者和等于iterations。最后三个计数必须与检查点完全相同，不能只检查行号。
3. 先按检查点覆盖的N条物理记录验证完整、可解析的历史，才处理其后尾部。检查点范围内损坏/缺行/半行/空行均失败，不当作尾部忽略。
4. 检查点后完整记录必须继续相同摘要和计数链；最后一个**未以换行结束**的JSON残片可截去。完整但损坏的记录、重复/倒序等不能确认正常中断的情况保守失败。
5. 所有检查通过后才原子替换截断日志；移除字节另存`training.jsonl.uncommitted_<SHA256>.bin`，并写恢复receipt。验证失败不改原日志。未改变检查点之前的原始字节。

专项`tests/test_deferred_locator_history.py`覆盖：正常恢复；编号连续但样本/查询内容改变；行摘要/末摘要改变；skip标志/计数递推/检查点计数改变；键序规范化；覆盖范围内缺失/损坏/半行；有效检查点+后续完整行+最后半行；重复已提交记录；完整坏尾行；零迭代检查点。

## 2. 训练更新核心与B分支验收

将原有A/B配对更新原样抽出为`scripts/train_deferred_locator.py:paired_step`，正式入口和冒烟共用；没有复制另一套loss或网络。新增记录每步实际输出内容摘要及`residual_applicable_candidates`。

A/B均forward并确认共同skip资格、均backward并检查有限梯度后才执行各自optimizer.step。256投影仍检查梯度存在；B在有适用残差监督时也要求残差头各参数梯度存在且有限。**不要求每参数每步非零**；是否产生实质学习信号/更新由冒烟累计梯度及相对共同初值的参数变化验收。

新冒烟入口`scripts/smoke_deferred_locator.py`和独立`configs/deferred_locator_smoke.json`仅授权固定100次主更新；原`configs/deferred_locator_training.json`内容保持不变，`training_authorized=false`、正式5000次未授权。冒烟的模型、AdamW与采样状态独立创建，不能用于正式初始化。

## 3. 固定数据与执行预算

- 32个train family各随机取1对，subset_seed=2026120103，不按模型/GT表现选样。使用原生256、现有OSFamilyDataset训练增强、原A4结构候选；没有GT候选注入。
- 原reader核验既有freeze_receipt并预载train图像后取32对。未构造val/test Dataset，未加载验证/封存影像或开展评价；既有划分文件摘要核验不用于选样或训练。
- A/B相同初值、数据顺序、增强与源点；batch2，每对24查询，原lr3e-4/AdamW/损失/窗口/阈值不变。32对在各epoch重复呈现，100批次是200次样本呈现，**不是200个独立图像对**。
- 主链CPU、2线程，`torch.use_deterministic_algorithms(True)`，AdamW显式foreach=False、fused=False；为逐位验收固定实现路径，未搜索验证配置。

| 分项 | A实际更新 | B实际更新 | 是否计入主100次/正式预算 |
|---|---:|---:|---|
| 连续主冒烟 | 100 | 100 | 主冒烟100；正式0 |
| 从50次检查点重载后回放尾部 | 50 | 50 | 独立续训核验；正式0 |
| 人工无256监督探针 | 0 | 0 | 不占主循环、不占正式；单独统计 |
| CUDA确定性反向能力探针 | 0 | 0 | 未创建optimizer，不占预算 |
| GPU真实资源探针 | 3 | 3 | 独立工程核验，正式0，权重丢弃 |

因此实际执行总计每模式153次optimizer.step，但主冒烟验收终点仍严格100次；没有把续训回放或资源探针偷算成“只训练100次”，也没有消耗正式预算。

## 4. 四项验收结果

### 4.1 预定分支确实更新

主链100次迭代=100次实际更新，两个optimizer的step post-hook均记录100调用，自然跳过0。每模式从未更新共同初值开始。

| 模式 | 光学256投影参数Δ L2 | SAR256投影参数Δ L2 | 残差头参数Δ L2 |
|---|---:|---:|---:|
| A：projection256_only | 0.1399610717 | 0.1632755050 | 0 |
| B：projection256_and_residual | 0.1400106664 | 0.1633064881 | 0.1504255564 |

两侧投影weight/bias均改变；B残差4个参数张量均改变。100个批次均有适用残差监督，首个适用的实际训练批次及全部query/增强seed保存于`parameter_updates.json`，不是额外合成候选。

逐参数梯度有限；投影每组200条正梯度记录=2个参数张量×100批次，B残差400条=4张量×100批次，不能解释成400个独立样本。记录允许某些步/参数为0，不依赖“每一步都非零”的机械规则。本次累计信号和参数变化明确非零。

### 4.2 冻结状态

每个主/续训步骤都核验：编码器、原legacy模块、各模式128投影/质量头、A残差头的state_dict（含buffer）摘要完全不变；冻结参数梯度None，冻结统计层保持eval。GPU探针同样核验。原定位器、loss、A生成、后端源文件SHA及正式配置与审查起点一致。

### 4.3 真实更新后续训逐位一致

连续运行到100；真实第50次更新后保存模型、optimizer状态、私有Schedule、进度、日程链及Python/NumPy/Torch RNG。然后从全新同初值对象加载该检查点，恢复log特意写入：前50条已提交历史、实际第51/52条完整未提交记录、`iterations=53`的最后半行JSON。

恢复receipt确认：保留50条；移除2条完整记录+最后半行，共13137字节，原字节有备份；重算摘要链与检查点一致。随后真实执行另外50次更新，不能以重新初始化优化器替代恢复。

`continuation_equality.json`记录全部成功：

- 模型参数/buffer、AdamW全部状态、Schedule游标/生成器、进度、日程链与RNG实际内容逐位一致；张量比较原始字节，不用allclose/atol。
- 全100条日志逐字节相同，覆盖逐步损失、梯度、日程、计数及各步输出内容SHA256；最终候选输出实际张量也逐位相同。
- 设备和确定性条件相同：CPU、2线程，严格deterministic；没有用“足够接近”替代一致。

**GPU范围限制实测定位明确**：当前PyTorch 2.11.0+cu128/CUDA12.8的`grid_sampler_2d_backward_cuda`在strict deterministic下抛出“不具备确定性实现”。能力探针只forward/backward，没有optimizer，更新0；没有假装GPU逐位证明通过。CPU逐位证明已完成。之后仅对GPU资源探针明确关闭strict确定性，做3次真实更新，不用于续训一致性结论。

### 4.4 跳过与资源

人工探针只把同一训练输入的GT监督mask清空，走与正式训练相同`paired_step`：返回skip=True，两个step hook均0调用，参数、optimizer、sampler、进度、RNG逐位不变。该探针在主循环外单列，不增加主iterations/skips。自然训练中未遇到跳过：主日志自然skipped_updates=0，不能将探针混成一次自然跳过。

资源（RTX5090，cuda:6，固定实际训练批次，含真实反向及AdamW状态）：

| 项目 | 值 |
|---|---:|
| GPU allocated常驻baseline | 92.3784 MiB |
| GPU allocated峰值 | 408.7607 MiB |
| 相对常驻增量 | 316.3823 MiB |
| A末态optimizer tensor | 0.008316 MiB |
| B末态optimizer tensor | 0.049362 MiB |
| GPU两模式各3次更新总时间 | 0.358932 s |
| CPU主100批次墙钟 | 93.1425 s |
| CPU续训50批次墙钟 | 45.2298 s |
| CPU整进程RSS highwater | 2673.3281 MiB |

GPU开始统计前已完成冻结A输入生成，baseline包括外部冻结模型、两模式locator和该批raw特征；峰值包括新forward/backward及AdamW状态，不是完整编码/匹配/配准吞吐。GPU计时前后同步，非预热后的正式性能基准。CPU墙钟包含取批/增强/编码/训练/诊断/日志/检查点；CPU RSS是含train预载的整进程高水位，不是单个定位头独立内存。没有将CPU和GPU成本混用。

## 5. 证据、命令与限制

证据根目录：`artifacts/shared_locator_smoke_20261201`。包括：

- `tests_final.log`：117项通过，1个第三方pytest插件弃用警告，18.23秒；该专项测试过程仍禁止optimizer创建。
- `run/completion.json`、两路`continuous/resumed/training.jsonl`、实际50次/100次检查点与optimizer状态、SHA清单；checkpoint明确标为smoke，不得做正式起点。
- `parameter_updates.json`、每步梯度/输出摘要、冻结前后摘要、32对train清单；`final_candidate_outputs.npz`为终点候选输出。
- `continuation_equality.json`、`resumed/resume_history_receipt.json`及被截尾部原始备份。
- `continuous/artificial_skip_probe.json`、`gpu_resource_probe.json`完整错误与资源记录、environment/source SHA前后记录。

复现入口（必须使用新的output配置以免覆盖现有证据）：

```bash
PYTHONPATH=. .venv/bin/python scripts/test_deferred_review.py
CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=. .venv/bin/python \
  scripts/smoke_deferred_locator.py --config configs/deferred_locator_smoke.json
```

本轮修复和冒烟均通过；没有更改模型、损失、阈值、候选或拟合预算，没有进行验证选参、最终测试或UBCv2。OS对应仍是名义底图+合成扰动标签，当前loss/坐标变化仅为工程诊断，不认证真实注册精度或泛化。正式5000更新配置仍关闭，也不从本轮smoke权重/optimizer续接。

完成固定提交和同步后停止；不自动扩大冒烟、正式训练或开展精度评价。
