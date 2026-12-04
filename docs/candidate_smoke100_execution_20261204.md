# B0–B3 有界冒烟执行记录

配置基点：`33db5e17e9981244d31f35baa11a6cf31ac12fec`；方法审查基点：`2fad43040379b10c7a00617e5122a19505248264`。

授权文件为 `configs/candidate_mechanisms_smoke100_authorization_20261204.json`，明确 configuration_locked=true、smoke_execution_authorized=true、formal_training_authorized=false。它只覆盖原提案的待锁定／执行禁止状态，不改动配置数值或方法代码。原配置摘要与完整参数清单摘要保持配置基点记录。

执行入口 `scripts/run_candidate_smoke100_sequence.py` 按 B0→B1→B2→B3，各启动独立 main 进程，再对已完成主路径启动独立 recovery 进程。四组从同一已审计终点重新初始化；恢复只从各自 update_050 续到 update_052，对照主路径 52，绝不覆盖 100 终点。每组最多 100 主更新／150循环，恢复额外 2 更新／8循环；人工探针更新为零。任何执行失败、循环上限未完成或恢复比较失败都停止，不隐式重启或追加更新。

运行前核对固定执行提交（外置 execution_source.json 逐文件绑定 Git 提交）、原配置摘要、完整参数名称／shape／dtype／顺序与初值摘要、实际 Python／PyTorch／CUDA 环境及 GPU UUID。远端使用独立源码快照，不更新其他实验目录。

固定8对数据与原候选日程不变。监控只在0／25／50／75／100；仅0和100完整节点导出，25／50／75保存精简指标、不调用终端。监控恢复全部 RNG 和模式。每次实际更新检查全部264冻结状态张量精确相等、eval、requires_grad、grad、优化器排除；记录逐参数数据梯度、真实增量和Adam step。零末层首步现象与后续上游学习分开报告，不能用AdamW衰减变化代替数据梯度证据。

交付证据包括：

- `B*_main.log`、`B*_recovery.log`：原始标准输出及错误。
- `process_ledger.json`：独立进程PID、命令、起止时间与返回码。
- `B*/main/update_ledger.jsonl`：每个主循环、自然跳过、真实step、五项损失、逐参数梯度与增量、Adam step、输入和RNG指纹。
- `B*/{main,recovery}/frozen_initial.json`、`frozen_updates.jsonl`、`frozen_final.json`：冻结状态审计。
- `B*/recovery/recovery_comparison.json`：恢复模型／优化器／日程容差，输入／候选／RNG／游标／计数精确比较及损失比较。
- `B*/main/monitor_000`、`monitor_100`：完整逐对节点诊断、数组及元数据绑定；中途monitor目录只有精简结果。
- `B*/{main,recovery}/receipt.json`、`sequence_receipt.json`：主更新与恢复额外更新独立台账、数据访问、冻结状态和停止回执。
- `checkpoint_roundtrips.jsonl`：保存／回读摘要验证；各固定更新状态checkpoint保留在远端。

候选诊断≤2px，训练标签8/12px，历史17×17控制点与最终≤3px工程口径保持原样；不作为官方16×16严格SR@5／SR@3结果。不得以8对成功率改善作为验收或调参目标。

FP32、float64仿射、无AMP／TF32；不承诺CUDA逐位恢复。恢复容差已在原配置预注册；共享GPU耗时只作工程记录。完成后不启动正式训练，不追加更新，等待审查。
