# 结构区域路由训练与四路冻结基座比较

历史代码审查阶段已结束；用户明确授权真实更新冒烟通过后进行学习分配／固定空间分配等预算训练。本轮不扩大代码审查范围，不更新下游，不调验证超参数。

## 固定协议

入口配置：`configs/structure_region_training.json`。区域定义、限幅及损失读取既有 `configs/structure_region_routing.json`，后者的历史“review only”说明保留为历史；新配置明确记录本轮授权。冻结完整匹配设置读取 `configs/matching_foundation.json`。

- 原生256、144源点、32×32目标网格；8px正邻域、24px顺序NMS和4候选预算不变。
- 结构前端、已有结构上下文、共享局部精定位器及几何选择／拒配保持原样。
- 只训练区域分配头（学习分支）、phi、跨模态兼容投影和限幅路由强度。无DINO或新语义训练。
- 两支全部共同参数同初值、独立存储；共用同一实际批次及其增强；学习分配比固定空间分配多内容分配参数，不是等参数容量对照。
- 一个预定配对种子2026112911，每支5000次更新，batch16、AdamW、lr1e-3恒定、wd1e-4、梯度裁剪1.0；不按验证选终点。
- 历史review测试不替代真实更新冒烟；正式训练不继承冒烟权重。

## zzvr执行

仓库根目录：`/mnt/sda/zhushihao/Semantically-guided-disambiguation-matching`，使用现有 `.venv/bin/python` 与配置中的GPU6。

```bash
PYTHONPATH=. .venv/bin/python scripts/run_region_training.py --phase smoke
PYTHONPATH=. .venv/bin/python scripts/run_region_training.py --phase train
PYTHONPATH=. .venv/bin/python scripts/run_region_training.py --phase evaluate
PYTHONPATH=. .venv/bin/python scripts/summarize_region_foundation.py
```

发生训练中断时，从最近1000步完整检查点重放未保存部分：

```bash
PYTHONPATH=. .venv/bin/python scripts/run_region_training.py --phase train --resume
```

输出目录固定为 `reports/structure_region_training_20261129`；完成记录不覆盖。复跑新实验需先更换输出目录并保留新的锁定配置。

## 真实更新冒烟契约

从32个训练family各抽1对，固定已有epoch1扰动。两支各更新100步；核验所有新增参数变化、各参数组梯度有限非零及损失响应。冻结模块的完整state_dict哈希覆盖参数与运行统计buffer，并检查没有冻结梯度。训练直接调用区域模块与稠密损失；`run_matching`的`@torch.no_grad()`仅用于评价。

保存区域参数、AdamW、Python／NumPy／Torch／CUDA随机状态、显式采样器epoch／permutation／cursor。随后比较直接续训2步与从磁盘重载续训2步；记录参数、优化器、稠密分数和候选的一致性。真实结果保存在 `smoke_response.json`，不以静态测试替代。

## 评价口径

A＝4结构；B＝2结构+2已有结构上下文；R＝2结构+2学习区域融合；R-fixed＝2结构+2固定空间区域融合。4路均复用同一完整冻结消歧、局部精定位、选择／拒配及鲁棒仿射估计，不向下游加入区域描述子或融合分数。

952对固定验证集和扰动不变，每对轮换4路执行顺序。主指标为有效GT重叠域17×17探针映射RMSE≤3px的成功率；全部尝试影像对进入分母，包括拒配。另存条件误差、拒配数、1/2/5px门槛及逐阶段耗时。候选@4≤8px、新增／丢失和补救率只用于解释。

完整family配对bootstrap2000次，保存逐family变化。区间只描述固定训练模型下样本不确定性；一个配对种子不支持训练稳定性结论，来源组隔离也不等于地理独立。

OS最终测试和UBCv2继续封存。本轮仍是合成标签相对的开发回归，不认证真实底图精度；正式论文数据集、比较方法和评价协议仍待确认。

## 结果位置

- `REPORT.md` 与 `registration_summary.json`：主结果及局限。
- `smoke_response.json`、`smoke_attempt_record.json`：真实更新、续训与冒烟比较器修复历史。
- `training/completion.json`：冻结状态、共同初值、训练顺序与权重哈希。
- `training/shared_schedule.jsonl`、`training/training.jsonl`：完整实际样本／增强和两支逐步诊断。
- `evaluation/per_pair.csv`、`transforms.jsonl`、`queries.npz`：逐对指标、GT及估计变换、候选与最终选择，包含独立误差核验所需探针有效掩码。
- `paired_family_changes.csv`、`stage_timings.csv`：family配对明细和耗时。

轻量结果同步Git仓库 `artifacts/structure_region_training_20261129`，完整数值输出同步本地 `outputs/structure_region_training_20261129`；完整AdamW权重留在zzvr并提供SHA256。
