# 共享模块二固定5000次实际更新协议

授权：本轮用户明确允许一个A/R共享模块二正式训练5000次实际更新，固定终点评价；此前冒烟100+3次不计入，不加载冒烟权重。OS最终测试与UBCv2继续封存。

## 固定代码与记录边界

训练工作区：`/mnt/sda/zhushihao/sdgm-module2-abdd363`，分离HEAD固定为完整提交：

```text
abdd3631777b4c7cfb2a6777925f91a0504d575d
```

训练网络、损失、冻结A/R候选、假设搜索、局部定位与后端代码全部直接从该checkout导入；启动前检查无sdgm／训练脚本改动，终点复核源文件SHA256。既有reports和Python环境以符号链接只复用资源，未复制或更新基座数学。

本次新增配置／执行／统计脚本位于主工作区。`run_candidate_relation_formal.py`仅包装原`train`的batch与optimization_step结果，记录新初值／空优化器身份及用户要求的A/R质量诊断，未修改原优化步骤。observer不做随机抽样、不影响输出或梯度；源码哈希与初值独立重建核验保存。

## 训练锁定

- 新初始化种子2026113002，sampler种子2026113003；原假设采样种子2026113001。
- 新单个模块二、新AdamW、新sampler与随机状态；共享A/R、每样本各0.5概率。
- batch8，AdamW lr1e-3恒定、wd1e-4、betas(.9,.999)、梯度裁剪1.0；无学习率调度，故不存在按循环误推进调度。
- 预算：5000次成功optimizer.step；iterations=optimizer_updates+skipped_updates；循环安全上限10000。上限不足预算则incomplete，不放宽规则或改变预算。
- 初值在第1次更新前保存为fresh_initial.pt，优化器state必须为空。独立CPU按固定种子重建初值并核对state_dict哈希。
- 每100循环原脚本原子保存last.pt用于恢复，终点按实际5000更新；过程点不运行验证、不选优、不追加训练。
- 编码器／结构描述子、A/R生成、R已有权重、基础定位器和几何后端冻结，参数、buffer与输入权重SHA256核验。
- 保持8px候选标准、3px基础定位前假设质量标准、quality≥.5、原正集合／loss权重与所有几何阈值和随机设置。

## A/R分开的池与质量统计

训练每个实际样本呈现保留generator、有效假设数、GT控制域是否可监督、池有无≤3px解释、是否任何质量通过、是否保留好解释、最终是否选中好解释、空选项和整对拒配。

各A/R统计如下矩阵，行是池存在／不存在≤3px解释，列是至少一个质量通过／全部不过；有GT控制域但无有效假设属于“无好解释、全部不过”，并另外统计无假设。无GT控制域不伪造负标签，单独排除／计数。

两个条件率的共同分母是池中确有好解释的样本：

1. 至少一个好解释也通过quality；只通过坏解释不计成功。
2. 实际rank选出的全局假设是好解释；GT不改变选择。

保存逐步、每500更新窗口和总累计。训练重复呈现不当作独立样本或验证证据。终点952对也执行相同离线诊断。

## 六条完整终点链路

同一952对／238个来源family、固定原生256／144源／候选及有效域和扰动：

1. A原选择。
2. R原选择。
3. A+共享模块二5000终点。
4. R+同一共享模块二5000终点。
5. A+非学习多假设几何基线。
6. R+非学习多假设几何基线。

非学习基线直接调用已审查`nonlearning_disambiguation`，同256次尝试、8px唯一支持、2px锚点投影去重、最多4假设、最多1次后端；无新学习头。其quality=0视为支持有效池在.5规则下合格，是启发式资格，不是校准预测。

原选择保留既有4096提案、最多8解释等原设置，不为了匹配新方法而改变。六条链路各自完整提特征、生成候选、选择、局部定位和鲁棒拟合。每对图像循环轮换首执行方法，warmup不计入，CUDA同步包裹完整调用；包含CPU采样／同步和重采样，不包括数据加载／离线GT诊断。不得拿合成模块前向耗时作总耗时。

主指标：全部952对分母的RMSE≤3px成功率（拒配也失败），family配对差值与2000次整family bootstrap95%区间、逐对成功新增／丢失、完整耗时。主比较A新−A原、R新−R原、R新−A新，并分别比较学习与非学习基线。

保存互斥结果归因：成功；无有效假设；质量全不过；未选出任何对应／全null；后端无有效估计；后端有估计但GT RMSE>3。逐点null另以选定假设后的native有效查询为分母。原选择没有新质量／null头，其对应字段不解释为经过质量预测。

## 执行入口

在固定checkout的cwd使用原环境，扩展脚本从主工作区绝对路径执行：

```bash
PYTHONPATH=. .venv/bin/python /mnt/sda/zhushihao/Semantically-guided-disambiguation-matching/scripts/run_candidate_relation_formal.py \
 --config /mnt/sda/zhushihao/Semantically-guided-disambiguation-matching/configs/candidate_relation_formal_20261130.json \
 --extension-root /mnt/sda/zhushihao/Semantically-guided-disambiguation-matching
```

若外部中断，仍从原完整checkpoint恢复，加`--resume`，不重置计数或另起种子。

训练终点完成后一次评价：

```bash
PYTHONPATH=. .venv/bin/python /mnt/sda/zhushihao/Semantically-guided-disambiguation-matching/scripts/evaluate_candidate_relation_formal.py \
 --config /mnt/sda/zhushihao/Semantically-guided-disambiguation-matching/configs/candidate_relation_formal_20261130.json \
 --extension-root /mnt/sda/zhushihao/Semantically-guided-disambiguation-matching
```

同目录`summarize_candidate_relation_formal.py`生成主表、family区间、门控诊断、误差独立复核和图。

## 限制

一个训练种子只提供初步证据；family区间不替代训练随机性，也不认证地理独立。误差仍相对合成标签，不认证底图真实精度。3px门控可能与8px粗候选和后续可修正范围存在差异，但不因初期拒配或终点结果改阈值。固定池回放已有接口，本轮不追加回放选参实验；完整流程的学习／非学习对照优先。

终点结果不佳也不额外训练；完成后如实报告，再决定哪些对照值得补种子。
