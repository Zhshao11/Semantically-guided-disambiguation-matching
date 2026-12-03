# FHReg论文及官方零样本脚本的评价口径

核查日期：2026-12-03。原文是用户提供的《Ultra-high-resolution SAR and optical image registration: From global benchmark dataset to frequency-guided registration method》，DOI：10.1016/j.isprsjprs.2026.03.010。指标定义见PDF第11页（期刊第200页）第4.1节、式17–21；OS/MSAW零样本结果见PDF第14页表6。

本说明分别记录论文公式与发布代码。二者不是同一套完整可互换协议，不能用公开代码输出直接替代论文表6的定义。

## 1. 输入、方向和对应误差

设第i对影像的原始预测对应为I_i，鲁棒过滤后的输出对应为O_i。每个对应为光学源坐标x_ij与SAR目标坐标y_ij。已知真值几何映射H_i从光学指向SAR，则

\[
E_{ij}=\|\pi(H_i[x_{ij}^{\mathsf T},1]^{\mathsf T})-y_{ij}\|_2.
\]

坐标顺序为xy，误差单位为当前评价影像坐标中的像素；齐次坐标须除最后一维。此误差衡量“预测点对相对参考变换的对应正确性”，不同于“预测变换在独立评价点上的配准误差”。

原论文使用已配准影像与合成仿射得到参考对应；它继承原始配准残差。不能把这种名义参考变换理解为精确人工地物对应。

## 2. 论文明确写出的公式

M为全部评价影像对数。NOM_i为第i对最终输出匹配数，NIM_i按正文解释为初始匹配数，NCM_i为输出匹配中误差严格小于3px的数量。

### 2.1 SR：式17

\[
\mathrm{SR}=100\%\,\frac{\sum_i p_i}{M},\qquad
p_i=\mathbf1[\text{registration error}_i<5\text{px}].
\]

论文写明成功阈值为5px，但没有在该定义处明确给出逐对registration error_i与式21的对应关系，也未完整解释失败/空输出时的逐对误差赋值。式21又是跨影像、按点汇总的全局统计。因此不能仅凭该页无条件声称“论文SR就是我们某一种逐对RMSE<5”。

本轮涉及SR时严格区分：

- 论文式17的阈值和分母是已明确的。
- 将每对**输出对应点**的截断RMSE作为registration error，是一种需标注的实现假设；若某对只含少量正确点和大量截为5的错误点，仍可能满足RMSE<5。
- 未截断输出对应RMSE<5可作补充统计，但不是论文已明确的另一官方定义。
- 我们的独立探针SR@3/5继续保留，属于另一明确协议。

因此，上次回答“47.81%为5px阈值SR”是对原文阈值的转述，不应继续推断其逐对误差计算与我们完全相同。

### 2.2 NCM：式18

\[
\mathrm{NCM}=\frac1M\sum_i\sum_{j\in O_i}\mathbf1[E_{ij}<3].
\]

是每对影像正确对应数量的平均值，不是成功影像对数。等于3px的点不计正确。

### 2.3 Recall与Precision：式19、20

\[
\mathrm{Recall}=100\%\,\frac{\sum_i\mathrm{NCM}_i}{\sum_i\mathrm{NIM}_i},\qquad
\mathrm{Precision}=100\%\,\frac{\sum_i\mathrm{NCM}_i}{\sum_i\mathrm{NOM}_i}.
\]

这里按论文正文对NIM的“初始匹配数量”解释实现，是跨影像**先加总计数再相除**。Recall文字称找回正确点的能力，但NIM是否隐含“初始正确点数”，正文没有进一步澄清；公开代码采用初始正确点数，分母不同。本轮将两种解释分列，不能无标注混用。

### 2.4 RMSE：式21

\[
\widetilde E_{ij}=\min(E_{ij},5),\qquad
\mathrm{RMSE}=\sqrt{\frac{\sum_i\sum_{j\in O_i}\widetilde E_{ij}^{2}}
{\sum_i\mathrm{NOM}_i}}.
\]

每点误差先截断到5px，然后所有输出匹配点共同汇总。它不是逐对RMSE的算术平均，不是只统计成功配准对，也不是独立探针的中位数/P90。空输出对仍在SR和NCM的M分母内；式21的点数分母不会因空对增加点，需另报空输出/求解失败，不能用有输出对的点RMSE掩盖失败。

## 3. 官方zero_shot_msaw_os.py实际执行的规则

本轮固定上游仓库https://github.com/vision-heng/GUSO，版本f3e5420d59902edd025f06159b9a2b2320ea51d4。源文件SHA另存freeze.json。使用zero_shot_msaw_os.py这条入口，不混用utils/rs_metrics.py中的另一compute_rs_metrics入口（后者FSC阈值为5）。

### 3.1 预测及FSC

1. 模型生成原始预测匹配I_i。
2. 若少于3条，视为失败，RMSE=5，NCM/Precision/Recall=0。
3. 否则调用原封不动的`FSC(src,dst,'affine',3,'Point')`。
4. 官方FSC内部2000次采样，并在每次调用中固定numpy随机种子0；根据预测点拟合仿射，使用3px一致性阈值、源/目标去重、再用保留点最小二乘估计。
5. FSC不接收真值。短返回、非有限结果、数值异常等未被官方主入口充分保护的情况，本轮作为显式失败保留分母，不用我们RANSAC替代。

### 3.2 真值筛点后的RMSE

utils/rs_metrics.py:compute_rmse_and_inliers实际先定义

\[
C_i=\{(x,y)\in O_i:E(x,y;H_i)<3\}.
\]

对C_i按目标坐标np.unique去重，保留返回索引对应的源点。随后：

\[
r_i=\begin{cases}
\sqrt{\frac1{|C_i|}\sum_{j\in C_i}E_{ij}^2},&|C_i|\ge3,\\
5,&|C_i|<3.
\end{cases}
\]

即错误点在计算RMSE之前已被真值排除，而不是论文式21那样保留、截断至5再计算。

### 3.3 脚本SR、NCM、Precision、Recall

脚本设置`RMSE_SUCCESS=3`：

\[
\mathrm{SR}_{\rm code}=\frac1M\sum_i\mathbf1[r_i<3].
\]

由于C_i中所有误差已经严格<3，**只要保留至少3个GT正确且目标去重的点，该影像对必然满足脚本SR条件**。这个统计不能单独证明模型估计的变换在独立位置上误差<3或<5。

- RMSE：先将r_i封顶5，再对M个影像对算术平均；失败贡献5。
- NCM：|C_i|按影像对平均；即使只有1或2点，仍记NCM=1/2，但SR失败。
- Precision：逐对|C_i|/|O_i|，空输出取0，再平均。
- Recall：先在原始I_i中同样用GT筛<3并对目标去重，得到B_i；逐对|C_i|/|B_i|，分母为0取0，再平均。该分母是“初始正确且目标去重的点数”，不是论文按字面解释的全部初始点数。
- RMSE@1：r_i<1的影像对比例；不是独立探针配准误差<1。

## 4. 三套统计不能混为一列

| 项目 | 论文公式 | 官方zero-shot脚本 | 我们原独立评价 |
|---|---|---|---|
| 正确对应阈值 | <3px | <3px | 诊断另报 |
| SR | registration error<5；逐对误差计算未完全明示 | GT筛点后RMSE<3，实际等价至少3个正确点 | 预测仿射在独立有效探针上RMSE<3/5 |
| RMSE点集 | 所有最终输出对应，每点误差截断5 | 仅GT筛出的正确对应；不足3个则赋5 | 不参与拟合的固定16×16有效探针 |
| RMSE汇总 | 按输出点池化后开根 | 各影像对RMSE算术平均 | 成功求解对均值/中位/P90；SR保留全部分母 |
| Recall分母 | 正文写初始匹配数；含义存在歧义 | 初始GT正确、目标去重的点数 | 不用该项决定配准成功 |
| 比率汇总 | 先跨影像加总计数，再相除 | 各影像对比率平均 | SR按影像对 |
| 估计器 | 论文patch流程FSC+仿射；宽幅另TPS | FSC affine阈值3 | 原完整仿射RANSAC |

## 7. 可复现入口与输出

配置：configs/fhreg_metric_recheck_v1.json。

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
 .venv/bin/python scripts/recheck_fhreg_metric_rules.py
```

四个CPU进程，不需要GPU。原官方FSC函数直接加载，官方compute_rmse_and_inliers原函数体在隔离NumPy命名空间执行作一致性核对。原函数源文件不修改、不随我们的仓库重新发布。

公开指标和哈希存reports/fhreg_metric_recheck_v1；逐对FSC点坐标存私有runs/fhreg_metric_recheck_v1。失败原因、分母、点数、原RANSAC和FSC独立探针结果均保留。

原文出处：PDF第10–11页第3.4/4.1节，PDF第13–14页第4.4节和表6。代码出处：官方zero_shot_msaw_os.py、utils/rs_metrics.py、utils/fsc.py（固定版本如上）。
