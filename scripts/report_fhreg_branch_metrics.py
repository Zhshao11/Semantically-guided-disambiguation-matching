"""Report the two FHReg metric protocols on two separately named backends."""
import json
from pathlib import Path


root=Path('artifacts/fhreg_branch_metrics_20261203')
data=json.loads((root/'summary.json').read_text())
execution=json.loads((root/'execution.json').read_text())
completion=json.loads((root/'completion.json').read_text())
lookup={(r['model'],r['stage']):r for r in data}
models=['branch1','branch2','branch3','branch4','independent1x1']
names=dict(zip(models,['分支1','分支2','分支3','分支4','独立1×1']))


def fmt(v):return '不可用' if v is None else f'{v:.3f}'
def table(headers,rows):
    return '\n| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)+'\n'


text='''# 四分支与独立1×1：按FHReg规则重算指标

已按用户提供的《评价规则.md》分开计算**论文公式口径**与**官方zero-shot脚本口径**。对象为正式5000步终点、成熟64→128精定位后的五组冻结真实对应，同一952对／238来源组。结果同时区分原后端历史输出，以及对同一初始对应重新调用官方FSC的输出。没有模型前向、训练、权重重选、融合或最终分支选择。

**不能把FHReg脚本SR直接解释为我们的变换配准成功率。** 官方脚本先用GT筛出误差<3px的对应并按目标坐标去重，只要剩下至少3点就满足其SR；这不保证预测矩阵在公共控制点上误差<3或<5。论文式17的逐对registration error计算也未完全明示，因此下文不把某一种实现假设称为“已确认的论文SR”。

## 输入和对应点定义

- 初始I：历史64→128实际定位有效的对应，位于原质量阈值／几何gate筛选之前，一源一点。四分支读取`locator_refined/locator_valid`，1×1读取`local_refined/local_valid`。不是仿射投影点，也不是候选坐标或GT注入点。
- 原后端O：原拟合成功时的历史`backend_inliers`；原拟合失败时为空输出，失败时返回的诊断内点另存计数但不作为成功输出。没有重新调用原后端。
- 官方FSC的O：未改动官方`FSC(I_source,I_target,'affine',3,'Point')`返回对应；2000次内部采样、每次调用numpy seed0。它替代了原质量/几何筛选与鲁棒后端，是**另一个后处理设置**，不能把其变化全部称为指标重算或模型提升。
- 不根据GT过滤I/O，不使用此前对应诊断的2px半径或Q域。全部实际输出对应按FHReg公式计数，包括GT投影落到原图边界外但数学上仍可评价的点。GT只在估计完成后用于指标。
- 光学source→SAR target，xy顺序、原图256像素中心单位；齐次GT除最后一维。四分支和独立1×1的样本、来源组和历史公共评价域摘要逐对一致。1904份历史NPZ摘要全部核验。
- 空输出/失败仍在SR及NCM的952分母中，官方RMSE贡献5；论文池化点RMSE没有空对对应点分母，必须连同失败数阅读。

## 原流程的变换级评价回归

该表只用于保持语义清楚：仍使用归档17×17公共有效控制点，**不是FHReg对应点RMSE**。不替换为用户另一项目的16×16探针；原≤3协议精确回归。新增严格<3、<5仅作阈值明确的补充。
'''
text+=table(['设置','有效/952','原控制点RMSE≤3成功','严格<3成功','严格<5成功','失败数'],[
    [names[m],952-lookup[(m,'original_backend')]['postprocess_failures'],lookup[(m,'original_backend')]['control_success_le3_count'],
     lookup[(m,'original_backend')]['control_SR3_strict_count'],lookup[(m,'original_backend')]['control_SR5_strict_count'],
     lookup[(m,'original_backend')]['postprocess_failures']] for m in models])
text+='''
## 论文公式口径：原后端输出（主要重算表）

NCM=所有输出对应中严格误差<3px的总数/952；Recall按正文NIM=全部初始匹配数解释，先跨对加总再除；Precision同样按总数相除。RMSE先逐点截断到5px，然后按全部输出点池化平方、均值、开根。此处不按目标去重，除非输出本来已去重。Recall正文含义存在歧义，不能和下文脚本Recall混称同一指标。
'''
paper_fields=['paper_NCM','paper_recall_percent','paper_precision_percent','paper_RMSE_clipped_pooled_px']
text+=table(['设置','NCM均值/对','Recall %','Precision %','截断池化RMSE px','失败/952'],[
    [names[m]]+[fmt(lookup[(m,'original_backend')][k]) for k in paper_fields]+[lookup[(m,'original_backend')]['postprocess_failures']] for m in models])
text+='''
## 官方脚本计分口径：原后端输出（仅移植计分）

此表没有重跑FSC，只将GT清洗、目标去重和宏汇总规则应用于原后端O。脚本NCM可能在失败SR样本中仍为1或2；GT正确点不足3时RMSE=5。Precision、Recall均逐对计算后再平均；Recall分母为I中GT正确且目标去重的点数，分母0按0。
'''
release_fields=['released_SR3_percent','released_NCM_mean','released_precision_macro_percent','released_recall_macro_percent','released_RMSE_mean_px']
text+=table(['设置','脚本SR成功/952','SR %','NCM均值','Precision %','Recall %','宏RMSE px'],[
    [names[m],lookup[(m,'original_backend')]['released_SR3_count']]+[fmt(lookup[(m,'original_backend')][k]) for k in release_fields] for m in models])
text+='''
## 官方FSC＋官方脚本计分口径

这是更完整的FHReg后处理/计分移植：对我们的冻结对应运行官方FSC，再使用官方脚本计分。模型和图像数据仍然是我们的，不是FHReg模型或论文表6测试集。不能称为FHReg方法复现成绩。
'''
text+=table(['设置','脚本SR成功/952','SR %','NCM均值','Precision %','Recall %','宏RMSE px'],[
    [names[m],lookup[(m,'official_FSC_affine3')]['released_SR3_count']]+[fmt(lookup[(m,'official_FSC_affine3')][k]) for k in release_fields] for m in models])
text+='''
同一官方FSC输出按论文公式计分如下，避免将后端与汇总规则的差异混为一谈：
'''
text+=table(['设置','NCM均值/对','Recall %','Precision %','截断池化RMSE px','失败/952'],[
    [names[m]]+[fmt(lookup[(m,'official_FSC_affine3')][k]) for k in paper_fields]+[lookup[(m,'official_FSC_affine3')]['postprocess_failures']] for m in models])
text+='''
## SR歧义和截断影响

论文明确registration error<5，但没有完整说明该逐对误差和式21的关系。下表第一列将“至少3个输出且逐对截断对应RMSE<5”作为**标注的实现假设**；第二列未截断对应RMSE<5仅作补充；第三列是对应估计矩阵在原公共有效控制点上严格<5。三者不能互相替代。仅含少量正确点、大量误差截为5的点时，第一列仍可通过，因此不能把它当作可靠变换精度结论。
'''
text+=table(['后端','设置','假设SR@5 %','未截断对应SR@5 %','控制点变换SR@5 %'],[
    [stage,names[m]]+[fmt(lookup[(m,stage)][k]) for k in ['paper_SR5_clipped_correspondence_assumption_percent','SR5_untruncated_correspondence_supplement_percent','control_SR5_strict_percent']]
    for stage in ['original_backend','official_FSC_affine3'] for m in models])
text+='''
## 本轮结果如何理解

在**原后端不变**的论文公式主表中，分支2的NCM、Precision和截断池化RMSE优于独立1×1；分支3也在这三项上略优于1×1。分支1、4的NCM更高，但Precision和RMSE没有优于1×1。1×1的论文Recall更高，需结合它较少的初始匹配分母解释，不能只按NCM或Recall一项判断整体优劣。

按官方脚本计分，原后端分支3的SR略高于分支2，而原变换控制点成功率仍是分支2更高。这直接说明两种“成功”定义会改变排序。官方FSC增加输出点和正确点数量，却不必改善论文池化RMSE或独立控制点成功率；它是后处理变化，不能记为模型训练收益。当前数据不支持把所有四个槽概括为在所有指标上均优于独立1×1，也不单独证明4候选与4假设各自必要。

## 整数分母、失败和可追溯性
'''
text+=table(['后端','设置','初始匹配ΣNIM','输出匹配ΣNOM','误差<3总数ΣNCM','空输出对','失败原因'],[
    [stage,names[m],lookup[(m,stage)]['initial_matches'],lookup[(m,stage)]['output_matches'],lookup[(m,stage)]['correct_matches_lt3'],
     lookup[(m,stage)]['empty_output_pairs'],json.dumps(lookup[(m,stage)]['failure_reasons'],ensure_ascii=False)]
    for stage in ['original_backend','official_FSC_affine3'] for m in models])
text+='''
跨设置比较仍固定五个身份，不按GT或预测分数挑选四槽，也不报告融合结果。独立1×1是独立训练5000更新的联合删减消融，不是从四分支删除三个槽。NCM取决于匹配数量，Precision取决于保留点集，和变换控制点成功率不必同方向；脚本SR尤其不能据此宣称融合或定位精度提高。所有差异是固定单种子、同一开发集上的描述性结果，未新增来源组重采样或显著性结论。

GT继承名义共注册加合成扰动的残差限制；952对开发集与FHReg论文OS的662原始对/两仿射1324对不是相同基准，不和论文表6直接作性能排名。
'''
text+=f'''
## 实际执行和验证

实际计算提交：`{execution['commit']}`；协议摘要：`{execution['protocol_sha256']}`。

官方上游固定版本 `f3e5420d59902edd025f06159b9a2b2320ea51d4`；FSC文件SHA `034fe60cb132659019611b994aeb72f91c380ecd341b81ba1b1ec0baae90152b`。原文件未修改、不重新分发。官方`compute_rmse_and_inliers`原函数体在隔离NumPy命名空间执行，避免其余模型/绘图库导入；{completion['official_metric_parity_calls']}次逐对原函数一致性核验通过，计数精确一致、RMSE容差atol/rtol=1e-12。

8项测试覆盖严格<3边界、目标去重、1/2正确点的NCM与SR区别、点池化而非对均值、失败分母、Recall两种分母、截断SR误读、齐次除法和官方FSC确定性。测试中官方FSC额外调用2次，正式4760次，分别记录。全量独立审计从952份保存坐标重算9520行的整数/公式汇总和输入/坐标摘要，无额外拟合。

正式CPU4进程、各BLAS/OMP线程1；numpy/Scipy/Python版本保存在protocol。原venv缺Scipy，使用隔离依赖目录`/tmp/fhreg_branch_metrics_dependencies_20261203`安装Scipy1.16.3，未修改原venv。正式耗时{completion['wall_seconds']:.3f}s，含FSC、计分、校验与坐标保存，不是网络推理速度。模型前向0、优化器更新0、原后端新调用0；未读取图像、模型权重或封存测试。

全部输入文件的前后摘要相同。输出包含protocol.json、execution.json、summary.csv/json、9520行per_pair.jsonl、952份coordinates/*.npz、coordinate_manifest.json、completion.json、tests和logs。坐标NPZ保存每模型初始I、两个后端O，方便在不前向/不拟合的情况下检查分母和重算指标。原报告与结果未覆盖。

复现命令（完整计算会进行4760次CPU FSC，不训练；在上述执行提交的新checkout中使用已锁定protocol，脚本拒绝覆盖已完成结果）：

```sh
uv pip install --python .venv/bin/python --target /tmp/fhreg_branch_metrics_dependencies_20261203 --no-deps scipy==1.16.3
PYTHONPATH=/tmp/fhreg_branch_metrics_dependencies_20261203:. \\
 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
 .venv/bin/python -m unittest tests.test_fhreg_metric_recalculation -v
# 在新副本/新输出位置使用已锁定协议运行：
PYTHONPATH=/tmp/fhreg_branch_metrics_dependencies_20261203:. \\
 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
 .venv/bin/python -m scripts.recompute_fhreg_branch_metrics
# 对已交付结果仅作公式核验，不调用FSC：
.venv/bin/python -m scripts.audit_fhreg_branch_metrics
```

完成指标重算、核验和交付后停止，不自动训练、调阈值、选择分支或进入融合。
'''
(root/'REPORT.md').write_text(text)
print('Wrote',root/'REPORT.md')
