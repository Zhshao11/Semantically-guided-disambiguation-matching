"""Render already-computed offline diagnostic tables; no new experiment."""
import csv
import json
from pathlib import Path

import numpy as np


root=Path('artifacts/four_branch_prefusion_diagnostics_20261203')
protocol=json.loads((root/'protocol.json').read_text())
summary=json.loads((root/'summary.json').read_text())
pairs=[json.loads(s) for s in (root/'per_pair.jsonl').read_text().splitlines()]
rows=list(csv.DictReader((root/'summary.csv').open()))
lookup={(r['subgroup'],r['metric']):r for r in rows if r['level']=='pair_macro'}


def f(value):
    return '不可用' if value is None or value=='' else f'{float(value):.3f}'


def value(metric,stat='mean',group='all'):
    return f(lookup[(str(group),metric)][stat])


def table(headers, data):
    return '\n'+'| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join(
        '| '+' | '.join(map(str,row))+' |\n' for row in data)+'\n'


def interval(key):
    x=summary['bootstrap'][key]
    return f"{f(x['mean'])} [{f(x['ci95'][0])}, {f(x['ci95'][1])}]"


text='''# 四分支融合前结构化诊断（冻结结果、无融合）

本轮完成952对、238来源组的只读诊断、测试和结构化交付。**变换误差以同向的共同偏差为主；真实对应存在广泛、但规模有限的源点和空间覆盖互补；整体失败分支也经常保留不可替代的局部正确点。** 这些结果支持优先检查如何在无GT条件下识别、保留对应证据，并处理相近但质量不同的对应；尚不足以选定具体融合算子，尤其不能据此承诺矩阵平均、点集重组或离散解释消歧必然改善成功率。本轮没有实施其中任何一种。

## 输入身份、锁定协议及回归

原运行完整提交为 `e1c5f19bfe21736e6d0aa855b6408462bf1014c8`，原交付为 `a7581599cb98141449d3fb866707e9fab457f0c1`。后者是前者的后续交付，不代替实际运行版本。当前诊断从 `fdbb7a82295b3f247a4d22865e7533de77208326` 工作基点新增独立文件，不消费该基点新增的1×1实验结果。计算执行提交见下文；模型、定位器、候选及拟合数学文件未改。

固定终点为正式训练第5000次实际更新权重，SHA256 `7ef7e3972ede4e202a4c8ce8e8842ebe1634ae02f45ce0a2615a6a96c5183697`。成熟 `LocalEvidenceRefiner` 为64→128，旧定位权重SHA256 `67c97608d8251a22435ebfd1c83ae0f2fa566a0ae38f6e9658cfc1657ffd3b68`；结构、上下文、区域路由、DINO及配置完整路径和SHA在 `protocol.json`。本轮读取权重身份收据，不加载模型或权重，不重新前向。全部952份NPZ及逐对清单与原服务器摘要一致，四槽固定编号。

主分析使用处理后的四槽结果。公共17×17控制点、原有效掩码、原图256像素单位均沿用缓存。成功为公共有效控制点上 **GT投影RMSE≤3px**，无效计失败，分母固定952。重算误差与归档最大差为 **'''+f"{summary['max_recomputed_vs_archived_rmse_difference_px']:.3e}"+''' px（预置核验容差atol=1e-6、rtol=1e-4；状态必须精确相同）。
'''
text+=table(['统计','四分支／集合'],[
    ['粗成功','337 / 536 / 500 / 445'],['处理后成功','407 / 572 / 542 / 496'],
    ['失败→成功','90 / 74 / 85 / 92'],['成功→失败','20 / 38 / 43 / 41'],
    ['粗／处理后任一成功','601 / 657'],['集合新增／丢失','85 / 29'],
    ['处理后有效','952 / 951 / 951 / 949'],['成功槽数0 / 1 / 2 / 3 / 4的对数','295 / 93 / 102 / 128 / 334']])
text+='''
5个无效槽均为原 `insufficient_robust_inliers`，无非有限最终矩阵。它们的GT RMSE为null并带原因，成功为false。六组分支对分别有1、1、3、1、4、4项投影差异／方向关系不可用；没有近零GT误差触发方向排除。未将无效误差填0，也未改变成功分母。

**保留历史来源限制：粗矩阵来自冻结配置下的只读重放补存，并非历史矩阵原件；已核对历史逐对误差及有效性，但无法验证历史矩阵逐元素一致性。** 本轮仅核对既有粗统计，不增加粗阶段实验轴。

## 坐标、真实源点与三层标记

变换方向为光学source→SAR target。原图像素中心(x,y)，原点0，仿射按 `xy @ A[:2,:2].T + A[:2,2]`；GT与实际对应均为原图像素。64特征stride4、offset1.5，128特征stride2、offset0.5；特征索引 `(xy-offset)/stride`，归一化采样坐标 `2*(index+0.5)/(W,H)-1`，`align_corners=False`、零填充。位移已为原图像素，不再按特征图宽高直接归一化或额外缩放。

每对144个真实源查询来自32×32、stride8、offset3.5网格的12×12固定稀疏抽样。用原始网格索引 `y*32+x` 恢复显式源ID，952对坐标全部与原生成规则精确一致；不做最近邻合并。主目标坐标为历史 `locator_refined`，即两级真实局部证据查询输出。`initial_query_xy`是解析仿射投影，`original_selected_xy`是原候选，均不冒充定位对应。描述符双线性采样不产生额外独立对应；本路径没有密集插值／上采样对应场。

原公共有效域为source-native支持、GT映射的target-native双线性支持、有限性及原图边界的交集。按同一谓词在144个真实源点上建立固定Q，另要求原 `source_valid`，不依赖任一分支是否有输出。Q合计116953个源观测，每对平均122.850、中位122；它只认证原合成扰动下的native域，不认证跨模态真实可见性或物理GT精度。

原缓存没有完整native掩码，但可由冻结验证增强元数据重建，无需读图。951对用原float64增强矩阵重建后匹配完整历史域摘要；仅 `OSdataset/256/val/46` 的本地float64重建差1个支持像素。其float32矩阵重建与**原完整域摘要逐字节一致**，故接受为原布尔域恢复；没有按诊断效果选域。所有952份GT(float32)、公共控制点掩码及包含完整native掩码的历史摘要均匹配。原平台与本地数值差异的具体原因未建立，不能声称原计算一定采用float32。本轮恢复的Q/native掩码、摘要和逐对恢复方式均保存。

三层历史标记分别保存：`localization_valid=locator_valid`；`fit_eligible=fit_accepted`，即原quality≥0.5、8px几何gate及分支内3轮LS筛选后的实际后端输入资格；`backend_inlier=backend_inliers`。后者已逐槽与历史紧凑返回掩码映射核对，包括5个失败拟合的返回掩码，不是本轮重放内点。后端为原2048提案、3px残差阈值、至少6内点、3轮IRLS及既定退化／覆盖检查；内点定义是相对自身拟合的对应残差≤3px，**不是GT正确性**。3803个有效拟合另以历史矩阵和真实对应独立核验了该定义，未重拟合。

本数据三类标记均完整。通用脚本仍使用-1未知／0否／1是；缺失／非有限对应、定位无效、有效但GT错误、Q外不可评价、拟合资格未知及内点不可用分开编码。原始三层标记不相互代替。

## 变换层：共同偏差更突出，存在尾部分离

下表全部使用同一公共有效控制点。GT误差统计仅对有定义的有限误差；不可用数同时列出，不能替代固定952对成功率。
'''
text+=table(['分支','成功/952','有效/952','均值px','P25','中位','P75','P90','缺失'],[
    [h,summary['final_success'][h-1],summary['final_valid'][h-1]]+
    [value(f'transform.rmse.{h}',s) for s in ['mean','p25','median','p75','p90']]+[952-summary['final_valid'][h-1]]
    for h in range(1,5)])
data=[]
for i,(h,g) in enumerate([(1,2),(1,3),(1,4),(2,3),(2,4),(3,4)],1):
    cs=[r['transform']['error_cosine'][i-1] for r in pairs if r['transform']['error_cosine'][i-1] is not None]
    data.append([f'{h}–{g}',lookup[('all',f'transform.projection_difference.{i}')]['available_count']]+
                [value(f'transform.projection_difference.{i}',s) for s in ['p25','median','p75','p90']]+
                [value(f'transform.error_cosine.{i}',s) for s in ['p25','median','p75','p90']]+[f'{sum(v<0 for v in cs)}/{len(cs)}'])
text+=table(['分支对','N','差异P25px','差异中位','差异P75','差异P90','方向P25','方向中位','方向P75','方向P90','负余弦数/N'],data)
text+='''
六组误差方向余弦大多为正，分支2–3尤其接近（投影差异中位0.701px，方向中位0.973）；分支1–2差异更大（中位2.159px，P90=5.296px）。这更符合共同偏差附近的分支估计差别，并有部分明显分离的尾部；没有按当前数据挑选“近／远”阈值，也未证明它们属于不同物理重复结构或离散几何模式。负余弦仅提示可能抵消，未验证任何平均收益。

四槽全失败时，六组方向余弦中位数仍为0.894、0.945、0.980、0.983、0.949、0.983，投影差异中位分别2.995、2.359、1.382、0.993、1.866、1.136px。**一致的错误并不少见，分支一致性不能证明正确。** 成功槽0—4分组的四槽误差、六组差异和方向的全部P25／中位／P75／P90及缺失原因保存在summary.csv；未按误差重排分支。

## 对应层：两种支持口径及空间互补

逐点正确半径固定为 **2px（≤）**，按用户“没有已冻结对应诊断半径时使用2px”的回退规则。原 `training.correct_local_px=3.0`仅是定位器训练标签，不能视为已冻结诊断半径；本轮初始审计曾混淆该来源，已将那次计算明确作废并完整压缩保存于logs/superseded_radius_provenance_error.tar.gz。更正理由是协议来源错误，不是按结果挑半径；先提交更正协议，再执行此处正式计算。未扫描半径，不把作废统计作为额外实验轴。逐点2px欧氏误差与最终变换RMSE≤3px严格分开。

V_h为Q内实际定位有效源点；共同支持S_cap为四个V的交集，并集支持S_cup为其并集。共同支持每对平均73.435、中位73，合计69910；并集平均94.668、中位95，合计90124；两者均没有空集。Q内另有26829个源观测四分支均无有效定位，属于覆盖缺口，不冒充“有效但错误”。所有统计主口径为逐对宏平均；下面每分支的正确率分母为自身该支持内有效数，统一支持覆盖分母为该支持大小，Q覆盖分母为固定Q大小。
'''
data=[]
for support,label in [('common','共同'),('union','并集')]:
    for h in range(1,5):
        prefix=f'correspondence.supports.{support}.'
        data.append([label,h]+[value(prefix+k+f'.{h}') for k in ['correct_count','correct_valid_precision','correct_support_coverage','correct_q_coverage','correct_cells','cell_coverage']])
text+=table(['支持','分支','正确点数均值','有效中正确率','统一支持覆盖','固定Q覆盖','正确格子均值','Q格子覆盖率'],data)
text+='''
空间格子为源原图固定8×8，仅包含Q源点的格子进入分母，每对可评价格子平均62.729（中位64）。格子占据是粗粒度覆盖，不能证明仿射可辨识性或几何精度。
'''
text+=table(['支持','正确源并集均值','正确格子并集均值','相对逐对最佳单支新增正确点均值[组95%区间]','新增格子均值[组95%区间]'],[
    [label,value(f'correspondence.supports.{s}.union_correct'),value(f'correspondence.supports.{s}.union_cells'),interval('all.'+s+'.gain'),interval('all.'+s+'.cell_gain')]
    for s,label in [('common','共同'),('union','并集')]])
text+='''
并集口径正确源并集平均29.940，相对逐对最多正确源的单分支平均增加5.643；正确格子并集平均22.144，相对单分支最多格子平均增加3.268。共同支持仍有3.659正确源、2.204格子的平均增量，说明互补不全来自缺失输出差异。这里“最佳单分支”每对由GT离线描述，源点最佳和格子最佳也可能不是同一槽，不是可部署选择器。
'''
text+=table(['成功槽数','对数','并集点增量均值/中位/P90','并集格子增量均值/中位/P90','点增量>0对数','格子增量>0对数'],[
    [k,summary['success_slot_histogram'][k],
     '/'.join(value('correspondence.supports.union.gain',s,k) for s in ['mean','median','p90']),
     '/'.join(value('correspondence.supports.union.cell_gain',s,k) for s in ['mean','median','p90']),
     sum(r['transform']['success_slots']==k and r['correspondence']['supports']['union']['gain']>0 for r in pairs),
     sum(r['transform']['success_slots']==k and r['correspondence']['supports']['union']['cell_gain']>0 for r in pairs)] for k in range(5)])
text+=table(['分支','去分支正确点损失均值[95%区间]','去分支格子损失均值[95%区间]'],[
    [h,interval(f'all.union.leave_out_loss.{h}'),interval(f'all.union.leave_out_cell_loss.{h}')] for h in range(1,5)])
text+='''
分支1虽然整体成功率最低，去掉它仍平均损失2.464个其他三槽没有的正确源和1.466个格子；分支3、4较冗余，但损失不为0。不能直接用整体分支成功排序代替局部证据贡献判断。

正确分支数量的点级微统计如下，同一源ID每对只计一次；共同／并集中的“0”是有效支持内没有任何正确分支，Q中的“0”还包括四槽均缺定位的源点。
'''
text+=table(['点域','点观测分母','0正确分支','1','2','3','4'],[
    [label,sum(counts),*counts] for label,counts in [
        ('Q',np.sum([r['correspondence']['q_correct_multiplicity'] for r in pairs],0).tolist()),
        *[(name,np.sum([r['correspondence']['supports'][s]['correct_multiplicity'] for r in pairs],0).tolist()) for s,name in [('common','共同'),('union','并集')]]]])
text+='''
点级微统计只作补充：并集支持中四槽各自正确/有效为17680/79607、21256/80710、20884/80720、19332/78243；正确/统一并集分母则分别为17680/90124、21256/90124、20884/90124、19332/90124。不能混用这两种分母。更详细宏分位数和微统计在CSV。

## 来源组分布与不确定性

正确点增量>0出现在916/952对，覆盖238/238组；格子增量>0为864/952对，同样覆盖238组。共同支持点增量>0为873对，也覆盖238组。并集点增量的前1／5／10组占总增量0.86%／3.93%／7.32%，有效组数(1/HHI)=212.97；格子增量分别1.00%／4.28%／7.81%，有效组数208.59。**总体互补并不集中于极少数来源组。** 逐组总量及每项去分支损失的集中度在summary.json。

所有关键点／格子增量、去分支损失、失败分支补充量均使用固定seed=2026112904、2000次来源组bootstrap，以238个完整组为单位，重复抽中的组按次数保留全部图像对；95%区间为2.5／97.5百分位。所有指标共用同一抽样索引。表中区间针对逐对宏均值；分组指标先抽完整238组、再按固定成功槽分组／适用条件计算，不把缺失当0。此数据每组4对。抽样矩阵和SHA已保存，不代表跨数据集、跨种子或地理独立的泛化保证。

## 整体失败分支的局部贡献
'''
failed_data=[]
for h in range(4):
    failed=[r for r in pairs if not r['transform']['success'][h]]
    failed_data.append([h+1,len(failed),sum(r['correspondence']['supports']['union']['correct_count'][h]>0 for r in failed),
        sum(r['correspondence']['supports']['union']['leave_out_loss'][h]>0 for r in failed),
        f(np.mean([r['correspondence']['supports']['union']['leave_out_loss'][h] for r in failed]))])
text+=table(['分支','整体失败对数','仍有正确定位点','仍有其他三槽没有的正确源','失败对内独有正确源均值'],failed_data)
text+='''
在至少一槽整体成功的657对中，失败分支相对成功分支集合平均补充 **'''+interval('all.union.failed_addition_to_success')+'''** 个正确源和 **'''+interval('all.union.failed_cell_addition_to_success')+'''** 个格子；其中290/657对存在新增正确源，来自186个组。前10组占该补充总量15.76%，比总体互补更集中，但仍不局限于少数组。包含全四槽成功的334对时，失败分支集合已知为空，其补充量为0；不是数据缺失。

另有四槽全失败295对（185组）：其中294对存在正确局部对应，1对无2px内正确对应，并集正确源平均 **'''+interval('all.union.all_failed_union_correct')+'''**，中位15、P90=27；正确格子平均 **'''+interval('all.union.all_failed_union_cells')+'''**，中位12、P90=21。此组没有成功分支作参照，“对成功分支补充量”为null，不能把这些总量混入前述657对补充均值。局部正确点数量或格子数不能单独保证能由无GT方法恢复正确仿射。

拟合资格和历史内点的补充分析可用范围为全部3808槽，但限制在Q内，分母与原所有点的后端计数不同：
'''
data=[]
for h in range(4):
    raw=sum(r['correspondence']['supports']['union']['correct_count'][h] for r in pairs)
    fitcorrect=sum(r['correspondence']['secondary']['fit_eligible']['correct_count'][h] for r in pairs)
    fitvalid=sum(r['correspondence']['secondary']['fit_eligible']['valid_count'][h] for r in pairs)
    incor=sum(r['correspondence']['secondary']['backend_inlier']['correct_count'][h] for r in pairs)
    inv=sum(r['correspondence']['secondary']['backend_inlier']['valid_count'][h] for r in pairs)
    data.append([h+1,raw,f'{fitcorrect}/{fitvalid}',f'{incor}/{inv}',f(incor/raw)])
text+=table(['分支','定位正确源总量','拟合资格内正确/有效','原后端内点中GT正确/内点','正确源保留到内点比例'],data)
text+='''
部分真实GT正确点未进入原后端／内点；同时原后端内点并非全部GT正确。主分析没有只读内点，因此未漏掉“局部正确但被整体错误解释排除”的证据。这仍是相关诊断，不能反推改变筛选／内点规则一定有收益。

## 对应位置冲突的辅助描述

在Q内同源且两槽实际定位均有效的点上，目标位置距离按三种GT状态分开。下表是点级微分布中位/P90（单位px）；逐对宏分布、各类点数和缺失类别另在CSV与逐对记录。
'''
micro={r['metric']:r for r in rows if r['level']=='point_micro'}
text+=table(['分支对','两者正确 中位/P90 (N)','仅一个正确 中位/P90 (N)','两者错误 中位/P90 (N)'],[
    [f'{h}–{g}']+[f"{f(micro[f'conflict_delta.{h}_{g}_{c}']['median'])}/{f(micro[f'conflict_delta.{h}_{g}_{c}']['p90'])} ({micro[f'conflict_delta.{h}_{g}_{c}']['available_count']})" for c in ['both_correct','one_correct','both_wrong']]
    for h,g in [(1,2),(1,3),(1,4),(2,3),(2,4),(3,4)]])
text+='''
例如2–3在两者都错误时的位置距离中位仅0.361px，说明“相近错误”存在；不能据此认定为同一物理重复结构。仅一个正确时通常分离更大，但这些类别使用GT离线划分，不能直接转为推理筛选规则。

## 路线判断与限制

1. **共同偏差比反向抵消更突出。** 高方向相关、尤其全失败样本的同向误差，不支持把“简单变换平均能抵消错误”作为已有结论。少量尾部分离和负相关不能单独证明离散解释冲突，尚缺无GT的模式／局部证据可辨性。
2. **真实对应层存在普遍互补潜力。** 共同支持和并集支持均有源点、格子增量；弱整体分支仍有独有正确证据。若后续另行授权，优先验证对应证据如何在无GT下保留、赋予可信度并消解相近对应冲突，比立即假定矩阵平均有效更有证据基础。
3. **具体融合路线暂不选定。** 当前GT并集不能说明实际推理如何识别正确点，也不能证明必须重组点集再拟合；保留固定对应的信息级融合仍可能足够。明显离散解释消歧不是本数据目前已被证实的主导问题。需要可部署的无GT证据及另行固定协议的比较，才能选定变换级、对应级或冲突消歧方法；本轮不执行这些比较。

正确源并集是GT辅助诊断的互补潜力，不是无GT可实现收益；分支一致性不能证明正确；更多正确点不自动使最终仿射更准。**本次未融合，没有融合后成功率。657只是既有四槽离线集合覆盖，不是任何新估计器的数学上限，也不是单输出性能。** GT基于名义共注册加合成扰动，不能认证真实地理精度；来源组隔离不保证地理独立。

## 测试、确定性、交付与复现

13项单元测试覆盖用户要求的12类内容（含真实952对统计），另加一般非整数仿射／精确≤阈值检查。源点乱序不改变结果；分支置换只置换身份字段；同源重复且一致观测折叠、冲突重复明确报错；未知标记不冒充false；空分母为null；bootstrap保留组内全部样本与重复次数。独立Python集合实现逐对核对源并集、增量、去分支损失和失败贡献，未调用诊断核心的集合函数。

同输入同seed重复完整诊断，**956个文件逐字节一致**：952个逐点NPZ、逐对JSONL、CSV、汇总JSON、bootstrap抽样矩阵。误差计算、集合计算和重采样均为CPU离线运算，重复过程无模型前向。记录的模型前向、训练更新、拟合与融合调用均为0；没有图像或封存测试读取、没有新优化器。独立审计亦无后端重拟合。
'''
text+=f"\n实际诊断计算提交：`{summary['diagnostic_execution_commit']}`。源文件SHA在summary.json；输入执行源码身份、配置、权重收据及缓存SHA在protocol.json。后续提交补充报告和交付审计；正式计算已基于更正2px协议执行，核心与协议SHA记录在summary.json。早期3px误用计算仅作作废审计归档，不纳入本报告统计。最终交付提交以Git交付记录为准。\n"
text+='''
文件：`protocol.json`（锁定身份/坐标/阈值/分母/缺失规则）、`per_pair.jsonl`（952对）、`points/0000.npz`…`0951.npz`（源ID、实际目标、Q、三态标记、逐点误差/正确性/状态）、`summary.csv`（总体及成功槽0—4分组）、`summary.json`（区间/组分布/摘要）、`bootstrap_group_draws.npy`、`recovered_domains.npz`、`tests/`、`logs/`。逐点文件是历史观测的副本及离线派生值，不是新推理结果。浮点无法评价项在NPZ中为NaN，JSON为null且有原因；已知无正确点可为0，数据不可得不为0。

CSV的列表下标从1开始，分支为1—4，六组分支对按(1,2),(1,3),(1,4),(2,3),(2,4),(3,4)；`correct_multiplicity.1…5`对应0…4个正确分支。`pair_macro`行的available_count为可定义图像对数；`point_micro`冲突行是点观测数。微正确率行available_count为正确点分子，具体有效／支持分母写在denominator字段。CSV可用误差均值不含无效，但缺失数和原因明确保留；总体失败数仍固定统计。

从仓库根目录复现（输出必须是新目录，拒绝覆盖已交付结果）：

```sh
.venv/bin/python -m unittest tests.test_prefusion_diagnostics -v
.venv/bin/python -m scripts.diagnose_four_branch_prefusion \\
  --protocol artifacts/four_branch_prefusion_diagnostics_20261203/protocol.json \\
  --output /tmp/four_branch_prefusion_new_reproduction
.venv/bin/python -m scripts.verify_four_branch_prefusion
.venv/bin/python -m scripts.report_four_branch_prefusion
```

初始输入审计脚本`audit_four_branch_prefusion.py`用于建立协议，锁定后拒绝覆盖；复现应直接使用已锁定protocol和recovered_domains。环境版本在logs/environment.json（该venv无pip，用importlib.metadata取包版本），完整运行／重复日志和各项检查凭据在logs/与tests/。

**完成本轮结构化诊断后停止。未训练、未实施融合、未调整精定位、未启动外部测试或自动后续阶段。**
'''
(root/'REPORT.md').write_text(text)
print('Wrote',root/'REPORT.md')
