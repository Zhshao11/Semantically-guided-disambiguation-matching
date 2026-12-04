"""Render fixed endpoint K4/H1 versus K1/H1 results from cached audits only."""
import csv
import json
from pathlib import Path

from sdgm.cardinality_control import sha256

ROOT=Path('artifacts/cardinality_4x1_formal_20261204')
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def table(headers,records):return '\n| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in records)+'\n'
def number(x,digits=3):return '不可用' if x is None else (x if isinstance(x,str) else f'{x:.{digits}f}')


def main():
    root=ROOT;run=root/'run';summary=read(root/'analysis/summary.json');c=read(run/'completion.json');cfg=read(run/'locked_config.json')
    paired=summary['paired'];errors=summary['error_tables'];cost=summary['cost'];n=952
    final_ci=paired['final']['paired_group_bootstrap']['interval95_pp'][0]
    if final_ci[0]>0:
        decision='4×1经同一成熟64→128及原后端后的最终成功率，在当前单种子、固定5000更新预算与该开发集上可靠优于独立1×1，支持单假设利用额外候选获得最终链路收益；粗假设本身尚未显示明确净收益。'
    elif final_ci[1]<0:
        decision='4×1在当前单种子、固定预算与该开发集上明显更差，有依据质疑当前配置的多候选消歧效果；不能据此否定所有多候选设计。'
    else:
        decision='当前区间未明确支持净收益，尚未证明4×1优于独立1×1；不能把差异不明确解释为等效。'
    main_table=[]
    for stage in ['coarse','final']:
        p=paired[stage];old=p['reference1x1_success'];new=p['new4x1_success'];ci=p['paired_group_bootstrap']['interval95_pp'][0]
        main_table.append(dict(stage=stage,pairs=952,reference1x1_success=old,new4x1_success=new,reference1x1_rate=old/n,new4x1_rate=new/n,
            common_success=p['success_to_success'],added_success=p['failure_to_success'],lost_success=p['success_to_failure'],
            common_failure=p['failure_to_failure'],net_success=p['net_success'],difference_pp=100*(new-old)/n,ci95_low_pp=ci[0],ci95_high_pp=ci[1]))
    with (root/'analysis/main_table.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(main_table[0]),lineterminator='\n');w.writeheader();w.writerows(main_table)
    report=f'''# 独立4候选×1假设正式5000更新：对照独立1×1

**正式训练完成5000次实际优化器更新，固定终点评价及独立审计完成，已停止。** {decision}

主比较是独立K4/H1与独立K1/H1，同一单查询/偏好、公共零步初值、完整训练划分、种子、增强、A/R日程、冻结范围、优化设置和成熟64→128＋原后端；不使用冒烟状态，不按开发表现挑检查点。

## 主要性能及逐对转移

固定952对/238来源组；同一17×17公共有效域控制点，原图像素GT投影RMSE **≤3 px**，无效和失败计入952分母。以下新增/丢失以1×1为旧、4×1为新，成功率差为4×1−1×1。
'''
    report+=table(['阶段','1×1成功数/率','4×1成功数/率','新增','丢失','净增','差值pp','来源组95%区间pp'],[
        [r['stage'],f"{r['reference1x1_success']}/952 ({100*r['reference1x1_rate']:.2f}%)",f"{r['new4x1_success']}/952 ({100*r['new4x1_rate']:.2f}%)",
         r['added_success'],r['lost_success'],r['net_success'],f"{r['difference_pp']:+.3f}",f"[{r['ci95_low_pp']:.3f}, {r['ci95_high_pp']:.3f}]"] for r in main_table])
    report+=table(['阶段','共同成功','1×1失败→4×1成功','1×1成功→4×1失败','共同失败'],[
        [r['stage'],r['common_success'],r['added_success'],r['lost_success'],r['common_failure']] for r in main_table])
    report+='''
主终点预先固定为**最终成功率差**，粗阶段为补充。粗阶段区间跨0不能解释为等效，粗误差均值也没有改善；最终收益与同一既有下游处理的响应有关，不能归因成粗仿射精度必然提高。来源组配对bootstrap：238组、每次抽238组且保留组内全部样本，重复组按次数计入；seed2026112904、2000次、95%百分位区间。粗/最终使用相同抽样，未按结果换种子/阈值/统计量。区间是一个模型种子下的来源组条件不确定性，不包含训练种子变异、不是跨数据集泛化保证；未做多重比较校正。

## 粗／最终误差及失败

无效输出不能从总体统计中删除。下表同时列可用误差均值和无效视为+∞的总体均值/分位数；有效输出子集的均值仅作补充。成功率分母始终952。
'''
    error_rows=[]
    for stage in ['coarse','final']:
        for key,label in [('reference1x1','1×1'),('new4x1','4×1')]:
            item=errors[stage][key];e=item['error_px']
            error_rows.append([stage,label,f"{item['valid']}/952",number(e['mean']),number(e['overall_mean']),number(e['overall_median']),number(e['overall_p90']),number(e['overall_p95'])])
    report+=table(['阶段','设置','有效数','可用误差均值px','总体均值px','总体中位px','总体P90px','总体P95px'],error_rows)
    report+=table(['阶段','两方案均有效子集n/952','1×1均值px','4×1均值px','4×1−1×1均值px','改善/恶化'],[
        [stage,f"{errors[stage]['paired_both_valid']['both_valid_pairs']}/952",
         number(errors[stage]['paired_both_valid']['reference_error_px']['mean']),number(errors[stage]['paired_both_valid']['new_error_px']['mean']),
         number(errors[stage]['paired_both_valid']['error_change_px']['mean']),
         f"{errors[stage]['paired_both_valid']['improved']}/{errors[stage]['paired_both_valid']['worsened']}"] for stage in ['coarse','final']])
    report+=table(['阶段/设置','无效','矩阵非有限','公共控制点不可用','有效但RMSE>3'],[
        [stage+'/'+label,errors[stage][key]['invalid'],errors[stage][key]['nonfinite_matrices'],errors[stage][key]['missing_controls'],errors[stage][key]['finite_valid_error_gt3']]
        for stage in ['coarse','final'] for key,label in [('reference1x1','1×1'),('new4x1','4×1')]])
    report+='\n4×1最终后端状态计数：`'+json.dumps(summary['fit_failure_reasons'],ensure_ascii=False)+'`。无效矩阵以valid=false占位保存，没有回退粗仿射冒充最终成功。\n'
    own=summary['new_coarse_to_final'];own_ci=own['bootstrap']['interval95_pp'][0]
    report+=f'''\n4×1自身从粗到最终：新增{own['failure_to_success']}对、丢失{own['success_to_failure']}对，净增{own['net_success']}；来源组95%变化区间[{own_ci[0]:.3f}, {own_ci[1]:.3f}]pp。这个变化同时包含成熟定位、原对应筛选及重新拟合，不能全部归因于定位网络。\n'''
    report+='''
## 计算成本

两方案沿用batch2、CUDA同步、共享编码及原A/R构池，粗段包括语义和生成器；最终成本计入投影、单分支定位及原后端，按对摊销，排除解码、GT评价和落盘。固定训练监测8对在终点开发评价前完成细化，沿用1×1预热方式，不另加开发预热。

计时来自不同时间段的共享GPU；显存是各自训练进程保留AdamW/训练状态时的PyTorch allocated峰值，不是整卡占用。只能作描述性成本对照，不宣称严格硬件加速比；同更新数不意味着相同计算预算。
'''
    report+=table(['指标','1×1','4×1'],[
        ['可训练参数量',cost['trainable_parameters'],cost['trainable_parameters']],
        ['粗推理均值ms/对',number(cost['reference1x1']['coarse']['mean']*1000),number(cost['new4x1']['coarse']['mean']*1000)],
        ['全链均值ms/对',number(cost['reference1x1']['full']['mean']*1000),number(cost['new4x1']['full']['mean']*1000)],
        ['全链中位ms/对',number(cost['reference1x1']['full']['median']*1000),number(cost['new4x1']['full']['median']*1000)],
        ['全链P95 ms/对',number(cost['reference1x1']['full']['p95']*1000),number(cost['new4x1']['full']['p95']*1000)],
        ['峰值allocated MiB',number(cost['reference1x1']['max_cuda_allocated_bytes']/2**20),number(cost['new4x1']['max_cuda_allocated_bytes']/2**20)],
        ['总执行秒（含评价/保存）',number(cost['reference1x1_training_seconds']),number(cost['training_seconds'])]])
    report+=f"\n全链时延均值描述性比值（4×1/1×1）：{cost['inference_time_ratio_descriptive_only']:.3f}；不作为因果加速比。无FLOPs测量，不用参数量相同代替计算量相同。\n"
    coverage=summary['coverage']
    report+=f'''
## 初始化、训练、冻结及版本审计

- 实际运行完整提交：`{summary['execution_commit']}`，基于冒烟交付`8efac6a4898bc59ba46673664bfb5e1b693fedcf`。
- 本轮只新增正式授权/输出适配、严格加载与日程审计。18份既有模型、损失、候选、成熟定位、后端及原1×1训练行为文件逐字节不变（math_scope.json）。
- 新增可训练部分从已锁定4×1零步开始；其模型摘要与独立1×1零步逐项相同。原偏好[0.6,0.1,0.3]保持不变，H1选边权重按既有ε式为1。未读取冒烟的训练终点/优化器/采样器状态。
- 零步initial.pt的优化器为空，FullSampler epoch=0、cursor=0、order=[]；新建正式优化器和正式采样日程。
- 完整7912对/1976训练来源组与952对/238开发来源组，样本、来源组、像素摘要及路径对隔离按原协议核验；完整清单在data_manifests，封存测试清单/影像未访问。
- 主链循环/实际更新/自然跳过：{summary['progress']['loops']}/{summary['progress']['actual_updates']}/{summary['progress']['natural_skips']}；7500上限未放宽。AMP跳步、异常、额外回放/人工更新分别为{summary['counts']['amp_overflow_skips']}、{summary['counts']['other_failures']}、{summary['counts']['replay_updates']}/{summary['counts']['probe_updates']}。
- 训练呈现{coverage['presentations']}对；独立覆盖{coverage['distinct_samples']}/{coverage['total_samples']}样本、{coverage['distinct_families']}/{coverage['total_families']}来源组；未访问样本{len(coverage['unvisited_samples'])}个、来源组{len(coverage['unvisited_families'])}个。逐样本/组次数全部保存。
- 前5000条取数及完整K4候选指纹逐项等于独立1×1归档，包括索引/样本ID/epoch/A-R身份。只是1×1在进入关系网络前保留固定最高结构候选，4×1保留原K4列表，不另造检索器。
- 单查询有限非零梯度批次数：{summary['query_positive_gradient_batches']}；实际变化L2：{summary['query_parameter_delta_l2'][0]:.8f}。主要16模块组梯度与逐参数变化已核验，不要求每个参数每步非零。
- 严格冻结加载6模块、264状态张量，名称/形状/dtype/值精确匹配；原模块/教师/成熟定位器参数和缓冲摘要前后相同，保持eval/无梯度。历史256持有对象仅加载，不执行256路径。
- AdamW lr.001、wd.0001、betas(.9,.999)、eps1e-8、clip1、恒定日程、foreach/fused=false；FP32、无AMP/TF32/梯度累积不变。优化器{summary['optimizer_state_count']}份状态step范围{summary['optimizer_step_min']}—{summary['optimizer_step_max']}；scheduler.last_epoch=5000。
- 初始、每500更新、每100循环last及固定5000终点全状态保存；逐次序列化重载模型/优化器/scheduler/RNG/采样日程/计数摘要。终点评价不创建新优化器或更新模型。
- 开发仅零步粗评价与5000固定终点；训练监测0/1000/2500/5000，未用过程结果选点/调参/提前停止。零步未额外做完整开发精定位，与1×1一致。
- 正式轮未中断、未做恢复回放。此前真实冒烟的恢复结论仍为“预定容差内一致”，不是CUDA逐位一致。正式轮只报告实际执行的序列化/状态审计，不冒称完成另一轮恢复训练测试。
- 原冒烟SAR分组前缀错误发生在100步之后的审计汇总，已修复；没有影响本轮初始化、训练或检查点，也未为此重跑冒烟主链。

## 固定4×4参照及解释边界

原4×4结果只读复用，不重训、不重新前向；四槽任一成功不作为实际单输出成绩或本轮主对照。这里不新增1×4训练，不根据GT选槽或部署选择器。
'''
    context=summary['fixed4x4_context_only']
    report+=table(['固定槽','原粗成功','原最终成功','本轮4×1粗/最终'],[
        [h,next(r['reference_success'] for r in context if r['stage']=='coarse' and r['fixed_slot']==h),
         next(r['reference_success'] for r in context if r['stage']=='final' and r['fixed_slot']==h),
         f"{paired['coarse']['new4x1_success']}/{paired['final']['new4x1_success']}"] for h in range(1,5)])
    report+='''
收益来源尚不能仅靠本轮统计进一步分解为局部定位改善或筛选/重新拟合改善；没有新增机制实验。

本轮是K=4相对K=1、H固定1的受控比较，不把结果推广成“四候选普遍必要”或“四假设必要”。来源组隔离不等于地理独立；名义共注册加人工扰动GT的残差精度限制沿用原评价。5000是固定预算，不代表已确认充分收敛。无外部测试、跨种子或跨数据集结论。

## 交付、复现与停止

- protocol.json、execution_source.json、package_receipt.json、math_scope.json：完整提交/配置/初值/权重摘要及输入。环境为Python3.10.20、PyTorch2.11.0+cu128、RTX5090 cuda:6原UUID，详见logs/environment.json。
- run/initial.pt、endpoint_5000.pt、last.pt；每500更新状态均已下载并保留SHA索引。
- run/training.jsonl、schedule.jsonl、checkpoint_audit.jsonl、data_coverage.json、frozen_tensor_load_audit.json、completion.json及原始控制台日志。
- run/evaluation/development_5000.jsonl：952对粗/最终结果；arrays含真实K4候选、单源选边及成熟64→128对应/有效性/后端内点。
- analysis/main_table.csv、paired_results.jsonl/.csv、summary.json、bootstrap_config.json：主对照、逐对新增/丢失、来源组区间、误差及成本。
- checks：启动前无更新回归、下载SHA核验、只读独立审计日志；不增加训练、前向或拟合。

```sh
# 远端隔离目录，一次独立正式运行；已有输出时拒绝重启
PYTHONPATH=. /mnt/sda/zhushihao/Semantically-guided-disambiguation-matching/.venv/bin/python \\
  -u -m scripts.train_cardinality_4x1_formal \\
  --config configs/cardinality_4x1_formal_20261204.json --source-manifest execution_source.json

# 本地缓存复核，不读取影像、不前向/拟合/更新
.venv/bin/python -m scripts.audit_cardinality_4x1_formal
.venv/bin/python -m scripts.report_cardinality_4x1_formal
```

**本轮到此停止。** 不因结果好坏追加更新、换检查点、加种子、修改消歧机制、接入融合/选择器或读取封存测试。
'''
    (root/'REPORT.md').write_text(report)
    protocol=dict(execution_commit=summary['execution_commit'],configuration=cfg,source_checkpoint_sha256=read('configs/cardinality_4x1_20261203.json')['checkpoints'],
        prepared_initial_sha256=read('artifacts/cardinality_4x1_20261203/real_teacher_zero_update_check.json')['initial_checkpoint_sha256'],
        initial_and_endpoint_sha256=summary['checkpoint_sha256'],main_budget=dict(actual_updates=5000,max_loops=7500),
        data_manifest_sha256=dict(train=cfg['data']['train_manifest_sha256'],development=cfg['data']['development_manifest_sha256']),
        primary_endpoint='final_success_rate_4x1_minus1x1',success='GT projection RMSE<=3 original pixels, same17x17 valid controls, invalid fails, fixed952 denominator',
        bootstrap=read(root/'analysis/bootstrap_config.json'),cost_conditions=cost['new4x1']['condition'],
        sealed_reads=0,formal_optimizer_updates=5000,extra_optimizer_updates=0,stopped=True)
    write(root/'protocol.json',protocol)
    print(json.dumps(dict(report=str(root/'REPORT.md'),conclusion=decision,main_table=main_table),ensure_ascii=False))


if __name__=='__main__':main()
