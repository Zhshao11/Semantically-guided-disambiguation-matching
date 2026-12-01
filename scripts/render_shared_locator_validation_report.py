"""Render already-computed fixed metrics into a concise Chinese Markdown report."""
import argparse
import json
from pathlib import Path


def write_report(summary_path,output):
    d=json.loads(Path(summary_path).read_text());rows={r['method']:r for r in d['method_summary']}
    lines=['# U／P／PR九路独立验证结果','',
        '固定评价代码提交：`0b8ded3654d366e3ada0e136868548055e5ed2e3`。952对验证样本、238个family，完整九路8568次尝试。样本/内容/family与7912对训练清单无交集；来源组隔离不等于地理独立。',
        '', 'U为保存的零更新新适配器，P为仅256投影5000次终点，PR为256投影+残差头5000次终点。实际参数内容摘要已核验。未创建优化器/执行反向/更新参数，未调阈值、选检查点或追加训练；OS最终测试和UBCv2封存。',
        '', '## 最终配准', '',
        'RMSE基于固定17×17源探针在有效GT重叠域中的原图像素映射误差，成功门槛≤3px；所有拒配、无有效假设、后端失败、超阈值均进入952分母。指标相对于名义对齐底图+合成扰动，不能直接认证实图底图精度。', '',
        '| 路径 | U 成功数／率 | P 成功数／率 | PR 成功数／率 |', '|---|---:|---:|---:|']
    for path in ['single','early','late']:
        values=[f"{rows[s+'-'+path]['successes']}/952（{100*rows[s+'-'+path]['success_rate']:.3f}%）" for s in ['U','P','PR']]
        lines.append('| '+path+' | '+' | '.join(values)+' |')
    lines+=['','## 预定15项配对比较','',
        '差值为新−旧成功率，新增/丢失指同一pair成功状态变化；区间为2000次整family重采样95%区间，seed2026120104。它们是单个训练种子的条件样本不确定性，未校正多重比较，不等于训练种子稳定性证明。','',
        '| 比较 | 差值pp | family 95%区间pp | 新增／丢失 |','|---|---:|---|---:|']
    for key,r in d['primary_comparisons'].items():
        lines.append(f"| {r['new']} − {r['old']} | {r['difference_pp']:+.3f} | [{r['interval95_pp'][0]:+.3f}, {r['interval95_pp'][1]:+.3f}] | {r['added_successes']}／{r['lost_successes']} |")
    lines+=['','## 共同候选身份上的局部定位','',
        '下表在同一路径U/P/PR三者共同有效的同一candidate_id交集比较256坐标误差，表明候选没有换成各自更容易的剩余子集。全部粗候选集合还包含不可达GT的错误候选，因此另外报告三者共同可达候选。完整三阶段、固定集合覆盖、流失/恢复和逐pair结果见summary.json及配套CSV。','',
        '| 路径 | 固定初始候选／三者共同有效 | U median/P95 px | P median/P95 px | PR median/P95 px |','|---|---:|---|---|---|']
    for path,v in d['all_three_state_common_identity'].items():
        b=v['256'];values=[]
        for s in ['U','P','PR']:
            x=b['error_on_all_three_common'][s]
            values.append(f"{x['median']:.4f}／{x['p95']:.4f}" if x['count'] else '无')
        lines.append(f"| {path} | {b['fixed_initial']}／{b['all_three_common']} | "+' | '.join(values)+' |')
    lines+=['','| 路径 | 三者共同可达且有效数 | U median/P95 px | P median/P95 px | PR median/P95 px |','|---|---:|---|---|---|']
    for path,v in d['all_three_state_common_identity'].items():
        b=v['256'];values=[]
        for s in ['U','P','PR']:
            x=b['error_on_all_three_reachable_common'][s]
            values.append(f"{x['median']:.4f}／{x['p95']:.4f}" if x['count'] else '无')
        lines.append(f"| {path} | {b['all_three_reachable_common']} | "+' | '.join(values)+' |')
    lines+=['',f"128分支在各状态保持冻结；同路径共同候选最大128坐标差为{d['max_128_state_coordinate_difference_px']:.9g}px。这是同输入同分支回归检查，不是局部精度提升。",'',
        '### 有效性与可达性','',
        '| 方法 | 128后／256后有效候选（全源） | GT源域固定初始／256保留 | 256可达候选率 | 至少一候选256可达的源点覆盖 |','|---|---:|---:|---:|---:|']
    for method,r in rows.items():
        l=d['local_error_and_attrition'][method]['256']
        lines.append(f"| {method} | {r['operational_candidates128']}／{r['operational_candidates256']} | {l['fixed_initial_count']}／{l['retained_metric_candidates']} | {100*l['reachable_rate']:.3f}% | {100*l['reachable_source_coverage']:.3f}% |")
    lines+=['','### 改善／恶化和流失','',
        '以下是共同有效候选上粗→256误差变化；失效数量另列。不能将两列互相替代，不能把不可达候选永久当负例。相等容差1e-4px。','',
        '| 方法 | 共同有效分母 | 改善／恶化／不变 | 初始有、最终无 | 固定初始集合≤3px命中／分母 |','|---|---:|---:|---:|---:|']
    for method in rows:
        r=d['within_route_changes'][method]['coarse_to256'];cov=r['fixed_common_initial_coverage']['3.0']
        lines.append(f"| {method} | {r['both_valid']} | {r['improved']}／{r['worsened']}／{r['unchanged']} | {r['old_only_valid']} | {cov['new']}／{cov['denominator']} |")
    lines+=['','## 失败、拟合资格与内点','',
        'fit_eligible是进入后端的资格，不是最终鲁棒内点；内点来自真实后端compact mask映射。全失败late无全局赢家，分支的拟合输入与内点仍单独保留，不能把顶层空mask理解为未调用后端。','',
        '| 方法 | 无效变换／有效但误差>3px | 全局fit资格／全部分支fit输入 | 可用后端内点总数／无内点mask对数 | 最终拟合尝试 |','|---|---:|---:|---:|---:|']
    for method,r in rows.items():
        stage=r['failure_stages']
        lines.append(f"| {method} | {r['operational_invalid']}／{stage.get('valid_transform_rmse_above3',0)} | {r['fit_eligible_total']}／{r['all_branch_fit_input_total']} | {r['robust_inlier_total_available_only']}／{r['robust_inlier_unavailable_pairs']} | {r['backend_calls']} |")
    for method,r in rows.items():lines.append(f"- {method}：失败阶段 `{json.dumps(r['failure_stages'],ensure_ascii=False)}`；分支后端失败原因 `{json.dumps(r['backend_branch_failure_reasons'],ensure_ascii=False)}`。")
    lines+=['','## 完整成本与拆分','',
        '全部952对每方法独立重做编码/投影/A候选；multi的CPU256尝试提案、NMS/选择、两级定位、全部最终鲁棒拟合/竞争、可用时重采样均计入完整墙钟，GPU正确同步。固定2对预热；9方法按pair循环轮换顺序。数据解码、canonical池检查/GT诊断/落盘另算，不计入每路推理。投影成本包含准备阶段，不混入局部query核心。单候选不生成hypothesis池，early/late各自重新生成并核验同一池，不把共享编码后增量时间冒充完整时间。','',
        '| 方法 | 完整均值/中位/P95 ms | 准备（含编码/投影）均值ms | 定位核心均值ms | 粗池/最终几何均值ms |','|---|---|---:|---:|---:|']
    for method,r in rows.items():
        t=r['timings'];alltime=t['complete_seconds']
        lines.append(f"| {method} | {1000*alltime['mean']:.3f}／{1000*alltime['median']:.3f}／{1000*alltime['p95']:.3f} | {1000*t['preparation_seconds']['mean']:.3f} | {1000*t['local_core_seconds']['mean']:.3f} | {1000*t['hypothesis_pool']['mean']:.3f}／{1000*t['final_fits_and_competition']['mean']:.3f} |")
    lines+=['','## 结论的可用范围','',
        '按表中同路径P/U、PR/U回答训练作用，PR/P回答残差适配，late/early与early/single回答选择时机和粗多假设作用。不要用U-single与PR-late的单一差值替代这些比较。局部误差改善、最终配准收益和训练稳定性必须分别判断。单个种子的family区间不能证明重复训练稳定，也不能排除剩余空间依赖；当前GT依赖名义底图，所有精度均相对合成标签。','',
        '本轮已完成固定九路验证，未训练、未调阈值、未选检查点、未运行OS最终测试或UBCv2。后续方向须依据完整比较；本轮不自动追加语义、区域、图网络或拒配模块。','',
        '原始证据：每对9路NPZ保存candidate/hypothesis稳定身份与有效性、粗/128/256坐标/可达性、逐分支fit与真实内点及最终矩阵；完整per_pair.jsonl、候选池身份与来源文件摘要、主表和15项配对/逐family/共同候选CSV一并交付。']
    Path(output).write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--summary',required=True);p.add_argument('--output',required=True);a=p.parse_args();write_report(a.summary,a.output)
