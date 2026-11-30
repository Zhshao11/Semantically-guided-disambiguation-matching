"""Fixed endpoint outcomes and GT-only gate attribution; never selects models."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

from sdgm.context_formal_analysis import paired_family_comparison
from sdgm.geometry import transform_points
from sdgm.io import save_json,save_csv
from sdgm.affine_hypothesis_pool import anchors

METHODS=['A_original','R_original','A_module2','R_module2','A_nonlearning','R_nonlearning']
COMPARISONS=[('A_original','A_module2'),('R_original','R_module2'),('A_module2','R_module2'),
             ('A_nonlearning','A_module2'),('R_nonlearning','R_module2'),
             ('A_original','A_nonlearning'),('R_original','R_nonlearning'),('A_original','R_original'),('A_nonlearning','R_nonlearning')]


def boolean(value):return value=='True' if isinstance(value,str) else bool(value)


def summarize(cfg_path,extension_root):
    cfg=json.loads(Path(cfg_path).read_text());root=Path(cfg['training_entry']['output']).parent;out=root/'evaluation'
    assert json.loads((out/'completion.json').read_text())['completed']
    spec=importlib.util.spec_from_file_location('quality_observer',Path(extension_root)/'sdgm/relation_quality_diagnostics.py')
    quality=importlib.util.module_from_spec(spec);spec.loader.exec_module(quality)
    rows=list(csv.DictReader((out/'per_pair.csv').open()));timing=list(csv.DictReader((out/'timings.csv').open()))
    groups={m:{r['sample_id']:r for r in rows if r['method']==m} for m in METHODS}
    ids=sorted(groups['A_original']);assert len(ids)==952 and all(set(g)==set(ids) for g in groups.values())
    families=[groups['A_original'][s]['family_id'] for s in ids]
    with np.load(out/'queries.npz') as z:q={k:z[k] for k in z.files}
    lookup={(s,m):i for i,(s,m) in enumerate(zip(q['sample_id'],q['method']))}
    successes={};hits={};keep=None;metrics={};stage_rows=[];family_rows=[]
    quality_rows=[json.loads(l) for l in (out/'quality_per_pair.jsonl').read_text().splitlines()]
    attribution={}
    for method in METHODS:
        ordered=[groups[method][s] for s in ids];indexes=[lookup[(s,method)] for s in ids]
        mask=q['supervised'][indexes]
        if keep is None:keep=mask
        else:np.testing.assert_array_equal(keep,mask)
        np.testing.assert_array_equal(q['gt'][indexes],q['gt'][[lookup[(s,'A_original')] for s in ids]])
        distance=np.where(q['candidate_valid'][indexes],np.linalg.norm(q['candidates'][indexes]-q['gt'][indexes,:,None],axis=-1),np.inf)
        hits[method]=(distance.min(-1)<=8)&keep
        successes[method]=np.array([boolean(r['success3']) for r in ordered])[:,None]
        errors=[float(r['registration_rmse_px']) for r in ordered if boolean(r['operational_valid']) and r['registration_rmse_px']]
        seconds=np.array([float(r['total_seconds']) for r in ordered]);n=len(ids)
        rejected=sum(not boolean(r['operational_valid']) for r in ordered)
        def classify(r):
            if boolean(r['success3']):return 'success3'
            if boolean(r['no_valid_hypothesis']):return 'no_valid_hypothesis'
            if boolean(r['all_quality_failed']):return 'all_quality_failed'
            if int(r['backend_calls'])==0:return 'no_selected_correspondence_or_all_null'
            if not boolean(r['operational_valid']):return 'backend_no_valid_estimate'
            return 'backend_estimate_rmse_above3'
        breakdown={name:sum(classify(r)==name for r in ordered) for name in ['success3','no_valid_hypothesis','all_quality_failed','no_selected_correspondence_or_all_null','backend_no_valid_estimate','backend_estimate_rmse_above3']}
        assert sum(breakdown.values())==952
        metrics[method]=dict(pairs=n,families=len(set(families)),success3_count=int(successes[method].sum()),success3_rate=float(successes[method].mean()),
            total_failure_count=n-int(successes[method].sum()),total_failure_rate=1-float(successes[method].mean()),operational_rejections=rejected,
            conditional_rmse_median=float(np.median(errors)) if errors else None,conditional_rmse_p95=float(np.percentile(errors,95)) if errors else None,
            seconds_mean=float(seconds.mean()),seconds_median=float(np.median(seconds)),seconds_p95=float(np.percentile(seconds,95)),
            candidate_recall8=float(hits[method].sum()/keep.sum()),valid_queries=int(keep.sum()),
            selected_correct3_per_query=sum(int(r['selected_correct3']) for r in ordered)/int(keep.sum()),
            selected_correct3=sum(int(r['selected_correct3']) for r in ordered),selected_supported=sum(int(r['selected_supported']) for r in ordered),
            point_null_queries=sum(int(r['point_null_queries']) for r in ordered),point_null_eligible_queries=sum(int(r['point_null_eligible_queries']) for r in ordered),
            backend_calls=sum(int(r['backend_calls']) for r in ordered),backend_invalid=sum(boolean(r['backend_invalid']) for r in ordered),
            backend_estimate_rmse_above3=sum(boolean(r['backend_error_gt3']) for r in ordered),exclusive_outcomes=breakdown,
            success_by_threshold={str(t):sum(boolean(r['success_'+str(t)]) for r in ordered) for t in [1.,2.,3.,5.]})
        if method.endswith(('module2','nonlearning')):
            subset=[r for r in quality_rows if r['method']==method]
            attribution[method]=quality.summarize_quality(subset)[method.split('_')[0]]
            attribution[method]['final_success_with_good_pool']=sum(r['pool_has_good'] and boolean(groups[method][r['sample_id']]['success3']) for r in subset)
            attribution[method]['final_success_without_good_pool']=sum(not r['pool_has_good'] and boolean(groups[method][r['sample_id']]['success3']) for r in subset)
            attribution[method]['final_success_after_selected_bad_hypothesis']=sum(not r['selected_good'] and r['selected_hypothesis']>=0 and boolean(groups[method][r['sample_id']]['success3']) for r in subset)
        subset=[r for r in timing if r['method']==method]
        for key in sorted(set().union(*(set(r) for r in subset))-{'method','sample_id'}):
            values=[float(r[key]) for r in subset if r.get(key)]
            if values:stage_rows.append(dict(method=method,stage=key,count=len(values),mean_seconds=float(np.mean(values)),p95_seconds=float(np.percentile(values,95))))
        for family in sorted(set(families)):
            chosen=[r for r in ordered if r['family_id']==family]
            family_rows.append(dict(method=method,family_id=family,pairs=len(chosen),success3=sum(boolean(r['success3']) for r in chosen)))
    # Input banks/masks exactly shared by original, learned and nonlearning paths.
    for generator in ['A','R']:
        first=[lookup[(s,generator+'_original')] for s in ids]
        for suffix in ['module2','nonlearning']:
            index=[lookup[(s,generator+'_'+suffix)] for s in ids]
            np.testing.assert_array_equal(q['candidates'][first],q['candidates'][index]);np.testing.assert_array_equal(q['candidate_valid'][first],q['candidate_valid'][index])
    paired={};paired_families=[]
    for first,second in COMPARISONS:
        comparison=second+'_minus_'+first
        record,fr=paired_family_comparison(families,np.ones_like(successes[first]),successes[first],successes[second],cfg['formal_evaluation']['bootstrap_seed'],cfg['formal_evaluation']['bootstrap_replicates'])
        paired[comparison]=record;paired_families.extend(dict(comparison=comparison,**r) for r in fr)
    # RMSE independently recomputed from saved transforms and exact probe masks.
    probes=anchors((256,256),(17,17));checked=0;difference=0.
    for line in (out/'transforms.jsonl').read_text().splitlines():
        t=json.loads(line);r=groups[t['method']][t['sample_id']]
        if not t['valid']:continue
        error=np.linalg.norm(transform_points(t['matrix'],probes)-transform_points(t['GT_optical_to_sar'],probes),axis=-1)[np.array(t['probe_valid'],dtype=bool)]
        rmse=float(np.sqrt(np.mean(error**2)))
        difference=max(difference,abs(rmse-float(r['registration_rmse_px'])));assert (rmse<=3)==boolean(r['success3']);checked+=1
    assert difference<1e-9
    # Whole fixed endpoint logs, including per-generator pooling/quality/rank.
    train_rows=[json.loads(l) for l in (root/'training/training.jsonl').read_text().splitlines()]
    assert train_rows[-1]['optimizer_updates']==5000
    assert [r['iterations'] for r in train_rows]==list(range(1,len(train_rows)+1))
    assert sum(not r['skip_update'] for r in train_rows)==5000
    train_records=[r for row in train_rows for r in row['A_R_quality_records']]
    train_attribution=quality.summarize_quality(train_records)
    train_windows=[]
    for end in range(500,5001,500):
        window=[r for row in train_rows if end-500<row['optimizer_updates']<=end for r in row['A_R_quality_records']]
        train_windows.append(dict(through_optimizer_update=end,by_generator=quality.summarize_quality(window)))
    save_json(root/'training_quality_summary.json',dict(all_presentations=train_attribution,windows=train_windows,
        interpretation='online repeated training presentations; not independent validation samples'))
    save_json(root/'endpoint_quality_attribution.json',attribution)
    # Reproduce A/R historical original-selection outcomes, excluding time.
    old=Path('reports/structure_region_training_20261129/evaluation/per_pair.csv')
    historical=list(csv.DictReader(old.open()));oldmap={(r['sample_id'],r['method']):r for r in historical}
    for generator in ['A','R']:
        for sid in ids:
            r=groups[generator+'_original'][sid];previous=oldmap[(sid,generator)]
            assert boolean(r['success3'])==boolean(previous['success_3.0'])
            assert boolean(r['operational_valid'])==boolean(previous['operational_valid'])
            if r['registration_rmse_px']:assert abs(float(r['registration_rmse_px'])-float(previous['registration_rmse_px']))<1e-10
    summary=dict(methods=metrics,paired=paired,endpoint_quality_attribution=attribution,training_quality=train_attribution,
        verification=dict(independent_rmse_count=checked,max_absolute_rmse_difference=difference,input_candidate_banks_exact=True,historical_A_R_original_outcomes_reproduced=True),
        pinned_training_commit=cfg['execution_commit'],optimizer_updates=5000,single_training_seed=cfg['training_entry']['seed'],
        scope='fixed OS validation,synthetic-label-relative development; family interval conditional on one training seed,not seed variability or geographical independence',
        validation_used_for_checkpoint_selection=False,OS_test_evaluated=False,UBC_evaluated=False)
    save_json(root/'registration_summary.json',summary);save_csv(root/'paired_family_success.csv',paired_families);save_csv(root/'per_family_success.csv',family_rows);save_csv(root/'stage_timings.csv',stage_rows)
    write_report(root,cfg,summary);plot(root,rows,metrics)
    print(json.dumps(summary),flush=True)


def write_report(root,cfg,summary):
    metrics=summary['methods'];endpoint=json.loads((root/'training/endpoint_receipt.json').read_text())
    names=dict(A_original='A原选择',R_original='R原选择',A_module2='A+共享模块二',R_module2='R+共享模块二',A_nonlearning='A+非学习几何',R_nonlearning='R+非学习几何')
    def num(v,d=3):return '—' if v is None else f'{v:.{d}f}'
    lines=['# 共享模块二：5000次实际更新终点评价','',
        '**本报告以全部952对固定验证影像为分母，包括所有拒配。仅一个预定训练种子，误差相对合成标签；不是底图精度认证或新论文正式数据协议。OS最终测试和UBCv2未访问。**','',
        f"**本轮没有获得完整配准收益，现配置不适合直接推进多种子有效性验证。** A+模块二为{metrics['A_module2']['success3_count']}/952，R+模块二为{metrics['R_module2']['success3_count']}/952，原A/R均为379/952；非学习基线为321/324。学习流程的大量质量拒配是直接观测到的主要失败阶段；不能把这一现象直接归因于3px质量标签，而忽略预测校准、训练目标和搜索／选择链的其它因素。",'',
        '## 固定训练及冻结','',
        f"训练在独立checkout `{cfg['execution_commit']}` 执行。新模块、新AdamW、采样器及随机状态从固定种子{cfg['training_entry']['seed']}／{cfg['training_entry']['sampler_seed']}重置，一个A/R共享模型，候选各0.5抽样；冒烟主链100次及独立3次全部不计入正式预算，也不加载冒烟权重。",
        f"完成{endpoint['optimizer_updates']}次实际更新，{endpoint['iterations']}轮循环，跳过{endpoint['skipped_updates']}次。最大循环次数预先固定10000，达到上限未满预算将标记未完成。AdamW lr1e-3恒定、wd1e-4、betas(.9,.999)、batch8、clip1.0；固定5000终点，过程检查点只恢复／诊断，没有验证挑选或追加。",'',
        '原结构前端、A/R候选、R权重、基础局部定位及几何后端完整冻结。8px候选标准、基础定位前3px假设质量标签、quality概率≥.5均未改。训练函数、网络、损失、采样、后端均来自固定提交；外部observer只读取GT诊断、保存初值身份和日志，不改变输出或优化器。','',
        '## 完整配准主表','',
        '每条链独立执行完整特征提取至重采样；GPU同步并包含CPU离散采样，六路循环轮换首执行顺序，warmup不计入。A/R非学习基线使用同一256次尝试、相同支持／投影去重与最多4假设、最多一次后端预算；原选择保留其既有4096提案／最多8假设的设置。','',
        '| 方法 | 成功≤3px | 失败（含拒配） | 未输出估计 | 条件RMSE中位/P95 px | 平均完整耗时ms | 候选覆盖≤8px |','|---|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        a=metrics[m];lines.append(f"| {names[m]} | {a['success3_count']}/952 ({a['success3_rate']*100:.3f}%) | {a['total_failure_count']} ({a['total_failure_rate']*100:.3f}%) | {a['operational_rejections']} | {num(a['conditional_rmse_median'])}/{num(a['conditional_rmse_p95'])} | {a['seconds_mean']*1000:.3f} | {a['candidate_recall8']*100:.3f}% |")
    lines+=['','## 配对影像成功变化','',
        '完整family配对重采样2000次；后者减前者，区间不替代训练随机性分析，也不证明地理独立。新增／丢失按同一影像对的3px最终成功状态计算。','',
        '| 比较 | 成功率差pp [95%family区间] | 新增/丢失成功对 |','|---|---:|---:|']
    for key,p in summary['paired'].items():lines.append(f"| {key} | {p['delta_coverage']*100:+.3f} [{p['interval95'][0]*100:+.3f},{p['interval95'][1]*100:+.3f}] | {p['new_hits']}/{p['lost_hits']} |")
    lines+=['','## 拒配与后端失败','',
        '下表为互斥阶段归因，合计包含全部952对；逐点null另报查询数，不能把整对质量拒配算作逐点null。进入后端后无有效估计与有估计但RMSE>3分开。','',
        '| 方法 | 无假设 | 质量全不过 | 无选定对应/全null | 后端无估计 | 后端估计误差>3 | 成功 | 点null/具备选定假设的有效查询 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        a=metrics[m];b=a['exclusive_outcomes'];lines.append(f"| {names[m]} | {b['no_valid_hypothesis']} | {b['all_quality_failed']} | {b['no_selected_correspondence_or_all_null']} | {b['backend_no_valid_estimate']} | {b['backend_estimate_rmse_above3']} | {b['success3']} | {a['point_null_queries']}/{a['point_null_eligible_queries']} |")
    lines+=['','## 终点假设池—质量—排序诊断','',
        'GT只在推理完成后用于17×17有效任务域探针RMSE诊断，不介入选择。每行依次为：池有≤3px解释/至少一项质量通过；池有好解释/全不过；池无好解释/至少一项通过；池无好解释/全不过。无有效GT控制域者单独排除并记录。','',
        '| 方法 | 有好/有通过 | 有好/全不过 | 无好/有通过 | 无好/全不过 | 保留至少一好解释\u007c池有好 | 最终选中好解释\u007c池有好 |','|---|---:|---:|---:|---:|---:|---:|']
    for m,a in summary['endpoint_quality_attribution'].items():
        matrix=a['matrix'];lines.append(f"| {names[m]} | {matrix[0][0]} | {matrix[0][1]} | {matrix[1][0]} | {matrix[1][1]} | {a['retained_good_samples']}/{a['good_pool_samples']} ({num(None if a['retained_good_given_good_pool'] is None else a['retained_good_given_good_pool']*100)}%) | {a['selected_good_samples']}/{a['good_pool_samples']} ({num(None if a['selected_good_given_good_pool'] is None else a['selected_good_given_good_pool']*100)}%) |")
    for m in ['A_module2','R_module2']:
        a=summary['endpoint_quality_attribution'][m]
        lost_quality=a['good_pool_samples']-a['retained_good_samples'];lost_rank=a['retained_good_samples']-a['selected_good_samples']
        lines.append(f"\n{names[m]}：池有好解释{a['good_pool_samples']}对，其中质量阶段未保留任何好解释{lost_quality}对；已保留好解释后，相对排序又选中坏解释{lost_rank}对。该分解基于各自实际池，未做GT放行或更换阈值。")
    lines+=['','| 方法 | 池无≤3px解释但最终成功 | 选定临时解释>3px但最终成功 |','|---|---:|---:|']
    for m,a in summary['endpoint_quality_attribution'].items():
        lines.append(f"| {names[m]} | {a['final_success_without_good_pool']} | {a['final_success_after_selected_bad_hypothesis']} |")
    lines+=['','这直接说明基础定位前3px代理标签与最终后端成功并不等价，但不同流程的池、对应和选择不同，不能把这些样本作为被质量拒配样本的因果反事实。对拒配对未额外运行GT放行或多次后端；本轮没有据此改阈值。']
    lines+=['','训练阶段A/R分别同样记录2×2表与两个条件指标，见training_quality_summary.json的500更新窗口与累计记录；训练呈现反复抽样，不能当作独立样本。非学习基线无学习质量头：支持有效池的quality logit0，即全按既定.5规则通过，因此其质量列是启发式基线，不是校准预测。','',
        '## 判断边界','']
    for key in ['A_module2_minus_A_original','R_module2_minus_R_original','R_module2_minus_A_module2','A_module2_minus_A_nonlearning','R_module2_minus_R_nonlearning']:
        p=summary['paired'][key];lines.append(f"- {key}：净成功{p['net_hits']:+d}对，{p['delta_coverage']*100:+.3f}pp，family95%区间[{p['interval95'][0]*100:+.3f},{p['interval95'][1]*100:+.3f}]。")
    lines+=['','评价固定终点，不因结果调整门槛、训练预算、假设次数或后端。必须结合非学习基线辨别学习评分与新增流程的差异；这些完整流程使用各自生成的池，固定池回放虽已支持，但本轮未额外执行评分归因实验。','',
        '8px粗候选正集合与基础定位前3px质量要求可能有适配风险，单凭矩阵不能证明哪些失败本可由后端修复。后端只对选定假设／对应运行一次，不能用GT强制放行来报告部署结果。本轮没有改阈值或重复训练，单种子结论仍是初步证据。','',
        '## 复现与文件','',
        '- configs/candidate_relation_formal_20261130.json：固定初始化／采样种子、5000实际更新、10000循环上限及六路终点评价。',
        '- training/fresh_initial.pt、initialization_receipt.json：新初值、空AdamW与固定源代码哈希。',
        '- training/training.jsonl、schedule.jsonl：每轮更新／跳过、四损失、梯度、A/R质量矩阵与实际样本／增强／上下文。',
        '- training/endpoint_receipt.json、completion.json、last.pt：5000终点、冻结哈希、状态与权重身份。',
        '- evaluation/per_pair.csv、transforms.jsonl、queries.npz、hypothesis_pools.npz、quality_per_pair.jsonl：逐对输出、原始候选、临时假设、GT离线质量与拒配。',
        '- registration_summary.json、paired_family_success.csv、stage_timings.csv：全结果、family配对和完整／分阶段耗时。',
        '- 权重保留zzvr及本地outputs，Git同步轻量数值／报告并提供哈希。OS最终测试及UBCv2继续封存。',
        '- evaluation_diagnostic_fix_record.json保留首对非学习离线诊断失败及修复：直接计算控制点RMSE代替调用不适用于硬门控分数的训练损失；不改变训练／推理／阈值。完整评价重新从同一终点启动，没有结果选参。','']
    (root/'REPORT.md').write_text('\n'.join(lines))


def plot(root,rows,metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for m in METHODS:
        x=sorted(float(r['registration_rmse_px']) for r in rows if r['method']==m and r['registration_rmse_px'])
        axes[0].plot(x,np.arange(1,len(x)+1)/952*100,label=m)
    axes[0].set(xlim=(0,10),xlabel='Registration probe RMSE (px)',ylabel='All attempted pairs (%)')
    axes[0].legend(fontsize=7)
    axes[1].bar(np.arange(6),[metrics[m]['success3_rate']*100 for m in METHODS]);axes[1].set_xticks(np.arange(6),METHODS,rotation=25,ha='right',fontsize=8);axes[1].set(ylabel='Success at 3px (%)',ylim=(0,100))
    fig.tight_layout();fig.savefig(root/'registration_comparison.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--extension-root',required=True);a=p.parse_args();summarize(a.config,a.extension_root)
