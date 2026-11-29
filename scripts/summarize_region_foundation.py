"""Paired family development outcomes; never select endpoints or hyperparameters."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sdgm.context_formal_analysis import paired_family_comparison
from sdgm.geometry import transform_points
from sdgm.io import save_json,save_csv
from sdgm.multicandidate_geometry import probe_points

METHODS=['A','B','R','R_fixed']
COMPARISONS=[('A','B'),('A','R'),('B','R'),('A','R_fixed'),('B','R_fixed'),('R_fixed','R')]


def summarize(cfg):
    root=Path(cfg['output']);out=root/'evaluation'
    assert json.loads((out/'completion.json').read_text())['completed']
    rows=list(csv.DictReader((out/'per_pair.csv').open()))
    grouped={m:{r['sample_id']:r for r in rows if r['method']==m} for m in METHODS}
    ids=sorted(grouped['A']);assert len(ids)==952 and all(set(x)==set(ids) for x in grouped.values())
    families=[grouped['A'][i]['family_id'] for i in ids]
    # Decompress once, never inside query loops.
    with np.load(out/'queries.npz') as stored:q={k:stored[k] for k in stored.files}
    lookup={(s,m):i for i,(s,m) in enumerate(zip(q['sample_id'],q['method']))}
    hits={};keep=None;success={};metrics={};stages=[]
    timing=list(csv.DictReader((out/'timings.csv').open()))
    for method in METHODS:
        ordered=[grouped[method][s] for s in ids]
        indexes=[lookup[(s,method)] for s in ids]
        mask=q['supervised'][indexes]
        if keep is None:keep=mask
        else:np.testing.assert_array_equal(mask,keep)
        np.testing.assert_array_equal(q['gt'][indexes],q['gt'][[lookup[(s,'A')] for s in ids]])
        distance=np.linalg.norm(q['candidates'][indexes]-q['gt'][indexes,:,None],axis=-1)
        distance=np.where(q['candidate_valid'][indexes],distance,np.inf)
        hits[method]=(distance.min(-1)<=8)&keep
        success[method]=np.array([r['success_3.0']=='True' for r in ordered])[:,None]
        valid=[r for r in ordered if r['operational_valid']=='True']
        errors=[float(r['registration_rmse_px']) for r in valid if r['registration_rmse_px']]
        seconds=np.array([float(r['total_seconds']) for r in ordered])
        accepted=sum(int(r['selected_supported']) for r in ordered)
        metrics[method]=dict(pairs=len(ids),families=len(set(families)),success3_count=int(success[method].sum()),success3_rate=float(success[method].mean()),
            total_failure_count=len(ids)-int(success[method].sum()),total_failure_rate=1-float(success[method].mean()),
            operational_rejections=len(ids)-len(valid),estimated_but_failed3=len(valid)-int(success[method].sum()),
            conditional_rmse_median=float(np.median(errors)),conditional_rmse_p95=float(np.percentile(errors,95)),
            candidate_recall8=float(hits[method].sum()/keep.sum()),valid_queries=int(keep.sum()),
            refined_oracle_coverage3=sum(int(r['refined_oracle_hits3']) for r in ordered)/int(keep.sum()),
            selected_precision3_supported=sum(int(r['selected_correct3']) for r in ordered)/max(accepted,1),
            seconds_mean=float(seconds.mean()),seconds_median=float(np.median(seconds)),seconds_p95=float(np.percentile(seconds,95)),
            success_by_threshold={str(t):sum(r['success_'+str(t)]=='True' for r in ordered) for t in [1.,2.,3.,5.]})
        for stage in timing[0]:
            if stage in ['sample_id','method']:continue
            values=[float(r[stage]) for r in timing if r['method']==method]
            stages.append(dict(method=method,stage=stage,mean_seconds=float(np.mean(values)),median_seconds=float(np.median(values)),p95_seconds=float(np.percentile(values,95))))
    paired={};family_rows=[]
    for first,second in COMPARISONS:
        key=second+'_minus_'+first
        parameters=dict(seed=cfg['evaluation']['bootstrap_seed'],replicates=cfg['evaluation']['bootstrap_replicates'])
        main,main_f=paired_family_comparison(families,np.ones_like(success[first]),success[first],success[second],**parameters)
        diag,diag_f=paired_family_comparison(families,keep,hits[first],hits[second],**parameters)
        missed=int((keep&~hits[first]).sum());diag['first_missed_queries']=missed;diag['rescue_rate']=diag['new_hits']/missed if missed else None
        for kind,array in [('registration_success3',main_f),('candidate_recall8',diag_f)]:
            family_rows.extend(dict(comparison=key,kind=kind,**r) for r in array)
        paired[key]=dict(registration_success3=main,candidate_recall8=diag)
    # Verify reported registration RMSE against saved independent transforms.
    grid=probe_points(n=17);row_lookup={(r['sample_id'],r['method']):r for r in rows};max_difference=0.;checked=0
    for line in (out/'transforms.jsonl').read_text().splitlines():
        record=json.loads(line);row=row_lookup[(record['sample_id'],record['method'])]
        if not record['valid']:continue
        gt=transform_points(record['GT_optical_to_sar'],grid)
        # The per-pair probe mask was determined from the fixed native target
        # support; save the exact mask in the evaluator for independent reuse.
        index=lookup[(record['sample_id'],record['method'])]
        support=q['probe_valid'][index]
        error=np.linalg.norm(transform_points(record['matrix'],grid)-gt,axis=-1)[support]
        rmse=float(np.sqrt(np.mean(error**2)))
        max_difference=max(max_difference,abs(rmse-float(row['registration_rmse_px'])))
        assert (rmse<=3)==(row['success_3.0']=='True');checked+=1
    assert max_difference<1e-9
    logs=[json.loads(l) for l in (root/'training/training.jsonl').read_text().splitlines()]
    training_diagnostics={}
    assert [r['step'] for r in logs]==list(range(1,5001))
    for branch in ['region_learned','region_spatial']:
        records=[r[branch] for r in logs]
        assert not any(r['skipped'] for r in records)
        values=np.array([r['loss'] for r in records]);assert np.isfinite(values).all()
        components={k:np.array([r['gradient_components'][k] for r in records]) for k in records[0]['gradient_components']}
        assert all(np.isfinite(v).all() for v in components.values())
        training_diagnostics[branch]=dict(updates=len(records),first100_online_loss_mean=float(values[:100].mean()),last100_online_loss_mean=float(values[-100:].mean()),final_alpha=records[-1]['alpha'],
            max_bias_observed=max(r['bias_max'] for r in records),max_empty_slots={side:max(r[side]['empty_slots'] for r in records) for side in ['optical','sar']},
            gradient_norm_range={k:[float(v.min()),float(v.max())] for k,v in components.items()},interpretation='online changing batches and transforms; not fixed-set generalization comparison')
    save_json(root/'training_diagnostics.json',training_diagnostics)
    summary=dict(methods=metrics,paired=paired,training=training_diagnostics,verification=dict(valid_transform_rmse_checked=checked,max_absolute_rmse_difference=max_difference),
        scope='OS fixed validation development,synthetic-label-relative; one paired training seed; family isolation does not certify geographic independence',OS_test_evaluated=False,UBC_evaluated=False)
    save_json(root/'registration_summary.json',summary);save_csv(root/'paired_family_changes.csv',family_rows);save_csv(root/'stage_timings.csv',stages)
    write_report(root,cfg,summary)
    plot(root,rows,metrics)
    print(json.dumps(summary),flush=True)


def write_report(root,cfg,s):
    smoke=json.loads((root/'smoke_response.json').read_text());train=json.loads((root/'training/completion.json').read_text())
    lines=['# 结构区域路由：真实更新与冻结基座比较','',
        '本次完成训练集真实更新冒烟、学习分配／固定空间分配等预算训练及冻结完整基座四路验证。仅为OS固定验证集开发回归，误差相对合成标签；不认证真实底图精度，不是正式论文实验。OS最终测试与UBCv2未访问。','',
        f"**本轮未显示区域路由带来最终配准收益。** R与A同为{s['methods']['R']['success3_count']}/952成功，B为{s['methods']['B']['success3_count']}/952，R-fixed为{s['methods']['R_fixed']['success3_count']}/952。R相对A候选新增{s['paired']['R_minus_A']['candidate_recall8']['new_hits']}、丢失{s['paired']['R_minus_A']['candidate_recall8']['lost_hits']}，但最终成功新增与丢失各10对。学习分配相对固定空间分配的最终成功率区间跨0，尚不能确认学习分配的有效性。",'',
        '## 训练与复现','',
        '32个训练family各1对，固定现有epoch1扰动，batch4，两支各100步冒烟；检查全部新增参数变化、各组件有限非零梯度、冻结参数和buffer不变。保存模型、AdamW、随机状态和显式sampler游标后，实际续训2步与磁盘重载续训2步比较。正式训练不继承冒烟权重。','',
        '| 冒烟项 | 学习分配 | 固定空间分配 |','| --- | ---: | ---: |',
        f"| 损失前→后 | {smoke['before_loss']['region_learned']:.6f}→{smoke['after_loss']['region_learned']:.6f} | {smoke['before_loss']['region_spatial']:.6f}→{smoke['after_loss']['region_spatial']:.6f} |"]
    for label,kind in [('续训参数逐位一致','parameters'),('续训优化器逐位一致','optimizer'),('续训输出逐位一致','outputs')]:
        lines.append('| '+label+' | '+' | '.join(str(smoke['resume'][m][kind]['bitwise']) for m in ['region_learned','region_spatial'])+' |')
    lines+=['',f"正式训练每支5000步，batch16，全部144查询、1024目标位置；AdamW学习率1e-3恒定，weight_decay1e-4、betas(0.9,0.999)，裁剪1.0。配对种子{cfg['training']['seed']}，实际批次和epoch增强共享，全部共同参数相同初值且独立存储。仅新增区域参数入优化器。全有效查询均值稠密8px正邻域概率质量损失，无辅助项及额外温度。每1000步保存全状态，5000固定终点，不使用验证选步数。",'',
        '原结构前端、第一个预登记上下文种子的5000步权重、共享局部精定位器及全部几何选择／拒配规则冻结。训练直接调用区域模块与稠密损失；run_matching仅用于无梯度评价。原图源掩码查询有效性契约不变，无区域证据时回退原4结构。区域槽不代表语义类别，mask不是SAR物理可见性。','',
        '学习分配41217个参数，固定空间分配24705个参数；后者移除内容分配头，保留相同局部空间先验及其余区域投影、兼容、路由强度训练。这是指定机制消融，不是等参数容量对照。','',
        *[f"{branch}：末步α={s['training'][branch]['final_alpha']:.6f}；全程梯度有限；最大空槽数（光学/SAR）={s['training'][branch]['max_empty_slots']['optical']}/{s['training'][branch]['max_empty_slots']['sar']}。" for branch in ['region_learned','region_spatial']], '',
        '## 完整配准主结果','',
        '固定952对／238个来源family；4路分别独立运行同一冻结完整匹配链路，计时顺序循环轮换，warmup不计入。成功判据是有效GT重叠域17×17探针映射RMSE≤3px；分母包含全部拒配和错误估计。','',
        '| 方法 | 成功≤3px | 总失败（含拒配） | 未输出估计 | 有效估计RMSE中位数/P95 | 平均耗时ms | 候选@4≤8px |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    names=dict(A='A：4结构',B='B：2结构+2上下文',R='R：学习区域',R_fixed='R-fixed：固定空间区域')
    for m in METHODS:
        a=s['methods'][m]
        lines.append(f"| {names[m]} | {a['success3_count']}/952（{a['success3_rate']*100:.4f}%） | {a['total_failure_count']}（{a['total_failure_rate']*100:.4f}%） | {a['operational_rejections']} | {a['conditional_rmse_median']:.4f}/{a['conditional_rmse_p95']:.4f}px | {a['seconds_mean']*1000:.3f} | {a['candidate_recall8']*100:.4f}% |")
    lines+=['','## 配对变化','',
        '以下均为后者减前者；区间重采样完整family，2000次，保持配对。只有一个配对训练种子，区间只描述固定模型下样本family不确定性，不能代替训练随机性分析或认证地理独立。','',
        '| 比较 | 成功率差pp［family95%区间］ | 新成功/丢失 | 候选新增/丢失 | 相对前者漏检补救率 |','| --- | ---: | ---: | ---: | ---: |']
    for key,p in s['paired'].items():
        a=p['registration_success3'];c=p['candidate_recall8']
        lines.append(f"| {key} | {a['delta_coverage']*100:+.4f}［{a['interval95'][0]*100:+.4f},{a['interval95'][1]*100:+.4f}］ | {a['new_hits']}/{a['lost_hits']} | {c['new_hits']}/{c['lost_hits']} | {c['rescue_rate']*100:.4f}% |")
    r=s['paired']['R_minus_B']['registration_success3'];l=s['paired']['R_minus_R_fixed']['registration_success3']
    lines+=['','## 结果边界','',
        f"学习区域相对现有上下文的成功率差为{r['delta_coverage']*100:+.4f}pp，95%family区间［{r['interval95'][0]*100:+.4f},{r['interval95'][1]*100:+.4f}］。学习分配相对固定空间分配为{l['delta_coverage']*100:+.4f}pp，区间［{l['interval95'][0]*100:+.4f},{l['interval95'][1]*100:+.4f}］。应以这些最终配准变化判断本轮结果，候选覆盖只用于解释；不能用低损失或少量候选新增替代最终收益。",'',
        '未因验证表现更换配置、路由限幅、NMS、精定位器或训练预算；未增加下游训练。来源组隔离仍不等于完整地理独立。当前冻结局部精定位器由原A/B候选训练，本次刻意不适配R；若后续适配，应共同训练一个共享版本后统一重评。','',
        '## 文件入口','',
        '- 配置：configs/structure_region_training.json；历史模块配置保持不变。',
        '- 训练：PYTHONPATH=. .venv/bin/python scripts/run_region_training.py --phase smoke / train；中断可用train --resume。',
        '- 评价：同入口 --phase evaluate；汇总：scripts/summarize_region_foundation.py。',
        '- smoke_response.json：参数更新、梯度、冻结状态和磁盘续训核验。',
        '- training/shared_schedule.jsonl：两支共用实际样本与增强种子。',
        '- training/completion.json：5000更新、冻结检查、权重哈希与资源记录。',
        '- evaluation/per_pair.csv、transforms.jsonl、queries.npz：逐对结果、独立误差核验、候选和选择记录。',
        '- paired_family_changes.csv、stage_timings.csv：配对family明细与分阶段耗时。',
        '- 大权重保留zzvr，轻量代码／记录同步GitHub；输出副本保留本地outputs。','']
    (root/'REPORT.md').write_text('\n'.join(lines))


def plot(root,rows,metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for m in METHODS:
        errors=sorted(float(r['registration_rmse_px']) for r in rows if r['method']==m and r['registration_rmse_px'])
        ax[0].plot(errors,np.arange(1,len(errors)+1)/952*100,label=m)
    ax[0].set(xlim=(0,10),xlabel='Registration probe RMSE (px)',ylabel='All attempted pairs (%)',title='Fixed full foundation; development validation')
    x=np.arange(4);ax[1].bar(x,[metrics[m]['success3_rate']*100 for m in METHODS]);ax[1].set(xticks=x,xticklabels=METHODS,ylabel='Success at 3px (%)',ylim=(0,100))
    ax[0].legend();fig.tight_layout();fig.savefig(root/'registration_comparison.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/structure_region_training.json');a=p.parse_args();summarize(json.loads(Path(a.config).read_text()))
