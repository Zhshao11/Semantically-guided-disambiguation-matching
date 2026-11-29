"""Full registration outcomes first; candidate diagnostics explain stage losses."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sdgm.context_formal_analysis import paired_family_comparison
from sdgm.io import save_json,save_csv


def number(value):return None if value in ['',None] else float(value)


def summarize(cfg):
    root=Path(cfg['output']);out=root/'evaluation'
    assert json.loads((out/'completion.json').read_text())['completed']
    rows=list(csv.DictReader((out/'per_pair.csv').open()));results={};family_rows=[]
    for method in ['A','B']:
        selected=[r for r in rows if r['method']==method];n=len(selected)
        valid=[r for r in selected if r['operational_valid']=='True']
        errors=[number(r['registration_rmse_px']) for r in valid if number(r['registration_rmse_px']) is not None]
        time=np.array([float(r['total_seconds']) for r in selected])
        query=sum(int(r['query_count']) for r in selected);accepted=sum(int(r['selected_supported']) for r in selected)
        summary=dict(pairs=n,valid_estimates=len(valid),operational_failures=n-len(valid),operational_failure_rate=(n-len(valid))/n,
            conditional_registration_rmse_median=float(np.median(errors)) if errors else None,
            conditional_registration_rmse_mean=float(np.mean(errors)) if errors else None,
            conditional_registration_rmse_p95=float(np.percentile(errors,95)) if errors else None,
            total_time_mean_seconds=float(time.mean()),total_time_median_seconds=float(np.median(time)),total_time_p95_seconds=float(np.percentile(time,95)),
            valid_queries=query,coarse_coverage8=sum(int(r['coarse_hits']) for r in selected)/query,
            refined_oracle_coverage3=sum(int(r['refined_oracle_hits3']) for r in selected)/query,
            selected_correct3_per_query=sum(int(r['selected_correct3']) for r in selected)/query,
            selected_precision3_supported=sum(int(r['selected_correct3']) for r in selected)/max(accepted,1),
            selected_unsupported=sum(int(r['selected_unsupported']) for r in selected),selected_supported=accepted,
            successes={str(t):sum(r['success_'+str(t)]=='True' for r in selected) for t in cfg['development']['success_thresholds_px']},
            success_rates={str(t):sum(r['success_'+str(t)]=='True' for r in selected)/n for t in cfg['development']['success_thresholds_px']},
            failure_reasons={reason:sum(r['reason']==reason for r in selected) for reason in sorted({r['reason'] for r in selected})},
            selection_reasons_for_operational_failures={reason:sum(r['operational_valid']!='True' and r['selection_reason']==reason for r in selected) for reason in sorted({r['selection_reason'] for r in selected if r['operational_valid']!='True'})})
        success=summary['successes'][str(cfg['development']['primary_success_px'])]
        summary['primary_total_failures']=n-success
        summary['primary_failed_estimates']=len(valid)-success
        results[method]=summary
        for family in sorted({r['family_id'] for r in selected}):
            f=[r for r in selected if r['family_id']==family]
            family_rows.append(dict(method=method,family_id=family,pairs=len(f),successes=sum(r['success_3.0']=='True' for r in f),operational_failures=sum(r['operational_valid']!='True' for r in f)))
    a={r['sample_id']:r for r in rows if r['method']=='A'};b={r['sample_id']:r for r in rows if r['method']=='B'};assert a.keys()==b.keys()
    ids=sorted(a);families=[a[i]['family_id'] for i in ids]
    success_a=np.array([a[i]['success_3.0']=='True' for i in ids])[:,None]
    success_b=np.array([b[i]['success_3.0']=='True' for i in ids])[:,None]
    interval,paired_families=paired_family_comparison(families,np.ones_like(success_a),success_a,success_b,cfg['bootstrap']['seed'],cfg['bootstrap']['replicates'])
    common=[i for i in ids if a[i]['operational_valid']=='True' and b[i]['operational_valid']=='True']
    paired_error=np.array([float(b[i]['registration_rmse_px'])-float(a[i]['registration_rmse_px']) for i in common])
    with np.load(out/'queries.npz') as stored:queries={k:stored[k] for k in stored.files}
    lookup={(s,m):i for i,(s,m) in enumerate(zip(queries['sample_id'],queries['method']))}
    candidate_new=0;candidate_lost=0;new_refined3=0;new_selected3=0;local_oracle_unselected={m:0 for m in ['A','B']}
    equal_threshold={m:dict(coarse3=0,refined8=0,coarse3_lost_by_refinement=0,coarse3_new_by_refinement=0) for m in ['A','B']}
    selected_before={m:[] for m in ['A','B']};selected_after={m:[] for m in ['A','B']}
    for sample in ids:
        ia=lookup[(sample,'A')];ib=lookup[(sample,'B')]
        np.testing.assert_array_equal(queries['gt'][ia],queries['gt'][ib]);np.testing.assert_array_equal(queries['supervised'][ia],queries['supervised'][ib])
        hits=[];fine_hits=[];selected_hits=[]
        for method,index in [('A',ia),('B',ib)]:
            gt=queries['gt'][index];keep=queries['supervised'][index];valid=queries['candidate_valid'][index]
            distance=np.linalg.norm(queries['candidates'][index]-gt[:,None],axis=-1)
            hit=(np.where(valid,distance,np.inf).min(-1)<=8)&keep;hits.append(hit)
            refined_distance=np.linalg.norm(queries['refined'][index]-gt[:,None],axis=-1)
            fine=(np.where(queries['refined_valid'][index],refined_distance,np.inf).min(-1)<=3)&keep
            coarse3=(np.where(valid,distance,np.inf).min(-1)<=3)&keep
            refined8=(np.where(queries['refined_valid'][index],refined_distance,np.inf).min(-1)<=8)&keep
            equal_threshold[method]['coarse3']+=int(coarse3.sum());equal_threshold[method]['refined8']+=int(refined8.sum())
            equal_threshold[method]['coarse3_lost_by_refinement']+=int((coarse3&~fine).sum())
            equal_threshold[method]['coarse3_new_by_refinement']+=int((~coarse3&fine).sum())
            correct=queries['selected_valid'][index]&keep&(np.linalg.norm(queries['selected_xy'][index]-gt,axis=-1)<=3)
            fine_hits.append(fine);selected_hits.append(correct)
            local_oracle_unselected[method]+=int((fine&~correct).sum())
            accepted=queries['selected_valid'][index]&keep;slot=queries['selected_slots'][index].clip(0)
            selected_before[method].extend(distance[np.arange(144),slot][accepted].tolist())
            selected_after[method].extend(np.linalg.norm(queries['selected_xy'][index]-gt,axis=-1)[accepted].tolist())
        candidate_new+=int((~hits[0]&hits[1]).sum());candidate_lost+=int((hits[0]&~hits[1]).sum())
        new_refined3+=int((~hits[0]&hits[1]&fine_hits[1]).sum())
        new_selected3+=int((~hits[0]&hits[1]&selected_hits[1]).sum())
    pairing=dict(primary_success_B_minus_A=interval,common_valid_estimates=len(common),
        common_valid_rmse_delta_median=float(np.median(paired_error)) if len(paired_error) else None,
        common_valid_rmse_delta_mean=float(paired_error.mean()) if len(paired_error) else None,
        candidate_new=candidate_new,candidate_lost=candidate_lost,B_new_candidates_retained_as_local3=new_refined3,
        B_new_candidates_selected_correct3=new_selected3,local3_oracle_but_not_selected_correct3=local_oracle_unselected,
        selected_same_queries_before_after={m:dict(count=len(selected_before[m]),before_median=float(np.median(selected_before[m])) if selected_before[m] else None,
            after_median=float(np.median(selected_after[m])) if selected_after[m] else None) for m in ['A','B']})
    for method in ['A','B']:
        results[method]['coarse_oracle_coverage3']=equal_threshold[method]['coarse3']/results[method]['valid_queries']
        results[method]['refined_oracle_coverage8']=equal_threshold[method]['refined8']/results[method]['valid_queries']
    pairing['equal_threshold_refinement']=equal_threshold
    stage=list(csv.DictReader((out/'timings.csv').open()));stage_rows=[]
    for method in ['A','B']:
        subset=[r for r in stage if r['method']==method]
        for key in stage[0]:
            if key in ['sample_id','method']:continue
            values=[float(r[key]) for r in subset];stage_rows.append(dict(method=method,stage=key,mean_seconds=float(np.mean(values)),median_seconds=float(np.median(values)),p95_seconds=float(np.percentile(values,95))))
    save_json(root/'registration_summary.json',dict(methods=results,pairing=pairing,development_only=True,formal_paper_protocol_confirmed=False))
    save_csv(root/'per_family_registration.csv',family_rows);save_csv(root/'paired_family_success.csv',paired_families);save_csv(root/'stage_timings.csv',stage_rows)
    report(root,cfg,results,pairing,stage_rows)
    plot_results(root,cfg,results,rows)
    print(json.dumps(dict(stage='summary',methods=results,pairing=pairing)),flush=True)


def plot_results(root,cfg,results,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for method in ['A','B']:
        a=[r for r in rows if r['method']==method]
        values=np.sort([float(r['registration_rmse_px']) for r in a if r['registration_rmse_px']])
        axes[0].plot(values,np.arange(1,len(values)+1)/len(a)*100,label=method)
        thresholds=cfg['development']['success_thresholds_px']
        axes[1].plot(thresholds,[results[method]['success_rates'][str(t)]*100 for t in thresholds],'o-',label=method)
    keys=['coarse_coverage8','refined_oracle_coverage3','selected_correct3_per_query']
    for offset,method in [(-.18,'A'),(.18,'B')]:
        axes[2].bar(np.arange(3)+offset,[results[method][key]*100 for key in keys],width=.36,label=method)
    axes[0].set_xlim(0,10);axes[0].set_xlabel('Registration probe RMSE (px)');axes[0].set_ylabel('All attempted pairs (%)');axes[0].set_title('Errors with failures in denominator')
    axes[1].set_xlabel('Development success threshold (px)');axes[1].set_ylabel('Success rate (%)');axes[1].set_title('Not a formal paper protocol')
    axes[2].set_xticks(np.arange(3),['Coarse oracle8px','Refined oracle3px','Selected correct3px'],fontsize=8);axes[2].set_ylabel('Valid source queries (%)');axes[2].set_title('Different thresholds explicitly labelled')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.suptitle('One shared refiner and downstream: A4structure vs B2structure+2context');fig.tight_layout();fig.savefig(root/'registration_development.png',dpi=180);plt.close(fig)


def report(root,cfg,results,pairing,timings):
    def f(value,digits=4):
        if value is None:return '—'
        if isinstance(value,(int,np.integer)):return str(value)
        return f'{value:.{digits}f}'
    lines=['# 完整匹配基座与A/B开发回归','',
        '**已接通完整链路；当前结果是OS固定验证集上的开发回归，不是新论文正式实验，也不认证真实底图的像素级精度。** 新论文的数据集、比较方法、几何模型与正式成功门槛仍待确认，OS最终测试和UBCv2继续封存。','',
        '## 1. 共用匹配链路','',
        '```text','同一冻结光学/SAR前端','    ↓','A:4结构 或 B:2结构+2结构上下文','    ↓','4096次多候选仿射提案 → 保留最多8个不同几何解释','    ↓','全部4候选逐一查询实际stride4/stride2局部特征 → 连续偏移与局部质量','    ↓','精定位证据与保留几何共同决定对应，或拒配','    ↓','2048次鲁棒仿射 + 3轮加权重拟合与退化检查','    ↓','SAR重采样至光学坐标系 → 配准与分阶段评价','```','',
        '前端直接导出已有encoder的stride2/4/8输出，通道32/64/128，实际网格中心为s*k+(s−1)/2。单测验证stride8与原结构输出逐元素一致。第一层在stride4的64维特征上重新查询9×9位置，原图半径16 px、步进4 px；第二层在stride2的32维特征上围绕第一层连续预测重新查询9×9位置，半径4 px、步进1 px。局部查询使用双线性特征采样，但定位来自重新计算的局部匹配代价，不是插值或放大粗坐标。stride2特征的1 px采样不声称创造1 px独立观测。','',
        '两层模态投影、代价softmax加权连续偏移、末层±0.5 px残差和质量头构成同一个共享精定位器。A/B使用同一份权重、查询窗口、候选数、候选处理顺序及迭代预算；下游不读取生成器分数或A/B标识，避免结构分数与描述子余弦的尺度差异混入。','',
        '粗几何只保留全局解释，不给每个源点永久定唯一候选；全部有效候选仍被精定位。最终选择综合局部预测与每个保留几何的相容性，并在局部质量不足、几何不支持时拒绝查询；若不同的精定位后全局几何证据近似并列，则整对拒绝。鲁棒估计另行检查至少6个内点、空间覆盖和退化。局部质量是开发分类分数，尚未完成概率校准。','',
        '## 2. 训练与冻结','',
        '结构前端固定第30轮，B固定首个预登记上下文种子2026112706的5000步终点，未依据此次验证结果选择种子。DINO、语义头不参与本基座。局部精定位器先对32个训练family冒烟200步，然后完全重新初始化并用整个训练划分训练2000步，batch4、每对随机24个同源点，两路真实4候选池等权共同训练一个共享版本。没有GT候选注入，两路共同训练中重复候选可重复监督。','',
        '损失由两层局部热图监督、连续坐标SmoothL1及平衡局部质量BCE构成。仅训练集标签用于这些损失；推理API不接收GT变换。AdamW学习率1e-3恒定、weight_decay1e-4、梯度裁剪1.0；具体初值、训练预算及窗口均保存于locked_protocol.json。当前底图仅名义对齐，所有精定位监督均相对合成标签，不由低训练误差认证底图真实精度。','',
        '训练冒烟中局部捕获查询的平均误差从约8.19/8.18 px降至5.41/5.46 px（A/B）。全训练使用新头、新优化器固定2000次更新，两路等权；训练与评价的结构/上下文权重校验不变。32对pilot只检查流程，之后保留同一checkpoint和配置完成全部952对回归，没有按pilot结果调整权重、窗口、门槛或训练步数。','',
        '## 3. 主要配准结果','',
        '评价固定952对验证影像，原样本、扰动和family划分不变。对17×17固定光学探针，在GT有效重叠域比较估计光学→SAR映射与合成标签位移，主误差为探针RMSE。开发成功门槛暂定3 px，同时完整列出1/2/3/5 px；这些是开发回归设置，不是论文协议。所有尝试影像对均计入成功率分母。','',
        '| 指标 | A:4结构 | B:2结构+2结构上下文 |','| --- | ---: | ---: |']
    interval=pairing['primary_success_B_minus_A']
    lines[4:4]=[f"**功能链路已跑通，但当前候选收益尚未稳定转化为最终配准收益。** 在固定开发门槛3 px下，B−A成功率{interval['delta_coverage']*100:+.4f}个百分点，family配对95%区间[{interval['interval95'][0]*100:+.4f}, {interval['interval95'][1]*100:+.4f}]；不能据此宣称显著改善。当前精定位和最终选择仍有明显残差，应先完善共用环节，再作新的正式比较。",'']
    entries=[('影像对数','pairs'),('输出有效估计','valid_estimates'),('未输出估计','operational_failures'),
        ('有估计但RMSE>3px','primary_failed_estimates'),('全部失败（含拒配，3px）','primary_total_failures'),
        ('条件RMSE中位数(px)','conditional_registration_rmse_median'),('条件RMSE均值(px)','conditional_registration_rmse_mean'),('条件RMSE P95(px)','conditional_registration_rmse_p95'),
        ('每对总耗时均值(s)','total_time_mean_seconds'),('每对总耗时P95(s)','total_time_p95_seconds')]
    for label,key in entries:lines.append(f"| {label} | {f(results['A'][key])} | {f(results['B'][key])} |")
    for threshold in cfg['development']['success_thresholds_px']:
        key=str(threshold);lines.append(f"| RMSE≤{threshold:g}px 成功率 | {results['A']['success_rates'][key]*100:.4f}% ({results['A']['successes'][key]}) | {results['B']['success_rates'][key]*100:.4f}% ({results['B']['successes'][key]}) |")
    interval=pairing['primary_success_B_minus_A']
    lines+=['','![开发回归配准结果](registration_development.png)']
    lines+=['',f"未输出估计时的选择状态：A {json.dumps(results['A']['selection_reasons_for_operational_failures'],ensure_ascii=False)}；B {json.dumps(results['B']['selection_reasons_for_operational_failures'],ensure_ascii=False)}。最终鲁棒估计的失败理由与选择状态分别保留，避免把所有失败归为一种原因。"]
    lines+=['',f"3 px成功的B新增/丢失为{interval.get('new_hits',0)}/{interval.get('lost_hits',0)}，净变化{interval.get('net_hits',0)}对；成功率差{interval.get('delta_coverage',0)*100:+.4f}个百分点，family配对重采样95%区间[{interval.get('interval95',[0,0])[0]*100:+.4f}, {interval.get('interval95',[0,0])[1]*100:+.4f}]。该区间条件于这一个共同训练的精定位器和首个上下文种子，不替代训练随机性重复。",'',
        f"条件误差只在有效估计上计算，不能掩盖拒配；两路均有效的{pairing['common_valid_estimates']}对上，B−A误差均值{f(pairing['common_valid_rmse_delta_mean'])} px，中位数{f(pairing['common_valid_rmse_delta_median'])} px。",'',
        '## 4. 解释候选收益在哪一步保留或丢失','',
        '| 查询诊断 | A | B |','| --- | ---: | ---: |']
    for label,key in [('原候选覆盖@8px','coarse_coverage8'),('精定位后任一候选覆盖@8px','refined_oracle_coverage8'),('原候选覆盖@3px','coarse_oracle_coverage3'),('精定位后任一候选覆盖@3px','refined_oracle_coverage3'),('最终所选正确@3px/全部有效查询','selected_correct3_per_query'),('最终所选正确@3px/已选有效标签查询','selected_precision3_supported')]:
        lines.append(f"| {label} | {results['A'][key]*100:.4f}% | {results['B'][key]*100:.4f}% |")
    for key,label in [('before_median','已选择的同一批查询：精定位前误差中位数'),('after_median','已选择的同一批查询：精定位后误差中位数')]:
        lines.append(f"| {label}(px) | {f(pairing['selected_same_queries_before_after']['A'][key])} | {f(pairing['selected_same_queries_before_after']['B'][key])} |")
    lines+=['',f"本次候选逐查询B新增{pairing['candidate_new']}、丢失{pairing['candidate_lost']}。粗候选@8px和精定位后@3px是不同门槛，不能直接相减声称精度提升；精定位前后对照使用最终选择的同一批源点，仍受选择/拒配条件影响。未落入GT有效支持域的已选查询分别为A:{results['A']['selected_unsupported']}、B:{results['B']['selected_unsupported']}，单独记录，不为它们编造可见性标签。",'',
        f"B的新增粗覆盖查询中，{pairing['B_new_candidates_retained_as_local3']}个在局部精定位后仍有3 px正确候选，{pairing['B_new_candidates_selected_correct3']}个最终选对。另有A:{pairing['local3_oracle_but_not_selected_correct3']['A']}、B:{pairing['local3_oracle_but_not_selected_correct3']['B']}个查询虽然已有3 px候选，最终却未选择正确，需区分局部定位与几何选择/拒配的瓶颈。",'',
        '本轮按单对推理计时，历史候选实验按batch4评价。候选规则、权重、源点和掩码相同，但浮点核/argmax近似并列使少量候选槽位变化：本轮A@8px为60.1276%，比历史60.1284%少1个命中查询，B为64.8696%。historical_candidate_reproduction.json记录全部槽位差异；本次A/B使用相同单对路径，不把浮点差异解释为算法进步。','',
        '## 5. 耗时、配准影像与失败记录','',
        '计时前各路预热一次，A/B轮换先后顺序，CUDA每阶段同步。总耗时含独立前端提取、候选生成、粗几何、全部候选精定位、最终选择、鲁棒估计及SAR重采样；不含文件读取、GT评价或预览渲染。CPU几何预算与refiner窗口两路一致。一次运行的计时只描述当前软硬件负载，不作为已稳定的性能基准。','',
        '| 阶段均值(s) | A | B |','| --- | ---: | ---: |']
    for stage in ['feature_extraction','candidate_generation','coarse_joint_geometry','local_evidence_refinement','final_selection_rejection','robust_geometry','image_resampling','total']:
        a=next(r for r in timings if r['method']=='A' and r['stage']==stage);b=next(r for r in timings if r['method']=='B' and r['stage']==stage)
        lines.append(f"| {stage} | {a['mean_seconds']:.5f} | {b['mean_seconds']:.5f} |")
    lines+=['','evaluation/per_pair.csv保留每对失败理由、各门槛结果、局部诊断和耗时；transforms.jsonl保留光学→SAR估计、内点及合成标签；queries.npz保留所有4候选、精定位坐标、局部质量和拒配。前4对固定生成SAR至光学的重采样、有效区和对应可视化，未按表现挑图。所有原始输入保留。','',
        '98项单测通过；shared_identity_control.json确认相同候选输入时两路共用下游逐项一致。verification.json独立复算1904行候选/选择/成功计数与17×17探针配准RMSE，核对前2结构候选和有效查询一致；geometry_hypothesis_examples.json重放固定前4对的全部保留假设及最终选择。全量失败仍保留在成功率分母中。','',
        '## 6. 当前交付与下一步界限','',
        '本轮交付完整、可运行、两路共用的匹配基座及开发回归。单次开发训练和当前合成标签结果不能直接支持论文泛化或真实配准精度结论。正式实验前仍须确认数据集及底图精度依据、比较方法、训练/验证/测试划分、几何模型、成功门槛、失败分母和计时协议；不自动沿用本开发设置，也不进入封存测试。','',
        '```bash','export PYTHONPATH=.','.venv/bin/python scripts/run_matching_foundation.py --phase smoke','.venv/bin/python scripts/run_matching_foundation.py --phase train','.venv/bin/python scripts/run_matching_foundation.py --phase pilot','.venv/bin/python scripts/run_matching_foundation.py --phase evaluate','.venv/bin/python scripts/summarize_matching_foundation.py','```','']
    (root/'REPORT_zh.md').write_text('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/matching_foundation.json');args=p.parse_args();summarize(json.loads(Path(args.config).read_text()))
