"""Render smoke report from locked cached outputs only; no inference/updates."""
import csv
import json
from pathlib import Path

import numpy as np

from sdgm.cardinality_control import sha256

ROOT=Path('artifacts/cardinality_4x1_smoke100_20261204')
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(v) for v in Path(p).read_text().splitlines()]
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def table(headers,records):
    return '\n| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in records)+'\n'
def csv_file(path,records):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)
def stats(records,key):
    values=[r[key] for r in records if r[key] is not None and np.isfinite(r[key])]
    return dict(n=len(values),mean=float(np.mean(values)) if values else None,median=float(np.median(values)) if values else None,
                min=min(values) if values else None,max=max(values) if values else None)


def main():
    root=ROOT;run=root/'run';recovery=root/'recovery';receipt=read(recovery/'completion.json');audit=read(root/'tests/independent_audit.json')
    cfg=read(run/'locked_config.json');prepared=read(cfg['training_config']);gcfg=read(prepared['generator_config'])
    pairs={u:rows(run/('monitor_%03d'%u)/'pairs.jsonl') for u in [0,100]};main_rows=rows(run/'main.jsonl')
    comparison=[]
    for p,q in zip(pairs[0],pairs[100]):
        assert p['sample_id']==q['sample_id']
        r=dict(sample_id=p['sample_id'],source_group_id=p['source_group_id'],candidate_method=p['candidate_method'])
        for u,item in [(0,p),(100,q)]:
            for k,v in item.items():
                if k not in ['sample_id','source_group_id','candidate_method','arrays']:r[k+'_'+str(u)]=v
            r['arrays_'+str(u)]=str(Path('run')/('monitor_%03d'%u)/item['arrays'])
        comparison.append(r)
    csv_file(root/'per_pair_comparison.csv',comparison)
    metrics=['soft_GT_RMSE_px','hard_GT_RMSE_px','soft_hard_RMSE_px','final_GT_RMSE_px','reject_fraction','accepted_coarse_sources',
             'localization_valid_sources','fit_inputs','backend_inliers','mean_max_candidate_probability','mean_null_probability']
    summary=[]
    for key in metrics:
        a=stats(pairs[0],key);b=stats(pairs[100],key)
        summary.append(dict(metric=key,zero_mean=a['mean'],endpoint_mean=b['mean'],zero_median=a['median'],endpoint_median=b['median'],
                            zero_n=a['n'],endpoint_n=b['n'],total_pairs=8))
    csv_file(root/'summary.csv',summary)
    changes=read(recovery/'module_parameter_changes.json');gradient_summary={}
    for name,delta in changes.items():
        norms=[r['gradient_groups'][name]['norm'] for r in main_rows if name in r['gradient_groups']]
        gradient_summary[name]=dict(gradient_record_batches=len(norms),finite_batches=sum(np.isfinite(v) for v in norms),
            nonzero_batches=sum(v>0 for v in norms),min_norm=min(norms),max_norm=max(norms),actual_parameter_delta_l2=delta)
        gradient_summary[name]['finite_batches']=int(gradient_summary[name]['finite_batches'])
    write(root/'gradient_summary.json',gradient_summary)
    sources=read(run/'source_identity.json')['sha256']
    protocol=dict(main_execution_commit=receipt['main_execution_commit'],continuation_execution_commit=receipt['continuation_execution_commit'],
        base_commit='ec4889b1bbc6acfc3d5342a73e513f91298bab74',config=cfg,prepared_training_config=prepared,generator_config=gcfg,
        checkpoint_sha256=sources,initial_checkpoint=dict(path='run/initial.pt',sha256=sha256(run/'initial.pt')),
        endpoint_checkpoint=dict(path='run/endpoint_100.pt',sha256=sha256(run/'endpoint_100.pt')),
        final_main_checkpoint=dict(path='recovery/final_main.pt',sha256=sha256(recovery/'final_main.pt')),
        initialization='exact locked K4/H1 zero, identical shared single-query/preference to independent1x1 zero; empty new AdamW',
        main_budget=dict(target_actual_updates=100,max_loops=150),replay_updates_separate=2,artificial_probe_updates=0,
        training_schedule=read(run/'samples_and_transforms.json'),candidate_policy=prepared['candidate_policy'],
        coordinate_protocol='optical source to SAR target; original256 pixels; native stride8 center3.5; same17x17 control grid and source/GT-target support domain',
        monitor=dict(updates=[0,100],mode='eval/inference',denominator=8,success='GT projection RMSE<=3px; invalid fails',
                     fixed_domain_hashes=read(run/'monitor_000/receipt.json')['fixed_public_domain_hashes']),
        execution=prepared['execution'],optimizer=prepared['training']['optimizer'],amp=False,gradient_accumulation=1,
        replay_tolerance=cfg['smoke']['replay_comparison'],replay_bitwise_claim=False,
        stopped=True,development_or_sealed_images_read=0,formal_training_started=False,
        exception='post100 audit aggregation prefix error; retained failure.json; no repeat main updates or monitoring')
    write(root/'protocol.json',protocol)
    comparisons=audit['resume'];query=receipt['query_parameter_delta_l2'][0]
    report='''# 4候选×1假设：100次真实更新冒烟交付

**更新、冻结、无监督跳过及保存恢复检查通过，已停止审查。** 主链100次实际更新，100次数据循环、自然跳过0；另计2次恢复回放更新。人工全无监督探针1次，更新0；本地测试更新0。因此本轮真实优化器调用总数为102，不能把回放混入主链100。

固定8对训练样本上，软仿射、硬粗输出及成熟64→128后的误差都下降，硬粗及最终成功数均由0/8变为5/8。这只说明固定训练样本发生有效优化，不是开发集成绩、泛化证明或候选数必要性的结论。

## 执行身份与固定配置
'''
    report+=f'''
- 主链实际代码：`{receipt['main_execution_commit']}`；基于上轮交付`ec4889b1bbc6acfc3d5342a73e513f91298bab74`。
- 审计修补及定点完成代码：`{receipt['continuation_execution_commit']}`。主链与续接的源码清单、压缩包及SHA分别保存在execution_source.json、continuation_source.json及对应包中，不能把交付提交当成主链运行版本。
- 锁定零步初始化：`artifacts/cardinality_4x1_20261203/initial.pt`，SHA256 `{cfg['prepared_initialization_sha256']}`；新建空AdamW，无已训练新增模块状态继承。全部共享初值沿用独立1×1，单查询与固定偏好[0.6,0.1,0.3]未改变。
- AdamW：lr0.001、weight_decay0.0001、betas(0.9,0.999)、eps1e-8、clip1.0、foreach=false、fused=false。constant scheduler只按实际更新推进；FP32、无AMP/TF32、无梯度累积。优化器参数组与实际可训练清单完全对应（run/optimizer_manifest.json）。
- 原GPU CUDA6、UUID `c32175d3-7e65-83aa-a3f6-fb85fe6a6c17`；原FP32前向、float64仿射求解等数值设置不变。完整环境见logs/environment.json；不提供未经测量的推理吞吐结论。
- 数据、增强和A/R保持真实零更新检查的同8对/4批、epoch1。按loops%4循环，主链每样本访问25次；来源组/样本均为8个。每次候选指纹均等于既有零更新记录，未新增扰动、候选重排或GT注入。
- 原生成器、损失、偏好、温度、候选阈值、成熟64→128和原后端数学文件不变；18份既定数学/运行/训练配置文件摘要记录在math_scope.json。H=1的选边权重为1，没有把四分支ε机制当成四候选权重。

## 硬性工程验收
'''
    report+=table(['项目','结果'],[
        ['主链预算','100/100次实际更新，100/150次循环，0自然跳过'],
        ['混合精度溢出','0；沿用无AMP配置'],['人工无监督探针','1循环，0更新，1跳过；不计主链自然跳过'],
        ['恢复探针','2循环、2更新；不计主链；终点随后恢复为100步'],
        ['异常','1次第100步后的审计代码异常；原始记录保留，见下文'],
        ['冻结身份','6模块、264状态张量，名称/形状/dtype/值严格匹配；检查点SHA先验核对'],
        ['冻结边界','每批eval、requires_grad=false、grad=None及完整状态摘要不变；原projection不变'],
        ['可训练范围','16个模块组均有有限非零梯度及实际参数变化；不要求每参数每步非零'],
        ['数据访问','两执行进程各只访问白名单16张训练影像；唯一影像16张；开发/封存访问0'],
        ['下游调用','监测仅0/100各8对；成熟定位投影8批、chunk45次、原后端16次；256调用0'],
        ['停止状态','没有完整开发评价、正式训练、融合或最终选择器']])
    report+=f'''
source_identity.json保留加载前文件身份快照；实际严格加载证明为run/frozen_tensor_load_audit.json及recovery中再次加载的同名凭据。264项状态值均已核验，pending字段不代表终态未加载。

单查询参数变化L2为**{query:.8f}**，SAR适配器模块变化L2为**{changes['sar_adapter']:.8f}**。所有主要组的每批梯度有限，实际变化与保存的初始/终点参数离线逐项复核一致。详见gradient_summary.json、run/main.jsonl、run/parameter_changes.json及recovery/module_parameter_changes.json。

无监督探针在第50步AdamW已有动量、weight_decay=0.0001时进行。只在单独探针的损失入口清空查询监督、公共控制域及可信监督掩码，真实五项损失全为0；沿用原has_supervision/audited_step，未调用step。模型、动量/二阶矩、scheduler摘要均保持完全一致；主链游标和随机状态不变。不是用零损失替代监督存在性判定（run/unsupervised_probe.json）。

保存状态含模型、AdamW、scheduler、Python/NumPy/CPU/CUDA随机状态、固定样本/增强记录、候选日程和指纹、下一批游标、全部计数、AMP空状态及冻结摘要。保存initial、25、50、52、75、100步；endpoint_100是主链终点。recovery/final_main.pt恢复后与endpoint_100的模型/优化器/scheduler/RNG/日程/进度精确相同，仅审计计数包含后续回放。

## 恢复证据及限制

从真实序列化main_050.pt加载，单独重放与连续主链相同的51/52两批。样本、候选、控制日程、随机状态、进度完全相同；模型及AdamW数值在运行前锁定容差内：atol1e-6、rtol1e-4；loss atol1e-5、rtol1e-4。
'''
    report+=table(['状态','最大绝对差','比较通过'],[[name,f"{v['max_absolute_difference']:.10g}",v['passed']] for name,v in comparisons.items()])
    report+='''
实际模型和AdamW存在极小非零差，**不宣称逐位一致**。这是继承数值配置下的CUDA恢复容差检查，不是跨设备确定性保证。回放完成后严格重新载入主链100状态，未把52步回放权重作为最终权重。

## 零步／100步：公共域软路径与硬推理

同8对、同四批、同eval/inference模式、原17×17公共有效控制域和原图像素；两时点域摘要逐项相同。以下误差为逐对宏均值（每项8/8可评价）；无效输出仍应计失败，本轮无无效输出。成功判据为GT投影RMSE≤3px，固定分母8。
'''
    stats_map={r['metric']:r for r in summary}
    headings=[('软GT RMSE px','soft_GT_RMSE_px'),('硬粗GT RMSE px','hard_GT_RMSE_px'),('软硬投影RMSE px','soft_hard_RMSE_px'),
              ('定位＋后端最终GT RMSE px','final_GT_RMSE_px'),('平均接受粗源点数','accepted_coarse_sources')]
    report+=table(['指标','零步','100步'],[[label,f"{stats_map[k]['zero_mean']:.4f}",f"{stats_map[k]['endpoint_mean']:.4f}"] for label,k in headings]+[
        ['硬粗有效率','8/8','8/8'],['最终有效率','8/8','8/8'],['硬粗成功数/率','0/8 (0%)','5/8 (62.5%)'],
        ['最终成功数/率','0/8 (0%)','5/8 (62.5%)'],['拒配率（逐对均值）','0%',f"{stats_map['reject_fraction']['endpoint_mean']*100:.2f}%"]])
    report+='''
软误差下降伴随硬误差下降，软硬差也显著缩小；没有出现“仅软路径变好而硬推理不响应”的本轮现象。但这8对被重复优化25遍，不支持泛化推断，也不证明100步充分收敛。未用在线首末批损失之差宣称学习效果。

各对原图像素RMSE及软硬差如下；末列为最终≤3px是否成功：
'''
    report+=table(['样本尾号','软GT 0→100','硬粗GT 0→100','软硬差 0→100','最终GT 0→100','最终成功 0→100'],[
        [p['sample_id'].split('/')[-1]]+[f"{p[k]:.3f}→{q[k]:.3f}" for k in ['soft_GT_RMSE_px','hard_GT_RMSE_px','soft_hard_RMSE_px','final_GT_RMSE_px']]+[
            f"{int(p['final_success'])}→{int(q['final_success'])}"] for p,q in zip(pairs[0],pairs[100])])
    report+='''
定位及拟合状态单列，不把最终变换有效当作成功，也不回退粗变换冒充最终成功。两时点均无定位/后端运行失败；最终GT不达标仍是配准失败。100步粗到精细没有新增/丢失成功（仍5/8），连续误差仍可能改善或损坏，逐对记录保留。例519的硬粗3.350px变为最终4.275px，113由6.086px变为6.410px，不能把接通定位写成每对都改善。
'''
    report+=table(['样本尾号','接受源点 0→100','定位有效源点 0→100','后端输入 0→100','内点 0→100','失败阶段'],[
        [p['sample_id'].split('/')[-1]]+[f"{p[k]}→{q[k]}" for k in ['accepted_coarse_sources','localization_valid_sources','fit_inputs','backend_inliers']]+[
            q['failure_reason'] or '无运行失败；另按GT判成功/失败'] for p,q in zip(pairs[0],pairs[100])])
    report+='''
## 必须保留的异常记录

主链7347927已经完成100次更新及0/100监测，随后模块变化量汇总代码将sar_adapter前缀末尾多拼一个点，没匹配到逐参数键，误计变化0并触发断言。run/failure.json、failure_state.pt、main_console.log完整保留，other_failures=1。原逐参数文件已显示SAR权重实际变化；没有冻结越界或非有限训练数值。

修复仅为审计分组前缀，新增真实键名回归测试，固定9d34759后在独立目录定点完成剩余审计。未修改研究超参数，没有重复主链更新、重新采样或重跑监测；只执行此前尚未发生的2次恢复回放。原结果目录每一文件运行前后SHA完全相同（recovery/original_result_hashes.json）。原结果与历史失败不会被“完成”状态覆盖。

部署SSH曾有连接关闭；保留连接日志，真正启动前未有run目录，独立启动器拒绝已有run/console，未隐式重启。主链启动器退出码1是上述审计异常，续接退出码0；不可将它描述为从头到尾无异常。

## 测试、独立核验与交付导航

- 运行前9项测试通过；修复后10项通过，新增SAR分组键名回归。测试优化器更新0。
- 52份远端结果文件SHA/字节数核验通过；下载后仅用缓存/NumPy/状态字典，独立重算16对时点记录的投影误差、软硬差、有效性/成功、选边单源约束、拟合及内点计数。
- 本地再次比较连续52与回放52状态及100步最终恢复状态，逐参数变化、调度器和计数核验通过。离线核验新增前向/拟合/更新均0。
- protocol.json：锁定配置、权重SHA、初始化与终点SHA、样本/增强/日程、数值及评价口径。
- run/initial.pt、run/endpoint_100.pt、recovery/final_main.pt：零步、主链终点、含完整审计计数的主链终点状态。
- run/main.jsonl、unsupervised_probe.json、recovery/replay.jsonl、restore_comparison.json、completion.json：原始训练、跳过、回放、恢复与停止凭据。
- data_coverage.json：主链每样本25次、200对呈现；另计监测16、人工探针2、回放4对呈现。
- per_pair_comparison.csv、summary.csv、gradient_summary.json；run/monitor_000、monitor_100下含逐对jsonl和真实定位/拟合诊断NPZ。
- 两份源码包及清单分别锁定主链和审计续接身份；result_hashes.json锁定远端原始结果，files.sha256.json锁定完整本地交付。原始归档不覆盖上轮交付。

已执行命令与环境：

```sh
# 主链：原目录；已有run时拒绝重启
cd /mnt/sda/zhushihao/cardinality_4x1_smoke100_20261204_7347927
PYTHONPATH=. /mnt/sda/zhushihao/Semantically-guided-disambiguation-matching/.venv/bin/python \\
  -u -m scripts.smoke_cardinality_4x1_100 \\
  --config configs/cardinality_4x1_smoke100_20261204.json --source-manifest execution_source.json

# 原主链保留不动；只完成剩余审计和两次恢复回放
cd /mnt/sda/zhushihao/cardinality_4x1_smoke100_continuation_9d34759
PYTHONPATH=. /mnt/sda/zhushihao/Semantically-guided-disambiguation-matching/.venv/bin/python \\
  -u -m scripts.complete_cardinality_4x1_smoke_audit \\
  --original-run /mnt/sda/zhushihao/cardinality_4x1_smoke100_20261204_7347927/run \\
  --source-manifest execution_source.json

# 本地只读复核；不读取影像、不前向/拟合/更新
.venv/bin/python -m scripts.audit_cardinality_4x1_smoke100
.venv/bin/python -m scripts.report_cardinality_4x1_smoke100
```

**交付后停止。** 未启动正式5000步训练或开发集评价。若后续另行授权正式训练，必须从锁定零步、全新优化器和正式数据日程重新开始，不能续用本轮100步或回放状态。工程验收通过与8对优化响应均不代替泛化或消融有效性结论。
'''
    (root/'REPORT.md').write_text(report)
    print(json.dumps(dict(report=str(root/'REPORT.md'),main_updates=100,replay_updates=2,optimizer_total_updates=102,stopped=True),ensure_ascii=False))


if __name__=='__main__':main()
