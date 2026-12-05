"""Render the requested short delivery using saved summary/rate JSON only."""
import argparse
import json
from pathlib import Path


def rate(r):
    x=r['fraction']
    return f"{r['numerator']}/{r['denominator']} ({100*x:.2f}%)" if x is not None else f"{r['numerator']}/{r['denominator']} (未定义)"


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();root=Path(a.root)
    s=json.loads((root/'summary.json').read_text());rates=json.loads((root/'mechanism_rates.json').read_text())
    curves=s['curves'];sel={r['method']:r for r in s['selections']}
    lines=['# B0/B1/B2/B3第3—4轮完整状态续训交付','',
      '**四组从各自原第2轮完整终点追加2个epoch，每组新增3000次原始呈现；只使用1500对module_train和176对module_val。完成后停止，316对module_test未运行。**','',
      '## 验证与选模','',
      '| 方法 | 第1轮SR5 | 第2轮SR5 | 第3轮SR5 | 第4轮SR5 | 所选轮 | 所选成功/176 | 有效数 | RMSE均值/中位/P90 px |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for m in ['B0','B1','B2','B3']:
        rr=[r for r in curves if r['method']==m];best=sel[m]['best']['epoch'];chosen=next(r for r in rr if r['epoch']==best)
        lines.append('| '+ ' | '.join([m,*[f"{r['SR5_percent']:.2f}%" for r in rr],str(best),str(chosen['SR5_successes'])+'/176',str(chosen['valid'])+'/176',f"{chosen['RMSE_mean']:.3f}/{chosen['RMSE_median']:.3f}/{chosen['RMSE_P90']:.3f}"])+' |')
    lines+=['','第1、2轮沿用原结果，没有重新评价；每个新增epoch只做一次固定176对评价。按第1—4轮SR@5严格<5px选最高，精确并列取更早轮。终点与最佳checkpoint分别保存。失败保留完整分母；RMSE包括所有有限有效预测，不以是否成功删点。','',
      '![训练与验证学习曲线](learning_curves.png)','',
      '[四轮训练/验证原值](learning_curves.csv) · [SVG曲线](learning_curves.svg) · [选模及完整文件SHA](selection_summary.json)','',
      '[所选checkpoint指标表](main_table.csv)同时携带已保存的NCM3/5、Precision3/5、Recall及defined/N、Params；FLOPs/Speed保持not_measured，未启动测速。本轮固定旧模块评价口径：Recall=NCM3/raw-K4初始正确目标去重数，NIM=0时为null，明确defined/N；匹配点计数在原公共过滤后、RANSAC前。没有将K4/H1完整集新独立工具包的另一I/O定义混入这四轮记录。','',
      '这是同一验证集上的选模及单配对种子观察；不是独立留出测试、训练种子稳定性或充分收敛证据。','',
      '## 追加真实预算','',
      '| 方法 | 新增呈现 | 新增microbatch | 新增实际更新 | 新增自然跳过 | 累计呈现/更新 | 追加阶段秒 | 峰值allocated/reserved MiB |',
      '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in s['budgets']:
        lines.append('| '+ ' | '.join([r['method'],str(r['added_presentations']),str(r['added_microbatches']),str(r['added_updates']),str(r['added_skips']),f"{r['cumulative_presentations']}/{r['cumulative_updates']}",f"{r['continuation_seconds']:.2f}",f"{r['peak_allocated_MiB']:.2f}/{r['peak_reserved_MiB']:.2f}"])+' |')
    lines+=['','每组新增两次完整1500对遍历；累计每条module_train记录恰好4次。先完整8044置乱，再过滤成员；epoch3/4的流编号2/3、seed=20261206/20261207，token=流epoch×8044+完整position。逐条实际日志与参考序列相同，四组公共日程相同。实际更新按step完成记账，没有凑750、补样或额外更新探针。','',
      '耗时从续训主循环开始，包含验证、已登记机制比例汇总和保存；不含父状态装载，不能当作推理速度。显存为本组独立进程的PyTorch训练峰值，不是nvidia-smi整卡显存。AMP保持关闭、scaler=None，溢出0；没有正式测速。','',
      '## 既有机制统计（分子/分母）','',
      '各epoch使用本系统当时自己的候选池及定位器；比例有助于看规模变化，仍不构成固定候选池消融或机制因果证明。正确候选/端点沿原诊断≤2px，与训练8/12px、公共RANSAC3px及SR严格3/5px分开。空分母记未定义，不填0。','',
      '### B1：有利相对加分','',
      '| 轮 | 全部有效非赢家的有利相对加分 | 正确非赢家的有利相对加分 |','|---|---|---|']
    for r in rates:
        if r['method']=='B1':lines.append(f"| {r['epoch']} | {rate(r['B1_nonwinner_favorable'])} | {rate(r['B1_correct_nonwinner_favorable'])} |")
    lines+=['','竞争者为修正前诊断最高选项，包含null；候选delta−竞争者delta>0计有利，null的delta=0。这里不是首次实际硬选择，也不等于排名翻盘或最终配准成功。','',
      '### B2：原正确身份晋升后的保留','',
      '| 轮 | 反馈仍选正确候选/正确晋升 | 原晋升身份原生保留/正确晋升 | 公共过滤保留/正确晋升 | 暂定公共内点保留/正确晋升 |','|---|---|---|---|---|']
    for r in rates:
        if r['method']=='B2':lines.append('| '+ ' | '.join([str(r['epoch']),rate(r['B2_correct_promotion_feedback_retained']),rate(r['B2_correct_promotion_native_retained']),rate(r['B2_correct_promotion_filtered_retained']),rate(r['B2_correct_promotion_inlier_retained'])])+' |')
    lines+=['','反馈保留沿原已有“反馈没有取消正确晋升”标签，允许仍选另一正确身份；终端各列额外要求晋升的同一身份。B0—B2终端坐标来自内部粗仿射查询后的实际定位，身份只是祖先；不能把“身份保留”当作最终端点一定仍正确。公共暂定内点可能属于最终未被接受的拟合。','',
      '### B3：各阶段正确源点','',
      '| 轮 | 原池 | 活动池 | 模型选中 | 原生接纳 | 公共过滤 | 暂定公共内点 |','|---|---|---|---|---|---|---|']
    stages=['raw_pool','active_pool','selected','native','filtered','inlier']
    for r in rates:
        if r['method']=='B3':lines.append('| '+ ' | '.join([str(r['epoch']),*[rate(r['B3_stages'][k]['correct_sources']) for k in stages]])+' |')
    lines+=['','分母为该阶段实际可用源点/对应数；池阶段分子为至少有一个正确候选的源数，选择后分子为所选/实际端点正确的源数。','',
      '| 轮 | 原池空间覆盖 | 活动池空间覆盖 | 选中空间覆盖 | 原生接纳覆盖 | 公共过滤覆盖 | 暂定内点覆盖 |','|---|---|---|---|---|---|---|']
    for r in rates:
        if r['method']=='B3':lines.append('| '+ ' | '.join([str(r['epoch']),*[rate(r['B3_stages'][k]['source_grid_coverage']) for k in stages]])+' |')
    lines+=['','空间分子为逐对源点在16×16描述格中的占据格数总和，分母176×256=45056。不是新筛选条件。对应的**正确源点空间覆盖**也逐轮逐阶段保存在mechanism_rates.json/CSV中；没有据结果增加空间门槛。','',
      '[全部机制分子、分母、比例](mechanism_rates.json) · [可制表CSV](mechanism_rates.csv)','',
      '## 恢复、调度与不可变性','',
      '- 四组入口均装载自己的原完整endpoint.pt，并逐项比对模型、AdamW状态、恒定LambdaLR、Python/NumPy/CPU/CUDA RNG、模式、梯度/累积状态及完整父采样游标。并非只加载权重；原endpoint与原epoch02完整状态相同。','- 原LambdaLR倍率恒为1.0，没有两轮终止点。恢复last_epoch=750及原组学习率3e-4/1e-3，继续step，不重置调度器、不引入新LR规则。','- 旧ParentStream身份含2轮上限，先按旧身份完整恢复，再显式记录唯一的上限2→4迁移；epoch=2、完整position=0、累计呈现3000和seed不变。原两轮入口与guard保持原样。','- 新目录携带原epoch1/2记录与checkpoint的逐字节副本，源目录原文件运行前后SHA一致；第3/4轮文件单独新增。四组模型、优化器及定位器仍独立，无跨组权重串接。','- 原模型、loss、标签、拒配、原生接纳、公共后端、候选/因子/查询预算均未改；没有教师、额外权重或数据。首次恢复后的正式更新从累计第751次开始，没有额外真实工程前向/反向或恢复更新。','- 15项针对性/原连接回归测试通过；完整恢复下一步一致性只在CPU toy模型上验证，真实GPU逐位恢复一致性不作声明。运行期恢复审计及实际步数/梯度记录另存。','',
      '## 文件、版本与停止','',
      '原训练执行提交ed9c435d10f4de80ffe219c1b9b46e128a36f8bf；本轮起点5a1c33ce8d06eefaffc4d4463e4c9941e1620c1b；本轮固定执行提交29e195981cf08c798357a4428cb007809604775f。交付提交另记delivery_receipt.json；本地汇总/绘图脚本不是远端训练代码变更。','',
      '执行环境zzvr、RTX5090 GPU6 UUID GPU-c32175d3-7e65-83aa-a3f6-fb85fe6a6c17；Torch2.11.0+cu128、OpenCV5.0.0、NumPy2.2.6，FP32、无TF32/AMP，CPU线程4/OpenCV线程1。','',
      '配置与启动核对：artifacts/no_teacher_continuation_20261205/B*.json、preflight.json、execution_manifest.json、pre_run_verification.json。预算、恢复与旧记录不变性审计：continuation_audit.json、各run/restore_audit.json、parent_immutability.json和continuation_access.json。','',
      '完整checkpoint、逐microbatch日志、epoch1—4原始验证记录与机制轨迹、原终点副本均在本输出目录的remote_results/runs及results_snapshot.tar.gz中；SHA索引和下载核验随附。没有重复开展上一轮的逐对离线机制排查。','',
      '**已按预算完成后停止。未运行316对module_test、其他数据集、测速、额外epoch或预算外真实评价。**','']
    (root/'REPORT.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
