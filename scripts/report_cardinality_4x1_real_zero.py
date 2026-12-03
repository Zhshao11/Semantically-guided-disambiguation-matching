"""Render cached real zero-update receipts only; no model or fitting calls."""
import csv
import json
from pathlib import Path


root=Path('artifacts/cardinality_4x1_real_zero_20261204');run=root/'run'
read=lambda p:json.loads(Path(p).read_text())
pairs=[json.loads(s) for s in (run/'pairs.jsonl').read_text().splitlines()]
batches=[json.loads(s) for s in (run/'batches.jsonl').read_text().splitlines()]
receipt=read(run/'receipt.json');audit=read(root/'tests/independent_audit.json');environment=read(root/'logs/environment.json')
final_errors={r['sample_id']:r['final_GT_RMSE_px'] for r in audit['per_pair_derived']}


def table(headers,rows):
    return '\n| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)+'\n'


def csv_file(path,records):
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,list(records[0]),lineterminator='\n');writer.writeheader();writer.writerows(records)


csv_rows=[]
for p in pairs:
    keys=['sample_id','source_group_id','candidate_method','coarse_valid','soft_valid','final_valid','accepted_coarse_sources',
          'localization_valid_sources','fit_inputs','backend_inliers','reject_fraction','soft_hard_RMSE_px',
          'soft_GT_RMSE_px','hard_GT_RMSE_px','mean_max_candidate_probability','mean_null_probability','failure_reason']
    r={k:p[k] for k in keys};r['final_GT_RMSE_px']=final_errors[p['sample_id']];csv_rows.append(r)
csv_file(root/'summary.csv',csv_rows)
csv_file(root/'batch_summary.csv',[dict(batch=b['batch']+1,loss=b['loss'],query_gradient_norm=b['query_gradient_norm'],**b['components']) for b in batches])

text='''# 4候选×1假设：真实配置8对训练样本零更新集成检查

**检查通过并停止。** 在既定权重可用的zzvr环境，严格加载全部冻结模块，对同一固定8对训练样本、4批进行前向/损失/反向和成熟64→128＋原几何后端检查。没有创建优化器、没有参数更新、没有读取开发/封存影像，没有启动更新冒烟或正式训练。

上一轮“完整真实冻结模块未重载”的证据缺口在本轮补齐：6个冻结模块共264份状态张量按名称、形状、dtype、值与固定检查点逐项精确一致；完整状态摘要与独立1×1零步记录一致，检查后保持不变。原检查配置、生成器、候选、损失、偏好、温度、几何阈值及成熟定位数学行为均未改变。

## 版本、初始化与环境
'''
text+=f'''
- 运行代码：`{receipt['source_commit']}`；基于已交付审查版`ec56ed7f3871f2fe65b445bca803eae86716aca6`。
- 新增模块使用已交付**零更新**4×1初始化，SHA256 `a48bd245059163e0a46c6e4a0bdf06ba047a48032921cea5ace7671ed6610133`；其全部74份状态已与独立1×1零步逐项相同。本轮再次严格核验，没有使用训练后新增模块权重。
- 实际目录：`/mnt/sda/zhushihao/cardinality_4x1_real_zero_20261204_1678552`，与原仓库分离。reports/external引用既定只读来源，文件摘要运行前后核对，不修改原权重。
- Python {environment['python'].split()[0]}、PyTorch {environment['torch']}、NumPy {environment['numpy']}、OpenCV {environment['opencv']}；{environment['gpu']}，CUDA6，UUID `{environment['gpu_uuid']}`，与锁定配置一致。
- 原FP32、无AMP/TF32、CPU2线程及原数值配置不变；仿射求解仍为原float64路径。
- 仅有一项兼容性修正：SHA256从Python3.11新增的`hashlib.file_digest`改为等价流式计算。模型/损失/候选/定位/后端及训练配置等17份既定文件逐字节不变（math_scope.json）。

## 冻结权重严格加载

全部文件先检查存在及SHA，再构造模型；不存在随机替代。严格state加载后逐状态张量比较，再核对独立1×1零步中的完整模块摘要：
'''
identity=read(run/'source_identity.json')['sha256'];cfg=read('configs/cardinality_4x1_20261203.json')
keys=[('structure','结构编码器',cfg['checkpoints']['structure']['path']),('context','上下文头',cfg['checkpoints']['context']['path']),
      ('region_generator','结构区域路由',cfg['checkpoints']['region']['path']),('mature_legacy_eval','成熟64→128定位器',cfg['checkpoints']['legacy_refiner']['path']),
      ('teacher','光学DINO教师','external/semantic_teacher_v1/dinov2_vits14_pretrain.pth'),
      ('locator128_256','历史冻结持有对象（不执行）',cfg['checkpoints']['locator128_256']['path'])]
text+=table(['模块','固定文件SHA256','状态张量数','运行前后状态'],[[name,identity[path],audit['frozen_tensor_counts'][key],'完全一致'] for key,name,path in keys])
text+='''
这同时核验了原冻结模块参数及缓冲。教师保持eval和无梯度；结构、上下文、区域路由、两个旧定位对象所有子模块均保持eval，所有参数requires_grad=false、grad=None。历史128→256持有对象仅为沿用旧冻结范围而加载，方法被显式拦截；**256调用0**。实际定位仅成熟64→128。

source_identity.json是模型加载前的文件身份快照，其中pending标记描述该时刻；实际严格加载及运行后的凭据是frozen_tensor_load_audit.json和receipt.json。264项名称/形状/dtype/源与加载值摘要全部保存。

可训练生成器与SAR语义适配器也没有变化。运行器在每批反向后对包含参数及缓冲的model_state完整摘要作相等断言，并清空全部梯度。该参考摘要为`016aac66bcca9104450767eb1b656868d582fb65a220d0446b83bb8457e9398e`。本轮没有另造“训练后检查点”来充当不变证明。

## 数据与预处理

使用原固定8个训练来源组各1对，训练选择种子2026120303、epoch1、batch2；原索引、样本记录及增强plan与已锁定参考逐项相同。只打开这8对的16张训练影像，未打开任何开发/封存影像或相应清单。数据守卫拒绝非白名单图像；实际拒绝触发0，打开路径明细在receipt.json。

逐批核验原生256单通道、有限[-1,1]范围、光学uint8/127.5−1逐值一致、SAR原OpenCV仿射增强/填充值/归一化及native支持掩码逐值一致。真实教师收到的输入与显式恢复的[0,255]光学数据逐值相同；后续预处理复用已审查教师实现，SAR没有进入光学教师。

两种原结构A/R候选在冻结特征上实际生成。观测包装不修改返回值；4×1使用的坐标、分数、特征和掩码逐项等于原生成器返回，物理网格ID可恢复、有效候选不重复且满足目标native支持。每对144个源点，真实K4/H1输出形状为[2,1,2,3]，候选/null概率为[2,1,144,5]。没有GT候选注入、候选重排、四查询隐藏计算或最终选择器。

GT仅用于原训练损失和离线记录，不进入候选查询、定位、选边后端或拟合。软硬差及GT投影误差均使用同一原17×17公共有效控制域、原图像素单位；没有用未掩码全图或矩阵元素差替代。

## 损失与梯度

4批反向均有限，单查询梯度均非零。16个主要可训练模块组（含SAR语义适配器）在每批均有有限非零梯度；不要求每个参数每步都非零。以下为不同训练样本批次的零步值，**不是损失随更新变化的曲线**。
'''
text+=table(['批次','总损失','蒸馏','辅助选边','初始选边','反馈后选边','几何','查询梯度L2'],[
    [b['batch']+1,f"{b['loss']:.6f}"]+[f"{b['components'][k]:.6f}" for k in ['distillation','auxiliary','initial_selection','final_selection','geometry']]+[f"{b['query_gradient_norm']:.8f}"] for b in batches])
text+='''
查询梯度来源亦保存了带符号向量并独立核对可加性：
'''
text+=table(['批次','初始选边→query L2','反馈后选边→query L2','几何→query L2'],[
    [b['batch']+1]+[f"{b['query_gradient_sources']['components'][k]['query_row_norm'][0]:.8f}" for k in ['initial_selection','final_selection','geometry']] for b in batches])
text+='''
蒸馏及共享候选辅助项对query行的直接梯度为0，是原计算图定义；它们仍向SAR适配器/共享编码评分部分传梯度，不代表损失缺少监督。各组梯度、有效监督数、分项损失和4批冻结/清梯度断言保存在batches.jsonl。每批两个样本都有软几何职责，未启用额外恢复或修改ε。

## 粗假设、真实定位与后端

8对软/硬粗仿射均有效；8对均实际接通成熟64→128及原后端，最终8对均返回有效仿射。调用数为教师4次、共享定位投影4批、定位器chunk前向24次、原后端8次；256阶段0。定位获取了真实局部证据，不是将粗仿射投影点直接当结果。
'''
text+=table(['训练样本尾号','A/R','粗/最终有效','拒配率','接受粗源点','定位有效','后端输入/内点','公共域软硬RMSE px','失败原因'],[
    [p['sample_id'].split('/')[-1],p['candidate_method'],f"{int(p['coarse_valid'])}/{int(p['final_valid'])}",f"{100*p['reject_fraction']:.1f}%",p['accepted_coarse_sources'],p['localization_valid_sources'],f"{p['fit_inputs']}/{p['backend_inliers']}",f"{p['soft_hard_RMSE_px']:.3f}",p['failure_reason'] or '无'] for p in pairs])
text+='''
当前未训练起点的8对均未发生生成器硬拒配（0%）；这只是记录现象，没有为得到非零拒配修改偏好或阈值。局部有效性和后端接受数不同，内点数又是另一状态；例如最低6内点的输出恰好满足原后端下限，不意味着精度可靠。

软硬投影差为22.095—36.551px，说明训练软估计与硬输出差别明显，保留作后续观察，没有调整温度或增加软硬损失。**8/8有效不等于8/8配准成功。** 这里是未训练初始化；按旧公共控制点GT误差≤3px，8对最终均未通过。仅列零步训练样本诊断，不是开发集成绩：
'''
text+=table(['样本尾号','软GT RMSE px','硬粗GT RMSE px','最终GT RMSE px'],[
    [p['sample_id'].split('/')[-1],f"{p['soft_GT_RMSE_px']:.3f}",f"{p['hard_GT_RMSE_px']:.3f}",f"{final_errors[p['sample_id']]:.3f}"] for p in pairs])
text+='''
不能凭链路有效、梯度非零或这些零步误差判断方法有效，也不能把不同批次损失比较当作学习响应。后续若另行执行有限更新冒烟，仍须同时观察硬输出；本轮没有启动该阶段。

## 异常、独立核验和停止

首次进程在加载模型、读取影像前因远端Python3.10不支持hashlib.file_digest停止；所有调用计数和影像打开数均为0。保留在attempts/0a9014e/，包括原源码清单、包、控制台及failure.json。只修复SHA兼容性并固定1678552新提交，换新独立目录执行；没有覆盖旧失败或调整任何研究参数。**完整真实8对检查只执行了这一次，4批反向、0次更新。**

5项本地守卫/严格加载/坐标诊断测试通过；SHA兼容性定向重跑1项通过。下载后逐个验证16份运行文件SHA和字节数；独立NumPy审计再从8份NPZ核对候选/单源选边、概率、控制点软硬差和拟合/内点计数，重算分项总损失及查询梯度分解，未增加模型前向或拟合。264份冻结加载值摘要和前后模块摘要均核对通过。
'''
text+=f'''
实际完整检查耗时{receipt['elapsed_seconds']:.3f}s，含严格加载、摘要检查、4批反向及8对定位/拟合，不是网络推理速度或训练吞吐率。模型及原权重文件摘要运行后再次匹配。本次进程已结束，未启动后台训练。

## 文件与复现

- `run/receipt.json`：终态、调用计数、冻结前后摘要、16张训练影像访问路径、停止声明。
- `run/frozen_tensor_load_audit.json`：264份参数/缓冲逐项源值与加载值证明；`run/source_identity.json`为加载前文件SHA快照。
- `run/batches.jsonl`：4批损失、梯度及清理/冻结/预处理断言。
- `run/pairs.jsonl`及`run/arrays/0000.npz`…`0007.npz`：粗/软/最终矩阵、有效性、候选ID与真实定位对应、筛选及内点标记。
- `summary.csv`、`batch_summary.csv`、`tests/independent_audit.json`：只读衍生汇总及核验；GT最终误差由保存矩阵离线重算。
- `execution_source.json`、`package_receipt.json`、`result_hashes.json`、`math_scope.json`、`logs/`：完整提交、输入/源码/结果摘要、依赖环境和原始日志。

已执行命令（独立目录，存在run/时拒绝重新执行；不自动追加检查）：

```sh
cd /mnt/sda/zhushihao/cardinality_4x1_real_zero_20261204_1678552
PYTHONPATH=. /mnt/sda/zhushihao/Semantically-guided-disambiguation-matching/.venv/bin/python \\
  -u -m scripts.check_cardinality_4x1_real_zero \\
  --config configs/cardinality_4x1_zero_update_20261204.json \\
  --source-manifest execution_source.json
```

只读复核（本地仓库根目录；不前向、不拟合）：

```sh
.venv/bin/python -m scripts.audit_cardinality_4x1_real_zero
.venv/bin/python -m scripts.report_cardinality_4x1_real_zero
```

**本轮到此停止：优化器对象0、更新0；无开发或封存影像访问；无更新冒烟、正式训练、融合、偏好调整或生成器扩展。**
'''
(root/'REPORT.md').write_text(text)
print('Wrote',root/'REPORT.md')
