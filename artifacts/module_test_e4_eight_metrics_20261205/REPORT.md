# 第4轮四组module_test固定评价：独立八指标口径

**四组各使用自己已选定的第4轮checkpoint，在冻结316对、78父组module_test上各完成一次完整推理。无训练、调阈值、重选模型或方法修改。用户明确“先不测FPS”，故本轮完成其余七项，Speed记未测。**

| 方法 | SR (%) | NCM | Recall (%) | Precision (%) | RMSE (pixel) | Params (M) | GFLOPs | Speed (FPS) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| B0 | 58.86 | 7.66 | 67.45 | 44.77 | 4.987 | 1.023342 | 7.004852 | 未测（用户关闭） |
| B1 | 60.13 | 10.64 | 67.62 | 43.00 | 5.061 | 1.027535 | 7.335333 | 未测（用户关闭） |
| B2 | 61.39 | 10.76 | 67.59 | 44.10 | 4.817 | 1.027599 | 7.010022 | 未测（用户关闭） |
| B3 | 53.48 | 7.11 | 55.32 | 40.17 | 5.780 | 1.027919 | 7.026276 | 未测（用户关闭） |

[完整数值CSV](main_table.csv) · [完整数值JSON](main_table.json) · [逐对/失败/有效数详情](result_details.json)

SR数值最高的是本次B2（194/316）；四组完整系统各自在自己的候选池上评价，单个配对训练种子不构成稳定优越性或充分收敛证明。测试结果没有用于修改方法、重新选模型或追加实验。

## 分母、误差与失败

| 方法 | SR成功/316 | 有效估计/316 | 几何失败 | RMSE中位/P90 px | 初始正确数B=0的对数 |
|---|---:|---:|---:|---|---:|
| B0 | 186/316 | 297/316 | 19 | 4.038/9.142 | 29 |
| B1 | 190/316 | 314/316 | 2 | 4.221/9.421 | 11 |
| B2 | 194/316 | 314/316 | 2 | 4.149/8.794 | 14 |
| B3 | 169/316 | 311/316 | 5 | 4.691/11.622 | 4 |

失败都保留在316对SR/NCM/Recall/Precision宏平均分母中。失败RMSE为null；表中RMSE是所有有限有效逐对误差的均值，包括≥5px的预测。B0的RMSE均值覆盖297个有效估计，其他组覆盖更多，不能脱离失败数单独解读该均值。B=0按新独立协议Recall=0，不删除该对。

失败状态直接沿工具包原记录：B0为1对insufficient_matches、18对ransac_failed_or_insufficient_inliers；B1/B2分别2对、B3为5对后者。没有重跑后端以细分失败。

## 本轮固定指标口径

- I为原生资格后的真实端点再通过公共有限性/边界/有效域过滤的匹配；O为公共RANSAC被接受时，返回mask选中的I原始行。估计失败时O为空，未从估计矩阵生成新对应或重算内点。
- C(S)先以端点误差**严格<3px**判断正确，再对正确目标二维浮点坐标精确去重。NCM=C(O)，Recall=NCM/C(I)，Precision=NCM/|O|。NOM保留重复和错误原始行，零分母记0，主表对全部316对宏平均。
- SR使用冻结共同有效16×16独立探针的逐对RMSE**严格<5px**；恰好5px不成功。参考矩阵只用于生成冻结任务/有效域及事后评价，不进入模型输入、评分、选择或拟合。
- 公共full-affine RANSAC：每对reset seed20261125，阈值3px、maxIters5000、confidence0.999、refineIters10，最终≥6内点。原内部反馈/拒配/定位/原生接纳/查询预算均保持第4轮部署链。参考来自OS名义对齐及冻结合成仿射，不宣称是官方逐点人工标注GT。
- 新NCM/Recall/Precision定义与此前module_val训练日志中的raw-K4分母及RANSAC前计数不同；原训练/验证记录保留，不将两种口径直接拼表或据此重新选模。

## Params与FLOPs；FPS按用户指令关闭

Params由独立核心count_parameters统计所选完整推理模型全部参数；四组均为原无教师模型，没有DINO、外部权重、仅训练损失模块或优化器计入。

FLOPs使用同一独立核心measure_flops，对固定24对真实module_val输入取均值，batch1、每对两张256×256、1MAC=2FLOPs。计数范围为原生forward可注册卷积/GEMM/注意力主要算术；QR/SVD、归一化、插值、索引、搬运与NumPy/OpenCV几何等约定范围外计算不计。实际原生推理无不透明自定义CUDA核，不是把全部系统指令当作精确FLOPs。

工具包自带24对属于官方val，本轮没有读取它们。测试前按冻结module_val176的等距位置np.linspace(0,175,24,dtype=int)登记四组共用24对，仅复制已有矩阵/路径/影像SHA，未重划分、重抽变换或覆盖冻结文件。清单见[fixed24_module_val.json](fixed24_module_val.json)。

首次独占资源入口在构造模型和读图前发现GPU6已有其他进程，检查拒绝启动；没有消费测试。随后用户明确“先不测FPS”。修订后的执行版本完全不调用benchmark_speed，仅在同一GPU6上统计数学算术量和参数；共享GPU不用于报告任何FPS/延迟或用测试耗时反推吞吐。原拒绝日志保留。工具包CPU toy核验中先前的计时只为合成核验，不是本模型结果。

执行环境：zzvr / RTX5090 GPU6 UUID GPU-c32175d3-7e65-83aa-a3f6-fb85fe6a6c17；Torch2.11.0+cu128、OpenCV5.0.0、NumPy2.2.6；原FP32、noAMP/noTF32、cuDNN deterministic设置，CPU线程4、OpenCV线程1。

## 一次性消费与核验

- 在任何测试影像读取前，逐组在父运行根目录module_test_consumption_e4/B?.json以独占创建登记消费；更换本次输出目录也不能绕过。原历史selection.json未改；新登记明确本轮测试已使用。
- 四组预测台账均为冻结顺序316条，每条完整部署前向次数1。资源阶段每组只读module_val24的48个影像文件，测试阶段每组只读module_test316的632个文件。没有读取module_train、unused train、官方val/test或其他数据影像。
- 每组所选checkpoint文件SHA与模型state摘要逐一核对；实际模型参数/缓冲在参数与FLOPs计数及测试前后完全一致，全部eval、grad=None，无优化器/训练/反向。
- 9项合成接入/门禁回归、原工具包合成/CPU资源toy核验通过；4组CPU合成完整前向计数仅作计数器连通性，不作正式FLOPs。
- 独立交付复算只读取保存端点、公共过滤索引、RANSAC输出索引和估计矩阵，复核正确点去重、分母、宏平均、严格阈值与探针RMSE，以及24对FLOPs均值。没有再次模型前向、求解或真实评价。见[independent_audit.json](independent_audit.json)。
- 归档SHA及56个结果文件逐一核验通过。所有四组测试完成后才汇总/查看主表，期间未根据结果改代码或方法。

## 版本与交付索引

起始提交：7871df863c5b85cdeb5cb366adbc08cb0f81d577。初始独占尝试提交a1ee3eef023935cbc87356e653a74064051fd062在测试之前被拦下；用户关闭FPS后，正式成功执行提交为**da78de586b6adaabe3f637f4823c18cfb9711e06**。模型/原生推理实现与原第4轮未改。最终交付提交在delivery_receipt.json外部登记，避免提交自引用。

独立核心registration_metrics.py SHA256：f8d39e34579a7b39f8cd9946813a4e81e9a18ecaa1e126255556ee2edf5c7b7d。提供工具包原代码未修改。

- [protocol_binding.json](protocol_binding.json)：协议、数据、四组checkpoint及FPS关闭授权绑定；[execution_manifest.json](execution_manifest.json)：实际执行文件摘要。
- [checkpoint_index.json](checkpoint_index.json)：所选第4轮文件/模型摘要及源路径；[module_test_plan.json](module_test_plan.json)：冻结316对矩阵的原序派生视图。
- remote_results/results/B?/test/：accuracy.json、逐对per_pair.jsonl、一次性消费及完成记录、prediction_ledger.jsonl、无损correspondences.npz、test_state_audit.json。
- remote_results/results/B?/resources/：resources.json中的24个真实输入FLOPs明细、参数量及resource_state_audit.json；Speed=None。
- remote_results/gate_registry/：稳定消费登记副本；remote_results/*console.log：原始日志。完整原始文件打包为results_snapshot.tar.gz，摘要见snapshot_receipt.json、results_manifest.json及download_verification.json。

**本轮已完成并停止。316对module_test已消费；没有追加训练、修改阈值、重新选模、重复测试或补测FPS。**
