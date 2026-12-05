# OSdataset 配准八项指标：计算协议与独立 Python 实现

版本：2026-12-05，适用于当前冻结的 OSdataset 仿射配准实验。文档与同目录 Python 文件共同构成可迁移工具包，代码不依赖任何具体匹配网络或原实验项目。

| SR (%) | NCM | Recall (%) | Precision (%) | RMSE (pixel) | Params (M) | GFLOPs | Speed (FPS) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 独立探针误差 <5 px 的影像对比例 | 每对最终正确匹配数的均值 | 初始正确候选被保留的比例，宏平均 | 最终输出中正确匹配的比例，宏平均 | 有效估计的逐对探针 RMSE 均值 | 全部推理参数 /10⁶ | 每对完整原生 forward 的约定算术量 /10⁹ | 计时循环实际处理影像对数 /总秒数 |

**两个阈值不可混淆：匹配点正确使用严格 `<3 px`，SR 成功使用独立探针 RMSE 严格 `<5 px`。** 等于阈值均不通过。Recall 使用当前确认的 FHReg 式“初始正确候选保留率”，已替代此前“全部有效源像素作为分母”的像素级 Recall。

## 1. 评测对象、参考几何与坐标

- 当前划分：训练 8044 对、验证 952 对、测试 1696 对，两张输入图均为 256×256。
- 使用现有冻结划分与变换计划，不重新划分、不去重、不重新抽取随机扰动。相同样本与相同参考变换用于所有方法。
- `H_ref` 是当前实验冻结的参考仿射映射，方向为光学源图 → 变换后的 SAR 目标图。它来自名义上已对齐的 OS 图像对及固定合成仿射变换，**不宣称是官方逐点人工标注真值**，不能消除原始图像对本身的残余误差。
- 所有输出点必须还原到原始 256×256 图像坐标，顺序 `(x,y)`，整数像素中心为 0…255，保留亚像素浮点坐标。归一化坐标、缩放后坐标、`(row,col)` 需要先转换。
- 点从源图映射到目标图：`target = source @ H_ref[:2,:2].T + H_ref[:2,2]`。接受 2×3 或仿射形式的 3×3 矩阵；本实现不适用于透视单应、稠密形变或相机极线模型。
- 参考矩阵仅供构造固定数据有效区域与事后评价；不得输入匹配网络、公共 RANSAC 或用于选取更有利的输出匹配。

冻结测试计划文件 SHA-256：

```text
6a982d8af5b6c186b2224a6c521faf87d50c19864a8606947f32e8f2173d4caf
```

该哈希识别现有 `plan.json`，迁移实验应继续使用同一份文件。

## 2. 初始匹配 I 与最终匹配 O

第 i 对影像的初始匹配为：

\[
I_i=\{(x_j,y_j,s_j)\}_{j=1}^{n_i}.
\]

网络正常执行其完整原生匹配流程，包括原生置信度选择和精匹配，接着执行公共有效性筛选：

1. 源点、目标点和置信度均有限；置信度 ≥0。没有置信度的方法可传 `None`，统一视为 1。
2. 两端坐标都处于闭区间 `[0,255]×[0,255]`。
3. 在各自有效掩膜上的双线性采样值严格 `>0.999`。
4. 此阶段不去重，不四舍五入，不按源整数像素合并。

通过以上筛选、进入公共 RANSAC 的匹配集合才是本文的 `I_i`。保留原生阈值，意味着各方法不必使用同一个网络内部置信度值；需要记录这些设置。

当前实验的源掩膜全有效；目标掩膜通过 `cv2.warpAffine` 对全 1 浮点图执行冻结参考变换、双线性采样、边界补 0，再以 `>0.999` 二值化得到。`reference_support()` 实现这一规则。其他数据若存在真实 NoData 或遮挡，须传入真实掩膜，不能直接套用全有效假设。

公共几何后端固定：

```python
cv2.setRNGSeed(20261125)  # 每对重置
A, returned_mask = cv2.estimateAffine2D(
    source.astype(np.float32), target.astype(np.float32),
    method=cv2.RANSAC,
    ransacReprojThreshold=3.0,
    maxIters=5000, confidence=0.999, refineIters=10,
)
```

至少 6 个后端返回内点才接受估计。源点退化、点数不足、矩阵非法或奇异、后端失败、返回内点少于 6 时，视为几何估计失败，`O_i=∅`、预测矩阵为 `None`。

`O_i` 只包含**被接受的 RANSAC 返回掩码选中的原始匹配**。不根据优化后的矩阵重新产生内点掩码，不把目标点替换为拟合投影，也不丢弃失配影像对。

这里使用 **FHReg 式统计定义 + 当前公共仿射 RANSAC**，不是 FHReg 原生 FSC 过滤算法的复现。OpenCV 版本也应记录；重新评估已有缓存时，使用已验证环境能避免跨版本后端差异。

## 3. NCM、Recall、Precision

### 3.1 正确匹配计数函数

设正确性阈值为 3 px，定义集合 S 的正确匹配计数：

\[
C_i(S)=\left|\operatorname{unique}_{y}\{(x,y)\in S:
\|H_{ref,i}(x)-y\|_2<3\}\right|.
\]

操作顺序是**先按 GT 误差筛选正确点，再对目标坐标精确去重**：

```python
projected = source @ H_ref[:2, :2].T + H_ref[:2, 2]
correct = np.linalg.norm(projected - target, axis=1) < 3.0
count = len(np.unique(target[correct], axis=0))
```

`[10,10]` 与 `[10,10]` 合并；`[10,10]` 与 `[10.00001,10]` 不合并。不按源坐标去重，不聚类，不设置浮点容差，也不把 RANSAC 内点自动当作正确点。

### 3.2 逐对定义

\[
B_i=C_i(I_i),\quad NOM_i=|O_i|,\quad NCM_i=C_i(O_i).
\]

`NOM_i` 是最终输出的原始行数，**包含重复匹配与错误匹配**。仅正确点计数使用上述目标坐标去重规则。

\[
Recall_i=\begin{cases}NCM_i/B_i,&B_i>0\\0,&B_i=0\end{cases},
\quad
Precision_i=\begin{cases}NCM_i/NOM_i,&NOM_i>0\\0,&NOM_i=0\end{cases}.
\]

因此始终应满足 `0≤NCM_i≤B_i` 且 `NCM_i≤NOM_i`。统计时不能只留下有正确点或后端成功的影像对。

### 3.3 主表汇总

以全部计划测试对 `M=1696` 为分母：

\[
NCM=\frac1M\sum_i NCM_i,
\quad Recall(\%)=\frac{100}{M}\sum_i Recall_i,
\quad Precision(\%)=\frac{100}{M}\sum_i Precision_i.
\]

NCM 单位是“个/对”，不乘 100。Recall、Precision 是逐对宏平均后换成百分比。每对权重相同。

可补充微平均 `100×ΣNCM/ΣB`、`100×ΣNCM/ΣNOM`，代码会保存，但不能替代主表宏平均，也不能把论文微平均与代码宏平均混用。

### 3.4 例子及解释范围

| 影像对 | 初始正确且目标去重 B | 最终总数 NOM | 最终正确且目标去重 NCM | Recall | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 10 | 20 | 8 | 80% | 40% |
| B | 2 | 4 | 1 | 50% | 25% |

主表 NCM=4.5，Recall=65%，Precision=32.5%。微平均 Recall=75%，Precision=37.5%。

**这里的 Recall 仅反映过滤器对已有正确候选的保留程度。** 初始阶段只找到极少量正确点，也可能获得很高 Recall；它不表示恢复了图中全部真实对应点。评估网络配准能力时应结合 SR、RMSE、NCM，不宜仅按 Recall 排名。

## 4. 独立探针 RMSE 与 SR

### 4.1 固定探针

在源图上划分 16×16 个等面积网格单元，取单元中心作为探针；256×256 图中的各轴坐标为：

\[
7.5,23.5,39.5,\ldots,247.5.
\]

用参考变换计算目标探针。只保留源掩膜有效、目标参考投影在图内且目标掩膜有效的探针。这个选择**仅由参考几何和数据掩膜决定，与模型预测或匹配点无关**。不同方法对同一图像对使用完全相同的探针。没有任何有效参考探针属于数据/配置错误，程序报错，不能默默跳过该对。

### 4.2 逐对 RMSE

对于得到有效估计矩阵的影像对：

\[
E_i=\sqrt{\frac{1}{K_i}\sum_{k=1}^{K_i}
\|H_{est,i}(p_{ik})-H_{ref,i}(p_{ik})\|_2^2}.
\]

单位为目标图像像素。它是每个二维误差向量的欧氏距离平方均值再开根号，不是把 x、y 两个轴各自作为独立样本平均。所有探针都参与，不按误差剔除坏点。

几何失败时 `rmse_px=None`，不写成 0。`solved=True` 仅表示有效几何估计，不代表 SR 成功。

### 4.3 SR 主指标

\[
SR(\%)=\frac{100}{M}\sum_{i=1}^{M}\mathbf1[
\text{有效估计且 }E_i<5\text{ px}].
\]

RMSE 恰好 5 px 视为失败。无匹配、RANSAC 失败都计入分母，成功指示为 0。SR 不使用 `NCM≥3`、RANSAC 内点比例或匹配点误差阈值代替。

### 4.4 主表 RMSE 的跨影像汇总

令 V 为具有有限有效估计误差的影像对集合：

\[
RMSE_{table}=\frac1{|V|}\sum_{i\in V}E_i.
\]

这是**有效估计的逐对 RMSE 算术均值**，包括 RMSE ≥5 px 的估计；不是仅成功样本的均值、不是中位数、不是把所有影像探针直接混合的总体 RMSE。全失败时输出 `None`，表中显示 `—`。

同时保存有效/失败估计数、RMSE 中位数和 P90。主表均值不包含无有效矩阵的样本，须与 SR 一起解释，避免高失败率方法仅在少数容易样本上得到较低 RMSE。

## 5. Params (M)

\[
Params(M)=\frac{\sum_{\theta\in\Theta_{inference}}numel(\theta)}{10^6}.
\]

```python
params_M = sum(p.numel() for p in model.parameters()) / 1e6
```

- 统计实际推理模型全部参数，包括被冻结但仍参与推理的参数；不是只统计 `requires_grad=True`。
- 共享参数按 PyTorch 参数对象去重后计一次；buffer、优化器状态、梯度、仅训练使用的损失模块不计。
- `model` 应只包含完整实际推理模块；若推理链包含额外网络，必须全部纳入，不能只传 backbone。
- 记录实际部署形式及精度。融合与未融合形式分别统计；不能用未融合的参数配融合的速度，或用不同 checkpoint 的指标拼成一行。
- 传统无学习参数方法可报 0，不能将其理解为不需要内存。

## 6. GFLOPs

### 6.1 当前统一计算边界

一份输入是 **一对两张 256×256 图像，batch=1**。不是单张图像，不含反向传播。计数范围为实际完整原生推理 forward 中可注册的卷积、矩阵乘、注意力主要算术，以及显式补计的真正不透明自定义算子。

采用：

\[
1\ MAC=2\ FLOPs,\qquad GFLOPs_i=FLOPs_i/10^9.
\]

例如普通卷积主要算术量：

\[
FLOPs_{conv}=2B H_{out}W_{out}C_{out}(C_{in}/groups)K_hK_w.
\]

本口径不计 bias 加法等逐元素运算、归一化、插值、索引筛选、CPU/GPU 搬运、OpenCV RANSAC。它是统一约定的主要算术量，**不是完整系统每条指令的精确 FLOPs**；GFLOPs 小也不必然更快。

### 6.2 输入与汇总

各方法使用同一份固定的 **24 对真实验证样本**及其现有冻结变换，事先全部载入 CPU 内存。不得使用测试结果选择这 24 对，也不能为每种方法重新随机抽样。

随包提供 `fixed24_samples.json`，包含与既有实验相同顺序的 24 个 `pair_id`、原图相对路径、原图哈希和冻结仿射矩阵。先按该清单在计时外构造真实输入图及有效掩膜，再封装为不含 GT 的 `InferencePair`。原图路径相对于自己的数据根目录，矩阵仅用于构造既有测试任务，不交给模型。正式资源入口默认校验这份清单的 ID 与顺序；演示适配器显式标记 `demo_only`，仅用于接入检查。

动态精匹配的计算量可能随输入/阈值变化，逐对执行完整 forward 后取均值：

\[
GFLOPs=\frac1{24}\sum_{i=1}^{24}GFLOPs_i.
\]

同时保存中位数、最小值、最大值、逐对记录和算子分解。空匹配属于实际运行路径，应保留。

### 6.3 Python 实现及自定义核补计

实现使用 `torch.utils.flop_counter.FlopCounterMode`，只统计 forward。代码采用全局计数跟踪器，避免 inference mode 下模块参数输入与反向钩子的兼容问题；不改变全局算术总数。

若网络有计数器不可见的自定义 CUDA 算子，不能直接将不完整计数标成完整 GFLOPs。通过 `opaque_specs` 显式注册，示例：

```python
# 假设 opaque_module.score_forward(q[B,N,D], k, idx[B,N,K])
# 每个查询仅与 K 个候选做 D 维点积，且此核内部未出现可见 torch matmul。
def score_flops(q, k, idx):
    B, N, D = q.shape
    K = idx.shape[-1]
    return 2 * B * N * K * D

opaque_specs = [(opaque_module, 'score_forward', score_flops)]
```

函数签名必须与真实扩展一致，公式必须来自真实执行张量形状。若该算子的内部 torch GEMM 已被自动计数，不应再手工补一次；同一个核不能重复注册。无法确认覆盖时应报 `N/A` 或注明部分计数，不能报为 0。`opaque_ops_present=True` 且没有公式时本工具直接报错，但工具不能自动判断某个未知算子是否遗漏，仍须审计原生 forward。

## 7. Speed (FPS)

### 7.1 主表速度边界

CPU 内存中的 uint8 图像对 → 原生预处理/归一化 → H2D → 完整模型匹配推理 → D2H → 公共有效性过滤 → 公共仿射 RANSAC → 矩阵或失败状态。

计时包含这条推理链的 CPU 与 GPU 工作，不包含文件加载、磁盘输出、合成扰动生成、GT 误差评价和 FLOPs profiler。输入图像预先载入，归一化及 H2D 不能提前缓存到计时之外。

原生 forward 必须走真实部署路径，关闭训练和梯度，不执行训练损失。批量大小固定 1，每次处理一对；不跨图像对并行。

### 7.2 测量与公式

固定 24 对验证输入，3 轮，每轮每对先预热 3 次，再正式测量 5 次。正式处理次数 `N=24×3×5=360`。预热不进入分母。

使用 `time.perf_counter()`，每次正式调用前后均同步 CUDA；同时累计各样本正式重复循环的 wall time（包括循环与记录的少量开销），不包含预热与显存统计查询。

\[
Speed(FPS)=\frac{N}{T_{timed\ serial\ loops}}.
\]

这里 FPS 单位是 **影像对/秒**。不能用 `1000/中位延迟(ms)` 替代实际吞吐；本实现另外保存逐次延迟的均值、中位数和 P90。失败样本仍执行真实失败路径并计入次数，不能只对成功样本测速。

### 7.3 公平性与硬件记录

- 使用同一物理 GPU、同一软件环境、batch=1；新建独立进程，只加载一个模型，不携带优化器或其他网络。
- 物理 GPU 编号以 `nvidia-smi` 为准，优先传 GPU UUID；设置 `CUDA_VISIBLE_DEVICES` 后进程内设备为 `cuda:0`。
- GPU 独占；脚本在测试前及每轮前后检查其他计算进程，有竞争即报错、该次结果作废。检查无法预约 GPU，操作者仍须保证整段测试没有外部作业插入；脚本不会停止他人的进程。
- CPU 线程固定 4、OpenCV 线程 1；CPU 不声明独占。脚本关闭 TF32 与 cuDNN benchmark，并将设置写入结果。
- 使用原实验已选定的实际推理精度，在适配器元数据写明 FP32/FP16/BF16/局部混合精度。若各方法精度不同，结果应明确标注；做严格同精度比较时需另设统一精度实验。不要为测速擅自改变原模型精度。
- FLOPs 单独测量，放在速度测量之后，避免 profiler 参与测速。
- `Params/GFLOPs/FPS` 与精度结果必须对应同一 checkpoint、输出阈值和完整推理链。

另保存峰值 `allocated` 和 `reserved` 显存（MiB，含常驻模型、预热后分配器状态），它们不属于这张八列主表；不等于 `nvidia-smi` 全进程显存。

## 8. 文件与依赖

| 文件 | 用途 |
| --- | --- |
| `registration_metrics.py` | 八项指标核心函数；准确性部分仅依赖 NumPy/OpenCV，资源函数按需导入 PyTorch |
| `evaluate_cache.py` | 从冻结 plan 和 NPZ 匹配点缓存生成前五项指标与逐对记录 |
| `measure_adapter.py` | 通过 `module:factory` 接入模型，测后三项，可合并八列结果 |
| `adapter_example.py` | 可运行的微型卷积演示，展示适配器签名；不是实际配准方法 |
| `fixed24_samples.json` | 当前实验统一的 24 对验证资源测量清单，含冻结变换和图像哈希 |
| `verify_implementation.py` | 阈值、去重、失败、宏平均、探针、算术计数与可选缓存回归核验 |
| `requirements.txt` | 基础依赖说明 |
| `verification_cpu.json` / `verification_gpu.json` | 本工具实测核验记录（如交付时存在） |

准确性部分：`numpy>=1.24`、`opencv-python>=4.8`。资源计数另需包含 `torch.utils.flop_counter` 的 PyTorch 与相匹配的 CUDA 安装；当前核验环境为 Python 3.10、NumPy 2.2.6、OpenCV 5.0.0、PyTorch 2.11.0+cu128。为严格重现当前结果，优先使用 zzvr 上已有 compared 环境，不必修改现有环境。

## 9. 接入自己的网络

### 9.1 缓存格式：用于前五项

逐对保存原生预测经过原生阈值后的匹配，可已通过公共有效性筛选，但**必须保留公共 RANSAC 之前的 I**。只保存最终内点 O 无法恢复 Recall 的分母 B。

一个压缩 NPZ 包含：

```python
np.savez_compressed(
    'correspondences.npz',
    pair_ids=np.asarray(ids, dtype=str),    # [M]，与冻结计划完全同序
    offsets=np.asarray(offsets, np.int64), # [M+1]，首0，末T，单调不减
    source=np.asarray(all_source),         # [T,2]，原始连续光学(x,y)
    target=np.asarray(all_target),         # [T,2]，原始连续SAR(x,y)
    confidence=np.asarray(all_scores),     # [T]；可省略，缺省全1
)
```

第 i 对切片为 `offsets[i]:offsets[i+1]`。空匹配对也必须在 `pair_ids` 中保留，对应两个 offset 相同。不允许少报失败样本，不要用全零坐标占位。NPZ 数组须无损保存，不先四舍五入、源点合并或目标点去重。

`plan.json` 使用当前冻结格式：

```json
{"test": [{"pair_id": "example", "A_forward": [[1,0,0],[0,1,0]]}]}
```

测试顺序必须完整匹配。默认掩膜按当前 OS 仿射规则重建；若有额外有效掩膜，传 `--masks masks.npz`，包含相同 `pair_ids` 及两个 `[M,256,256]` 数组 `mask0`、`mask1`。

运行（先进入本工具目录）：

```bash
PY=/home/zzvr/miniconda3/envs/compared/bin/python
$PY evaluate_cache.py \
  --cache /absolute/path/correspondences.npz \
  --plan /mnt/sda/zhushihao/registration_benchmark_os8044_v1/data/os8044_v1/plan.json \
  --output /absolute/path/my_evaluation
```

默认要求 1696 对；演示或验证其他划分才显式设置 `--expected-pairs` 与 `--split`。得到 `accuracy.json` 和 `per_pair.jsonl`，后者保留 B/NOM/NCM、比例、RMSE、状态、预测矩阵及索引映射。已缓存 RANSAC 前匹配可直接重算，不需要重训模型。

### 9.2 单对调用示例

```python
from registration_metrics import evaluate_pair, reference_support, summarize_accuracy

rows = []
for sample in frozen_test_plan:
    # 自己的模型不得接收参考矩阵；输出原生初始匹配。
    source, target, confidence = predict(sample['pair_id'])
    mask0, mask1 = reference_support(sample['A_forward'])
    row = evaluate_pair(sample['pair_id'], source, target, confidence,
                        sample['A_forward'], mask0=mask0, mask1=mask1)
    rows.append(row)
summary = summarize_accuracy(rows, [s['pair_id'] for s in frozen_test_plan])
```

`predict()` 是需替换的自有模型入口；上例的 `frozen_test_plan` 是 `plan['test']`。所有计划行都应生成记录；若模型未输出匹配，使用两个 `(0,2)` 数组和空置信度。程序异常、缺权重、未完成推理应先修复或完整记录，不得删除该对再汇总。

### 9.3 资源适配器签名

新建 `my_adapter.py`，实现 `build(config, device)`。模块必须可被 Python 导入，例如放在本工具目录；模型仓库的依赖通过明确的 `PYTHONPATH` 或已安装包提供。

```python
from registration_metrics import InferencePair, prepare_grayscale

def forward_fn(model, prepared):
    result = model(prepared)  # 替换为完整原生推理；关闭loss
    # 必须返回RANSAC前、原始坐标中的三个tensor/array，形状[N,2],[N,2],[N]
    return source_xy, target_xy, confidence

def build(config, device):
    model = load_selected_checkpoint(config).to(device)  # 自己实现
    samples = load_the_fixed_24_validation_pairs(config) # 自己实现，先在CPU载入
    # samples: 24个InferencePair；两张CPU uint8图，真实有效掩膜，不包含H_ref
    return {
        'model': model,
        'samples': samples,
        'prepare_inputs': prepare_grayscale,  # 根据原生归一化/RGB等替换
        'forward_fn': forward_fn,
        'opaque_ops_present': False,          # 有不透明核时改True并提供公式
        'opaque_specs': (),
        'metadata': {
            'precision': 'FP32',
            'checkpoint': '/absolute/path/selected.ckpt',
            'checkpoint_sha256': '实际文件哈希',
            'native_thresholds': '实际设置',
            'sample_manifest': '/absolute/path/frozen_24_val_pairs.json',
        },
    }
```

这段是接入模板，其中 `source_xy` 等变量需由真实输出提取，`load_*` 需按自己的仓库实现。**无须改核心指标公式，须实现真实网络入口。** 不要把伪随机输入、演示网络或训练数据的资源结果填进正式表。

若原生 forward 修改输入字典，`prepare_inputs()` 每次必须产生新字典，不要在测量间复用含历史输出的字典。若原生推理需要 autocast，应在 `forward_fn` 中按原实验设置，并记录。不要在适配器内再跑公共 RANSAC；工具会统一执行。

执行：

```bash
nvidia-smi --query-gpu=index,uuid,name --format=csv
PY=/home/zzvr/miniconda3/envs/compared/bin/python
$PY measure_adapter.py \
  --adapter my_adapter:build \
  --adapter-config /absolute/path/my_adapter_config.json \
  --gpu GPU-REPLACE_WITH_IDLE_UUID \
  --accuracy /absolute/path/my_evaluation/accuracy.json \
  --name my_method \
  --output /absolute/path/my_resources
```

`--gpu` 使用事先确认空闲的同一物理 GPU。脚本在导入 torch 前设置可见设备。省略 `--gpu` 可进行 CPU 接入检查，但 CPU FPS 不能和 RTX 5090 正式结果放在同一比较列。

输出 `resources.json` 包含完整 Params、GFLOPs 分解、360 次速度记录、延迟分位数、显存、GPU/设置和可选 `table_row`。元数据由适配器提供，核对 checkpoint 和输入清单哈希仍是实验者的责任。

### 9.4 可运行演示与核验命令

```bash
PY=/home/zzvr/miniconda3/envs/compared/bin/python
$PY verify_implementation.py --resources
$PY measure_adapter.py --adapter adapter_example:build --output /tmp/metrics_demo_cpu
```

演示共享卷积为 `Conv2d(1,2,3,padding=1,bias=False)`，两张图分别执行一次：参数 18，理论算术量 4,718,592 FLOPs/对，即 0.004718592 GFLOPs。脚本检查实际计数与公式一致，并检查手工补计恢复与实际串行 FPS 公式。

有已有六种方法缓存的 zzvr 环境还可运行：

```bash
$PY verify_implementation.py --resources --baseline-root /mnt/sda/zhushihao
```

核验范围是逐对初始匹配数、B、NOM、NCM、Recall、Precision、后端状态、有效估计状态与独立探针 RMSE；不会重新训练网络，不改原结果。

交付前已在 zzvr 上完成：六种方法共 10,176 对缓存回归核验，匹配统计逐对相同，RMSE 最大绝对差约 `3.6e-15 px`；CPU 和 RTX 5090 的参数量/FLOPs 手算对照、自定义算子补计与恢复、串行 FPS 公式检查均通过。还执行了完整 1696 对离线命令行及 GPU 端 24×3×5 次演示测速。GPU 演示数值仅验证工具可运行，不作为任何真实配准网络的资源成绩。

## 10. 交给自己项目中 Codex 的执行要求

> 沿用当前冻结 OSdataset 训练/验证/测试划分和仿射计划。接入本工具的独立指标实现，不修改阈值与汇总公式。完整保存所有 1696 测试对的 RANSAC 前原生匹配，坐标为原始 256×256 图像中的连续 `(x,y)`。公共有效性筛选后用指定仿射 RANSAC，保持返回内点为初始匹配的原样子集。匹配正确阈值严格 <3 px，先判正确后对目标坐标精确去重；NCM 为全测试对均值，Recall 为 NCM/初始正确目标唯一点数、Precision 为 NCM/最终原始匹配行数，均按逐对宏平均。SR 使用固定16×16独立参考有效探针的 RMSE 严格 <5 px，分母1696；主表 RMSE 为所有有效估计的逐对均值，并保存失败数和分位数。Params/GFLOPs/FPS 对应同一 checkpoint 和真实完整推理链，GFLOPs 每对两张图、1MAC=2FLOPs，明确算子覆盖；固定相同24对验证图、batch1，在同一独占物理GPU上测实际串行端到端 FPS，记录精度与硬件。输出逐对结果、汇总 JSON 和八列主表，不用像素级 Recall 替换此定义，不用中位延迟倒数替换 FPS。
