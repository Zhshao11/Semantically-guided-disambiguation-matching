# K4/H1 完整集八项指标重新计算

完成日期：2026-12-05。使用用户提供的八项指标独立工具包原代码，未修改算法、checkpoint或推理阈值。

| 方法 | SR (%) | NCM | Recall (%) | Precision (%) | RMSE (pixel) | Params (M) | GFLOPs | Speed (FPS) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K4/H1，完整训练集模型，已选epoch27 | 91.92 | 31.83 | 76.40 | 62.69 | 2.718 | 23.233166 | 23.377577 | 24.02 |

完整精度见 `metrics.json` / `metrics.csv`。前五项覆盖官方test完整1696对；后三项对应同一个已选模型，其中FLOPs和速度使用随包固定24对官方val输入。没有将训练、验证和测试混合为一个精度分母。“完整集”在此指完整数据规模训练所得模型的完整测试集评价。

## 计算口径

- SR：独立16×16共同有效探针的逐对RMSE严格<5 px。成功1559/1696；有效估计1696/1696，几何失败0。
- RMSE：全部有限有效逐对RMSE的算术均值，包括≥5 px的预测。中位数2.345210 px，P90 4.712021 px。
- I：原生选择、精细定位和公共有效性过滤后，公共RANSAC前的实际匹配。使用既有缓存的 `final_source/final_target/final_scores`，没有使用raw K4的 `initial_*`。这些字段的“final”是原生阶段命名，不表示公共RANSAC内点。
- O：接受的公共full-affine RANSAC返回mask选中的I原始行。未用估计矩阵重新制造对应或重判内点。
- 正确匹配：端点误差严格<3 px后，按目标二维坐标精确去重。B=C(I)，NCM=C(O)，NOM=|O|（NOM保留重复及错误行）。Recall=NCM/B，Precision=NCM/NOM；分母0时记0。对全部1696对宏平均。
- I总行数127792；B总计68242；O原始行总计81641；NCM总计53987。5对B=0，Recall记0，未删除；空O为0对。补充微平均Recall=79.111105%、Precision=66.127313%，不替代主表宏平均。
- Params包含实际部署全部参数，包括冻结但实际参与推理的原公开DINO教师：23233166个参数。没有用可训练参数数代替总量。
- GFLOPs：工具包FlopCounter，1 MAC=2 FLOPs，batch=1、两张256×256。对固定24对真实输入完整原生forward主要算术量取均值；最小23.377576764，最大23.377577640。不计逐元素、归一化、插值、索引、搬运、QR/SVD及OpenCV几何等约定范围外运算；未发现需补计的不透明自定义核。这不是完整系统全部指令计数。
- Speed：CPU内存uint8输入→每次预处理/H2D→完整原生推理/D2H→公共有效性过滤→公共full-affine RANSAC；不含磁盘读图、仿射数据生成、GT评价、FLOPs计数。24对×3轮×5次=360次正式测量，每对每轮预热3次；360/14.98621543601621秒=24.022075589198852影像对/秒。计时包含串行循环记录的少量开销，未用中位延迟倒数替代。

## 模型、硬件与不变性

对象是历史完整8044训练记录的K4/H1部署模型，原选模结果epoch27，含其原公开冻结DINO，**不是近期无教师B0/B1/B2/B3模型**。本轮不重新训练、不重新选模，不更改小数据集实验。

- checkpoint SHA256：`6fb35a325fd00a85c2cc93a454013f5ff3d9fc1e52f310de5d8e364edac8096e`。
- zzvr物理GPU6：NVIDIA GeForce RTX 5090，UUID `GPU-c32175d3-7e65-83aa-a3f6-fb85fe6a6c17`。进程内cuda:0。驱动580.178.04，PyTorch2.11.0+cu128、CUDA12.8、OpenCV5.0.0、NumPy2.2.6。
- FP32，无AMP、TF32，内部仿射保留历史float64；cuDNN benchmark关闭，保持历史确定性设置；CPU线程4，OpenCV线程1。GPU竞争检查通过，CPU不声明独占。
- 正式延迟中位数41.407387 ms、均值41.621462 ms、P90 42.056021 ms；峰值allocated 169.998535 MiB、reserved 240 MiB（附加信息，不等于nvidia-smi全进程显存）。速度先测，FLOPs后测。
- 独立进程未构造优化器，无梯度、全部eval；测量前后参数与缓冲摘要均为 `97c9a8aa01cdcb6908cb952104658b07e84f3681e001511e2879559359091d8c`。
- 真实资源输入仅固定24对val的48个文件，逐文件SHA核对；参考矩阵只用于计时外构造冻结任务和有效域，不交给推理模型。没有读取test影像或重新前向test；前五项只重算已有缓存。

## 核验及与旧报表关系

1. 工具包目录SHA256SUMS全部核对，核心代码与用户zip一致；本轮执行用户提供的合成核验及CPU资源toy核验通过。用户此前的10176对核验是其随包证据，本轮没有宣称重新执行该批核验。
2. 1696对ID、顺序、参考矩阵与冻结plan一致；缓存无损打包；进入新I的行未再次丢弃或重排。
3. 独立算术复核逐对B/NCM/NOM、目标去重、宏平均、0分母、Recall/Precision范围、360次速度次序与公式、24对FLOPs均值、总参数及模型不变性，全部通过。
4. 与历史逐对记录对照，1696个公共估计矩阵逐元素完全相同；RMSE最大差1.7763568394002505e-15 px，为独立实现的浮点归约舍入差。SR及汇总RMSE复现。
5. 新工具包的I/O、NCM和Recall定义与旧补测不同，不能直接把旧匹配点报表与本表混用。旧两次合成输入FLOPs及其他FPS汇总方式均不作为本表资源值。旧文件保留，不覆盖。

## 版本及文件索引

- 起始完整提交：`70bc7322ce44812a25b8136b18b2e0c7b94470d2`，起始工作区干净。
- 实际执行adapter/工具包提交：`617ea1e4117476ab7edad8b0d4091bd304e92df1`。最终报告与独立复核提交见输出目录 `delivery_receipt.json`；不以最终报告提交冒充实际执行提交。
- 方法adapter：仓库 `scripts/k4h1_independent_metrics_adapter.py`；独立算术复核：`scripts/audit_k4h1_independent_metrics.py`。
- 用户原工具包：仓库本交付目录 `provided_toolkit/`，核心SHA `f8d39e34579a7b39f8cd9946813a4e81e9a18ecaa1e126255556ee2edf5c7b7d`。
- 冻结plan SHA：`6a982d8af5b6c186b2224a6c521faf87d50c19864a8606947f32e8f2173d4caf`。
- 无损缓存SHA：`4c84d63ce3c447fc0ffd3d976005c8543b8a64d94380a4b658744654ab475d34`。
- fixed24 SHA：`2cd206875c86d89a1f63e266dce54a44107a92cd9a66befac9adafe746502ec8`。
- `input_binding.json`、`measurement_config.json`、`execution_mapping.json`：输入/配置/实际执行版本；`results/execution_manifest.json`：实际执行包文件摘要；`download_verification.json`：远端7个结果文件下载后逐一核对。
- `results/accuracy/accuracy.json`、`results/accuracy/per_pair.jsonl`：汇总及全部逐对结果、索引、矩阵；`results/resources/resources.json`：360次速度与24对FLOPs原始记录；`results/resource_state_audit.json`：状态/文件访问审计；`results/*console.log`：原始日志。
- `independent_audit.json`、`independent_audit.log`：独立复核。大文件plan、缓存、既有记录及原始压缩包保存在本地输出目录：`/Users/shihao/Documents/ChatGPT/研究内容一（重构）/outputs/k4h1_independent_metrics_20261205`。
- zzvr执行目录：`/mnt/sda/zhushihao/k4h1_independent_metrics_20261205`；本地仓库交付目录：`artifacts/k4h1_independent_metrics_20261205/`。

本轮已完成并停止；没有追加训练、选模、test影像推理或B0–B3测试。
