# 八项指标补齐：历史K4/H1与后续报告接口

**已完成两份历史固定checkpoint的指标补充，八列结果如下。没有训练、优化器或参数更新。后续主要报告这八列；原SR3、主SR父组CI、失败数、有效数和RMSE中位/P90继续保存。**

| 历史K4/H1 | SR (%) | NCM@3 | Recall@3 (%) | Precision@3 (%) | RMSE均值 (pixel) | Params (M) | FLOPs† (G) | Speed中位 (ms/对) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 完整集 | 91.92 | 40.24 | 169.09 | 51.42 | 2.718 | 23.233 | 23.378 | 46.39 |
| 模块集 | 41.14 | 5.89 | 41.17 | 27.32 | 6.586 | 23.233 | 23.378 | 43.45 |

SR为独立16×16共同有效探针上的逐对配准RMSE严格<5px，完整预定分母分别1696和316。NCM/Precision主用对应误差严格<3px，另附5px；NCM与Precision表值均为逐对macro平均。RMSE为所有有限有效逐对RMSE的均值，非成功样本均值，也非全部探针混池的RMSE；完整集1696/1696有效，模块307/316有效。

| 实验 | NCM@5 | Precision@5 (%) | Recall有定义对数/N | Recall>100%的对数 | E2E P90 (ms) | 实测计时段对/秒 |
|---|---:|---:|---|---:|---:|---:|
| 完整集 | 62.47 | 80.85 | 1694/1696 | 1511 | 48.16 | 21.18 |
| 模块集 | 9.65 | 45.63 | 315/316 | 20 | 56.95 | 21.37 |

## 用户指定的NIM与Recall

NIMᵢ=初始匹配中GT误差严格<3px的目标坐标，精确行去重后的数量。K4/H1初始阶段明确登记为进入选择器前的原始有效K4候选池；先判断正确，再按目标xy精确去重，不做像素取整或半径合并。最终NCM是在实际原生筛选与公共过滤后、RANSAC前的对应中计算，GT不进入推理或筛选。

Recallᵢ=NCM@3ᵢ/NIMᵢ。**这个公式不是范围保证在[0,100%]的通用召回率。** 最终局部细化会增加原始K4中不存在的3px正确对应，而分母只统计初始正确目标去重数；分子与分母不是固定集合的包含关系。故完整集169.09%是按指定公式如实计算，没有截断或换公式。若以后需要通常意义的召回率，应另行定义固定真实可恢复对应全集，不能静默改当前行。

NIM=0时比例数学上无定义，逐对Recall记null，另报defined/N；不填0或无穷，也不改变SR分母。完整集两个此类样本为test/29（NCM3=46）、test/488（NCM3=31）；模块为train/5104（NCM3=1）。上述Recall主表对有定义的逐对比例取macro平均。微平均ΣNCM/ΣNIM另存summary.json：完整164.21%，模块42.78%，不要与主表169.09%/41.17%混用。

## Params、FLOPs和Speed口径

Params总数23,233,166，含公开冻结DINO的22,056,576及项目参数1,176,590；共享张量只计一次，排除buffer/优化器。两份训练架构相同。补测时所有参数临时requires_grad=False且eval；parameter_inventory.json还保存原训练可训练子计数，不能因补测冻结而宣称原训练可训练参数为0。

† FLOPs以2 FLOPs/MAC，batch1、两幅256×256灰度输入，实际教师预处理为3×252×252。对两组固定合成随机影像运行完整predict_tensors（加载对应固定checkpoint），使用PyTorch FlopCounterMode统计支持的卷积、矩阵乘法和注意力内核，包含实际执行的教师、两份A/R构池、语义适配、K4/H1和定位器；各run原数值/算子计数/调用清单见FLOPs.json。**23.378 GFLOPs是明确范围的受支持算子计数，不是无遗漏系统总运算量**：归一化、逐元素、softmax、grid_sample、插值、QR/SVD及CPU选择/公共RANSAC未纳入。输入依赖支路和数值规模亦可能影响细小计数；不能据相同GFLOPs宣称各研究组等成本。

Speed为本次新增端到端墙钟测量中位数，GPU6 UUID GPU-c32175d3-7e65-83aa-a3f6-fb85fe6a6c17，batch1、FP32、无AMP/TF32，独占GPU但CPU非独占。起点CPU内存uint8双影像/有效支持，终点公共几何映射；含预处理/传输/网络/原生筛选/公共估计，不含解码、加载、合成变换生成、GT评价。测速中无FLOPs hooks/profiler。完整轮用固定24对官方val、3轮、每对预热3次/重复5次（360测量）；模块轮只用固定8对module_val、1轮、预热1次/重复3次（24测量），是单列低成本资源代理。两行输入预算不同，不宣称严格速度优劣。

实测“对/秒”=已完成计时次数/全部E2E计时时长，非中位延迟倒数；它是重复batch1延迟试验的平均完成速率，不是流水线或大batch吞吐。网络前向另存，含原生CPU标量同步和float64拟合，CUDA事件数值不等同纯GPU算子总和。历史旧完整测速43.05ms没有覆盖；本次新值46.39ms单独登记，不改旧行。

## 执行、复算与冻结审计

执行代码提交：`c39c4011d7db0cc102a313fb423f8b85ebcb8c49`。以新supplement注册包追加一次固定checkpoint对应导出：完整1696对、模块316对。所有预测/原生决策在读取参考矩阵计算指标前完成；GT只在离线正确性与误差计算中使用。原始测试freeze、日志、矩阵、数据清单和checkpoint未覆盖。该新增测试观察是用户本轮补齐指标请求下单独登记的历史补测，不是首次盲测，不用于改方法、选checkpoint或调阈值。

四个独立进程按full resources→module resources→full correspondences→module correspondences执行。每组模型参数、缓冲前后digest相同、全部eval、梯度均None、优化器构造被禁止、实际更新0。完整对应阶段仅读取既定test3392幅、模块仅读取其module_test632幅（均来自官方train）；测速只读各自val白名单48/16幅；无越权访问。

与原测试逐对比较：**2012对的最终矩阵和RMSE逐元素数值一致，最大差0，SR5变化0对，对应数量一致。** 每对保存原K4 source/target/valid、最终实际source/target/score与参考矩阵NPZ；先后顺序及原始pair_id保存，可脱离影像/模型复算。scripts/report_eight_metrics.py已独立复算所有NCM/Precision/Recall与注册误差汇总，均一致。下载的2044个产物文件逐文件SHA256全部匹配。原始日志与数据见remote_measurements.tar.gz，逐对可读结果见输出目录attempt3/runs。

合成与回归45项通过（synthetic_test_log.txt/JUnit），覆盖3/5px严格边界、正确后目标去重、源/目标去重差异、空输出、NIM0、>100%不截断、macro/micro与完整分母、公共GT-free过滤、总参数含冻结与共享去重、实际端点字段的trace接线（合成）及保存数组独立复算/篡改拒绝；原scratch和v3协议回归一起通过。早期两次环境/打包失败发生在影像与前向前，未消耗测试观察，原日志保留。

## 后续实验接线与许可

新增sdgm.eight_metric_reporting提供matching_record、matching_from_checkpoint、summarize_matching、registration_columns、parameter_inventory。已有B0/B1/B2/B3可将本轮identity trace、原raw K4及已完成的公共过滤结果接入；不新增模型前向或改变方法。scripts/report_eight_metrics.py支持--tracks指定实验ID，保存数组可独立复算并产出main_table.csv。主报告约定已写入AGENTS.md、README及docs/eight_metric_supplement_20261205.md；后续实验注册时引用该新增契约及SHA，旧冻结协议不覆盖。

本轮没有修改核心算法、loss、8/12训练标签、v3冻结子集/矩阵、选模或预算，没有重训或重建基座。B0/B1/B2/B3严格初始化与真实训练阻断继续保留；本历史补测授权不扩展到新严格模块实验。全部既有配置及v3冻结文件保持原字节，integrity_audit.json记录保护范围。交付后停止。

[完整数值CSV](main_table.csv) · [完整汇总JSON](summary.json)
