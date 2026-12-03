# 四分支首轮正式训练：固定5000次更新交付

已完成5000次实际优化器更新及预定零步／固定终点评价，并已停止。实际训练代码为 `975e9de449b2a24202ba8ff7da6a7d2a922acd8a`；只读核验代码为 `6838af4` 及其结果交付后继提交。结果提交不能替代实际运行版本。

**工程执行通过；新模块在本次固定开发集上相对原uniform pool的四个槽位均改善；四槽产生有限的额外覆盖。** 三项结论分别由计数／冻结审计、原方案对照主表和离线集合统计支持。5000步不代表充分收敛，结果仅代表假设生成阶段。

## 原方案与新模块的主性能对照

原方案直接调用未经修改的 `sdgm.deferred_geometry.uniform_hypothesis_pool`。保留原256次均匀三对提案、种子2026113014、支持数／4×4覆盖／残差中位数／稳定ID排序、原投影去重和最多4槽规则。主参考是原支持排序slot1；原四槽均列出。新模块四槽为固定查询身份，未重排、未加入最终选择器。

共同协议：相同图像、A/R候选张量与掩码、坐标、GT、17×17公共控制点及source-native∩GT-target-native有效域；每对投影RMSE≤3px为成功。表中误差是逐对RMSE的均值／中位数／尾部分位数，单位为原图像素。总体分母保留无效、非有限和缺控制点样本。本次所有三种状态、所有槽位均有效，且无缺控制点／非有限输出，因此总体与可用误差分布相同。

### 开发验证集（952对／238来源组，仅零步与终点访问）

| 方案 | 槽 | 硬成功 | 有效 | 均值px | 中位px | P90px | P95px |
| --- | --- | --- | --- | --- | --- | --- | --- |
| uniform_pool | 1 | 16/952 (1.68%) | 952/952 | 15.078 | 11.145 | 29.549 | 41.424 |
| uniform_pool | 2 | 2/952 (0.21%) | 952/952 | 21.171 | 16.305 | 40.477 | 53.261 |
| uniform_pool | 3 | 0/952 (0.00%) | 952/952 | 25.826 | 20.593 | 49.755 | 64.031 |
| uniform_pool | 4 | 0/952 (0.00%) | 952/952 | 29.842 | 24.132 | 55.322 | 73.508 |
| new_zero | 1 | 0/952 (0.00%) | 952/952 | 31.245 | 31.088 | 41.587 | 46.366 |
| new_zero | 2 | 0/952 (0.00%) | 952/952 | 45.890 | 45.360 | 56.814 | 60.778 |
| new_zero | 3 | 0/952 (0.00%) | 952/952 | 43.587 | 42.992 | 53.833 | 58.202 |
| new_zero | 4 | 0/952 (0.00%) | 952/952 | 42.224 | 41.649 | 53.031 | 57.382 |
| new_5000 | 1 | 337/952 (35.40%) | 952/952 | 4.225 | 3.609 | 7.177 | 8.770 |
| new_5000 | 2 | 536/952 (56.30%) | 952/952 | 3.122 | 2.832 | 5.128 | 6.084 |
| new_5000 | 3 | 500/952 (52.52%) | 952/952 | 3.209 | 2.917 | 5.283 | 6.028 |
| new_5000 | 4 | 445/952 (46.74%) | 952/952 | 3.505 | 3.096 | 5.806 | 6.826 |

开发集终点四槽总体失败数分别为[615,416,452,507]，失败率为[64.60%,43.70%,47.48%,53.26%]；所有槽位退化／无效数和非有限输出数均为0，失败来自未达到3px阈值。

### 固定训练监测集（同8对／8来源组，epoch1固定扰动）

| 方案 | 槽 | 硬成功 | 有效 | 均值px | 中位px | P90px | P95px |
| --- | --- | --- | --- | --- | --- | --- | --- |
| uniform_pool | 1 | 0/8 | 8/8 | 14.943 | 11.290 | 26.756 | 27.494 |
| uniform_pool | 2 | 0/8 | 8/8 | 16.048 | 14.569 | 26.659 | 32.730 |
| uniform_pool | 3 | 0/8 | 8/8 | 19.735 | 17.251 | 30.476 | 34.729 |
| uniform_pool | 4 | 0/8 | 8/8 | 25.187 | 22.675 | 37.894 | 41.508 |
| new_zero | 1 | 0/8 | 8/8 | 28.003 | 25.405 | 39.935 | 44.453 |
| new_zero | 2 | 0/8 | 8/8 | 42.501 | 40.048 | 52.527 | 55.584 |
| new_zero | 3 | 0/8 | 8/8 | 40.134 | 37.547 | 50.065 | 53.436 |
| new_zero | 4 | 0/8 | 8/8 | 37.762 | 35.441 | 48.283 | 51.654 |
| new_5000 | 1 | 4/8 | 8/8 | 4.062 | 2.971 | 7.358 | 7.542 |
| new_5000 | 2 | 4/8 | 8/8 | 3.283 | 2.801 | 6.197 | 6.691 |
| new_5000 | 3 | 5/8 | 8/8 | 3.359 | 2.748 | 6.216 | 6.681 |
| new_5000 | 4 | 4/8 | 8/8 | 3.605 | 2.804 | 6.701 | 6.952 |

开发集相对原支持排序slot1的逐对变化如下。完整4×4汇总及全部逐对记录保留在JSON中，未按GT改变输出槽位。

| 新槽 | 共同成功 | 原成功→新失败 | 原失败→新成功 | 共同失败 |
| --- | --- | --- | --- | --- |
| 1 | 9 | 7 | 328 | 608 |
| 2 | 11 | 5 | 525 | 411 |
| 3 | 9 | 7 | 491 | 445 |
| 4 | 9 | 7 | 436 | 500 |

开发集新槽1—4的硬成功分别为35.40%、56.30%、52.52%、46.74%，原slot1为1.68%。这支持本次预设协议下假设阶段性能改善；不等同于完整配准链路的改善，也不等同于与独立单槽训练的比较。

## 四槽互补性与连续误差改善

| 划分 | 逐槽成功 | 任一成功 | 逐槽独有成功 | 集合比新槽1多成功 | 描述性最佳固定槽 | 集合比最佳固定槽多成功 | 原池任一成功 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train_monitor | [4, 4, 5, 4] | 5/8 | [0, 0, 0, 0] | 1 | 3 | 0 | 0 |
| development | [337, 536, 500, 445] | 601/952 | [20, 62, 2, 1] | 264 | 2 | 65 | 16 |

开发集集合为601/952（63.13%），比预指定新槽1多264对（27.73个百分点），比描述性最佳固定槽2多65对（6.83个百分点）；逐槽独有成功为[20,62,2,1]。存在额外覆盖，但“任一成功”和逐对GT最小误差均为离线集合上界，不是可部署的单输出性能。最佳固定槽仅作描述，推理仍返回固定四槽。

训练监测集任一成功为5/8，比新槽1多1对，但不超过最佳固定槽3的5/8，逐槽独有成功均为0。不能将该小集合的观察替代完整开发集统计。

| 划分 | 最小硬误差相对槽1：均值改善px | 中位改善px | P90改善px | 正改善对数 | 正改善但仍全部失败对数 |
| --- | --- | --- | --- | --- | --- |
| train_monitor | 0.932 | 0.708 | 1.805 | 7 | 3 |
| development | 1.390 | 0.979 | 3.161 | 814 | 307 |

同8对训练监测样本的连续误差如下；改善值为新槽1硬RMSE减四槽最小硬RMSE。

| 训练样本ID | 槽1硬RMSE | 四槽最小硬RMSE | 改善px | 四槽成功(1/0) |
| --- | --- | --- | --- | --- |
| OSdataset/256/train/4969 | 2.303 | 1.758 | 0.545 | 1111 |
| OSdataset/256/train/7914 | 2.024 | 2.024 | 0.000 | 1011 |
| OSdataset/256/train/7653 | 2.341 | 1.505 | 0.836 | 1111 |
| OSdataset/256/train/4097 | 1.412 | 1.232 | 0.180 | 1111 |
| OSdataset/256/train/7435 | 3.601 | 2.399 | 1.202 | 0110 |
| OSdataset/256/train/3002 | 5.890 | 3.203 | 2.687 | 0000 |
| OSdataset/256/train/519 | 7.726 | 7.146 | 0.580 | 0000 |
| OSdataset/256/train/113 | 7.200 | 5.773 | 1.427 | 0000 |

## 执行、初始化与冻结审计

| 审计项 | 结果 |
| --- | --- |
| 主链循环／实际更新／自然跳过 | 5000 / 5000 / 0；7500循环安全上限未触发 |
| AMP溢出跳步／其他失败／正式恢复事件 | 0 / 0 / 0；FP32，无AMP，无累积 |
| 正式恢复回放／人工无监督探针更新 | 0 / 0；未重复100次冒烟 |
| 单元测试优化器更新 | 6次合成CPU玩具更新，单独ledger；不计入正式主链 |
| 初始化 | 种子2026120304全新初始化；所有初始模块摘要与既有审查零步相等；未加载冒烟训练状态 |
| 可训练范围 | 73个张量；四分支生成器与SAR语义适配器，清单及numel见initialization_receipt |
| 优化器／日程 | AdamW lr=.001, wd=.0001, betas(.9,.999), eps1e-8, clip=1, foreach/fused=false；恒定LambdaLR按实际更新推进 |
| 权重／损失 | ε=.1；正常赢家.925、其余各.025；几何赢家监督及恢复路径、其他权重和数学实现未改变 |
| 优化器真实计数 | post-hook=5000；73个状态step全部5000；scheduler.last_epoch=5000 |
| 四查询有效梯度批次数 | [5000, 5000, 5000, 5000] |
| 四查询参数变化L2 | [0.365137, 0.732998, 0.569609, 0.471081] |
| 全部主要模块 | 16个组每组5000批有限非零梯度；实际参数变化已逐张量复算 |
| 原模块与教师 | 参数及缓冲完整摘要前后相等；原模块eval、requires_grad=false、grad=None，运行中持续检查 |
| 精定位／后端／最终选择 | 方法拦截守卫未触发；未调用 |
| 模型／配置／来源 | 239份归档源码配置文件前后SHA核对；既定检查点及教师SHA前后不变 |
| 服务器原仓库 | 保持d28a74d4d7ed10b9f018d82bd492ff1ed20c10cf，git工作区前后均干净 |
| 运行时长 | 2371.885秒（含预定评价、审计和保存） |

四查询梯度为裁剪前非累积autograd诊断，主要模块梯度日志记录裁剪后的.grad；不将共享参数误称为四个独立网络。非零梯度与参数变化证明参与学习，不单独证明多样性或性能。

| 可训练模块组 | 有限非零梯度批次数 | 实际组参数变化L2 |
| --- | --- | --- |
| source_projection | 5000 | 3.540760 |
| target_projection | 5000 | 3.599849 |
| semantic_projection | 5000 | 3.485885 |
| encoder | 5000 | 12.261707 |
| relations | 5000 | 28.882060 |
| key | 5000 | 7.485178 |
| value | 5000 | 4.440590 |
| branch_state | 5000 | 5.732344 |
| score | 5000 | 8.571240 |
| reject | 5000 | 5.205403 |
| feedback | 5000 | 12.338440 |
| feedback_reject | 5000 | 7.286717 |
| auxiliary | 5000 | 1.039309 |
| auxiliary_reject | 5000 | 0.470534 |
| queries | 5000 | 1.103169 |
| sar_adapter | 5000 | 18.889198 |

## 数据覆盖与保存恢复

完整训练7912对／1976来源组，开发952对／238组；样本ID、family_id、联合像素摘要和配对路径交集均为0。未据此宣称地理独立。训练主链呈现10000对：首遍7912对，第二遍2088对；未访问样本和来源组列表均为空。样本／来源组访问次数已从私有采样种子、epoch顺序和游标独立复算；实际样本ID、来源组、增强种子及候选A/R日程均与日志一致。

训练监测额外访问32对（4个预定节点×8）；开发评价访问1904对（零步、终点各952），与主链覆盖计数分开。原图唯一访问路径加3份允许清单／收据共17731个；未打开封存测试清单或图像。读取器复用原预处理，避免原全文件冻结核验读取封存清单。

零步initial.pt、每500更新的10份过程检查点、固定endpoint_5000.pt和完整last.pt已保存。每100循环保存last；65次保存均重新加载并比较完整状态摘要。保存内容含新增模型、优化器、日程、scaler=None、Python／NumPy／CPU／当前CUDA随机状态、私有采样顺序游标、候选规则、全部计数、覆盖和来源摘要；冻结模型用既定路径／SHA定位。

本次没有中断，未执行额外真实恢复回放。保存重载的完整性不等同于实际续训回放；沿用既有冒烟已通过的真实GPU恢复验收（atol=1e-6、rtol=1e-4），本次不冒称CUDA逐位确定。入口只允许从本正式运行完整状态恢复，存在超出检查点的日志尾部时停止，不静默丢弃更新。

零步、固定终点和last已下载，21份本地运行文件的字节数／SHA与服务器一致。10份过程检查点保留服务器独立运行目录，完整路径、字节数和SHA列于remote_output_hashes.json，未删除。

## 固定监测与机制诊断

| 实际更新 | 固定训练监测四槽硬成功 | 任一成功上界 |
| --- | --- | --- |
| 0 | [0, 0, 0, 0] | 0 |
| 1000 | [4, 3, 4, 5] | 5 |
| 2500 | [3, 4, 5, 4] | 5 |
| 5000 | [4, 4, 5, 4] | 5 |

主链累计几何职责为[3591, 2705, 1872, 1832]（总计10000个样本职责）；最长连续无几何获胜批数为[17, 92, 192, 62]。四查询每批仍有有限非零梯度；不要求职责均衡，也没有因职责变化更改机制。

以下软／硬误差与两者差值均在完全相同的公共有效控制点上，已替代未掩码全图差值口径。概率为源点级无条件概率：四候选最大值不含空项；支持数遵循原软／硬拟合定义。分布、覆盖及逐对原值均保留于analysis和原始evaluation。

| 划分 | 槽 | 软成功 | 软误差均值 | 硬误差均值 | 软硬差中位 | 软硬差P90 | 拒配比例 | 最大候选P | 空项P | 软支持 | 硬支持 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train_monitor | 1 | 4/8 | 4.179 | 4.062 | 0.213 | 0.482 | 0.296 | 0.702 | 0.296 | 128.2 | 101.4 |
| train_monitor | 2 | 4/8 | 3.290 | 3.283 | 0.102 | 0.261 | 0.293 | 0.698 | 0.301 | 122.0 | 101.8 |
| train_monitor | 3 | 5/8 | 3.388 | 3.359 | 0.166 | 0.404 | 0.293 | 0.703 | 0.296 | 123.0 | 101.9 |
| train_monitor | 4 | 4/8 | 3.648 | 3.605 | 0.167 | 0.417 | 0.306 | 0.689 | 0.310 | 123.5 | 100.0 |
| development | 1 | 300/952 | 4.532 | 4.225 | 0.406 | 1.286 | 0.385 | 0.612 | 0.385 | 119.7 | 88.5 |
| development | 2 | 508/952 | 3.142 | 3.122 | 0.228 | 0.575 | 0.381 | 0.617 | 0.382 | 116.2 | 89.1 |
| development | 3 | 495/952 | 3.246 | 3.209 | 0.223 | 0.541 | 0.382 | 0.616 | 0.383 | 115.6 | 88.9 |
| development | 4 | 433/952 | 3.595 | 3.505 | 0.252 | 0.703 | 0.400 | 0.599 | 0.400 | 115.0 | 86.3 |

| 划分 | 槽 | 软源覆盖 | 软目标覆盖 | 硬源覆盖 | 硬目标覆盖 |
| --- | --- | --- | --- | --- | --- |
| train_monitor | 1 | 0.927 | 0.912 | 0.927 | 0.912 |
| train_monitor | 2 | 0.938 | 0.916 | 0.916 | 0.909 |
| train_monitor | 3 | 0.927 | 0.912 | 0.906 | 0.905 |
| train_monitor | 4 | 0.927 | 0.912 | 0.927 | 0.912 |
| development | 1 | 0.935 | 0.922 | 0.922 | 0.917 |
| development | 2 | 0.935 | 0.922 | 0.927 | 0.919 |
| development | 3 | 0.934 | 0.922 | 0.926 | 0.918 |
| development | 4 | 0.934 | 0.922 | 0.923 | 0.917 |

| 开发集分支对 | 源点级选边一致率 | 真正边集合Jaccard | 公共域变换差RMSE均值px |
| --- | --- | --- | --- |
| [1, 2] | 0.743 | 0.740 | 2.780 |
| [1, 3] | 0.801 | 0.799 | 2.117 |
| [1, 4] | 0.882 | 0.881 | 1.283 |
| [2, 3] | 0.922 | 0.922 | 0.735 |
| [2, 4] | 0.832 | 0.831 | 1.584 |
| [3, 4] | 0.900 | 0.900 | 0.908 |

分支2/3的边Jaccard均值约0.922，仍有较高重叠；集合额外覆盖65对说明存在有限互补，不能据此推断强多样性保证。未引入变换排斥、职责均衡、软硬一致性损失或温度调整。空集合指标不可用时为null，本次未用“空集完全相同”代替。

## 阶段耗时与资源条件

| 划分 | 方案 | 语义ms/对 | 生成器ms/对 | 独占假设阶段ms/对 | 共同准备与损失开销ms/对 |
| --- | --- | --- | --- | --- | --- |
| train_monitor | new_zero | 6.886 | 78.266 | 85.152 | 49.479 |
| train_monitor | new_5000 | 4.913 | 100.347 | 105.260 | 12.594 |
| train_monitor | uniform_pool | — | — | 208.902 | 共同候选，另见说明 |
| development | new_zero | 4.698 | 43.524 | 48.222 | 11.409 |
| development | new_5000 | 5.255 | 71.436 | 76.691 | 13.640 |
| development | uniform_pool | — | — | 121.900 | 共同候选，另见说明 |

条件：RTX5090 cuda:6（固定UUID），批2、FP32、CPU2线程、TF32关闭、CUDA同步、首批排除，批时长除以2；共享GPU环境，不作硬件等价速度结论。uniform pool是CPU NumPy256提案，new为GPU DINO语义+关系网络+软／反馈／硬拟合，训练成本和算法预算不同。新阶段时间包括语义；原池不使用教师。共同准备与损失开销含审计训练损失，并非纯前端或完整配准耗时；原池候选接口构造不计入pool函数计时。终点原池仅在候选及完整控制域／GT摘要相等后复用零步缓存，缓存读取未作为基线时长。

本进程评价峰值CUDA allocated：开发256.61MiB，含梯度诊断的训练监测436.12MiB。它包含已装载冻结组件和评价开销，未独立测量原池RSS／独立进程显存，不能当作两方案内存比；CPU数值提案预算和额外教师开销已明确列出。

## 异常与结论边界

- 无数值失败、冻结变化、更新／日程计数不一致或预算未完成。SSH只读连接曾间歇关闭，改用任务专属复用连接；训练未重启、无恢复事件。首次服务器打包前置启动命令的通用python不存在，已在正式进程创建前改用指定.venv；没有模型运行或更新。
- 仅一个正式初始化种子、固定5000次更新；未调参、过程选点、提前停止、延长预算或增加训练种子。未以在线损失首尾差宣称收敛。
- 原pool历史入口默认A候选，本比较按预锁定公共协议共享既有A/R候选；未改pool核心算法，不宣称复现原完整链路。原pool用4×4占用覆盖和三点解，新模块用既有加权拟合／包围框覆盖，原数值配置各自保留，未强行统一核心阈值。
- 数据GT是发布者名义共注册基础上的精确人工扰动，残余跨模态共注册误差未知；3px为本协议判据，不认证数据真实物理定位精度。来源组隔离不等于地理隔离。
- 所有集合最小误差、任一成功及最佳固定槽为离线分析；没有实际最终单输出性能，也没有独立单槽训练对照。本轮未访问封存测试、未接精定位或选择器。
- CUDA严格确定性未开启，不承诺逐位恢复；本次没有真实中断续训。独立基线内存与专用硬件时延对照未补测，已如实限定资源统计。

**本轮已停止。工程审计通过；固定开发集上四个硬输出各自优于原uniform pool对照；集合上界比最佳固定单槽多覆盖65对。没有自动续训或修改研究模块。**

## 文件与复现索引

- [启动前锁定协议](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/docs/four_branch_formal_protocol_20261203.md)
- [复现命令与运行目录](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/REPRODUCE.md)
- [完整实际提交与源码SHA](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/execution_source.json)
- [相对已验收结果版本的运行代码差异](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/execution_vs_accepted.patch)
- [锁定完整配置](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/run/locked_config.json)
- [完整训练／开发清单及来源组](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/run/locked_manifests.json)
- [初始化／可训练清单／优化器组／冻结摘要](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/run/initialization_receipt.json)
- [划分隔离凭据](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/run/split_isolation.json)
- [零步检查点](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/run/initial.pt)
- [固定5000步检查点](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/run/endpoint_5000.pt)
- [完整最后状态](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/run/last.pt)
- [原始训练与梯度日志](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/run/training.jsonl)
- [原始数据候选日程](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/run/schedule.jsonl)
- [样本／来源组完整访问次数](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/run/data_coverage.json)
- [65次完整状态保存重载凭据](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/run/checkpoint_audit.jsonl)
- [计数与冻结终点凭据](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/run/completion.json)
- [独立只读核验与参数变化](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/analysis/audit.json)
- [完整原方案／零步／终点主表](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/analysis/PERFORMANCE.md)
- [8对逐对对照](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/analysis/train_monitor_paired_results.jsonl)
- [952对逐对对照](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/analysis/development_paired_results.jsonl)
- [训练监测软硬／互补／完整4×4变化](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/analysis/train_monitor_analysis.json)
- [开发软硬／互补／完整4×4变化](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/analysis/development_analysis.json)
- [预定监测历史](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/analysis/train_monitor_history.json)
- [全部服务器文件和10份过程检查点SHA](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/remote_output_hashes.json)
- [下载一致性凭据](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/download_verification.json)
- [原始控制台日志](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/formal.log)

- [训练进程退出凭据](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_formal_20261203/stop_verification.json)
