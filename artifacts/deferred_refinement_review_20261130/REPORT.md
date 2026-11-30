# 四路径共享精细化：实现与审查交付

**四条独立路径及回放、测试、冻结审计与资源入口已实现。没有优化器更新、没有训练权重输出、没有952对验证评价或封存测试。现在停止等待代码审查。**

**关键审计发现：真实旧locator为64×64→128×128，不是单候选底座。编码器有真实256×256 adapter特征，但缺少已训练256匹配投影；新增16→32投影明确UNTRAINED。新路径不能被称作已验证的预训练128→256定位器。**

代码实现完整提交：`d66a26c31b67baf6174777d8cc5bb1078367034a`；含本报告与全部审计证据的最终交付提交在回复中提供。

## 文件与调用链

详细真实旧基座审计表（文件、函数、调用点、形状、权重、坐标）、阈值来源、四条调用链、回放及限制见DESIGN_REVIEW.md，与仓库docs/deferred_refinement_review.md一致。

新增文件：

- `configs/deferred_refinement_review.json`
- `docs/deferred_refinement_review.md`
- `scripts/audit_deferred_refinement.py`
- `sdgm/deferred_contracts.py`
- `sdgm/deferred_geometry.py`
- `sdgm/deferred_pipeline.py`
- `sdgm/deferred_refinement.py`
- `sdgm/deferred_replay.py`
- `tests/deferred_test_helpers.py`
- `tests/test_deferred_geometry.py`
- `tests/test_deferred_pipeline.py`
- `tests/test_deferred_refinement.py`

主入口sdgm/deferred_pipeline.py：legacy_reference原样调用run_matching；新路径prepare_matching一次编码和A候选池，single取最高分，early在128前选解释，late保留所有解释到256后竞争。粗仿射不在中间重拟合；K与H独立，候选以目标网格ID保持身份。

统一配置configs/deferred_refinement_review.json，training_enabled=false；显式geometry以真实stride／offset映射原像素到feature index再到align_corners=False采样grid；native／feature完整支持、孔洞／图外屏蔽，源点不动。

## 真实测试及冻结验收

- 全仓226项通过，其中本轮40项新增，28条既有／环境警告。首轮20通过，扩展轮28通过2失败的真实日志和修复原因全部保留，最终无失败。
- 独立验证半像素坐标、非整数／非方形／异stride-offset解析特征、两级原像素位移累计、第二级center来自第一级、实际256证据改变输出、孔洞／无效窗口与零源点明确失败。
- 候选不足不重复凑数；候选重排保持稳定ID与最终几何、每源每假设计1票、0/1/4假设、数值退化、256尝试与独立RNG、固定池／archive原样回放、chunk与单／多候选一致。
- early确实128前选，late256后选；粗支持变化不删支；候选共享定位次数不随H增长。错误粗排序可被非周期细证据纠正的案例具备实质断言；不保证晚选总胜。
- 真实旧路径回归包括随机模型／不规则mask和能成功拟合身份变换的案例，候选／最终点／变换／重采样精确一致。旧源码、配置与checkpoint未修改。
- CPU／CUDA审计均参数和buffer前后哈希一致，原模型梯度None；新256光学投影可获得有限非零合成反向梯度，但没有任何optimizer／step。
- 推理接口无GT；修改离线诊断GT不改变推理结果。回放npz为输入／特征／候选／假设，不是训练权重。

## 非周期合成纠正案例

仅为解析功能例子：真实目标平移+4px，粗错误+28px解释因稳定ID胜出；人工非周期描述子提供真实局部查询证据。测试locator使用零残差／local-quality强制通过以隔离位移和路径逻辑；不是已训练模型或真实数据有效性结果。

| 路径 | 最终解释ID | 对已知合成位移的中位映射误差 |
|---|---:|---:|
| 单候选（128→256） | -1 | 23.880049px |
| 多候选早选（128→256） | 10 | 23.880049px |
| 多候选晚选共享（128→256） | 20 | 0.062603px |

candidate ID300是错误粗候选、ID200是可纠正候选；coarse→128→256轨迹、K×H支持、粗／最终矩阵及分支竞争见frozen_release_cuda/analytic_*_trace.npz与JSON。

## 合成完整链路资源

以下随机滚动影像仅是资源测量，不是真实数据性能。每路径独立从编码到重采样计时，包含CPU采样、同步、全部定位和每个分支拟合；1次warmup后3次平均。GPU显存为整个测量范围的绝对分配峰值，含常驻模型／特征；基线及增量见audit.json。

| 路径 | CPU完整均值ms | GPU完整均值ms | GPU绝对峰值MiB | 本例每级候选量 | 本例最终拟合次数 |
|---|---:|---:|---:|---:|---:|
| 真实旧基座（64→128） | 177.667 | 113.944 | 71.963 | 旧全4候选 | 1 |
| 单候选（128→256） | 185.976 | 37.888 | 98.479 | 141 | 1 |
| 多候选早选（128→256） | 240.582 | 135.405 | 98.479 | 141 | 1 |
| 多候选晚选共享（128→256） | 389.456 | 172.255 | 98.479 | 564 | 4 |

单候选／早选每级最多N候选、1次最终拟合；晚选最多4N、4次拟合。实际本例native有效源141个，因此141与564分别记录。**不声称这些范式已经计算预算公平。** 原legacy还是旧64/128及原多解释选择设置，不能把其差异全部归因于早／晚选。

## 回放与审查入口

- frozen_release_cuda/synthetic_input_pool.npz +同名JSON：完整合成原图、mask、特征geometry、候选、固定初始池、配置／权重／种子身份；不含训练参数。
- sdgm/deferred_replay.py:replay_path可回放4条路径；legacy用保存图像／mask和旧固定seed执行真实旧算法，early／late直接消费原池且不重采样／排序／去重。
- frozen_release_cuda/*trace.npz／JSON：coarse、128、256坐标与位移、支持和最后变换字段分别保存。
- scripts/audit_deferred_refinement.py：合成冻结、输入回放、四条独立完整链路耗时和峰值显存测量入口，输出目录禁止覆盖。
- completion.json／failure_and_fix_record.json：源码身份、冻结范围、无训练记录、缺口及真实失败修复。

## 未实现与限制

新增256匹配投影1088参数未训练；旧local残差／quality迁移到128/256分布未经验证。没有使用返回零位移的占位函数来完成生产链，实际窗口每级重新读真实尺度证据。已训练256 locator仍是后续正式研究的缺口。

仿射条件定位未实现，非None context显式报错；本轮仅shared[B,N,K,2]，不是四套按H引导的定位。完整新后端限定native256，独立几何与局部算子支持非方形测试；保持旧backend255²空间面积归一化不变。自洽错误变换未必能在无GT时识别，不能声称所有错配都会被拒绝。

没有加载R或上一轮模块二训练权重。没有优化器更新或正式训练，没有验证选参、952对完整评价、OS最终测试或UBCv2运行。完成后停止，不自动开展后续实验。
