# 模块二实现与审查交付

**仅完成模块二、测试及共享训练入口。没有创建优化器、没有参数更新、没有新训练权重；现在停止，等待用户代码审查。**

代码实现固定提交：`61e518b12c37dd495483d53c1cc0ecc416a7ae33`。仓库：https://github.com/Zhshao11/Semantically-guided-disambiguation-matching 。包含本报告和真实日志的交付提交由最终回复提供。

## 实现结果

候选图消息传递（唯一阶段，2层）→初始4候选+null评分→停止梯度的最多256次三点仿射抽样→支持筛选／退化／投影去重→最多4个全局竞争假设→共享几何条件重评分→rank与绝对quality→选择一个假设后逐点选择／拒配→原基础定位与一次原最终几何后端。

K=4与H≤4无编号对应；允许一个假设下不同源点取不同候选槽。模块不改候选坐标／顺序／基础分数，不输入R专属区域中间量或来源标签。GT仅进入独立损失。没有改动旧基座数学主体、阈值、随机种子、数据划分、有效域或评价协议。关闭模块二直接调用原run_matching。

## 文件与入口

完整接口、默认值依据、坐标映射、损失／梯度、调用链和未解决问题见 `docs/candidate_relation_disambiguation_review.md`；统一配置为 `configs/candidate_relation_disambiguation.json`。

- `configs/candidate_relation_disambiguation.json`：全部阈值、冻结身份、训练禁止及三个消融overrides
- `docs/candidate_relation_disambiguation_review.md`：详细审查说明和规格边界
- `scripts/audit_candidate_relation.py`：只合成前向／反向、冻结核验与资源测量，无优化器或权重写入
- `scripts/train_candidate_relation.py`：仅准备的共享训练脚本，默认plan，授权false时在任何加载／优化器前拒绝
- `sdgm/affine_hypothesis_pool.py`：独立可复现的离散三点仿射池、唯一支持统计、投影RMS去重与固定池回放
- `sdgm/candidate_relation_disambiguation.py`：稀疏候选图、初始／条件评分、假设rank／quality和非学习基线
- `sdgm/candidate_relation_loss.py`：独立GT集合监督、几何控制点排序与绝对质量损失
- `sdgm/relation_foundation.py`：最小A/R适配、关闭原样回归、共享四路比较入口与一次后端预算
- `tests/test_affine_hypothesis_pool.py`：对应数值／置换／梯度／集成测试
- `tests/test_candidate_relation_disambiguation.py`：对应数值／置换／梯度／集成测试
- `tests/test_relation_foundation.py`：对应数值／置换／梯度／集成测试

## 真实验证

- 新增相关测试56项通过；完整仓库179项通过，28条环境／既有rasterio警告。原始日志完整保留。
- 独立核验平移／旋转／尺度／剪切／一般仿射、不同图像尺寸、源→目标方向、像素单位、唯一支持、覆盖封顶和锚点去重公式。
- 测试空输入／无效掩码、不规则native孔洞、少源／无邻域／无假设／全部质量不过关、多正候选／null及全坏假设标签。
- 固定物理池下候选评分等变与假设评分不变；假设槽置换、批次重排、单样本／批量、完整采样上下文恢复均已测试。
- 所有可训练参数组反向梯度有限非零；已有结构／上下文／R／定位器完整参数与buffer哈希不变，冻结梯度None。
- A/R不规则native掩码下关闭回归包括有效身份仿射、最终对应和重采样结果精确一致；启用时零／一次最终后端及条件概率权重测试通过。
- GPU／CPU随机图像实际A/R候选接口均为141个native有效源、564个native有效候选，图路径不额外更改源任务域。A的原始候选valid未预先与源mask合并时为576，适配后共同按native源mask得564；这是掩码契约差异的显式记录。
- 早期argsort调用、固定池精度和测试夹具property赋值问题及修复见failure_and_fix_record.json；生产基座未为测试更改。

## 合成资源测量

新模块参数量：394,566。默认B=1、N=144、K=4、邻点8、Hmax4、尝试256；2次warmup后测5次。

| 环境 | 平均模块前向（含CPU采样） | CUDA分配峰值 | 测量前CUDA基线 |
|---|---:|---:|---:|
| CPU | 157.359ms | — | — |
| cuda:6 | 149.569ms | 46.478MiB | 41.295MiB |

这是模块合成前向，不是完整匹配、训练或真实数据吞吐。CUDA峰值包括常驻冻结权重、输入、既有梯度buffer；CPU RSS是整进程加载权重的high-water。无完整(NK)×(NK)注意力矩阵；源kNN和候选消息按32源chunk、有最大B16/N256/邻点8/H4/尝试256限制。

## 训练与实验保持禁止

`PYTHONPATH=. .venv/bin/python scripts/train_candidate_relation.py --phase plan` 已实际执行，仅显示计划，记录见training_entry_plan.log。配置training_authorized=false，--phase train会在数据／优化器／输出目录创建前拒绝。

准备的共享训练为固定0.5概率取A/R、同一模块二参数；准备A原选择、R原选择、A共享模块二、R同一共享模块二四路入口。准备无邻域图、无几何条件重评分、非学习多假设基线和固定池回放；本轮未调度这些实验。

未运行真实训练／验证集，未访问OS最终测试或UBCv2。输出审计目录没有.pt文件，预备训练目录未创建。已有输入权重只读。

## 当前限制

模块未训练，quality/null未校准；不声称准确率、泛化或最终配准改善。CPU解算同步有耗时，256次搜索可能漏解；0.5质量阈值和所有数值容差是固定初值。评分置换性质不等于平分数最终argmax的唯一物理不变性；池回放仍需绑定无GT生成来源。基座局部定位器原由A/B训练，本轮按要求冻结，不适配新候选或模块二。

没有发现必须改变基座数学主体、候选接口或任务监督协议才能接入的阻塞。完成后停止，待用户代码审查通过再训练。
