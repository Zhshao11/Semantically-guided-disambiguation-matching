# 八项指标接入与历史结果补充

用户要求后续主要报告SR (%)、NCM、Recall (%)、Precision (%)、RMSE (pixel)、Params、FLOPs、Speed。SR成功定义已固定：原256坐标独立公共探针逐对RMSE严格<5px，全预定分母。此文件为新增报告契约，不覆盖完整协议v1.1、原OS256配置或模块v3冻结产物。

## 已确定的统计边界

- SR：最终公共几何链的有效预测且逐对RMSE<5px。原SR3、CI、P90和失败台账继续保留。
- RMSE：逐对独立网格RMSE的有限有效样本均值，列为RMSE_mean；原中位数/P90也保存。包括有解但误差>5px的样本，失败为null、单列有效数/N。
- Params：部署模型全部参数，包括冻结教师；共享参数只计一次。可训练参数另列，不拿它冒充总量。排除优化器和buffer。
- FLOPs：batch1、256×256光学/SAR影像对的完整原生网络前向；2 FLOPs/MAC，公开教师/候选构池/语义/定位都计入。统计工具不能覆盖的算子、CPU几何与数据依赖支路需显式披露，不能将部分算子计数冒称无遗漏系统算力。
- Speed：E2E ms/pair中位/P90；完整CPU内存输入至公共几何输出；网络前向另列。若报FPS，必须按一段实际测量的总对数/总耗时，不将中位延迟倒数冒称实测吞吐。
- NCM/Recall/Precision：按用户后续确认，NCM与Precision主阈值严格<3px，另附<5px。在公共有效性过滤后、RANSAC前对应统计。NIM=原始有效K4池中误差严格<3px的目标坐标精确去重数；Recall=NCM3/NIM，不用候选覆盖源数或RANSAC内点数替代。NIM=0时Recall为null，报告defined/N；超过100%保留并计数。原生每源至多一最终输出，NCM按最终正确对应条数，空输出Precision=0。NCM和Precision按全预定影像对macro mean，另附micro计数；Recall仅对数学有定义的对取均值并公开分母。

## 预算与来源

历史full/module均已一次测试，原日志没有逐对应坐标。离线统计可复用已存矩阵误差；Params与合成输入FLOPs可以不读取数据集影像。NCM/Recall/Precision无法从已存matches/inliers反推，缺失源/目标端点需另行受控导出；本次用户要求补齐指标后，依据已确认定义单独登记一次历史checkpoint对应重放；checkpoint/code/config摘要、数据角色和新增观察次数见configs/eight_metric_supplement_20261205.json，原test_freeze及原日志拒绝覆盖。新增观察不用于选模、调参或对新严格轨准入背书。原module资源默认关闭，额外Speed要登记新资源配置，不冒充原测试已测。

当前B0/B1/B2/B3严格初始化和训练阻断不变；新增报表不授权训练或切换历史基座。测试集结果不用于调参与选模。

## 后续实验接线

新runner在推理和GT-free common过滤完成后调用sdgm.eight_metric_reporting.matching_record；B0/B1/B2/B3可用matching_from_checkpoint消费既有identity trace与common-filter结果（不额外前向、不额外拟合）。原始候选池与实际最终对应都应保存，之后report_eight_metrics可无模型/无影像独立复算。主表按本文件八列，保留3/5阈值标识、有效数、CI、失败数和资源scope，不将旧行静默更名。

原始匹配NIM的阶段必须登记；此版K4H1以输入K4池为初始匹配，不以最终几何筛选后的集合反推NIM。目标坐标去重是精确数值行去重，不另加像素取整、半径合并或GT筛点。
