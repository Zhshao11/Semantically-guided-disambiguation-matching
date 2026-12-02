# U晚选最小分阶段诊断与真实旧系统锚点

本轮只读诊断，不训练、不调参、不重跑九路，不设计新网络。基线`1784fd84dd7872985c765cd5e87d96bcb39ac0f8`，起点本地/zzvr HEAD一致、工作区干净。

## 旧独立系统锚点先行

`replay_legacy_anchor.py`直接调用原`matching_foundation.run_matching(method='A')`，原结构checkpoint与`shared_refiner.pt`内容摘要核对，未改任何原数学；加载952对相同冻结验证样本/扰动，使用原源点、A4/NMS24px、原几何/质量配置和17×17 GT重叠域RMSE。

已复现379/952（39.810924%），39个operational failures；952对成功状态、operational validity、GT输入全部与原始per_pair.csv/transforms.jsonl一致，全部可比较RMSE最大差0。原locator及encoder state_dict前后不变，无optimizer/更新。

旧系统实际64→128定位、旧局部质量≥.5筛选与原置信权重、4096提案/最多8粗解释、原精细化后选择/拒配；新系统128→256、U的256投影未训练、质量只诊断中性权重、256提案/最多4粗解释及新竞争。两者是独立系统，不把379与47成功差值归给单因素。历史A未使用context分支，所以未加载其权重，传入Identity作为完全未被调用的eval参数。

旧运行数值按原runtime复现：cuda6，CPU4线程，cudnn.benchmarkFalse/cudnn.deterministicFalse/cudnn.allow_tf32True、matmul_tf32False；不是偷偷把新128/256策略放入旧路径。state与原结果完全一致，故允许继续分阶段定位损失。新干预数值继续沿用九路配置FP32/无AMP/无TF32、CPU2线程，不把不同系统计时视严格预算公平。

## 三种只读坐标干预

配置`configs/u_late_stage_diagnostic.json`，`diagnose_u_late_stages.py`，诊断包装器`locator_stage_intervention.py`。候选/假设直接读上轮保存的每对slot坐标、score、valid、stable ID；当前图像编码/候选必须与归档逐数组一致，初始粗池传原样对象，不产生任何新提案。所有源点、U权重、质量中性策略、选择/拟合预算和后端/阈值不变。

- coarse_passthrough：128/256/残差均零增量，不读局部证据，不调用quality头；保留原始几何candidate_valid。
- only128：正常128查询/更新，用真实128输出valid；256和残差零增量，保留该128有效性，不根据完整两级恢复或丢弃mask。
- full128_256：正常U128+256+原残差，保留真实两级支持mask；必须与上一轮保存的U-late的坐标、valid、最终仿射/valid逐位一致。

本轮包装器不是新可训练模型或部署方案，仅是诊断干预。所有最终loc_score对valid恒1，质量不参与硬拒/排序/拟合权重。

强制零增量先做geometry.to_pixel(geometry.to_index(x))往返验证，最大容差1e-5原图px；输出直接保留原native坐标副本，保证valid槽输出逐位不变。测试也覆盖非整数坐标、孔洞正常查询拒绝与直通原mask独立，不能把“直通mask较宽”混成坐标改善。

## 每个初始候选槽记录

每对NPZ保存coarse/真实128/真实256坐标、GT误差、valid与实际delta（软256位移/残差另列），三个干预最终坐标/valid、所选stable ID、fit_eligible、后端真实inlier、粗/最终矩阵和每假设对应资格。全失败时仍保留分支记录。

`locator_stage_evidence.response_diagnostics`只读GT：

- 实际当前查询中心/窗口；GT是否在闭方窗；GT原图及feature完整支持；实际查询stencil支持；可达mask；实际有效局部采样数。
- 实际有效格点中最高cosine响应位置/分数（并列按原raster第一个用于展示），平局数、并列峰距GT最近/最远距离。
- GT≤3原图px实际有效采样点的最大cosine、softmax质量、与全窗口最大分数差；GT的有效双线性stencil加权cosine，支持缺失则明确NaN+标志，不能伪造0响应。
- 预测输出位置；前4对额外保存全cost/prob/有效响应mask，以便复核。GT仅用于离线度量，不送入推理。

GT在窗口/支持有效表示有纠正机会，最高响应是否在GT邻域、GT响应是否占优势另行统计，不混称定位证据正确。未查询的零增量干预不伪造响应，证据表来自一次正常完整查询。

## 统计与交付口径

固定原始candidate_valid且GT源/目标原图支持的初始集合，所有3/4/8px覆盖以同分母统计、无效计未覆盖。并列报告：

1. 候选槽命中保留/丢失/新增、同槽误差差、有效性lost/new；坐标误差只在共同真实有效位置比较，不能按各路剩余点均值宣称改善。
2. 每源至少一个候选覆盖；真实128/256 mask另列，坐标移动造成的丢失与支持失效造成的丢失单独数。
3. 同槽GT可达与响应峰/GT邻域概率质量，按原coarse命中→128丢失、128命中→256丢失/补救分组。
4. 准确对应在光学源点/GT目标原图4×4格中的分布及热点图，不只给全局平均。
5. 三种输出接同一非学习晚选/鲁棒仿射后端的RMSE≤3px成功/失败/新增丢失，真实旧anchor独立列；不是mask恢复或系统单因素因果证明。

入口137项测试加证据响应测试后138项通过；两对pilot通过，full与已保存U-late逐位相同。旧anchor已先通过精确回归。正式仅952×3新干预；初始candidate/pool、源数据/权重/代码摘要在运行中冻结，输出存在则失败而非覆盖。

完成后只整理诊断与优先排查方向，不放宽窗口/阈值、不新增语义/区域/关系图/拒配，不自动训练。OS最终测试及UBCv2继续封存。
