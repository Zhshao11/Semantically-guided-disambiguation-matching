# 固定U/P/PR × single/early/late：九路独立验证协议

用户本轮明确授权完整验证，禁止训练、检查点选择、阈值调整、新模块与封存测试。基线`5304d39ff266e5442da78a1e595baa4feb9a4434`，本地/zzvr起点干净。所有数学模型、候选/定位/几何后端和已训练权重保持不变；新增的是评价与只读统计代码。

## 锁定入口

配置：`configs/shared_locator_nine_validation.json`。评价：`scripts/evaluate_shared_locator_nine.py`，默认仅preflight；完整入口显式`--phase run`。全局禁止Optimizer构造，整个评价处于no_grad，所有参数冻结eval，无backward或训练入口。

- U：正式训练保存的`initial_locators.pt:projection256_only`，actual state SHA `6688c1b6635d12c0652960310415f85e705c74cac7c7637f0dbd87a321cccb4e`。
- P：`last.pt:projection256_only`，固定5000更新，actual SHA `96a00d8850e89d73cdc282c34be3a5e6b48902e5d858dbeff4ac8f199984bbf3`。
- PR：`last.pt:projection256_and_residual`，固定5000更新，actual SHA `49845b253c4b0e32be5a8fc5ebf0c4228e6cf63a9cb6ebf80265ac1a7cf7b090`。

构造模块后strict加载保存的全部state_dict并核验实际内容，不使用构造时随机权重作为U。U的A/B保存初值本身也必须相等。所有状态的128和质量头实际参数摘要相同；质量只诊断，各有效候选local_score恒1，检查分支confidence_rejected_count恒0，不参与拒配、排序或拟合权重。

验证集固定952对/238个family，与完整7912对训练集的sample_id、family、joint_pixel_sha256及物理配对路径严格无交集；不把来源family隔离称地理独立。验证扰动使用原`validation_transforms.jsonl`，文件SHA `155541e28c5c4bdbe32fe0d7d7da1c587d6a97edac848775b90e5f0e45e27808`，样本顺序与冻结val清单逐项对齐。只构造val图像reader，train仅读清单做隔离核验；OS最终测试/UBCv2不读取评价。

## 共同推理与时间

每对先在非计时参考路径生成canonical A候选/初始粗池。九路实际推理均从图像重新编码/投影并生成同一A4候选；early/late各自按相同源样本ID、私有种子、原sampling_context、256尝试/相同去重/排序生成初始H≤4池，结果必须逐数组身份匹配canonical。**single按已有机制不生成/不消费假设**，不能为声称九路同池而改变单候选底座；其可用的canonical参考仍记录。

所有阈值/预算/源点/有效域/后端/质量策略不变，不重排初始池，GT不进入任何推理选择。每对9方法按index循环旋转执行顺序；固定前2对全九路预热，正式952对从头完整评价，不以预热/试运行结果调参。

每路完整同步墙钟：编码→投影/候选→CPU提案（multi）→128/256→最终拟合/竞争→图像重采样。数据解码、canonical参考计算、身份检查、GT诊断和落盘不计入每路完整时间，另有整评价墙钟。定位核心计时为refine128+refine256+residual/quality诊断；投影成本包含preparation，不假称已单独拆分。geometry_pool与final_fits_and_competition单列。显存记录绝对allocated及常驻baseline，包括同时加载的3种状态及参考粗池；各方法释放其特征/结果再测下一路，不与完整配准时间混淆。

## 局部诊断与候选流失

每对保存所有九路的稳定candidate_id/原粗坐标、有效性、active0、128/256坐标/valid、GT可达mask、局部quality、fit_eligible、真实后端inlier及可用标志、所选candidate/hypothesis ID、粗与最终矩阵/valid。逐分支对应资格/内点/失败也保存；全失败的late没有全局赢家，不能把空全局资格当作未尝试拟合。

局部GT域采用定位训练同一规则：source原图支持及GT目标支持；无GT来源点显式排除，不另用粗网格正集合筛点。可达性沿用已审查stage_targets：实际窗口、GT原图/feature支持、实际局部格点stencil均有效。

- 每路报告初始候选固定集合的数量、阶段有效数/失效数、误差中位/P95/均值、逐级改善/恶化/不变与共同有效分母、可达候选率及至少一个可达候选的源点覆盖。
- 同一路径的U/P/PR同时报告三者共同有效候选身份上的误差；不能仅按各自有效子集比均值。
- 所有预定配对比较报告both_valid、old_only_valid（丢失）、new_only_valid（恢复）、both_invalid；误差差只在共同身份/共同有效交集计算，另给**固定初始集合**的1/3/8px覆盖（无效计失败），让候选删除可见。
- early/single初始所选槽可能不同，局部比较明确使用两路请求的共同candidate_id交集；同时记录固定GT源点集合上的候选oracle覆盖。这是离线诊断，不向部署候选注入GT。

## 最终配准与预定比较

RMSE沿用原17×17源探针、float64仿射映射误差；有效GT目标域/原图源支持。真实val源mask全有效，等价于之前目标域检查。RMSE≤3px成功，所有拒配/失败仍进入952分母。分别保存最终变换valid、backend失败阶段/原因、资格数、真实inlier及可用性；缺后端inlier不伪造。

固定15项主要比较：每路径P−U、PR−U、PR−P（9项）；每状态late−early、early−single（6项）。报告新成功/丢失成功、逐family配对差异及95%区间。bootstrap用seed2026120104、2000次整family有放回重采样，按pair加权；不丢失败pair。区间是单配对训练种子条件下的family抽样不确定性，未校正15项多重比较，不能替代训练多种子稳定性。

入口预检133项测试通过；前2对pilot仅作工程完整性检查，18路均正常，未调配置。完整评价启动后代码/配置/来源文件摘要冻结。数据状态NPZ是离线诊断材料，不冒称包含真实特征的v2完整回放归档；原图、固定计划和实际权重身份足够重建同一次推理。

本轮只完成九路验证与结果核验，不据一次结果追加训练/种子，不设计下一模块。完整结果、主要比较及未支持结论将在固定评价后交付。
