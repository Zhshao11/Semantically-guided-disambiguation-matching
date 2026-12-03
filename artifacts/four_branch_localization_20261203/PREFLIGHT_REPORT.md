# 冻结四分支接入精定位：接口审计、测试与粗阶段复现

状态：**前置工作完成；正式精定位评价未启动，等待历史矩阵缺口的处理确认。** 没有训练、反向或优化器；没有运行其他生成器对照、融合或最终单槽选择，没有读取封存测试。

## 固定身份

- 正式训练实际代码：`975e9de449b2a24202ba8ff7da6a7d2a922acd8a`。
- 正式训练交付提交：`88cef517cff8be4eaa2f4bd429f58fe851ddbf94`；完整提交和祖先关系已核实。
- 本轮前置代码：`898dea5d6bc1ae63f2270571169bbe580fe909f5`。
- 固定5000步终点：`endpoint_5000.pt`，SHA256 `7ef7e3972ede4e202a4c8ce8e8842ebe1634ae02f45ce0a2615a6a96c5183697`，与原交付文件索引相符。
- 本轮独立服务器目录：`/mnt/sda/zhushihao/four_branch_localization_20261203_898dea5`。服务器原仓库保持干净，旧归档保持只读。

## 接口结论

成熟旧路径为`LocalEvidenceRefiner`的实际**64×64→128×128**特征定位（原生256图上的stride4、stride2），不是128→256。两侧投影、残差及quality都来自已训练2000步旧检查点，18个state项完整严格加载，实际配置与当前锁定配置一致；本轮没有新投影、新网络或随机参数参与推理。

已完成外部逐分支包装：保留四槽、粗有效性及生成器选边；每分支仅对原已接受源点，以其`A_h*x`初始化目标查询中心，真实执行旧两级局部证据查询。一级16px半径/4px间隔，二级4px半径/1px间隔，均81点；旧温度0.1、残差上限0.5px、quality门槛0.5不变。原选择函数只接收该分支一个粗假设与每源一个对应，不接收其他分支；原几何后端2048次预算、3px内点门槛、至少6内点、3轮IRLS和seed2026112902均保留。每槽状态独立，图像编码与投影图可共享。

后来的共享128→256适配路径确有独立已训练终点，但其非空hypothesis context接口不支持；本轮固定使用成熟旧定位路径，不运行共享晚选比较。完整调用链、权重、尺度和坐标审计见下方链接。

## 最小测试

14项本轮专项测试通过；与已有正式数据/采样测试合计21项组合检查通过，lint通过。覆盖：

- 已知仿射/平移的原图单位、方向及真实64/128采样坐标；
- 改变合法粗初始化确实改变实际局部查询；
- 分支隔离、分支置换等变、参数/缓冲和特征只读；
- 全无效、图外、支持不足、退化、非有限初始化和无查询安全返回；
- GT不能作为推理参数；
- 单分支与原定位/筛选/后端调用一致；
- 逐对归档检查能捕获“成功总数相同但槽对调”的错误。

这些为合成契约测试。实际旧权重的严格加载和冻结摘要另经服务器前置核验，粗阶段运行未调用定位器。正式精定位阶段尚未运行，不能宣称其实际精度已通过验收。

## 952对粗阶段逐对复现

- 样本952对，来源组238个，与归档顺序、身份一致。
- 每个样本的固定四槽身份、hard_valid和成功标记均匹配。
- 候选张量fingerprint、GT/控制点/原图支持域fingerprint逐批/逐对一致。
- 四槽硬成功数：`[337,536,500,445]`；任一成功：`601/952`。
- 最大逐槽RMSE绝对差：`1.61878603064e-05 px`。
- 运行前固定容差：atol=1e-6、rtol=1e-4；误差全部通过；有效/成功标记要求完全一致且已通过。
- 所有模型eval、无梯度；参数与缓冲摘要前后不变；未创建优化器，更新0。
- 实际教师前向476批；旧定位器前向0。已确认粗阶段进程退出。
- 新保存完整`[952,4,2,3]`粗矩阵和逐对有效/误差/成功记录；下载5份运行文件的字节数和SHA均与服务器一致。

## 唯一待确认项：不存在历史粗矩阵原件

上一轮正式逐对归档没有保存`affine_hard`或`coarse_transform`，其完整运行文件索引也没有矩阵输出包。这是上一轮归档缺口；现有记录可核对误差、有效性、候选和公共评价域，但无法与不存在的历史矩阵逐元素比较。

你第3节明确要求核对归档中的“粗仿射及有效标记”。当前不能声称这一项已完整通过。可行补充为：接受本轮使用固定终点/原数学只读重放并补存的矩阵作为明确标注来源的参考，随后正式包装推理再逐矩阵核对该参考；所有历史记录保持只读。该替代需确认，不以成功总数相同代替逐对核对。

代码配置`accept_replay_matrix_reference=false`，正式评价入口会显式拒绝启动；本轮没有执行952对精定位、几何后端或结果重采样，因此没有“处理后成功率”或性能主表。已提出矩阵参考处理问题，仍等待回复。

## 后续评价方案已准备

若接受上述明确标注的重放参考，才固定新配置/提交并执行正式四槽链路。公共评价控制点沿用原952对有效域，成功判据仍为RMSE≤3px，失败保留分母。主成本将记录共享编码下的批2完整四槽处理时间、串行分支细化/拟合及峰值CUDA显存，预热2对；诊断性重拟合成本单列。

配置已锁定按238来源组进行2000次配对重采样，seed2026112904，95%区间。未执行重采样或根据结果修改该设置。

定位前重拟合采用同一最终资格mask、quality权重及同一后端，仅将目标坐标替换回原生成器选中的原始候选；它是**固定终端资格条件下的坐标替换诊断**，依赖定位后mask/权重，不是独立“没有定位网络”的完整旧流程。不会把全链差异全部归因于定位网络。

## 文件

- [接口与权重审计](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/docs/four_branch_localization_interface_20261203.md)
- [锁定配置](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/configs/four_branch_localization_20261203.json)
- [外部四槽包装器](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/sdgm/four_branch_localization.py)
- [分阶段评价入口](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/scripts/evaluate_four_branch_localization.py)
- [21项组合测试原日志](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/checks/preflight_tests.log)
- [原数学文件未变摘要](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/math_identity.json)
- [粗阶段完整逐对结果与补存矩阵](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/run/coarse_replay/pairs.jsonl)
- [粗阶段复现凭据](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/run/coarse_replay/receipt.json)
- [实际权重与冻结初始摘要](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/run/coarse_initial_receipt.json)
- [完整执行源码SHA清单](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/coarse_execution_source.json)
- [服务器输出SHA与停止凭据](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/coarse_output_hashes.json)
- [下载一致性核验](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/coarse_download_verification.json)

粗阶段复现命令（已运行）：

```sh
/mnt/sda/zhushihao/Semantically-guided-disambiguation-matching/.venv/bin/python -u -m scripts.evaluate_four_branch_localization --phase coarse --source-manifest execution_source.json
```

正式评价入口`--phase evaluate`当前配置会拒绝启动。本报告仅交付前置审计与复现，未完成用户请求的全部精定位评价；等待矩阵参考协议确认后继续同一任务。
