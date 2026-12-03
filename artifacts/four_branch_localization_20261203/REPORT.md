# 冻结四分支逐分支接入成熟64→128定位：952对正式评价

**正式评价已完成并停止。四个分支净成功数均增加，但每个分支都有原成功样本被损坏；尾部误差没有同步改善。** 本次不训练、不调参、不重选权重、不融合、不竞争或选择唯一输出。未读取封存测试，未额外评价其他生成器。

## 主表：处理前后成功与有效率

分母固定952对／238来源组；公共17×17控制点及其source-native∩GT-target-native有效域完全相同；GT投影RMSE以原生256像素计，成功判据严格沿用 **≤3px**。定位或后端失败计失败，不回退粗变换；四槽编号固定。

| 分支 | 粗成功数／率 | 处理后成功数／率 | 失败→成功 | 成功→失败 | 净增 | 最终有效 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 337/952 (35.40%) | 407/952 (42.75%) | 90 | 20 | +70 | 952/952 (100.00%) |
| 2 | 536/952 (56.30%) | 572/952 (60.08%) | 74 | 38 | +36 | 951/952 (99.89%) |
| 3 | 500/952 (52.52%) | 542/952 (56.93%) | 85 | 43 | +42 | 951/952 (99.89%) |
| 4 | 445/952 (46.74%) | 496/952 (52.10%) | 92 | 41 | +51 | 949/952 (99.68%) |

其他配对状态与预定来源组重采样：

| 分支 | 成功→成功 | 失败→失败 | 成功率变化pp | 配对来源组95%区间pp |
| --- | --- | --- | --- | --- |
| 1 | 317 | 525 | +7.353 | [5.147, 9.559] |
| 2 | 498 | 342 | +3.782 | [1.681, 5.987] |
| 3 | 457 | 367 | +4.412 | [1.891, 6.828] |
| 4 | 404 | 415 | +5.357 | [2.941, 7.671] |

重采样单位为238个完整来源组，seed=2026112904，重复2000次，2.5／97.5百分位区间；四分支与集合使用同一组抽样索引，索引SHA保存在summary.json。区间仅反映本次固定模型下的来源组抽样不确定性，未做多重比较校正，不证明跨训练种子或地理独立稳定性。

## 误差统计与配对变化

无效变换无可定义的有限投影误差。下表同时给可用子集均值和“无效视为+∞”的总体分位数／总体均值，避免静默剔除失败。粗阶段全部952有效；最终有0／1／1／3个无效。

| 分支 | 阶段 | 可用N | 可用均值px | 总体均值px | 总体中位px | 总体P90px | 总体P95px |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 粗 | 952 | 4.225 | 4.225 | 3.609 | 7.177 | 8.770 |
| 1 | 64→128＋原后端 | 952 | 3.938 | 3.938 | 3.357 | 7.209 | 8.766 |
| 2 | 粗 | 952 | 3.122 | 3.122 | 2.832 | 5.128 | 6.084 |
| 2 | 64→128＋原后端 | 951 | 2.936 | +inf | 2.487 | 5.034 | 6.387 |
| 3 | 粗 | 952 | 3.209 | 3.209 | 2.917 | 5.283 | 6.028 |
| 3 | 64→128＋原后端 | 951 | 3.016 | +inf | 2.643 | 5.325 | 6.308 |
| 4 | 粗 | 952 | 3.505 | 3.505 | 3.096 | 5.806 | 6.826 |
| 4 | 64→128＋原后端 | 949 | 3.295 | +inf | 2.900 | 6.077 | 7.071 |

双阶段均有效子集的误差变化定义为“处理后−处理前”，负数为改善；其分母明确列出，不能替代952总体成功率。误差改善／恶化以1e-4px为相等容差。

| 分支 | 共同有效N | 差值均值px | 差值中位px | 差值P90px | 差值P95px | 改善／恶化／相等 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 952 | -0.287 | -0.324 | 0.482 | 0.790 | 683 / 269 / 0 |
| 2 | 951 | -0.183 | -0.207 | 0.557 | 0.926 | 618 / 333 / 0 |
| 3 | 951 | -0.189 | -0.245 | 0.648 | 0.972 | 631 / 320 / 0 |
| 4 | 949 | -0.197 | -0.269 | 0.616 | 0.995 | 641 / 308 / 0 |

四分支可用误差均值与中位数改善；最终总体P90分别为7.209、5.034、5.325、6.077px，P95分别8.766、6.387、6.308、7.071px。分支1的P90略变差；分支2—4的P95变差，不能仅凭成功数增长声称所有误差区间均获益。

## 集合覆盖附表（离线上界）

| 粗任一成功 | 处理后任一成功 | 共同成功 | 新增成功 | 丢失成功 | 共同失败 | 净增 | 变化pp／95%区间 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 601 | 657 | 572 | 85 | 29 | 266 | 56 | +5.882 [3.674, 8.193] |

即601/952（63.13%）→657/952（69.01%），新增85、丢失29。它只是四槽任一成功的**离线集合覆盖**，不是融合效果、单输出成功率或部署最终配准性能。没有根据GT在推理中选分支。

## 失败与阶段归因

| 分支 | 完成局部查询对数 | 满足拟合数量资格 | 主后端调用 | 拟合成功／最终有效 | 非有限输出 | 最终有效但>3px | 后端失败 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 952 | 952 | 952 | 952 | 0 | 545 | {} |
| 2 | 952 | 952 | 952 | 951 | 0 | 379 | {"insufficient_robust_inliers": 1} |
| 3 | 952 | 952 | 952 | 951 | 0 | 409 | {"insufficient_robust_inliers": 1} |
| 4 | 952 | 952 | 952 | 949 | 0 | 453 | {"insufficient_robust_inliers": 3} |

所有分支每对都完成定位并具有≥6条拟合资格对应。最终无效仅有5个分支输出：分支2一例、分支3一例、分支4三例，原因均为原后端`insufficient_robust_inliers`；无非有限输出，无静默回退。它们均来自粗阶段本已失败的样本。原成功→失败的20／38／43／41例全部仍产生有效变换，但GT误差超过3px，因此损坏主要表现为有效结果的坐标偏移与重拟合变化，而不是运行失败。

| 分支 | 原接受源点／实际查询 | 64级窗口active | 128级窗口active | 最终局部有效 | 后端输入对应 | 后端内点 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 84248 | 84244 | 84244 | 84244 | 44139 | 32340 |
| 2 | 84844 | 84843 | 84843 | 84843 | 45333 | 33556 |
| 3 | 84670 | 84670 | 84670 | 84670 | 45298 | 33473 |
| 4 | 82187 | 82186 | 82186 | 82186 | 44111 | 32580 |

这些对应计数与对级成功率不同；每源在每分支最多一条对应。128级active不等于最终有效，最终有效不等于quality／几何筛选资格，资格不等于鲁棒内点。所有独立mask与原坐标均保存于952份NPZ中。

为观察局部证据本身，以下在每分支相同的“原接受源点∩GT映射在256范围内∩最终局部有效”对应集合上比较点误差均值。这不是17×17变换评价；该诊断未另行认证GT目标native支持或跨模态可见性，不能直接替代配准主指标。

| 分支 | 共同对应数 | 粗仿射查询点均值px | 64级后均值px | 128级后均值px | 原选中候选均值px |
| --- | --- | --- | --- | --- | --- |
| 1 | 79607 | 3.559 | 4.209 | 4.193 | 5.924 |
| 2 | 80710 | 2.723 | 3.647 | 3.642 | 5.396 |
| 3 | 80720 | 2.800 | 3.699 | 3.691 | 5.416 |
| 4 | 78243 | 3.015 | 3.841 | 3.829 | 5.440 |

从该共同点集合看，64级查询后平均点误差反而高于粗仿射投影初始化，128级仅有小幅恢复；整条链的最终成功率仍上升。这说明不能把最终收益全部归因于“定位网络逐点更准”：局部证据、quality／几何筛选与鲁棒重新拟合共同作用，部分局部漂移也会损坏已有好结果。本轮未新增stage-only拟合消融，不对各阶段因果贡献作进一步结论。

### 固定终端资格的重新拟合诊断

| 分支 | 原始粗成功 | 原候选坐标＋同终端mask/quality＋原后端成功 | 定位后坐标＋同后端成功 |
| --- | --- | --- | --- |
| 1 | 337 | 277 | 407 |
| 2 | 536 | 298 | 572 |
| 3 | 500 | 294 | 542 |
| 4 | 445 | 283 | 496 |

该中间诊断共另行调用3808次原后端：固定最终选择mask及定位后的quality权重，仅将后端目标坐标替换回生成器原选中的候选坐标。它不是独立无定位流程，因为资格／权重来自定位后；也不是仅在粗仿射投影坐标上做重拟合。完整保存了原始选中坐标、实际仿射查询初始化和两级细化坐标。该诊断不能把全链差异全部分解为定位网络的因果增益，成本单列，不混入主推理时长。

## 接口、权重与参考来源

- 本轮实际运行提交：`e1c5f19bfe21736e6d0aa855b6408462bf1014c8`；只读汇总提交：`09a4e91`。模型、候选、损失、拟合及旧定位数学文件相对原交付不变，差异只在外部包装、执行、审计和配置。
- 原正式训练实际代码：`975e9de449b2a24202ba8ff7da6a7d2a922acd8a`；交付：`88cef517cff8be4eaa2f4bd429f58fe851ddbf94`。
- 固定终点`endpoint_5000.pt` SHA256：`7ef7e3972ede4e202a4c8ce8e8842ebe1634ae02f45ce0a2615a6a96c5183697`。严格加载四分支生成器及SAR语义适配器；结构、上下文、区域候选、DINO等加载原正式指定来源，全部eval／无梯度。
- 成熟定位器：`sdgm/local_refinement.py:LocalEvidenceRefiner`，实际stride4的64×64→stride2的128×128特征，非共享128→256。旧head来自`reports/matching_foundation_20261129/training/shared_refiner.pt`，真实2000步、配置相同、18项状态strict加载，SHA `67c97608d8251a22435ebfd1c83ae0f2fa566a0ae38f6e9658cfc1657ffd3b68`。没有未训练层或随机参数参与。
- 每槽使用同一份锁定矩阵`A_h`及原生成器接受mask，局部中心为`A_h*x`；源码中重建输出只做容差核验，实际初始化覆盖为参考文件值。源点不移动；64后first只进入同槽128；没有隐藏循环状态或跨槽坐标交换。固定K=1，每源最多一条对应。
- 窗口及估计器：原16px半径/4px间隔→4px半径/1px间隔，两级均81点；温度0.1，tanh残差上限0.5px，原quality≥0.5及8px几何gate。每槽仅以自身一个hypothesis调用原选择函数的分支内LS；不存在分支间竞争。
- 后端：原`robust_affine`，2048提案，3px内点阈值，至少6内点，源三角面积≥32，线性奇异值范围0.1—10，3轮IRLS，源bbox面积≥0.05×255²；每次私有种子2026112902，无跨槽随机状态污染。完整值见锁定matching_foundation配置与执行源码摘要。
- 原像素中心(x,y)，source光学→target SAR，位移与仿射平移以原生像素计；64图stride4偏移1.5，128图stride2偏移0.5，align_corners=False、零填充、旧native支持规则保持不变。

**粗矩阵参考明确标记为：冻结5000步终点权重、本轮只读重放生成的粗矩阵。** 生成代码`898dea5d6bc1ae63f2270571169bbe580fe909f5`，前置交付`2b86156142f7ad2bc7414028cf464143842ddacc`；锁定文件：

`run/coarse_replay/pairs.jsonl` SHA256 `be626334ccb03d598878a1124a51e666eb70181070ba61e6455e12813d03b1de`。代码／配置／检查点／输入候选和公共评价域摘要均保留。正式评价的前指标及后初始化使用这同一份矩阵和有效标记，逐对数组核验为精确一致；配套分支选边不重采样、不重排，重建后输入摘要及原接受源点数与归档相符，实际mask和坐标已一起存档。

**归档限制仍保留：历史矩阵未保存，无法证明本轮补存矩阵与历史未保存矩阵逐元素相等。** 前置已核对952对误差、有效性、成功标记、候选及评价域摘要，最大误差差异1.618786×10⁻⁵px，在既定atol1e-6／rtol1e-4容差内。用户已明确接受以补存矩阵建立可追溯配对参考；本轮没有重复已有21项检查或独立粗复现，也没有覆盖旧归档。

## 测试、冻结与运行审计

沿用已通过的14项包装专项／21项组合检查：跨尺度坐标、初始化依赖、分支隔离和置换、全无效／图外／支持不足／退化／拟合失败、GT隔离、单分支原调用回归、冻结。它们没有因本次确认而重复运行。新增3项纯只读统计测试仅检查配对状态、来源组重采样和投影误差，不构建优化器、不执行模型。授权后仅做执行入口lint和语法检查。

独立汇总逐个验证952个NPZ摘要、锁定矩阵与实际查询关系、生成器接受mask与定位输入、后端资格是局部有效且quality≥0.5的子集、内点是后端输入子集，并从保存矩阵／GT／同一控制域重算全部粗／最终／条件重拟合误差与成功标记。959份运行文件字节数／SHA与服务器一致，粗参考未变。

所有参数及缓冲状态的运行前后完整摘要相同；每批检查eval、requires_grad=false、grad=None。未创建优化器、未反向、更新0。主链3808次独立后端调用，条件诊断另3808次；预热2对另有8次主拟合与8次诊断拟合，均排除正式952对计数和时长。教师总477批（预热1＋正式476），旧定位器8898次chunk调用（预热16次，正式8882次）。服务器源码摘要前后不变，原仓库干净，正式进程已确认退出。

## 全四分支成本

| 项目 | 测量值 |
| --- | --- |
| 一次完整四槽推理均值（批2按对摊销） | 142.683ms/对 |
| 中位／P90／P95 | 110.910 / 278.229 / 301.850ms/对 |
| 完整952对主推理总时长 | 135.834s |
| 条件重拟合诊断额外时长 | 35.769s |
| 参考/GT一致性检查额外时长 | 2.204s |
| 峰值CUDA allocated | 221.473MiB |
| 执行条件 | RTX5090 cuda:6，固定UUID；FP32，无AMP/TF32；CPU2线程，batch2；预热2对 |
| 共享与分支执行 | 编码、候选、语义和定位投影共享；每图四槽依次独立定位／筛选／拟合 |

GPU同步计时。主范围包含冻结编码、既有A/R候选、语义、四分支生成及全部四槽定位／主几何拟合；不是只报单槽增量。排除解码、GT评价、文件落盘和单列的条件诊断后端；主函数内部保留必要张量搬运/对应拼装开销。峰值为本进程PyTorch allocated，包含装载模型和评价张量，非nvidia-smi整机占用或独立定位器显存；共享GPU负载可影响时延。按批2摊销，不等同于单图batch1延迟。

## 结论与停止

四个分支在固定952对上均净获益，分支1净增70最多；但损坏20／38／43／41个原成功样本。直接运行／支持失效很少，五个最终无效出现在鲁棒内点阶段；主要残余问题是有效变换仍超过3px及尾部误差，局部点诊断提示64级证据查询可能引入偏移。不能把最终增长全部归因于定位网络，也不能保证每对都改善。

本轮结果代表固定四槽分别经过成熟64→128及原几何流程后的表现。没有融合、唯一最终输出、定位器训练或后续调参。数据GT仍基于名义共注册加人工扰动，3px是该协议判据，不能认证真实地理定位精度；来源组隔离不等于地理隔离。完成评价、审计与交付后已停止。

## 交付文件与复现

- [接口与权重审计（前置）](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/docs/four_branch_localization_interface_20261203.md)
- [完整锁定配置与参考SHA](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/run/evaluate_locked_config.json)
- [完整运行提交及源码SHA清单](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/run/evaluate_execution_source.json)
- [相对正式训练交付的代码差异](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/evaluate_vs_formal_delivery.patch)
- [实际权重来源与冻结摘要](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/run/evaluate_initial_receipt.json)
- [沿用21项检查日志](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/checks/preflight_tests.log)
- [新增3项只读统计测试](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/checks/summary_tests.log)
- [独立核验日志](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/checks/completed_audit.log)
- [锁定粗矩阵与粗结果](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/run/coarse_replay/pairs.jsonl)
- [前置粗阶段逐对复现凭据](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/run/coarse_replay/receipt.json)
- [952对处理前后及阶段状态完整记录](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/run/evaluation/pairs.jsonl)
- [952份阶段坐标／掩码／内点NPZ](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/run/evaluation/arrays)
- [主表／误差／区间／阶段／成本结构化统计](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/analysis/summary.json)
- [逐对成功状态转移表](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/analysis/transitions.jsonl)
- [冻结／0更新／正式调用计数](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/run/evaluation/completion.json)
- [服务器原始文件SHA与停止凭据](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/remote_evaluate_hashes.json)
- [下载一致性核验](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/evaluate_download_verification.json)
- [原始执行日志](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/four_branch_localization_20261203/evaluate.log)

实际服务器独立目录：`/mnt/sda/zhushihao/four_branch_localization_20261203_e1c5f19`。运行命令（已完成，不追加执行）：

```sh
/mnt/sda/zhushihao/Semantically-guided-disambiguation-matching/.venv/bin/python -u -m scripts.evaluate_four_branch_localization --phase evaluate --source-manifest execution_source.json
```

源码归档在该提交，reports/external指向既定只读权重，正式终点指向原独立训练目录；coarse_replay参考文件必须匹配配置SHA。纯只读复核命令：

```sh
.venv/bin/python -m scripts.summarize_four_branch_localization --root artifacts/four_branch_localization_20261203
```
