# 四候选机制：代码审查交付

已实现 **B0 原4×1继续训练对照、B1候选共同支持、B2仿射高阶共识、B3四候选先精细复核后选择**。四组推理入口独立；均只保留一个全局仿射解释，每源点一个候选或拒配，原终端后端最多调用一次。

**本轮结束于代码审查交付：优化器对象0、参数更新0；没有100步冒烟、正式训练、完整952开发评价或封存测试。** 单元测试和8对检查证明工程链路及数值契约，不证明机制有效。

## 审查入口与版本

- 分支：`codex/candidate-mechanisms-review`。
- 固定代码／证据提交：`e211f59a6e5d74cfbc99f86dbc69810ad9801561`；相对历史交付 `be31918c214f8ed1ffa0af7c8158eb4f7db26e09` 审查。
- [完整实现审计、四组数据流、形状／坐标／梯度契约](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/docs/candidate_mechanisms_review_20261204.md)。
- [核心入口：MechanismAffine / mechanism_forward / terminal_once](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/sdgm/candidate_mechanisms.py)。
- [B1支持与B2因子](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/sdgm/candidate_support.py)。
- [原K4/H1仅新增的评分扩展点](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/sdgm/cardinality_ablation.py:138)。
- [零更新检查driver](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/scripts/check_candidate_mechanisms.py)、[诊断导出](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/sdgm/candidate_mechanism_diagnostics.py)、[合成测试](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/tests/test_candidate_mechanisms.py)。
- [四组完整配置与未来草案](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/candidate_mechanisms_review_20261204/protocol.json)。

历史正式执行提交为 `822a791985982a5485a7bc85ee64724c58a346f6`；同一5000步终点 SHA256：`1ddeb5b8f88f5978edef98d53a04c6bb6d858a4fc1c1db4dc619e9c32cd7ae6b`。新组不继承旧优化器或采样器。原冻结结构、context、region、teacher、旧128/256对象、成熟64/128定位器六模块、264状态张量逐项 strict load核对。

工作开始时项目分支 `codex/four-branch-affine` 干净，HEAD=be31918；没有覆盖或回退已有修改。新增审查分支。既有源码只修改 `sdgm/cardinality_ablation.py`，增加无参数identity评分扩展点和诊断；既有损失、候选生成、成熟定位和后端源码均未改。其余实现为新增文件。最终报告／索引提交只追加文档与交付索引，代码版本以以上固定提交为准。

## 方法实现与审查重点

| 组 | 实现 | 重点 |
|---|---|---|
| B0 | 原K4/H1原数学行为，公共诊断接入 | 未来额外训练的必需对照；不能用历史556/952替代 |
| B1 | 复用原最后一层关系兼容性参数；每邻居全部候选取max，再跨有效源邻居取均值，直接有界修正首次评分 | 无原选择概率门控；低排名候选有直接支持路径；不是第二套完整图网络 |
| B2 | source-only最多4个合格三角形，每因子最多64锚点组合，重心残差噪声归一化，因子内max/因子间均值 | 原图px；共享锚点冲突显式输出；组合数与相关因子不当独立票 |
| B3 | 成熟冻结定位器原生K4中心复核；活动坐标重采描述/语义/关系读出，后续soft/hard/feedback一致 | 不依赖仿射方向尺度；直接复用端点；失败保留raw与ID，终端资格要求refine_valid |

B1/B2/B3新评分头分别增加4193、4257、4577参数；单个零末层初始化，不叠第二个零门。首个反向末层非零、上游零符合此初始化；独立临时非零测试状态证实上游可达后完整恢复参数，未持久化为实验初值。B1/B2正常零初始化下回归B0；B3活动坐标已改变，故激活态不要求回归B0，显式bypass才回归。

## 零更新验收

- 本地相关合成／回归 **69 passed**，退出码0；远端Python3.10新增机制 **27 passed**，退出码0。
- GPU6四组分别运行相同8对锁定训练样本、4批/batch2；每组退出码0、终止状态passed_and_stopped。
- 公共generator/SAR adapter摘要四组一致、原候选与采样指纹四组一致；旁路与原终点逐值一致。
- 每组六模块264张量加载完全一致；冻结参数、缓冲、eval模式和无梯度状态保持不变；全部模型状态前后相同，梯度清空。
- 实际backend hook：四组每组8次，每对1次；B3终端阶段没有第二次完整定位。
- 每组只解码指定8对的16张训练影像；开发／封存测试读取0，denied0，256路径调用0。
- 缓存只读审计核验32份NPZ及其metadata摘要、端点摘要、公共输入、记录数、资格／内点维度；不加载模型、不读影像、不前向、不拟合。

[测试与执行命令、退出码和原始日志索引](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/candidate_mechanisms_review_20261204/commands_and_exits.json)；[缓存独立审计](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/candidate_mechanisms_review_20261204/cache_audit.json)；[源文件与运行后诊断差异说明](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/candidate_mechanisms_review_20261204/final_vs_execution_source.json)。

## 8对资源记录

| 组 | 可训练参数 | 实际有效候选中心查询数 | 合格因子数 | 前向ms/对 | 终端ms/对 | 峰值allocated MiB |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 627434 | 820 | 0 | 171.8 | 19.1 | 475.5 |
| B1 | 631627 | 820 | 0 | 165.9 | 19.0 | 520.9 |
| B2 | 631691 | 820 | 4608 | 519.5 | 19.5 | 482.6 |
| B3 | 632011 | 4608 | 0 | 267.5 | 13.4 | 490.2 |

B3共4608个候选中心，mature locator chunk forward12次（每批144源点分3块，K4），每中心内部两级查询；B0/B1/B2共820个已接受源点的单中心查询，chunk forward21次。没有仅按配置名称声称查询预算相同。B2共4608个合格三角形，组合预算每因子最多64。

环境：Python3.10.20、PyTorch2.11.0+cu128、RTX5090物理GPU6、UUID `c32175d3-7e65-83aa-a3f6-fb85fe6a6c17`；原FP32／float64拟合、无AMP/TF32。

这些是**无预热、共享GPU不同时段、零更新工程检查**。前向含encoder/候选/teacher/机制，终端含原下游；排除GT/解码/落盘以及额外回归／梯度探针计时。峰值覆盖整批检查，含驻留基座对照、反向和临时梯度探针，不是纯部署峰值，也没有驻留AdamW。不可据此宣称B1更快、训练成本相同或机制提升配准效果。

## 数据与阶段示例

每组的 `evidence/checks_v2/B*/per_pair.jsonl` 共8行；每对对应 `arrays/00..07/candidates.npz` 与metadata。保留原/活动坐标、候选/源ID、raw分数、各节点logits/rank/choice、B1逐邻居支持与空间位置、B2三角形/组合/冲突、B3两级窗口/prob/有效性/端点、soft/hard/first仿射、公共控制域、终端资格和内点mask。

[示例B1第1对元数据](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/candidate_mechanisms_review_20261204/evidence/checks_v2/B1/arrays/00/metadata.json)、[B2第1对元数据](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/candidate_mechanisms_review_20261204/evidence/checks_v2/B2/arrays/00/metadata.json)、[B3第1对元数据](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/candidate_mechanisms_review_20261204/evidence/checks_v2/B3/arrays/00/metadata.json)。完整数组仅导出train8；未来大规模默认只导出固定监测8对数组，其余聚合，扩容须显式配置。

严格恢复统计已通过缓存离线重算：所选同一candidate_id在raw中已≤2px、基座未选对、当前active仍正确，才计“恢复原正确非赢家”。原v2统计采用源点内存在raw正确项的较宽定义；**原记录未改写**，纠正结果保存在cache_audit的derived_recovery，最终诊断代码也使用身份级定义。另增加可关闭诊断的no-op接口和scalar日志detach，不改推理、损失、查询或拟合。最终核心模型/支持/定位适配代码与真实运行摘要逐文件一致，诊断及记录层差异逐项归档；远端最终合成测试针对最终源码运行。

初次B0曾在补齐终端定位数组和总查询计数之前完成一次同train8的零更新检查；其原日志、receipt和源码manifest单列preliminary_B0保留。正式验收表使用v2四组，未用初次结果调参，未进行额外训练。

## 待审查事项与明确未实现范围

1. **标签协议未锁定。** 原训练正8/负12px、请求的离线候选2px、最终配准3px不可混用。你选择保留接口待审查，故B3训练损失默认PermissionError。本轮B3只做标明非训练目标的无标签梯度可达性探针；B0/B1/B2在raw坐标上检查原损失。B3活动坐标下aux/initial/final标签、歧义带与拒配语义需一起确认。
2. B3保留raw检索logit作为来源证据，但描述/语义改采活动位置；失败复核保留raw候选，评分可选择失败项，终端再因refine_valid拒绝。需要审查这种可解释的失败路径是否符合未来实验意图。
3. B2仍可能偶然一致；平均因子与冲突统计不等于全局一致性优化，不宣称概率独立。pool/面积/条件数/重心上限/sigma均是工程初值，未扫开发集。
4. `pointwise_only`、`shuffled_relation`、`independent`、`winner_only_matched_budget` 只预留开关并显式抛NotImplementedError，尚未实现、未运行。
5. 未来train/evaluate/resume只准备配置、状态schema、身份校验与入口守卫；完整未来执行driver尚未实现，不能自动开跑。lr/wd为null，优化设置/预算/标签需审查后锁定；四组未来新建优化器、同数据日程、比较B1/2/3 vs新B0。历史556/952仅背景参考。

## 复核和停止

```sh
# 在本地项目根目录，只读缓存复核（无模型/影像/前向/拟合）
.venv/bin/python -m scripts.report_candidate_mechanisms

# 合成测试（无优化器）
.venv/bin/python -m pytest -q tests/test_candidate_mechanisms.py tests/test_cardinality_ablation.py tests/test_cardinality_4x1.py tests/test_four_branch_localization.py

# 未来草案预览（不训练）
.venv/bin/python -m scripts.plan_candidate_mechanisms --config configs/candidate_mechanism_baseline_continue_20261204.json --phase plan
```

远端隔离目录 `/mnt/sda/zhushihao/candidate_mechanisms_review_20261204`；本地源码/证据无需覆盖远端主仓库。四组零更新检查已结束，交付后停止。需要代码审查无阻断问题并收到明确训练授权后，才可补齐和锁定未来训练执行协议。
