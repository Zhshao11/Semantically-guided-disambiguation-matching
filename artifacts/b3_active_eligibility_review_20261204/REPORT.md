# B3活动候选与完整标签：审查交付

七项要求已完成。**B0／B1／B2／B3训练仍锁定，优化器构造0、step尝试0、参数更新0。** 只复跑B3历史固定8对真实训练损失前向／反向；B0/B1/B2不重复真实8对。最终验收为8对／4批，另保留一次诊断修正前同8对零更新执行，共两次B3检查，所有执行的优化器与更新计数均为0。检查结束，已停止。

## 本轮修改

| 用户要求 | 实现／证据 |
|---|---|
| 统一活动资格 | active mask在encoder/关系交互/评分和拒配之前生效，贯穿首次soft拟合、feedback、最终soft/hard拟合、aux和终端；无效logits为−inf、概率／权重为0 |
| B3完整8/12标签 | 协议`b3_active_candidates_8_12_v1`；aux/initial/final共用active标签，原geometry/recovery/distillation及归一化保留，真实五项loss反向 |
| 失败导致覆盖损失节点 | 新增评分前端点／资格前置节点、raw正确复核失败、回退坐标虚假覆盖、资格损失／净覆盖损失、细化新增正确与全部active无效等候选／唯一源统计 |
| 补合成情况 | raw正确却失败、全部active无效、raw错误细化后正确、8/12边界、歧义/null、非有限／越界、错坐标／mask拒绝、语义蒸馏与真实梯度 |
| B3固定8对复跑 | 4批完整真实五项loss反向、264冻结张量核验、模型／缓冲摘要前后相同，原始标签NPZ和梯度齐全 |
| 公共代码回归 | 公共feedback identity扩展点；B0/B1/B2从194789d历史源码逐值对比前向、loss和所有参数梯度（atol/rtol均0） |
| 版本对应 | 执行提交`3424f2ca46205466983d902cc1c0b9e17bbfe909`；执行后应用代码、配置、测试保持逐文件SHA相同，交付提交仅新增报告／证据／索引 |

[实现与标签完整协议](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/docs/b3_active_eligibility_review_20261204.md) · [核心B3代码](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/sdgm/candidate_mechanisms.py) · [新增合成测试](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/tests/test_b3_active_eligibility.py) · [诊断代码](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/sdgm/candidate_mechanism_diagnostics.py)。

## 统一资格及损失语义

活动资格为原候选有效且源点有效、定位器valid、两个stage active、端点／quality有限、端点在原图边界内且目标支持有效。它只使用推理可得信息，未加GT／距离误差门限、未新增置信阈值。

raw坐标和ID保留，失败时活动坐标仍保存raw回退位置，但candidate_valid_active=false；回退不再赋予参与选择和拟合的资格。native source_valid不因为四候选都失败而被置false。无效候选的几何反馈4维输入也置0，null汇总只用active候选；feedback_residual_px原值仍保留诊断，是否参与由mask／实际feedback_geometry明确区分。终端校验同一mask／端点后直接复用，不重复定位。

训练正≤8px，负>12px，active的8<d≤12为歧义；inactive不进任何候选标签或选择loss分母。存在positive则监督positive set；无positive但有active歧义时忽略该源选择监督；两者都无则null，包括全部active无效。null只表示**当前可用活动集合应拒配**，不是原始四候选没有正确项。

aux/initial/final三项共用上述同一套标签；geometry从同一active soft affine计算，原无效恢复／跳过geometry不改；distillation仍在GT(x)取SAR语义监督，不因候选全部无效被关闭。全部active失效时softmax只剩null，候选选择项可为0，不强求新头此时非零梯度；合成测试单独验证此时真实语义蒸馏仍可给SAR adapter梯度。

新头仍是单个零末层初始化，没有第二个零门。首个真实反向记录末层梯度；另用临时末层`.02`、**同一真实训练loss**核验上游梯度，随后完整恢复，前后状态摘要相同。这不是优化器更新，也未保存为后续训练初值。

## 测试和真实复核结果

- 本地相关测试：**91 passed**，退出码0。
- 远端Python3.10机制测试：**42 passed, 3 deselected**，退出码0；3项历史Git源码回归已在本地通过，隔离执行包没有Git历史，故不重复。
- 真实B3：同原8对／4批、同终点权重、同数据与增强、同原成熟定位器；全部批次成功，退出码0。
- 结构／context／旧128256持有对象／region／teacher／成熟定位器共6组、**264个状态张量**strict load逐值核验；全部冻结eval、无梯度，参数及缓冲摘要前后一致。
- generator＋SAR adapter的完整状态前后一致，梯度全部清空；SAR adapter与新评分末层收到真实loss有限梯度；临时测试状态上游梯度非零。
- 实际调用：teacher4次，成熟定位器chunk forward12次、候选中心4608次，终端后端8次且每对≤1；终端没有再次完整定位，256路径0。
- 仅打开锁定16张训练影像；开发／封存测试影像读取0，denied0；没有100步冒烟、正式训练或完整开发评价。

| 批 | 总loss | 蒸馏 | auxiliary | 首次选择 | 反馈后选择 | geometry |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.114447 | 0.289701 | 0.212576 | 0.205628 | 0.063593 | 0.342949 |
| 2 | 0.831898 | 0.284654 | 0.156086 | 0.160138 | 0.032809 | 0.198211 |
| 3 | 2.229806 | 0.452410 | 0.407529 | 0.406267 | 0.193514 | 0.770087 |
| 4 | 4.833230 | 0.447322 | 0.917620 | 0.899088 | 0.889687 | 1.679512 |

这些数值用于证明五项真实loss执行且有限，**不能作为方案有效或收敛证据**。没有按8对效果换样本、调阈值、改权重、扫描或补训练。

原图≤2px离线候选诊断与8/12px训练标签分开。本8对中，原正确唯一源84，复核后active正确唯一源99；原覆盖丢失51、另有66个原不覆盖源在细化后覆盖。**本固定8对没有发生复核资格失败（4608个候选均active）**，因此真实检查不能声称覆盖了“正确但复核失败”执行分支；这些分支由专门合成案例验证。资格导致的覆盖丢失计数本次为0，51个丢失明确标为有效细化移离；review_coverage_loss_cause区分失败、移离与混合，不能把评分前节点的所有损失都称为资格失败。保留原始节点数组，不据此推断实际失败概率。

这是历史固定8对接口复核，复用历史基座及原控制域／后端作节点诊断，不是新版1500/176/316严格留出效果测试，也不是新OS8044完整方法成绩。原始8对的最终成功率不作为本报告结论。

## 诊断补测和两次执行的映射

第一次执行为`d5c4d07`，8对真实loss反向成功。随后新增的两个合成断言暴露了before_support**诊断**选边未屏蔽inactive项，包括全部active无效的情况。实际推理／loss已正确屏蔽。修正了诊断logits，并区分复核失败、有效细化移离和混合原因；未改变任何推理、loss、资格阈值、模型参数或初始化。

最终以`3424f2c`复跑同8对，确保最终交付版本本身完成真实loss检查。两次执行源码差异只有诊断、对应合成测试和协议说明，逐文件SHA见[映射](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/b3_active_eligibility_review_20261204/preliminary_to_final_execution_mapping.json)；第一次完整原始证据保存在preliminary_d5c4d07。缓存比较确认八对的raw/active坐标、资格、初始/soft/hard/final矩阵、选择logits及资格／内点数组逐值相同，四批五项loss也逐值相同，见[缓存比较](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/b3_active_eligibility_review_20261204/preliminary_final_cached_comparison.json)。复核用于最终执行版本一致性，没有按8对效果调参。

## 执行／交付版本和证据

- 分支：`codex/b3-active-eligibility-review`。
- 应用实现、配置与测试固定在执行提交`3424f2ca46205466983d902cc1c0b9e17bbfe909`，远端隔离目录`/mnt/sda/zhushihao/b3_active_eligibility_review_20261204_3424f2c`。
- [execution_source.json](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/b3_active_eligibility_review_20261204/evidence/execution_source.json)包含321份执行文件的SHA；它们与执行提交Git对象和交付工作树逐文件一致。
- [version_mapping.json](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/b3_active_eligibility_review_20261204/version_mapping.json)提供执行提交、最终交付提交的确定性解析命令、tree比较命令、源码／证据包SHA。
- 最终交付提交可用 `git log -1 --format=%H -- artifacts/b3_active_eligibility_review_20261204/version_mapping.json`解析；该提交只追加报告、缓存审计工具、原始证据和索引，不改执行源码。
- 单独已授权的K4/H1从头训练快照SHA仍为`0424ec8eed3d9f2ee610ed1f270327c25538bf5d37c68cf051bae80f940d4d95`，未向其目录同步任何本轮修改。

[命令／退出码索引](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/b3_active_eligibility_review_20261204/commands_and_exits.json)、[真实8对原始日志](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/b3_active_eligibility_review_20261204/evidence/real_train8.log)、[逐批loss／梯度](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/b3_active_eligibility_review_20261204/evidence/check_B3/batches.json)、[冻结加载核验](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/b3_active_eligibility_review_20261204/evidence/check_B3/frozen_tensor_load_audit.json)、[最终receipt](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/b3_active_eligibility_review_20261204/evidence/check_B3/receipt.json)。

每对`evidence/check_B3/arrays/00..07`保留NPZ和metadata SHA绑定；每批`batch_00..03_training_labels.npz`保留positive/negative/ambiguous/null/allowed/target_set/supervised/GT位置，供核对全部选择损失共用标签。只读缓存审计核验33份下载文件、8份数组／元数据、4608个候选标签、264冻结张量及源文件版本，结果见[cache_audit.json](/Users/shihao/Documents/ChatGPT/研究内容一（重构）/Semantically-guided-disambiguation-matching/artifacts/b3_active_eligibility_review_20261204/cache_audit.json)。

```sh
# 只读缓存复核：不加载模型、不读影像、不前向、不拟合、不创建优化器
.venv/bin/python artifacts/b3_active_eligibility_review_20261204/audit_cached_evidence.py

# 检查执行与交付的应用／配置／测试差异必须为空
git diff --exit-code 3424f2ca46205466983d902cc1c0b9e17bbfe909 HEAD -- sdgm scripts configs tests AGENTS.md docs/b3_active_eligibility_review_20261204.md
```

已完成交付并停止。B0/B1/B2/B3全部训练授权为false；标签实现可调用不等于获准训练。没有重复无关路径真实8对检查，也没有根据本次8对结果调参。
