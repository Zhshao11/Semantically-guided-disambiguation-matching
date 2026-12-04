# 设计要求—实际实现—测试证据—剩余问题

所有测试证据为合成、固定预置权重或随机fixture，不是训练效果。函数位置见call_chains.md/code_locations.json；每条实际通过case见synthetic_test_results.json与原始JUnit。

| 组别／要求 | 实际实现 | 已执行测试证据 | 限制／审查事项 |
|---|---|---|---|
| B0真实对照 | scoring/null/feedback/locator/fit代码不改；仅adapter旁路收集状态 | test_B0_previous_core_and_adapter_exact_output_rng_and_memory_save_reload；B0 full extraction/predict sink回归；旧公共forward/loss/gradient回归 | 无真实权重/影像一致性结论；内存save/reload不是训练恢复实验 |
| B1所有有效候选先获支持 | 4×4 pair兼容性，mask贯穿max/mean，未按winner或A_first筛选 | 混合正确槽、原局部分数正确项末位的nonwinner circuit；delta与actual initial_logits核对 | 证明可达性，不证明训练后的模型学会正确利用支持 |
| B1同源不能多投独立票 | 每邻居源内max，有效源间mean；公共原relation也每源一个K+null分布 | test_B1_candidate_duplicates_one_source_vote_and_invalid_poison_no_effect；旧one-neighbor测试 | 复制候选slot不增加独立源票。任意重复“物理源行”可能仍重复计源；原生网格坐标唯一。trace对重复source_id拒绝，未擅自为任意重复输入加去重算法 |
| B1非赢家证据独立性 | 复用最后一层relation_input；无硬赢家或初始矩阵依赖 | test_nonwinner_evidence_reaches_mixed_correct_slots_and_changes_actual_scores[B1]，原参数/输入顺序回归 | h含同源/跨源学习上下文，非独立几何证明；dx/dy不是仿射不变量 |
| B2组合与随机性 | source-only确定性近远pool、最多4因子、每因子64组合；每个query候选都算 | B2混合槽、改变原局部logits不改变三角及最佳组合；既有排列等变/低rank覆盖测试 | 4因子有限覆盖；没有保证任意场景总能找到正确组合 |
| B2退化与重复 | 排除query及重复物理anchor，面积/condition/λ门限，合法组合mask | test_B2_duplicate_anchors_near_collinear_and_factor_participants；边界矩阵；masked NaN不影响 | 精确duplicate源作为query仍可存在；不是任意近重复源去重策略 |
| B2高阶支持进入消歧 | mean、第二原点矩、共享anchor冲突→有界head→初次软拟合前logits | B2 controlled circuit支持到原非赢家、actual score/choice变化；head上游非零梯度 | 非零残差高斯核不是一般仿射不变量；相关因子不当独立投票；不改这些定义 |
| B3所有合格候选复核 | 原有效K4在任何模型选择前查询，stride4/2实际cost与evidence；不是只查原赢家 | test_B3_actual_synthetic_feature_queries_nonwinners_evidence_rescores_and_reuses：手工feature map，64有效候选均查询，真实peak4进入head，15次身份提升，其中13为原正确非赢家提升 | fixture readout为预设权重，不能称为真实精度提升或训练结果；dense槽开销额外登记 |
| B3活动资格/坐标/标签 | 同一active_cv/active_xy贯穿encoding、soft/hard、feedback、8/12标签、终端；失败raw回退无资格 | test_b3_active_eligibility.py全部18项及新增失败trace两case；真实原五loss无更新反向 | 不更改8/12或loss；v3接入不代表重新批准标签/训练策略 |
| B3不重复终端定位 | terminal_once/public extract均复用已复核端点 | 本轮actual feature query test记录second_locator_calls=0；原terminal_once backend_calls=1/0测试 | native robust_affine与public OpenCV分轨；没有替换后端结果 |
| 检查点身份与无副作用 | source/candidate ID随输入重排，slot只是位置；只读旁路；默认off | permutation stable ID、B0/B1/B2 trace开关、B3失败trace开关、完整adapter开关；GT替换只影响离线统计 | 同分argmax原本受输入顺序影响，未新加tie策略；调用方必须保持身份一致 |
| 缺失正确项与终端保留 | 缺失正确raw池不能记已有恢复；新细化正确独立；选对候选与配准分开 | missing pool/newly-refined test；candidate-choice-vs-registration test；最终actual endpoint/common filter/inlier trace | 未附packet/registration不作终端/配准效果推断 |
| 公共轨边界 | 输出真实局部端点，B0/B1/B2祖先身份不假装原candidate-centered查询；公共fit只处理实际导出对应 | full extraction旧版逐bit；synthetic terminal身份、query center、实际target及common一次调用；module_v3_protocol30项 | 全链真实影像adapter尚未执行，需以后单独授权 |

## 不自行决定的研究选项

1. 若未来需要支持任意重复物理源输入，可选择在输入约束中禁止，或显式设计源身份合并；后者会改变支持计数/归一化，不在本轮实现。当前原生网格无需此变更。
2. 若要把B1支持或B2核称为一般仿射不变，需要另外改变定义并讨论预算/监督；当前报告仅陈述代码现状。
3. B0/B1/B2最后定位从单一A_hard*x出发，保留原候选祖先身份。改成逐选中候选原坐标定位会改变对照和研究因素，本轮不做。
4. B3现有活动资格及8/12标签、零末层初始化、loss和梯度机制原样保留；没有新增训练策略选择。

严格初始化阻断仍保留。本轮不重复暴露审计，不选择或实现R1/R2、不改变教师政策、不切换seen-base诊断轨。
