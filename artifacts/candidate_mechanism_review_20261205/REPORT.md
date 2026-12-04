# 四候选机制核对与代码审查交付

起点：`00a3b28b3e38942d7d838478ae11d6c849da96bd`，分支`codex/candidate-mechanism-checkpoints`，起始工作区干净（start_state.json）。最终完整提交由delivery_version.json及输出目录delivery_receipt.json给出。

## 结论

已按真实源码顺序核对B0/B1/B2/B3；没有发现必须改动算法、标签、loss或训练策略的明确实现偏差。本轮保留核心方法不动，补充候选身份可追踪检查点、独立GT诊断和adapter可选旁路元数据。**111项合成／单元／回归测试通过**；只证明连接、边界与实现性质，不产生真实效果结论。

真实顺序是：全K4编码/关系层→H1状态与score→B1/B2/B3证据修正→首次软拟合→几何反馈→最终软拟合→首次实际硬选择→硬拟合。B3局部复核更早，发生在编码前。机制前后的argmax是诊断选项，不是提前发生的硬选择。调用链、shape/mask、梯度与真正失去再参与机会的位置见[call_chains.md](call_chains.md)。

B1在硬选择前让每条有效候选获取其他源的候选级支持，每邻居源只给一票，无赢家/初始矩阵门控。B2用确定性source-only三角与每因子64组合为所有query候选提供支持，支持、第二原点矩与冲突实际进入修正。B3在选择前用真实LocalEvidenceRefiner对所有合格K4做局部查询；失败项原坐标仅留作来源，活动资格已消失；终端复用端点、不二次完整定位。

B0/B1/B2的成熟定位器实际查询中心为A_hard*x，最终候选ID表示粗选祖先，不能将终端正确端点直接归因为原候选中心的局部复核。B1并非仿射不变量；B2非零欧氏核并非一般各向异性仿射不变，因子也并非独立证据。均如实登记，未自动扩展方法。

## 改动范围

| 文件 | 改动与目的 |
|---|---|
| sdgm/candidate_mechanism_checkpoints.py | 新增纯观察接口；记录原身份、坐标、资格、支持/因子/局部证据、评分/排名/选项、反馈、实际终端及公共过滤/内点；dense默认关闭 |
| sdgm/candidate_mechanism_diagnostics.py | 只在末尾追加checkpoint_correctness；晋升与正确性、原正确恢复与新细化正确、候选与最终配准分开；旧diagnostic不改 |
| sdgm/module_method_adapter.py | 只新增可选checkpoint_details/sink/arrays；收集原生状态/真实查询中心/原mask；方法和过滤数学不改 |
| tests/test_candidate_mechanism_checkpoints.py | 新增36个case；混合正确槽、非赢家可达、失败/退化、身份/GT隔离、无副作用、无更新反向、旧版回归及内存保存重载 |
| scripts/check_candidate_mechanism_review.py | 运行上述及既有27+18+30项；拒绝真实影像读取/解码、磁盘权重加载和优化器构造，保存原始日志及证据 |
| artifacts/candidate_mechanism_review_20261205/* | 本报告、调用链、对照表、契约、日志、审计与版本摘要 |

核心candidate_mechanisms、candidate_support、cardinality_ablation、loss、local_refinement、native geometry、公共module_evaluation、全部configs及v3冻结产物均与起点逐文件一致（integrity_audit.json）。既有运行许可没有改动。

## 实际验证与工程限度

命令：`PYTHONPATH=. .venv/bin/python scripts/check_candidate_mechanism_review.py`。本轮在当前本地仓库CPU执行，不在zzvr运行真实实验，不是测速；pytest内部耗时不能作方法资源数据。环境见environment.json。

最终日志[synthetic_test_log.txt](synthetic_test_log.txt)、逐项[synthetic_test_results.json](synthetic_test_results.json)、原始[synthetic_junit.xml](synthetic_junit.xml)。初轮fixture失败原日志保留initial_test_log.txt.gz，已修正测试挂钩/辅助输入契约/旧版比较对象后复跑；不是改算法来通过测试。

受控固定权重B1/B2电路在16个混合正确槽源上均让原末位正确候选获得更高支持并改变实际评分；真实局部cost的B3合成图特征查询全部64有效候选，15项选项提升、13项为已有正确身份提升。预设readout权重未训练，没有用真实8对调参。结果只证明证据进入非赢家评分，不证明真实泛化。缺失正确项不记已有恢复，反馈抵消/最终身份保留及候选正确和SR分别核验。

无更新反向覆盖原五loss、B1/B2修正head上下游、B3共享评分与活动坐标8/12标签，以及零末层首次仅末层/非零末层后上游可达。B1/B2电路为隔离通路预置部分stub，其null梯度不能被误读为完整模型梯度缺失；另有既有无stub的公共梯度回归。冻结定位器/合成教师无梯度，参数与缓冲digest保持，定位器eval/requires_grad=False；详见gradient_freeze_results.json及原测试。

guard_receipt.json记录：真实影像open/decoder尝试0、磁盘权重load尝试0、优化器构造尝试0、更新0；合成反向和内存重载次数按实际计数。B0与起点完整源码的核心输出逐bit一致；三组实际extract端点与旧版一致；sink开/关packet、RNG、state一致。保存重载仅合成state的BytesIO，未构造优化器，不声称训练恢复已验证。

## 审查入口与待执行

逐项要求／证据／限制见[requirements_evidence.md](requirements_evidence.md)；字段shape/坐标/身份和GT隔离见[checkpoint_contract.md](checkpoint_contract.md)。完整参数名沿既有登记，不新增优化提案或授权，见parameter_scope.json。四组实际合成逐候选记录见synthetic_checkpoints_B0/B1/B2/B3.json；GT诊断单列offline_correctness，B0样例不附GT标签，B1样例终端未观测，B2/B3保留实际合成终端。代码和冻结文件SHA256及相对起点一致性见integrity_audit.json。

真实影像全链adapter、真实权重梯度/定位效果、真实验证/测试、训练恢复与GPU数值一致性均**未执行**；不能用合成通过替代。没有运行新的8对冒烟、module_val/module_test、官方val/test、测速或训练；未重审来源、未选择/实现R1/R2、未更改教师政策或切换历史基座轨。

严格初始化阻断继续保留，所有真实运行许可仍关闭。已完成本轮代码审查交付后停止，等待审查。
