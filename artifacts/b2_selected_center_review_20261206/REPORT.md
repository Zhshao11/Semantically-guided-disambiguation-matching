# B2等预算定位中心对照与共同支持接纳设计

本轮完成`b2_selected_center_localize`：在原B2选择、评分、内部仿射和查询资格之后，只把同一次原定位的中心从`A·x`换为选中原候选坐标。直接传递本次定位的endpoint／quality／valid给原生接纳和公共出口，不追加查询，不回退坐标制造接纳。关闭精确恢复参考B2。真实运行许可全部关闭。

审查基点／起始完整提交：`53b8d562dd3dc12cefd8c59766ba169b76afed3a`；工作区起始干净。实现提交：`46ed8de23a6b3e877ac4cbeac5a57b8005868908`。最终交付映射见`delivery_version.json`，最终完整SHA另记外部`delivery_receipt.json`避免Git自引用。

## 已实现与核验

| 要求 | 实现与证据 | 边界 |
|---|---|---|
| reference／feedback保留 | 原generator／反馈数学代码没有修改；新旧adapter源码对照B0/B1/B2的packet与details完全一致，RNG一致；原scale0/1测试保留 | 完整学习反馈残差强度干预，不是几何特征单独消融 |
| 等预算中心替换 | 原query_mask不变，稳定IDgather候选中心；16源、chunk5合成例参考与变体均4次call／16源查询；两级定位仍原实现 | 中心可能导致本次valid／quality变化，属于研究因素；不增查 |
| 当次定位向下游传递 | 零位移返回候选中心；非零只改变真实端点；低quality、invalid、NaN、越界、无支持实际定位等走原native拒绝并进入公共失败处理 | 不借参考路径旧quality或坐标fallback获得接纳 |
| 上游与身份隔离 | pool、final_logits、selected ID/valid/weight、内部hard affine不变；混合槽位、候选重排ID关联均核验 | 未选候选不再查询；最终ID是粗候选祖先，不声称最终端点等于粗坐标 |
| 冻结与无副作用 | eval/no_grad定位，无参数／buffer变化，恢复混合模式与requires_grad，RNG一致；B2下游评分梯度仍存在 | 仅合成随机模型／特征；没有训练权重前向 |
| 来源与兼容性 | B2 epoch1—4严格加载、状态摘要相等；六个关系参数每轮moment与变化证据；零新增模型键／参数 | 没有跨B1/B3迁移；形状相同不被当作跨系统语义兼容 |
| 公共协议冻结 | 25份冻结文件逐SHA核验，独立指标核心与原配置SHA核验；四配置所有permissions=false | 数据1500/176/316不变，test已查看事实保留 |

实际执行的合成／回归：**164 passed，0 failed，0 skipped**，24项新增中心／梯度测试，31项前轮B2节点测试及109项相关回归。原始`combined_tests.log`、JUnit及逐项`synthetic_test_results.json`随附；本轮未重复整套机制审查。不同的完全一致检查使用rtol=0/atol=0或结构摘要一致；已知人工仿射公共恢复检查atol=1e-5px/rtol=0，旧回归各自保留原明示容差，没有放宽。

开发首轮有1项测试期望错误：人工构造hard_valid=true且hard matrix=NaN，旧实现本来就抛finite-matrix错误；已将测试改为要求两中心策略同样显式报错且均不查询，没有修改方法去接纳该不一致状态。首轮原日志保留在development_logs；最终164项全通过。

## support_accept的当前结论

六个B2自身关系参数确实参与原关系计算，并有epoch1—4累计375/750/1125/1500步Adam状态、非零一二阶矩及逐轮参数变化。实际执行manifest SHA与checkpoint身份对应，相关历史源码摘要匹配。证据见`support_parameter_training_evidence.json`；不能据此宣称B1 sigmoid/max/均值重组公式已在B2中校准或有效，也不能声称每一步单参数梯度均非零。

`support_accept_design.md`给出待审查的具体映射`delta=a(s-c)`、符号／单位／无邻居归零、module_train拟合提案，以及最终null-logit竞争→softmax→weight→最终软硬拟合→定位／native／公共链的一致装配。a/c无默认值，未拟合、未实现生产映射。拟合目标、预算及校准设计仍待批准；旧late-delta接口不等于完整干预。support启用仍抛PendingResearchDecision。

## 交付入口

- [四路径调用链与代码位置](call_chain.md)
- [检查点身份／坐标／当次quality契约](checkpoint_contract.md)
- [共同支持来源及映射提案](support_accept_design.md)
- [逐组件参数／moment证据](support_parameter_training_evidence.json)
- [协议冻结绑定](protocol_binding.json)和四个`b2_*.json`
- [测试原始日志](combined_tests.log)、JUnit、逐项汇总及权重审计日志
- `source_integrity.json`记录相对基点的改动／保护文件摘要，`artifact_manifest.json`记录交付文件SHA。

没有加载真实影像、没有构造优化器／更新参数、没有训练、真实验证／测试、测速、阈值搜索或重选模型；没有再次打开316对测试，没有转向基座重建或重做暴露审计。没有真实数据上的效果结论。原B2和feedback等效性仅由本轮实际运行的合成／回归支持；新中心路径真实影像adapter及真实效果尚未验证。资源测量not_measured。完成交付后停止，等待代码审查，不自动进入下一阶段。
