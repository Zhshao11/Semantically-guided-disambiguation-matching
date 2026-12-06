# support_accept：来源证据与待审查映射设计

本文件是提案，不是已实现的生产映射或拟合授权。`support_enabled=true`仍在`b2_forward`抛出`PendingResearchDecision`；不加载B1权重、不建立随机读出、不拟合参数。旧`acceptance_competition`仅保留为合成接口，不能代表完整干预。

## 1. 已补齐的训练来源证据

来源限于B2自己的第4轮所选完整checkpoint（SHA256 `4dfe84eefd14fe671b14305986e4532e83955298ef4a9704b1091e6f2d02e808`）。审计读取零步及epoch1—4参数、保存的Adam状态、训练日志和实际执行manifest；没有创建优化器或进行训练权重前向。

- 六个参数：`generator.relations.1.{left.weight,left.bias,right.weight,relative.weight,support_score.weight,support_score.bias}`。
- 原计算：`SparseRelationLayer.forward`以left/right/relative生成配对特征，support_score参与候选/null softmax；概率进入message和support，继而进入评分及原方法loss。它们不是仅存档的非活动状态。
- 初始两轮实际执行提交`ed9c435d10f4de80ffe219c1b9b46e128a36f8bf`，续训实际执行提交`29e195981cf08c798357a4428cb007809604775f`。manifest文件SHA与checkpoint身份字段相等，相关历史源码逐文件SHA与manifest相符；交付提交70bc732/7871df8不冒充执行提交。
- 每个参数在每轮均有非零`exp_avg`与`exp_avg_sq`，Adam step分别375/750/1125/1500，并有相对前轮和零步的非零变化。24条逐参数／逐轮证据包含摘要、L2、moment非零项数和优化器参数ID。
- 两份日志各750窗口，均记录generator组非零梯度，组内71个参数张量有grad。历史日志没有单独记录六参数每一步的梯度范数，不能声称每一步均非零。
- 参数变化单独不能排除AdamW衰减作用；独立记录的非零一／二阶矩提供梯度历史证据。未重新做暴露审计。

完整数值见`support_parameter_training_evidence.json`和`support_weight_audit.log`。这证明参数受过原B2训练，**不证明B1公式重组后的支持量经过接纳校准或有效**。

## 2. 既有支持公式与拟议输入

复用`candidate_support.joint_support`，使用原B2最后一层关系的输入隐藏状态（不是输出状态），以及B2自己的上述参数与原邻居列表：

`c(i,k,j,l) = sigmoid(support_score(GELU(left(h_ik)+right(h_jl)+relative(dx,dy))))`

对每个其他源查询j，在其有效候选l间取max，再对有效邻居源查询取均值，得到`s_ik∈[0,1]`。坐标差沿原规范归一化，不声称是仿射不变量。自源排除、同源候选不累加票数，沿原geometry_knn和allowed mask；无有效邻居时原公式输出0，**新增映射必须用neighbor_count==0显式令delta=0，不能把0当负证据**。不按val/test重新归一化或拟合统计。

在反馈完成、最终候选/null竞争之前，保留最佳有效候选`k*=argmax(valid candidate logits)`及其稳定ID。拟议映射只读取`s_i=s_i,k*`及其有效邻居数。无候选／无监督不是“可恢复正确候选”；无候选时delta=0并维持null。候选池、候选间排序、原反馈和首次软拟合不变；原null查询可以接纳同一个预null最佳候选，但不能改选其他身份。

## 3. 一个具体可审查的映射提案（未批准／未实现）

提议使用单调、带中心的标量映射：

`delta_i = a * (s_i - c)`，`a>=0, 0<=c<=1`。

- 输入：上节的均值支持s；不把候选编号、GT、终端误差或B1权重输入推理。
- 符号：s>c给接纳正证据，s<c给拒配证据；单调性本身是待审查的研究假设，不由原权重训练自动证明。
- 尺度：a的单位为logit，c的单位为支持值；二者**没有默认值，没有直接把支持当logit，也没有1倍等隐式尺度**。
- 归一化：只用现有有效邻居均值，不添加基于val/test的z-score／分位校准。
- 无邻居、无有效候选时显式delta=0。a=0是精确参考旁路，不用乘零后继续重算来假设逐位一致。
- 非有限支持／增量报告错误并停止，不静默转0；全无监督不更新映射，不延长预算。

若采用此提案，a/c需要**另行批准的module_train拟合**。建议固定B2模型，仅拟合这两个标量，使用预null最佳候选的原8/12px正／负标记、原有效域及监督mask；8—12px模糊区不作为二分类标签；既有query监督规则仍适用，不用最终3px匹配标签或5px SR替换。拟议目标为以原最佳候选/null分差m为offset的`BCEWithLogits(m+delta,y)`；这校准的是“最佳候选对null”的门控边际，**不是五分类softmax概率**。此目标、a/c参数化／正则化、拟合预算、优化配置和使用in-sample还是train内整组留出的校准设计均未批准；本轮没有实现或拟合。若改变该目标，需独立审查，不能包装成旧loss。

176对val未来仅按预登记开发规则使用，不自动搜索映射形式或强度。已查看的316对test禁止用于拟合、校准、选映射或决定符号／尺度。新增拟合不是免费无训练干预，需要同起点同新增预算B2对照；不得混归因于纯推理互补。

## 4. 完整下游装配设计（尚未实现）

为保持候选间排名不变，建议把“已选候选的支持证据”作用于null竞争项：

`z'_ik = z_ik`（全部候选保持原值），`z'_inull = z_inull - delta_i`。

这等价于所有有效候选logit共同加delta。delta由固定k*的支持决定，不是给各候选不同加分；因此候选排名和预null最佳ID不变。通过改变null竞争，接纳状态可以改变；不应强求最终null/accepted不变。

未来完整装配必须在原`CardinalityAffine.forward`最终反馈logits之后、softmax和硬拟合之前完成，统一执行：

1. 保存原logits／k*／支持／邻居计数／delta；生成新null竞争logits。
2. 重新计算完整softmax `p'=softmax(z')`、按原argmax与mask规则选候选或null。候选间并列仍沿原argmax顺序，不另加`>=null`人工门控。
3. 依原公式更新`selected_weight=p'[selected]*selected_valid`和one-hot hard_weights；重新计算最终硬仿射和hard_valid。最终软仿射也按新p'一致重算；**首次软拟合与已算出的反馈保持原样，不递归重做反馈**。
4. 原终端定位接收更新后的hard affine与selected_valid。新接纳查询按原规则消耗定位查询；实际查询变化必须记录，不能声称新增接纳没有计算成本。不引入第二候选输出或重复源点。
5. 本次定位端点／quality／valid→原生接纳→公共过滤→原公共full-affine RANSAC，规则不变。原生几何仍可拒绝辅助接纳的源查询。
6. delta全0直接调用原路径；未来须测试非零下logits／probability／weight／hard-fit的一致性、全无效与并列边界、正确与错误项代价。当前旧late-delta接口不具备这些性质，不能解锁运行。

与feedback_scale及selected-center严格互斥。若本设计改变软拟合的诊断语义、拟合后接纳解释或查询预算契约不能接受，应在审查时决定其他装配；不要仅改变late accepted布尔值后声称完成。

## 5. 当前阻断

权重是否实际训练：已有上述证据；共同支持的接纳映射、拟合协议及完整pre-hard-fit装配：仍待决定。训练、真实前向、val/test、测速和自动下一阶段许可全部关闭。
