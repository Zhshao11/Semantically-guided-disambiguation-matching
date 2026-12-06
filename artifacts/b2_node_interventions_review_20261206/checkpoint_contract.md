# 节点检查点契约

入口：`sdgm/b2_node_checkpoints.py:b2_checkpoints`，基于既有`candidate_mechanism_checkpoints.v1`的source/candidate/stages布局，增加`b2_node_extension`与每源`node_observations`。基础core仅在`capture_relation_input=True`时添加捕获字段，默认不开启；默认完整输出格式及随机流不变。大数组仍不导出。

## 复用字段

`pair_id`、`records[].source_id/source_xy/source_valid`、`candidates[].candidate_id/input_slot/raw_xy/active_xy/raw_valid/active_valid/raw_retrieval_score/before_score/after_score/feedback_score/rank`、`stages.before_correction/after_correction/after_feedback`、`B2_factors`、`internal_geometry.first_soft/final_soft/hard_selected`及`fit_status`保持现有身份和含义。rank/slot不是ID，invalid ID不可当有效身份。仅凭坐标近邻不允许恢复ID；有效ID重复或源ID重复直接报错。

原始张量约定：source[B,N,2]、raw_xy[B,N,4,2]、valid[B,N,4]、候选分数[B,1,N,4]、null[B,1,N,1]、choice/accepted[B,1,N]；局部操作器original/proposed/output_xy[B,N,2]、selected/attempted/engineering_valid[B,N]；公共端点[N,2]与按原source顺序关联的candidate ID。坐标为original256pixelcenters_xy，单位px。

## 新增字段

| 位置 | 内容/来源 | 未执行行为 |
|---|---|---|
| b2_node_extension | path、code_version、config_sha256、checkpoint_source、stable_identity_source、nullable_unexecuted_nodes | 来源由调用方显式传入；合成示例明确随机权重，无冒充真实B2状态 |
| core diagnostics（仅开启时） | feedback_candidate_update、feedback_null_update、feedback_scale、relation_input_for_joint_support | 默认完全不增字段；不添加parameter/buffer/state_dict键 |
| candidates[].feedback_* | 原反馈前/后分数、未缩放增量、scale、相对null的前/后margin | 只有真实原计算的量，不从两浮点分数相减来猜原增量 |
| candidates[].support_observation | status、raw、normalized、normalization、weight_source | 未观察值null；归一化沿原邻居均值，未批准映射不得生成接纳delta |
| node_observations.feedback | 完整候选/null pre/post、未缩放增量与强度、选项ID | 无GT；候选和null一起缩放。原before/after_correction不是不可逆硬选择 |
| identity_selection | 原反馈后best-valid候选（null前）稳定ID、原selected ID、rejected、与null分差 | 无有效候选时best ID和margin为null；不是最近坐标重建 |
| support_acceptance | status、辅助delta、同一绑定候选ID、接纳前后margin/accepted | 本轮只有synthetic_node_only；真实映射pending；原generator输出不变 |
| coordinate_refinement | status、original/proposed/output坐标、attempted、engineering_valid、displacement_px、fallback_reasons、coordinate_origin | 未执行值null；未选中status=not_selected；disabled无查询；失败status=fallback_original |
| native_acceptance | observed status、candidate ID、accepted、原failure_reasons | 未调用export则accepted/ID/reasons均null，不记false |
| common_filter | status、kept、reason | 未执行null；原后端只存kept索引而没有逐条原因时reason明确not_exported_by_existing_backend，不伪造原因 |
| terminal | status、fit_eligible/backend_attempted、inlier、geometry_success、geometry_status | 未执行null。后端未报告资格时仍为null；不是把“未观察”记false |

扩展trace在packet未提供时，亦把旧`final_correspondence.present/eligible/failure_reasons`及`summary.final_eligible_correspondences`的未执行占位升级为null。原全局checkpoint函数没有改变；消费新扩展的工具应识别`nullable_unexecuted_nodes=True`。实际运行且观察到拒绝时才写false。公共后端未执行时绝不把它当作终端失败。

## 精化与失败

操作器只压缩selected行，分batch、chunk逐源调用本组传入的locator，不查询未选候选。原selected mask、候选ID、评分、null、排序、旧quality及其他raw候选均由调用方保留；返回的local probability仅用于观测，不自动覆盖旧quality。disabled或0位移的坐标输出精确等于原输入。

工程失败检查：非有限端点、非有限locator probability、端点越出[0,255]、目标采样支持不完整、locator valid=false、stage4/2没有有效采样。失败恢复同一源绑定的原坐标，不删除该源、不根据GT判断、不把quality低但有限当新的工程失败阈值。窗口部分越界但既有采样mask仍允许有效输出时沿用原locator规则；并非要求81点全部有效。No-grad/eval只覆盖局部查询，退出恢复模式/参数requires_grad与RNG，检查buffer不变。没有把整个B2评分前向包进no_grad。

## GT独立层

`offline_label_flows(trace, reference_affine, candidate_radius_px=2)`只在合成示例/离线层附加raw_correct_ids、正确/错误晋升及反馈/原生/内点保留、原正确项损失。未执行下游保留值null。推理函数无reference或diagnostic_labels参数；换GT仅改变此附加层。≤2px沿旧候选诊断，不能替换训练8/12px或新协议匹配严格3/SR严格5px。

B2所选candidate ID是粗选择祖先，原终端定位是A*x中心观测；不能把保留身份直接当最终坐标正确。正确收益和错误代价字段对称保留，不只统计被保住的正确项。
