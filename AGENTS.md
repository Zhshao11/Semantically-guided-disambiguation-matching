# 本项目实验协议（用户于2026-12-04确认）

- 完整方法训练与评价遵循 `/Users/shihao/Documents/ChatGPT/实验对比/outputs/可迁移评价协议与OSdataset配置/OSdataset_256实验配置_v1.json` 和同目录 `光学SAR配准评价协议_v1.1.md`。不得默默复用旧7912视图、17×17网格、≤3px或旧后端口径作为新规范结果。
- 官方test1696对封存，只在完整方法训练完成、按官方val选模且部署形态冻结后作最终评价。模块设计、调参、训练、验证、内部测试和测速不使用官方val/test影像。
- 模块的train/val/test全部从官方train8044条中抽取并保持整父组。当前按训练1500对、沿原8044:952:1696比例取验证176对和测试316对，共372/44/78父组，其余6052条不参与本版。配置和协议位于 `/Users/shihao/Documents/ChatGPT/研究内容一（重构）/outputs/module_validation_protocol_20261204_v3/`；使用v3，之前260对v1和全8044划分v2草案均未运行且已废止。
- 整组隔离、原始重复保留、pair ID/原plan顺序和保存矩阵保持一致。模块角色由membership sidecar定义；原记录split=train不代表module_val/test可进入训练。
- 重新划分不能消除既有权重的数据暴露。旧K4/H1已在旧train上训练；复用它时单列seen_base_module_diagnostic，不宣称本次train内留出是基座未见数据。严格留出需审计初值、教师、统计拟合、校准和选模来源。
- 模块精简指标默认SR@5px为主、SR@3px为次（均严格<），独立16×16探针RMSE中位/P90、完整失败分母、主SR及配对父组CI。候选诊断半径与训练标签是不同定义，B3活动资格和8/12px完整标签按用户后续指令实现并仅做零更新审查，B0/B1/B2/B3训练仍锁定，不因损失接口可调用而批准优化器或训练。
- 配置生成本身不授权执行训练或评价；遵循用户后续任务授权。模块预算可独立锁定，不能通过改变数据划分挑结果。旧实验记录保留原口径。
- 用户于2026-12-05要求后续主要报告八项：SR (%)、NCM、Recall (%)、Precision (%)、RMSE (pixel)、Params、FLOPs、Speed；新增契约见 `docs/eight_metric_supplement_20261205.md`。SR严格RMSE<5px；NCM/Precision主用严格3px并另附5px。用户指定NIM=初始匹配中误差<3px且目标坐标精确去重后的数量，Recall=NCM3/NIM（不是通用可见源点召回率；NIM0标无定义、>100%不截断）。RMSE均值另列并保留原中位/P90；总Params含冻结教师，FLOPs/Speed披露完整scope与缺项。八项报告不改变数据隔离、原选模、训练预算或真实运行许可；历史补测单独登记新增观察，不覆盖原记录。
- 用户于2026-12-05明确授权新的无教师B0/B1/B2/B3全组件从头训练，且已批准“公共shared_refinement_loss训练本组定位器＋B3当前权重eval/no_grad复核”的连接。仅本轮v3 train1500、engineering_zero8和val176可读，四组各2epoch/3000呈现；module_test及其他数据/旧或外部权重/DINO/语义蒸馏/额外阶段仍禁用。具体入口、优化值与审计见docs/no_teacher_four_group_20261205.md。该明确授权优先于早前审查轮的“训练锁定”；不再以旧权重暴露阻断本全新初始化，不为同一训练连接重复请求批准。
