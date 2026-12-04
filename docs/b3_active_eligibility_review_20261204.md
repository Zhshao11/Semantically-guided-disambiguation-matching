# B3活动资格、完整标签与零更新复核：执行协议

用户明确要求B0/B1/B2/B3继续锁定训练，不创建优化器。此次只实现资格、标签、诊断、合成回归及B3历史固定8对真实损失前向/反向，固定提交后停止。独立远端K4/H1从头训练快照不受本分支修改影响。

## 一个活动资格贯穿全链

`candidate_valid_active = candidate_valid_raw & source_valid & locator.valid & stage4.active & stage2.active & finite_endpoint_and_quality & endpoint_inside & endpoint_support`。

其中finite检查first/refined/residual两维及quality_logit/probability；inside为原图像素中心[0,W−1]×[0,H−1]；endpoint_support沿原成熟定位器的sample_support契约。资格不读GT，不增加置信阈值，不改候选检索或定位窗口。

失败候选保留candidate_id、candidate_xy_raw以及回退raw的candidate_xy_active，但active mask为false。原始数组不原地覆盖、不删槽或重编号。Refined原始非有限输出保留在诊断，回退坐标有限；无效局部证据在进入神经评分前置0，避免NaN*0污染。

mechanism_forward在调用原生成器前替换candidate_valid为active mask；原encoder、关系消息/汇总、global attention、score/reject、aux、首次soft拟合、feedback后soft与hard拟合均使用该mask。无效候选logits=−inf、概率/拟合权重为0。source_valid仍是原生源查询资格，**不因为四候选全失效而抹掉该源点**，以便正确学习null。

公共CardinalityAffine新增无参数identity反馈接口，B3在接口处将无效候选的4维几何反馈置0，null反馈的masked mean也只聚合active候选；B0/B1/B2走identity，前向/损失/梯度与上版逐值回归。feedback_residual_px保留计算原值作数值诊断，其无效位置不作为有效证据；新增feedback_geometry和feedback_candidate_valid保存真正输入的屏蔽结果。

B3直接调用时必须提供与复核context逐值一致的active坐标/资格；loss和terminal也校验同一组端点及mask。终端不再首次才施加refine_valid，而是继承前端已使用的active mask，选择结果端点直接复用；不重复完整64→128定位。

## 完整8/12px标签协议

协议ID：`b3_active_candidates_8_12_v1`。它授权**计算和审查真实损失**，不授权训练或优化器。

对原生有效且满足原query_supervised、GT有限、源点及GT目标在图内的源查询，在**活动坐标和活动资格**上重新计算候选误差：

- positive：active且误差≤8px；
- negative：active且误差>12px；
- ambiguous：active且8px<误差≤12px；
- inactive：不进positive/negative/ambiguous，不进候选损失分母或正目标集合；
- 有positive：以全部active positives为set target，歧义候选不进选择损失分母；
- 无positive但有active ambiguous：此源查询的选择监督忽略，不伪造null；
- 无positive且无active ambiguous：null target，包括全部active候选无效的查询。其含义是“拒绝当前可用活动集合”，不能声称原始四候选均没有正确项。

原8px/12px训练容差不改；auxiliary、initial_selection、final_selection共用以上同一份标签。Geometry使用同一active soft affine和原控制点/scale/validity，H1权重和原归一化不改；soft无效时保留原选择恢复、跳过geometry，不伪造仿射或赢家。全部候选失效时无候选可学习，选择loss可能为0，这是softmax只剩null的数学结果，不能强求新评分头非零梯度。

Distillation仍是teacher(optical x)与SAR adapter(GT(x))的原native支持监督，不因为候选复核失败而关闭，也不把raw候选标签偷用于aux。GT只进入这些loss和离线诊断，推理消息/资格/筛选完全不接收GT。模型和loss边界核验所用坐标、mask与协议ID，误用raw坐标或非8/12容差直接报错。

所有五项权重沿原配置，未新增辅助损失。B3真实8对检查将保存每项loss、标签NPZ、监督源数、positive/negative/ambiguous/null数、generator/SAR adapter梯度，并从同一真实loss检查临时非零末层的上游梯度。零末层初始化的首轮只有末层梯度属预期；临时测试状态完整恢复，参数和缓冲摘要不变。

## 复核失败的覆盖诊断节点

离线候选正确仍单独固定原图≤2px，不能与8/12训练标签混用。

新增候选级raw_correct_review_failed、raw_correct_survives_eligibility、newly_correct_refined_candidate，以及唯一源级：

1. raw_coverage_lost_at_eligibility：原坐标覆盖存在，但所有raw-correct候选都不满足active资格；单独隔离资格损失，可被其他细化候选补救。
2. raw_coverage_lost_after_review：raw存在正确覆盖，但复核后的最终active池不再覆盖。
3. net_coverage_loss_with_failed_raw_correct：净覆盖丢失且至少一个raw-correct候选复核失败；作为节点事实，不把混合原因全部宣称为单一因果。
4. fallback_coordinate_coverage_removed_by_eligibility：若只看回退坐标会误判覆盖，施加资格后该源的正确覆盖消失。
5. newly_covered_after_review：原池不覆盖，复核后active池覆盖；不同于恢复原正确candidate_id。
6. all_active_candidates_invalid：原生有效源点无任何活动候选。

first_lost_stage_index在评分之前增加0=review_endpoints_and_eligibility，随后1=before_support、2=after_correction、3=after_feedback，−1=记录节点未丢失。review_coverage_loss_cause进一步区分复核失败、有效细化移离和两者混合，不把评分前的所有覆盖丢失误称为资格失败。before_support诊断logits也先屏蔽active无效项，其诊断选边与实际选择资格一致。分清候选覆盖损失和最终选择正确率损失；保存source/candidate ID、raw/active mask、真实输入几何及节点数组，错误恢复不按“同源存在任意raw正确项”宽松计算。

## 测试与真实样本边界

合成测试覆盖raw正确但复核失败、全部active无效、raw错误但细化后正确、8和12边界/歧义null、非有限/越界端点、坐标/资格错配fail-closed、终端无重复定位、完整真实loss梯度/冻结状态以及所有候选无效时仍有效的GT语义蒸馏。B0/B1/B2读取194789d的真实历史源码比较前向、loss和全部参数梯度（绝对/相对容差0），不写镜像预期实现。

只复跑B3原锁定8对训练影像（4批、batch2），原终点及264冻结张量SHA/值审计、原成熟定位器、原数据和增强不变。它是**历史固定8对接口复核**，沿旧控制域/后端作节点诊断，既不是新版1500/176/316模块效果评价，也不是完整OS8044方法评价。样本不换、阈值不扫，只读取锁定的16张训练影像，不读开发／测试影像。B0/B1/B2只补合成回归，不重复真实8对。

## 版本和停止规则

先固定包含全部实现/配置/测试的执行提交；生成其精确源码文件SHA清单并上传新隔离目录。以该提交执行B3检查。后续交付提交只追加报告、原始证据和索引；逐文件核验可执行源码/配置/测试与执行提交无差异。原始日志、退出码、运行manifest、配置/权重摘要、执行与交付映射一并交付。

如执行失败保留现场及失败日志，不根据8对成绩改参数或补训练。正常完成后停止，B0/B1/B2/B3全部训练许可保持false；不创建优化器、不启动100步冒烟、正式训练或完整开发评价。
