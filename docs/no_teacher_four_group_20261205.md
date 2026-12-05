# B0--B3无教师全组件从头训练：已批准连接与执行契约

用户于2026-12-05明确批准：结构、router、各组方法目标与已有shared_refinement_loss联合训练；B3仅用本组当前定位器做eval/no_grad复核，退出恢复运行模式。无旧/外部权重、教师、语义缓存、蒸馏或新增预训练阶段。

四组配置位于artifacts/no_teacher_four_group_20261205/B0.json等；来自已登记scratch seed20261204、structure lr3e-4/其他1e-3、AdamW wd1e-4 betas(.9,.999) eps1e-8、global clip1、constant、micro2累积2、FP32/noAMP/noTF32。四目标原等权相加，定位监督保留pre-review A4/R4、24源、每A/R独立原损失归一化再均值。源查询索引继承旧scratch的(arange24*5+actual_update)%144。接口间detach保持，不声称NMS可导。语义关闭使用已有disabled分支，蒸馏项数学零，无假教师或零目标。

新类NoTeacherMechanismScratch只复用ScratchK4H1的结构金字塔/候选输入规则，跳过其教师构造及硬依赖；不调用要求冻结前端的旧ModuleMethodAdapter。B3显式review_mode=scratch_current_locator，在当前定位器临时eval/参数requires_grad=False、no_grad读取后恢复所有子模块mode/原requires_grad和torchCPU/CUDA RNG；直接定位监督在正常训练状态先行构图，复核返回后方法score仍在autograd中。旧review_candidates保持原冻结断言。

v3固定train1500/val176/test316，372/44/78父组；协议/矩阵摘要不变。AuthorizedPairs+RoleAccess白名单只放行training/engineering_zero/module_val，另加文件open白名单拒绝其他影像与教师权重/cache。工程8对用冻结smoke_train8，不用first8。父序列epoch0/1先完整8044 randperm(seed20261204+epoch)再过滤；presentation_token=epoch*8044+完整position。3000原始呈现为硬预算，750仅无跳过条件参考。

运行顺序：新目录prepare生成四组新随机zero checkpoints并逐项比较公共张量→四个独立engineering无优化器无更新前向/反向→全部通过后四个独立训练进程B0/B1/B2/B3。工程后恢复全部零步参数、缓冲、mode、grad和RNG。各组每epoch仅一次完整176val，公共full-affine/固定16×16独立有效探针、严格RMSE<5主SR，失败计分母；两epoch并列选早。保存全部epoch、best与endpoint，不测试。

每200实际更新以及epoch保存完整模型/optimizer/scheduler/scaler(None)/RNG/stream/ledger/累计梯度/coverage/modes/选模；旧750硬断言退出，记录真实更新/自然跳过/呈现/微批。保存边界为累积窗口结束；恢复支持同一运行的last状态，不自启重跑或补更新。CPU序列化roundtrip验证不冒称GPU逐位恢复。selection内checkpoint_sha字段标记model-state digest，外部selection.json/completion.json另列实际文件SHA，避免自引用哈希。

每个验证对保存原候选身份/坐标/资格/阶段score/选择/因子/局部观测和实际最终端点的gzip trace，GT诊断独立附加；候选2px诊断、训练8/12px、NCM/Precision严格3/5px及最终SR5分别记录。不同组自己的candidate pool不当作强制固定池对照；本轮不追加固定池回放或额外验证。主八指标尽可能从同一验证导出；无正式测速时Speed/FLOPs写not_measured。

非有限数、数据越权、关键梯度缺失或配置偏离保存failure现场并停止；不静默回用旧权重或增加预算。module_test、其余6052train、官方val/test、测速、外部数据与自动扩展均关闭。用户授权仅覆盖本新运行，旧冻结协议和历史实验记录不覆盖。
