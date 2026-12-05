# 已授权无教师四组epoch3/4续训

四组从各自原epoch2完整endpoint.pt续接，模型、AdamW矩、恒定LambdaLR计数、Python/NumPy/CPU/CUDA随机状态、采样流、模式与累积状态逐项核对。原AMP关闭、scaler=None保持。模型和数据/损失/标签/门槛/查询预算不变，不做零步或旧8对检查，不重评epoch1/2。

原调度器是lambda=1.0，没有终止点；保留last_epoch=750及参数组lr 3e-4/1e-3继续，不重置计数，不引入新的学习率规则。每组新增3000次记录呈现，epochs编号3/4（流编号2/3），先以seed20261206/20261207完整置乱8044再过滤1500；token保留完整position。新采样流身份显式记录从2轮上限到4轮上限的唯一迁移，旧身份先验证，epoch/游标/呈现数不改变。

原两轮入口及其预算/SelectionState守卫不改；新增continued_module_lifecycle只允许本续训追加第3/4轮，第1/2轮观测不重写。按四个原定checkpoint的SR@5严格<选最高，严格更好才替换，精确并列留早。module_test入口仍禁止。

只在新的epoch3/4完整176对验证时调用原validate，并复用原候选检查点统计比例：B1非赢家delta相对修正前最高选项（含null）的有利比例及正确非赢家比例；B2以原正确身份晋升为分母的反馈、原生、公共过滤及内点保留率；B3各阶段正确源点/可用源点，及每对16×16占据格总数/(176*256)，同时报告正确点覆盖。保持候选诊断≤2px，与训练8/12px和SR严格3/5px分离。不同系统/epoch候选池会变，计数和分母全记录，不作固定池因果结论。

新目录携带原epoch1/2 checkpoint、结果及trace的逐字节副本，以支持四点选模；源目录原文件运行前后哈希验证，不覆盖历史。全部恢复checkpoint保存优化器、调度器、scaler=None、随机状态、完整流游标、覆盖计数、累计和新增更新数、历史四epoch损失及选模状态。每200次累计实际更新保存当前状态，epoch末和终点另存；实际跳过不补预算，无GPU逐位恢复声明。真实恢复后在首次更新前验证状态摘要，无额外模型更新探针。

脚本：scripts/continue_no_teacher_four_group.py。运行只开放本轮1500对训练及176对验证；316对module_test、其余官方train、官方val/test、教师/旧或外部权重、测速均关闭。父endpoint是本轮同一运行的授权来源，不允许换入历史K4H1或其他run权重。

本轮启动前CPU合成测试涵盖完整AdamW/scheduler/RNG续接下一步一致性（仅toy模型）、数据流后续epoch顺序与token、四观测选模及旧guard、机制分母、原训练连接回归。真实运行不追加engineering_zero、训练前向/反向探针或恢复额外更新。
