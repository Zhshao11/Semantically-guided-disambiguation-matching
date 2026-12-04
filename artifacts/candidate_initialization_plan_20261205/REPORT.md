# 活动依赖与严格初始化来源方案

准备基点：`8fe0c2313ae6b9ee64c192cbcb4b5ffa62d7f1f1`；日期：2026-12-05。

**当前严格初始化仍不可执行，但阻断范围已收敛到真正活动的学习／标定链。** 不再因为checkpoint里有旧context、旧128→256持有器或原型状态，就要求为推理额外重建这些组件。共同活动链需要干净encoder、R路由器与结构RMS、SAR语义adapter、K4/H1和成熟64→128定位器；公开DINO的来源未知单列保留，既未接受，也未移除或改loss。

本轮只读取源码和已有JSON/配置，做静态调用链、摘要与预算算术核对。没有读取真实影像、加载或重新散列权重、构造模型／优化器、前向／反向／更新、追加冒烟、合成实验、验证／测试或测速。上一轮75项合成测试仅引用为历史接口证据，没有重跑，也不能证明新基座可用。所有真实运行许可仍关闭，不切换历史基座诊断轨。

## 本轮结论

1. **活动依赖已区分。** 结构描述子来自同一个encoder；A和R bank在四组都先生成，之后才按ID选择。教师既在训练也在推理执行。成熟定位器四组共用，并非仅B3依赖。当前B0/B1/B2模块训练会计算定位器投影map，但loss不消费，完整定位器forward只在其推理终端条件调用；B3在前选择阶段消费K4复核。
2. **非活动载荷不是新准入障碍。** context只在候选B分支执行，当前推理A/R不用；QR也不被A/R消费；旧128→256持有器不参与当前定位；旧prototype/SARPrototypeHead/teacher cache不在当前连续语义路径。保留或删除这些装配字段的代码尚未修改，最小装配仍待后续实现审查。
3. **来源方案不能用“冻结”和“随机新头”绕过。** 既有历史项目权重已被上一轮否决，本轮直接引用结论，不重扫旧清单或重复暴露计数。每项现有initializer可用，但合格训练权重未产生；蒸馏旧基座也继承其问题。GN/LN仿射参数属于学习状态，router `alpha_max`属于经验标定，不能冒充无拟合常数。
4. **可保持当前定位器架构与五项loss，但必须付出独立重建成本。** R1保留定位器A/B训练候选构成，需要额外一个干净、仅训练时使用的structure_context头；R2省去它，将定位器训练池改成A/R，明确作为待决定的训练配方变化。没有默默换定位器、去语义、改监督或切轨。
5. **严格可用性尚无证明。** 随机后冻结encoder／locator只解决自身来源的一部分，不证明候选与定位功能可用。拟议训练终点也没有充分收敛保证；公开DINO未知项未解决时，项目组件全部重建也不使完整严格实验自动合格。

## 逐组件来源与证据

详见[活动依赖表](active_dependencies.md)、[逐组件来源方案](initialization_source_plan.md)及其JSON/CSV。每项登记可用来源、拟议训练与继承、严格准入证据和缺口，具体代码位置及基点SHA在[source_evidence.json](source_evidence.json)。

本轮新增证据是**静态分支和状态用途**，没有以调用trace或实际前向作为依据。此前明确的历史来源拒绝／未知结论仅引用`artifacts/candidate_module_v3_20261204/initialization_exposure_audit.json`，未重新审计；没有把“不活动”解释成旧定位器此前也没有通过context继承来源。

确定性网格、offset、preferences、种子和几何三角形不用重新拟合；逐输入L2/GN/LN moments、region pooling与routing centering是瞬时计算。GN/LN学习仿射参数、外部教师预处理及持久经验RMS分别登记，不能混在“都不需要训练”之下。

## 公开教师单独保留的决策

同一公开DINO权重及源码身份沿上一轮登记。本轮没有接受其未知预训练交集，也没有删掉教师、语义信息或蒸馏loss。当前严格条款要求来源证明，尚无证据就继续阻断。

如果改为接受“本项目阶段严格留出、外部预训练交集未知”的范围，需要先单独审查协议修订和声明（如另命名外部预训练条件留出轨），这不是自动豁免。更换教师、随机冻结假教师或重新训练教师均不能冒充普通来源接入；各自研究影响见[方法影响与待决项](method_impacts_and_decisions.md)。

## 公共基座重建提案与独立账本

详见[公共基座训练提案](shared_base_rebuild_proposal.md)和[机器可读提案](shared_base_rebuild_proposal.json)。两条路线均`selected_variant=null`，未锁定、未授权、无训练runner。

| 路线 | 阶段 | 基座训练呈现 | 条件参考更新 | 另计统计呈现／更新 |
|---|---|---:|---:|---:|
| R1 保留定位器A/B训练候选 | encoder20epoch→RMS→训练专用context4→router4→locator4→公共G＋SAR adapter4 | **54000** | 13500 | 1500／0 |
| R2 最小活动训练依赖 | encoder20epoch→RMS→router4→locator(A/R)4→公共G＋SAR adapter4 | **48000** | 12000 | 1500／0 |

统计只在encoder冻结后对module_train1500做一次，按原structural RMS公式重拟合并冻结`alpha_max=0.1*s`，不拿历史经验值或任意1.0占位。所有训练／统计／校准只用module_train；其余train、module_val/test与官方val/test不进入基座。

每阶段只用预定最终epoch checkpoint，不选最佳训练loss，不以module_val选择基座checkpoint、轮数或R1/R2。若确实需要module_val选基座，必须先修订协议，本轮不自行放行。

S提议lr3e-4，C/R/L/G为1e-3；AdamW、wd1e-4、betas0.9/0.999、eps1e-8、clip1.0、constant、无warmup，FP32、无AMP/TF32、microbatch2×累积2。数值和预算均是待审查建议，不是沿用旧授权。无监督窗口自然跳过、不补呈现；参考更新数不是必须补足的目标。非有限立即停止，不改精度或监督。恢复只消耗剩余预算，不追加优化器探针。

共享基座只训练一次。后续四组各自独立从同一完整公共状态初始化，新的B1/B2/B3头仍按原独立随机流和零末层；公共encoder/router/locator/teacher/统计冻结，模块阶段训练G/SAR adapter/新增头。**每组模块两epoch仍是独立3000呈现（条件750更新），四组12000；不包含上述54000／48000基座呈现，也不包含1500统计pass。**

## 可行性边界与尚缺工作

- 在来源上，原架构＋module_train独立分阶段训练是有条件可行的方向；本轮没有找到已经准入的完整训练链，也没有把随机冻结前端当成可用基座。
- 公开教师来源／政策仍是单独阻断项；不能通过只重建项目权重、冻结或蒸馏绕过。
- R1多一个训练专用祖先；R2减少它但改变定位训练分布。研究因素影响已公开，等待决定，不默认采用任何一条。
- 新最小装配、训练器、完整来源manifest、固定终点及未来可用性检查尚未实现或运行。历史驱动有旧数据／checkpoint／teacher-cache副作用，不能直接复用；已有ScratchK4H1联合训练配方也不等于本分阶段方案，不继承其权限或结果。
- 未用module_val选择基座，也未新增任何被默认批准的协议例外。未提出把基座成本藏入模块两epoch的安排。

## 交付与验证范围

- `active_dependencies.md/.json/.csv`：实际活动、非活动载荷、确定性／统计状态及四组阶段用途。
- `initialization_source_plan.md/.json`：逐组件可用来源、拟议经历、继承与证据缺口。
- `shared_base_rebuild_proposal.md/.json`：R1/R2训练顺序、初始化、冻结、checkpoint、优化和独立预算。
- `method_impacts_and_decisions.md`：教师／定位器／监督／基座选模政策变化的研究影响。
- `source_evidence.json`：源代码位置、SHA及原审计引用；`review_metadata_checks.json`：本轮只读和预算算术核对；`delivery_version.json`：固定提交及文件摘要。

仅检查源码/JSON和预算算术，没有执行新合成测试或真实实验。方法、配置、冻结数据与所有原许可文件保持基点字节；新增材料本身不构成执行许可。固定交付后停止，等待审查。
