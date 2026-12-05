# 第4轮四组module_test一次性评价与八指标

用户本轮授权四组各自所选epoch04.pt在冻结316对/78父组module_test上各推理一次。固定原选模、模型、阈值、查询预算、loss与权重，不训练/构造优化器，不重选或据测试反馈改方法。原历史selection.json保持不变，新checkpoint级稳定消费登记在父运行根目录module_test_consumption_e4/B?.json，第一次测试前以独占创建写入；失败或部分完成不自动重试。

实际模型来源为b0_b3_no_teacher_continue_e34_20261205/runs/B?/epoch04.pt，摘要及原模型state摘要逐组登记。8项计算使用用户提供的registration_metrics.py原字节（核心SHA f8d39e34579a7b39f8cd9946813a4e81e9a18ecaa1e126255556ee2edf5c7b7d），不改独立工具包。

I是原生资格后的真实端点再经过工具包公共有效性过滤的对应，O是被接受的公共RANSAC返回mask中的原始I行；C先严格<3px判正确，再按目标二维浮点坐标精确去重。NCM=C(O)，Recall=NCM/C(I)，Precision=NCM/len(O)，零分母0，316对全分母宏平均。SR为独立16×16探针RMSE严格<5px，RMSE为所有有限有效逐对误差均值。此新定义仅用于本轮新表，不回改旧module_val的raw-K4 Recall/原生输出计数；两者不能直接拼表。

使用冻结evaluation_instances的原module_test矩阵及顺序；不重新抽取扰动。只生成一个无损CLI plan视图module_test_plan.json，不覆盖冻结文件。原predict_item与extract_for_common_fit不改：B0—B2单次原生终端定位，B3使用预选择复核端点且不再定位。模型输入只有图像、有效域和pair身份，无参考矩阵或GT。终端公共几何只调用独立工具包一次，每对单独reset seed20261125、阈值3、maxIters5000、confidence.999、refineIters10、最终≥6内点。

原工具包固定24对资源清单属于官方val，模块禁止读取。故在测试影像访问之前，预登记冻结module_val176的等距索引np.linspace(0,175,24,dtype=int)，复制这些记录已有矩阵/身份/路径/SHA为独立资源子视图，四组共用。无随机抽样、无新增划分或矩阵。官方val/test、unused train及module_train影像本轮都不读取。

资源入口调用用户measure_adapter.py原代码，使用--sample-manifest指定上述module_val24。各方法独立进程，同GPU6 UUID GPU-c32175d3-7e65-83aa-a3f6-fb85fe6a6c17，原FP32/noAMP/noTF32/确定性cuDNN设置，CPU线程4/OpenCV线程1。batch1，每对两张256×256；24对3轮，每轮每对先预热3次、正式5次，总计360正式串行处理。Speed=360/正式循环秒，单位影像对/秒（FPS），包含预处理/H2D/完整原生forward/D2H/公共筛点/RANSAC，不含磁盘加载、任务生成和GT评价。速度先测，FLOPs后测；FLOPs为24个真实输入的主要算术量均值，1MAC=2FLOPs，不计归一化/插值/索引/搬运/原生数值求解与OpenCV等约定范围外算术，无自定义不透明CUDA核。Params包含本无教师完整部署的全部参数，不夹带旧含教师模型参数。

每组先完成资源测量；四组资源全部正常后才依次进行B0→B1→B2→B3测试。全部方法/配置/工具包在第一次测试前已固定；运行期间不改方法。模型前后参数、缓冲、eval模式和无梯度状态核对；test forward ledger逐条记录1，总计316。保存实际原生端点缓存、每对RANSAC索引/矩阵/失败状态、独立指标和资源原始记录；不为验证统计重复测试前向或求解。

9个针对性合成测试（含FPS关闭门禁回归）覆盖原生导出一致性、预处理、资格与GT隔离、稳定消费门禁和资源/测试角色清单；原工具包合成与CPU资源toy验证另行执行，4组CPU合成完整forward计数仅为计数器连通检查，不能作正式GFLOPs。无真实数据工程冒烟。完成一次固定测试与资源交付后停止。

## 启动前用户修订：本轮关闭FPS

首次资源进程在gpu_exclusive入口被其他进程占卡拦下，尚未构造模型或读取影像，更未消费module_test。用户明确回复“先不测FPS”。据此冻结新执行版本：不调用benchmark_speed，不报FPS；在同一GPU6的固定module_val24上仅调用原独立核心count_parameters和measure_flops。数学计数无需独占；不改变模型/阈值/测试预算。上文速度测量参数仅为工具包默认协议，本轮全部不执行。原失败进程与日志保留；正式本轮使用独立nofps目录。其余七项全部按固定实现，316对每组只前向一次，四组FLOPs完成后才进入测试。
