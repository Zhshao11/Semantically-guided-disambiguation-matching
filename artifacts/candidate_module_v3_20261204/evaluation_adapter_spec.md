# B0–B3 / OSdataset256 module-v3 adapter specification

本文件描述已实现接口。本轮没有加载影像、实例化真实模型、构造优化器、运行验证或测速。真实适配正确性仍须在后续独立授权后检查。

1. **固定身份与角色**

   `ProtocolBundle`先验证四项用户登记SHA、v3配置SHA及原始文件索引SHA，再验证全部引用、角色JSONL/membership、整父组、单边文件SHA和保存评价实例。索引也不可被重写后冒充新真值。`subsets/evaluation_instances.json`原字节保留，每个val/test pair恰好一条保存A_forward，禁止重抽矩阵或double warp。元数据核验不等于像素近重复或地理scene隔离。

   `RoleAccess.paths(action,pair_id)`在任何影像字节读取前检查独立权限和角色。training/statistics/calibration只接收module_train；val和test分别只能使用对应sidecar；engineering_zero只能使用v3冻结8对。unused6052、官方val/test及跨角色路径拒绝。所有Permissions默认false。`AuthorizedPairs`懒读取，无preload；不复用会按原split=train放行的历史dataset构造器。统计/校准具体采样方案未锁定，`sample()`进一步拒绝该动作，不能借此偷偷扩充训练。

2. **输入与训练呈现**

   原始optical不扰动；SAR_aug由保存或在线前向矩阵`cv2.warpAffine(SAR,A_forward,(256,256),INTER_LINEAR,BORDER_CONSTANT,0)`生成，不使用WARP_INVERSE_MAP。valid0为全true，valid1为全1 float32图同warp严格>0.999。基础灰度uint8/255，原生匹配前端显式做`2*x-1`以保持现有模型和DINO预处理约定，不能把此转换描述为更换父协议基础归一化。

   `ParentStream`用局部torch.Generator(seed20261204+epoch)对8044条生成完整randperm，再保留module_train。presentation_token=epoch*8044+完整父序列position，过滤之后分microbatch。只返回训练成员元数据，未选影像不读取。在线仿射局部种子为SHA256(`20261204/{pair_id}/{presentation_token}/OS8044-online-v1`)前8字节little，局部default_rng依次抽角度、同轴scale、xy平移、xy剪切；center127.5，R@H@S。新组件初始化使用独立fork_rng，不消耗数据／增强随机流。

   两epoch各1500原始呈现，共3000。microbatch2、累积2为待锁定提案：每个原生microbatch平均loss乘1/2；无监督microbatch为零，不补抽；窗口有至少一个原生监督microbatch才step，全部无监督窗口自然跳过。epoch末按实际窗口大小flush，不跨验证边界累积，不丢原始样本。当前1500能被4整除。750只在无自然跳过、有效batch4每批一次更新时成立，不设必须补足的更新目标。

3. **方法边界与真实对应导出**

   `ModuleMethodAdapter`只接收调用者显式提供的合格共享组件，**不加载任何默认历史权重**。`predict_tensors`输入仅两个灰度tensor、valid0/valid1、pair ID及执行许可，不接收A_forward。`training_loss`先执行同一GT-free生成，再把训练矩阵交给已有mechanism_loss；GT不进入候选生成、B2三角形、评分、原生筛点或拟合。所有真实调用在初始化准入、配置锁与独立执行许可之前立即拒绝。

   保持旧A/R原生K4/H1：144源点、1024目标网格、24px NMS、最多4候选；B1附加支持读出；B2每源最多4因子、每因子64组合，anchor_pool10；B3四候选实际64→128复核，最多576候选查询/原生pair。source_chunk和48查询chunk只影响分块，不能减少预算。具体上限、权重、标签与全部参数名称列于method_registry。额外查询和计算并不相等，不宣称等计算。

   B0/B1/B2保留内部仿射反馈和成熟定位器：A_pred*x只能是查询中心，导出的target必须来自真实定位器refined端点。B3保留活动坐标、活动资格、8/12px完整标签契约并复用已复核端点，禁止第二次完整定位。`predicted_endpoint_export`保留所有源点行、raw source/candidate身份、资格、原生定位置信度和阶段；无粗仿射则显式空输出，不以预测变换生成虚拟对应。

   保留原生`choose_after_refinement`筛点（包括内部确定性局部拟合和原阈值），**不调用旧robust_affine终端拟合**。其选择资格与端点交给公共几何。保留terminal_once/旧完整native后处理或只有变换输出的路线只能另列native_system，不能混入主表或伪造对应。

4. **坐标恢复与公共几何**

   当前adapter为原256像素坐标；stride8中心8*i+3.5，stride4中心4*i+1.5，stride2中心2*i+0.5，原生局部位移为原像素。不额外统一加半像素。若有resize/crop/pad，必须显式提供P_source/P_target，真实端点分别用逆P恢复，矩阵为inv(P_target)@T_input@P_source。`feature_centers`要求明确stride和首中心；未实现稠密场接口，不能冒充已验证flow单位恢复。

   `estimate_common`只接收Correspondences及输入支持，不接收GT。公共filter：资格、两端与分数有限、[0,255]²边界、OpenCV线性采样支持严格>0.999、转换后score>=0。不新增topK，不去重预测对应，不按GT筛点。对无效非有限行先排除，再做边界／支持采样；不能因为一行NaN丢掉整对的合法对应。

   现有四组使用定位器概率原值`probability_identity`；未登记的负概率／logit拒绝，不默默过滤。可供其他接口显式登记`registered_logit_sigmoid`或缺分数`constant_one_missing`，前者保留非有限值供公共filter拒绝，后者只允许确实缺分数。RANSAC不加权，分数只用于有效性门限。

   过滤后至少3对应才尝试，源中心化rank<2失败。保存float64对应，调用OpenCV转float32；每对在进程内锁住reset+fit，cv2.setRNGSeed(20261125%(2**31-1))；cv2.estimateAffine2D/full-affine RANSAC阈值3、maxIters5000、confidence0.999、refineIters10。最终至少6内点，矩阵须有限且线性部分rank2，NumPy与OpenCV版本进记录。GT与内点不改变评价探针。

5. **评价与独立复算**

   独立16×16网格轴7.5,23.5,...247.5。仅参考映射和输入支持决定共同有效探针，预测越界保留误差。逐对RMSE，严格<5/<3；恰好5/3失败。空对应、退化、缺输出、非有限结果、无探针都保留完整预定分母；失败RMSE=null。无共同参考探针或缺失输出还标complete=false，不能静默删样本。有效但大误差仍进有限预测分位数；空集合median/P90=null。

   `complete_records`按预定pair映射补缺失失败行，重复／额外ID／错父组拒绝。`summarize`只复算逐对RMSE，不相信外部success标志；记录失败类别和完整性。bootstrap字典序父组、default_rng20261204、2000次有放回抽G组、保留组内全部行和重数，分母随样本组大小变化；2.5/97.5 percentile linear。module_val44组、test78组。`paired_change`复用同一抽样，记录相对B0的逐对变化、SR差和配对CI。`registered_summary`/`registered_paired_change`检查strict轨、准入、公共对应轨、固定实例摘要，以及同预算、共同初值、seed和公共几何；native或seen_base不能进入严格主表。

   候选2px、训练8/12px、最终3/5px独立登记。AUC／候选诊断／资源主表默认not_measured，机制诊断仅作预登记附表，不自动扩表。父组CI不等于训练seed或地理泛化稳定性。

6. **选模、测试与恢复**

   `SelectionState`只接收epoch1、2各一次完整176对val结果；SR5最大，并列保留更早；不据结果续训／早停。两epoch后才可绑定method、threshold、budget、部署链和best checkpoint身份；module_test还需独立许可，一次性门禁在启动前消耗（失败/部分运行也不可静默重试）。module_test不得修改checkpoint选择；官方val/test永不进入模块流。

   恢复接口不构造优化器，只校验调用者提供状态：模型、优化器、scheduler，Python/NumPy/CPU/CUDA及新模块RNG，完整父游标、过滤后呈现、累积位置、未step梯度、监督窗口计数、实际更新与自然跳过，选模状态、模式、冻结摘要及code/config/plan/groups/matrix/init/部署身份。必须保存累积中梯度才可从microbatch中间恢复；非有限loss/梯度立即停止，不能静默skip或改精度。本轮只以合成状态测接口，未做真实optimizer checkpoint roundtrip。

7. **本轮不具备的执行资格**

   严格初始化未合格，configuration_locked=false；所有影像、optimizer、training、val、test、timing、formal、base_rebuild与seen_base执行许可false。旧冒烟授权和旧scratch配置授权不继承。没有自动选旧端点，也没有为严格基座偷偷增加训练预算。

8. **待授权后才能实测**

   engineering_zero固定v3八对真实读取／warp／归一化／候选／语义／真实locator和公共后端全链；真实支持边缘及设备精度；共享初始权重／完整参数白名单／冻结状态；真实累积梯度与checkpoint恢复；两epoch训练、176验证、选模冻结后的316测试；任何资源测量。合成测试不能替代这些检查。
