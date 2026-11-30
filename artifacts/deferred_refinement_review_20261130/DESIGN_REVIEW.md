# 四路径精细化基座：真实审计、实现与审查契约

本轮只做仓库审计、工程实现、合成／回归测试、冻结审计、资源测量入口和固定提交。**training_enabled=false，没有创建优化器或更新参数，没有生成训练检查点，没有加载上一轮模块二／R权重，没有运行952对验证集或OS最终测试／UBCv2。** 完成后停止等待代码审查。

## 1. 真实旧基座审计表

源码审计基线提交：`ed1059ead7418362cfe79d616c55b574080e1948`。本轮旧文件不修改，行号对应该版本。

| 审计项 | 文件／函数／调用位置 | 实际张量／行为 | 权重来源 | 坐标与有效性 |
|---|---|---|---|---|
| 源点 | coarse.py:StructuralRetriever.__init__，matching_foundation.py:run_matching | 256原图→32×32粗网格；两轴round(linspace(0,31,12))，144源点；source_feature_xy为xy索引 | 源点buffer随结构checkpoint核验 | 原像素8*index+3.5；原图source_support在该点完整双线性支持 |
| A候选 | coarse.py:spatial_candidates；matching_foundation.py:generate_candidates第29行 | scores[B,144,1024]；L2点积/0.1；greedy argmax取4；选后抑制原像素距离≤24px；有效目标不足则indices=-1、valid=False，不复制；并列沿原网格索引顺序 | 结构epoch30 | 目标中心8*i+3.5；target_support完整采样；旧原始候选valid还未合源mask，run_matching后续与source_valid合并 |
| 编码特征 | local_refinement.py:frozen_pyramid；coarse.py:input_adapter／encoder | adapter[B,16,256,256]真实存在但旧导出不含；encoder第4／9／14层分别[B,32,128,128]／[B,64,64,64]／[B,128,32,32] | 结构epoch30 | stride1 offset0；stride2 offset.5；stride4 offset1.5；stride8 offset3.5 |
| 旧投影 | local_refinement.py:LocalEvidenceRefiner.project | 两侧独立stride4 64→32、stride2 32→32的1×1 Conv后L2 | shared_refiner.pt，A/B候选共同训练2000更新 | 原实际特征，非上采样 |
| 旧第一级 | local_refinement.py:local_cost／forward，matching_foundation.py第63行附近 | 先对全部4候选重查询64×64 stride4；半径16px，间隔4px，9×9＝81；源端1点特征与目标81位置点积→softmax；加权offset得到first | 旧共享投影；offset estimator无额外参数 | 特征半径4、间隔1；原像素输出连续位移；source不变；native mask筛窗口 |
| 旧第二级 | 同上forward | 围绕first重查询128×128 stride2；半径4px，间隔1px，81位置；加权offset，加MLP tanh×.5px残差；quality MLP sigmoid | shared_refiner.pt中的residual、quality | 特征半径2、间隔.5；valid=候选+两级窗口active+最终native支持；quality≥.5用于旧选择 |
| 旧粗多解 | multicandidate_geometry.py:diverse_hypotheses，run_matching第60行 | 4096提案，source triangle area≥32px²，线性奇异值.1..10；12px支持；最多8解释，5×5源探针投影中位距离4px去重 | 无参数 | 源→目标全局仿射；不是候选槽分支 |
| 旧何时单选 | multicandidate_geometry.py:choose_after_refinement，run_matching第67行 | 全4候选先完成两级定位；各粗解释最多3次选点／LS重拟合；local quality≥.5、几何gate8px；按支持／soft score竞争，近并列解释整对拒配；之后每源唯一或拒配 | 无新网络 | 因此**旧基座不是单候选底座，也不是上一轮先门控再定位流程** |
| 最终拟合 | multicandidate_geometry.py:robust_affine，run_matching第72行 | 输入accepted source/target/quality权重；2048提案；最终3px门槛；至少6内点；3轮IRLS；源bbox占255²≥.05；退化／无提案／空间不足显式失败 | 无参数 | 每次独立np.default_rng(seed2026112901+1)；3×3输出（本轮分别存2×3粗／最终）；原函数原样复用 |
| 重采样／评价 | matching_foundation.py第76行；scripts/run_matching_foundation.py:evaluate | SAR用光学→SAR直接查询，OpenCV WARP_INVERSE_MAP；评价以有效GT域17×17探针映射RMSE，原native256 | 相同冻结权重 | 本轮只审计、不运行真实验证评价 |
| 上轮模块二差别 | relation_foundation.py:run_relation_matching | 图／学习评分→最多4临时仿射→学习quality整对门→精细化前选一个假设和每点一个候选→旧64/128 locator→一次后端，权重为条件概率 | 上轮last.pt，本轮**禁止加载** | 本轮新路径没有图／学习整对门；不能把该适配层称为原基座 |

源结构checkpoint：`reports/os_continuation_diagnostic_20261126/run/last.pt`，SHA256 `40aefd473566fa5c14557b9d9198bf26e8b2b753b35cb435bda589b28b6f19bc`。

旧定位checkpoint：`reports/matching_foundation_20261129/training/shared_refiner.pt`，SHA256 `67c97608d8251a22435ebfd1c83ae0f2fa566a0ae38f6e9658cfc1657ffd3b68`。

## 2. 审计缺口与实现选择

**旧定位实际64×64→128×128，缺少现成已训练256×256匹配投影。** 256×256×16的真实adapter特征已存在；没有改encoder，也没有把128上采样成256。新`exposed_pyramid`在一次原编码中导出adapter真实stride1及原stride2/4/8；原stride2/4/8和粗score逐元素复现旧frozen_pyramid。

新128级复用旧第二级（stride2）两侧32→32投影；新256级新增两侧16→32投影，以局部私有随机种子2026113013初始化，**UNTRAINED，不能冒充预训练256匹配器**。新增参数1088个，未更新。旧残差与局部quality头复制冻结，用同样81点输入、softmax位移、tanh±.5px残差和sigmoid局部置信度数学；输入改为真实128/256证据，分布适配尚未验证。

这是新的两级定位适配，不是旧定位器的数值原样替代。旧locator及旧入口原样保留，不为新流程改checkpoint。局部quality是冻结旧定位置信度，不是模块二学习整对质量门；本轮没有学到的pair-gate。

本轮没有需要改动现有编码器、监督协议或旧数学主体的阻断项。**可用于正式有效性比较的已训练256匹配器仍是明确缺口**；本轮仅完成真实模块、接口、合成和冻结验收，不认证该适配可直接用于研究结果。

## 3. 四条调用链

入口`sdgm/deferred_pipeline.py`：

```text
legacy_reference
  → 原matching_foundation.run_matching(method=A)
  → 原4结构、最多8粗解释、全4候选64/128定位、原选择／拒配、一次原后端

新路径共用prepare_matching
  → exposed_pyramid(一次编码)
  → 原spatial_candidates(A,4,NMS24px)
  → CandidateBank(stable target-grid ID,原图有效域)
  → 实际128/256投影与特征mask

single_candidate
  → 同池最高有效结构分数；并列稳定candidate_id
  → 128重查询 → 256重查询 + 旧残差／局部质量
  → 一次原robust_affine
  （不建立粗假设、不用粗3px或学习pair-gate）

multi_early
  → UniformHypothesisPool(256次均匀三源／候选采样，最多4解释)
  → 支持／覆盖／中位残差／稳定提案ID选一个
  → 该解释每源残差最近候选
  → 128 → 256 → 一次原robust_affine
  （无粗解释就明确失败，不隐藏fallback）

multi_late_shared
  → 同一候选池、同一初始假设池
  → 全有效候选共享128 → 更新[N,K,H]残差／支持
  → 全仍有效候选共享256 → 更新[N,K,H]残差／支持
  → 每个仍有效粗解释分别选一个对应／源
  → 每解释一次原robust_affine（最多4次）
  → 在公共256候选池上按最终支持／覆盖／残差／稳定ID竞争
```

粗仿射保持不变；128／256状态更新不删粗分支、不做中间迭代重拟合。候选因真实采样无效／窗口无支持而失效，与粗几何质量无关。同候选被多解释支持也仅精细化一次。定位[B,N,K,2]，支持[B,N,K,H]，不是四套仿射引导定位。

## 4. 张量、坐标和有效域

- `CandidateBank`：source_xy[B,N,2]、source_valid[B,N]、candidate_xy_coarse[B,N,4,2]、candidate_score/valid/id[B,N,4]。candidate_id取原目标网格线性索引，重排／压缩／chunk后仍保留。无效ID=-1，不复制补满；分数是原logit，不称正确概率。
- `HypothesisBank`：coarse[B,4,2,3]、valid/id[B,4]，id为提案尝试号；无效槽安全身份矩阵+valid=False+id=-1，不能当结果成功。K和H独立。
- `refine_stage`：source_xy、候选xy/valid、两侧真实特征字段、两侧FeatureGeometry、optional_hypothesis_context=None；返回refined_xy/delta_xy[B,N,K,2]、local_score/valid[B,N,K]和窗口诊断。
- `refinement_mode=shared`；任何非None hypothesis context或其它mode显式NotImplemented，不静默回退。
- 所有外部xy、delta、支持距离和仿射均为原图像素；源坐标两个阶段固定。新256输出delta包括其软位移及最终旧残差，所以`y256=y0+delta128+delta256`。
- 像素中心：原图第一个中心0；feature index `(xy-offset_xy)/stride_xy`；采样grid `2*(index+.5)/(feature_W,feature_H)-1`，align_corners=False，zeros padding。不是把原图xy直接除特征宽高。
- 128 stride2 offset(.5,.5)；256 stride1 offset(0,0)；独立FeatureGeometry支持非方形、异stride和offset的坐标验证。
- `source_valid`来自原图sample_support，不因图邻居或粗几何改变。特征mask由原图mask在真实特征中心完整双线性采样；局部重查询再要求完整feature-mask支持及native支持。无效候选先压缩，**不参与采样、分数归一化、残差／置信度评分或拟合**；图外或孔洞填充值不能产生有效峰。
- 对声明有效的NaN／原图越界输入抛契约错误，不静默收窄源域；无效槽任意NaN占位不进入实际计算。

新支持规则比旧locator“只看native窗口、特征zero-padding”更明确地要求完整特征支持。这个差异只存在独立新路径，旧路径不变；它不能被解释为源图物理不可见。

## 5. 两级窗口与冻结定位数学

| 阶段 | 真实匹配图 | 原图窗口 | 特征窗口 | 操作 |
|---|---|---|---|---|
| 新128 | 32通道128×128，旧stride2投影 | 半径16px／步进4px，81点 | 半径8／步进2个特征像素 | 围绕粗目标；源单点归一化特征与目标点积，温度.1，masked softmax加权位移 |
| 新256 | 32通道256×256，新16→32投影UNTRAINED | 半径4px／步进1px，81点 | 半径4／步进1个特征像素 | 围绕128更新目标；同样重查询，旧冻结残差tanh×.5px，旧local quality sigmoid |

捕获范围是窗口几何范围，不保证能恢复范围内任何误差。全无效窗口prob=0、active=False；候选不会因此制造零位移成功。源点不更新。完整新路径仅原生256，因为现有最终backend的bbox面积归一化写死255²；没有擅自改成通用图像后端。坐标／局部函数可单独用于非方形合成测试。

## 6. 均匀假设池、排序、选择与后端

`sdgm/deferred_geometry.py`复用旧已审查的`solve_three`、数值退化和投影去重基础函数，不实例化或导入候选图评分／质量模型。

- 源点在至少1有效候选的native-valid源中均匀无放回取3个；每源在有效候选中均匀抽1。候选先按stable ID规范顺序，保证重排候选后相同物理抽样。
- 256次尝试，重复／共线／退化同样消耗预算。私有PCG64 seed由原SHA256规则`global seed+sample ID+explicit JSON context`派生，默认proposal_seed2026113014；不消费全局NumPy／Torch RNG。
- 数值设置继承旧candidate_relation_disambiguation配置：归一化点距1e-6、三角面积1e-5、rank relative tol1e-8、max condition1e6、线性最小奇异1e-6；无GT或强新尺度／旋转先验。
- 支持8px（原候选标准，不是最终3px质量gate）；每源取最小有效候选残差后计1票。至少4唯一源支持进新采样池。
- coarse排序：唯一支持数↓、源覆盖↓、支持残差中位数↑、proposal ID↑。与旧模块二balanced_support优先不同，此处按本轮规格；无学习logit参与。
- 覆盖域固定为原图native-source-valid像素所占4×4格。覆盖=支持源所占的可用格数／固定可用格总数；边界孔洞不从候选／阶段临时改变分母。所有粗／128／256／最终共同使用同一coverage_cells。
- 去重：固定源3×3原图锚点目标投影RMS距离<2px；不是参数差；不足4不复制。
- 假设内选候选：当前投影残差最小；精确并列时local_score高、原结构分数高、candidate ID小。粗local_score全0。没有跨候选坐标平均，没有强制同槽对应。
- 最终拟合原`robust_affine`函数原样调用，参数完整读`matching_foundation.json:geometry`，独立私有seed+1＝2026112902，各分支同设置；local confidence≥.5资格及其sigmoid作为fit weight，继承可核验旧规则，不混入模块二pair-quality。
- 最终竞争在**公共256后候选池**统计唯一源支持、固定源覆盖、中位残差、hypothesis ID，支持半径3px继承最终backend内点阈值，且只在最终拟合后排序；不是粗阶段3px拒配门槛。
- 分别输出`hypothesis_affine_coarse`、`hypothesis_affine_final`、final_valid／score、selected_hypothesis_id、final_affine／final_valid／failure_reason。早选／单候选最终失败不回退其他路径。

所有看似错误但能组成一致仿射的对应，GT-free算法不能普遍识别为假；测试采用可识别的支持不足／退化场景验证明确失败，不伪称“任何错误场景都能拒配”。

## 7. 回放、输入身份与资源入口

`save_replay/load_replay`使用无pickle的npz+JSON，保存候选坐标／ID／源有效域、真实匹配特征与几何、图像mask、初始hypothesis矩阵／valid／id及诊断、稳定seed/context、配置、权重manifest及完整内容／archive SHA256。回放不重新采样、排序或去重；矩阵仅检查数值有效性，不按当前支持静默删分支。

`replay_path`支持四条路径：legacy从归档原图／mask与旧固定seed重跑真实旧算法，不把新池塞入旧路径；其余路径直接消费归档准备状态。显式传`pool`用于early／late共享初始池。配置`pool_replay_path`还可加载完整准备状态：核对sample IDs、原图／mask和locator权重哈希；跳过编码。`save_trace`保存候选coarse→128→256的xy/delta/score/valid、三次K×H残差／支持、粗／最终矩阵、最终选择和失败。离线`diagnose_result(result,GT)`独立，修改诊断GT不改变任何推理状态。

原图入口`run_images`对每个新方法从编码到最终重采样计完整耗时；公平对照入口可先`prepare_matching`一次，再共用候选／假设／特征运行三个新方法。原legacy直接原run_matching，不通过新特征替代旧编码数学。

```bash
PYTHONPATH=. .venv/bin/python scripts/audit_deferred_refinement.py \
  --device cuda:6 --output reports/deferred_refinement_review_20261130/cuda --repetitions 3
PYTHONPATH=. .venv/bin/python scripts/audit_deferred_refinement.py \
  --device cpu --output reports/deferred_refinement_review_20261130/cpu --repetitions 3
```

输出已存在则拒绝覆盖。GPU每条完整路径1次warmup、3次同步测量；包括编码、候选、CPU采样、全部定位、全部后端与重采样。CUDA记录绝对peak、常驻baseline及增量peak；CPU RSS为整进程highwater。并非真实数据吞吐或有效性评价，真实输入未来需另行协议授权。

| 新路径 | 候选定位上限／级 | 最终拟合上限／对 |
|---|---:|---:|
| single_candidate | N | 1 |
| multi_early | N | 1 |
| multi_late_shared | 4N | 4 |

这是实际范式成本，**没有严格预算匹配，不声称计算公平**。资源上限B4/N256/K4/H4/256尝试；定位48候选chunk，单候选只定位一次而非按H重复。

## 8. 测试、失败修复与审计边界

测试命令：

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python -m pytest \
 tests/test_deferred_refinement.py tests/test_deferred_geometry.py tests/test_deferred_pipeline.py -q
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. .venv/bin/python -m pytest -q
```

包括真实128/256采样、半像素几何往返、非整数／非方形不同步长offset解析ramp；两级累计位移、第二级center来源、孔洞／全无效；已知位移恢复与改256证据改变输出；chunk／单候选和多候选一致；K/H独立与0/1/4解释、唯一计票、候选不足不补重复、退化、稳定RNG、固定池与archive身份；early先选、late后选、无粗质量隐藏删支；真实模块及有效身份仿射的legacy回归；无优化器、完整参数buffer冻结；诊断GT不入推理。

开发日志原样保留：

1. tests_attempt1：20通过。
2. tests_attempt2：28通过、2失败。trace错误使用support_128而生产字段为support128；已统一导出键。周期正余弦合成图出现远处相似结构，正确分支保留但固定最终规则仍选错，不能断言晚选必胜；改用非周期随机描述子平移+4px构造明确证据可纠正的案例，保留并强化“early错选、late保留／最后选对”断言，不改变算法或阈值。
3. tests_attempt3：30通过；后续增加archive配置入口与有效legacy回归及边界，最终真实日志以full_suite_final.log为准。

CPU／GPU审计读取的只有既有结构与旧local checkpoint；合成随机影像／解析特征，不读取任何真实数据集。对新256投影可做有限梯度反向，但不创建optimizer或step，完整state_dict前后hash必须相同；旧参数／统计量梯度None。不存在.pt训练输出，npz回放明确为输入／特征证据，不是权重。

## 9. 未实现、偏差与停止条件

- **256级匹配投影缺少已训练权重**，新增真模块未训练；移用旧残差／local quality到128/256的分布也未验证。不能把本轮结果宣称可用预训练定位器或准确率提升。此为审计发现的显式缺口，不以零位移占位绕过验收。
- 精细化源点保持单点采样，与旧locator一致，没有新增研究型源块／关系图／语义／R／多运动模块。
- 不支持仿射条件窗口，非None context显式报错；本轮是shared[N,K,2]，不是[N,K,H,2]。
- 完整backend仅支持native256；独立坐标与局部查询验证非方形，但未更改旧backend写死255²面积归一化，不能据此宣称任意尺寸全链已支持。
- final3px只在最终拟合和竞争，不用作粗阶段质量门。固定非学习策略不保证正确，也可能保留一个自洽的错误变换。
- B=0明确资源契约拒绝；B≥1、N=0返回明确失败。无最终valid时safe身份矩阵必须通过final_valid=False阻止使用。
- 所有新路径的候选／特征有效支持更严格、分辨率不同，不能与legacy差值直接全部归给早／晚选择；真正范式对照应只在共用新底座的single/early/late之间解释，且尚未正式实验。
- 没有改旧基座数学、编码器、监督协议或已有文件；未加载模块二或R，没有优化器更新，没有952对评价、OS最终测试或UBCv2运行。

完成实现、测试、审计和固定提交后停止，等待用户审查；不自动训练或开展后续实验。
