# 四分支审查意见：指标修正与真实教师零更新验收

日期：2026-12-03（Asia/Shanghai）。本轮以 `06967ecb9869b920254954ccc6c7f5b00307b956` 为起点；后续固定提交号见工作区 `outputs/four_branch_acceptance_20261203/DELIVERY.json`。未改生成器设计、候选生成、精定位、后端和原损失，未训练、未更新参数、未使用验证集。

## 1. 重叠指标已更正

初版 `edge_overlap` 的分母是至少一个分支接受的源点数，其正确名称是**源点级选边一致率**，不是边集合Jaccard。初版报告的名称错误已标注。

对每对分支定义：`same` 为两分支接受且选择相同候选的源点数，`accepted_a/b` 为各分支接受数，`source_union` 为至少一分支接受的源点数。边身份是共享候选银行中的 `(source_row, candidate_slot)`，同源不同候选是不同边。

| 当前JSON字段 | 定义 |
| --- | --- |
| `source_selection_agreement` | `same / source_union`，源点级选边一致率 |
| `source_selection_agreement_available` | `source_union>0` |
| `edge_jaccard` | `same / (accepted_a+accepted_b-same)`，真正的边集合Jaccard |
| `edge_jaccard_available` | 边集合并集非空 |
| `same_edge_count/source_union_count/edge_union_count` | 对应原始计数，便于复核 |

计算使用float64计数比值。两集合均空时两指标为JSON `null`、可用性为false；一空一非空时为0且可用。旧含糊字段 `edge_overlap/edge_overlap_available` 已移除；下游如读取旧字段，应迁移到明确命名的新字段。历史 `artifacts/four_branch_affine_review_20261203/` 保留原样；当前格式在 `artifacts/four_branch_acceptance_20261203/`。

新增测试包含审查中的10源点例子：5条相同边、5条不同候选，断言源点级一致率=.5、边集合Jaccard=1/3，并覆盖源集合不交、一空、双空和全部6对分支。这项改动只更正差异度量，不改变四仿射、分支编号、成功判据或分母。

## 2. 工作文件、断言和历史日志核对

本轮修改前逐项比较 `git ls-tree 06967ec` 中2081个跟踪文件的提交blob与工作区 `git hash-object`：**差异0个**，当时工作树干净。凭据为 `commit_consistency_before_edits.json`。

已读取并核对原40项测试的覆盖与断言，包含仿射恢复、候选/源重排、掩码/全拒配/空批、退化与覆盖、双峰软硬差、冻结和无状态更新、GT边界、分支职责、语义采样、A/R原路径回归。已成功打开原 `new_module_tests.txt`、`pytest_output.txt` 和 `baseline_regression.txt`，原始结果确为40通过、扩大201通过1失败。

当前新增指标例子和两项权重身份拒绝测试后，该模块共43项通过。原A/R入口测试进一步拦截原整条pipeline、refiner.project/forward、原随机假设搜索、最终竞争及鲁棒后端，任何触达立即失败；实际触达列表为空。因此验收依据调用拦截及实际调用链，不将返回的常量 `refinement_calls/backend_calls=0` 当作计数证据。

扩大同范围回归本轮实际结果：**204 passed, 1 failed**。唯一失败仍为：

`tests/test_deferred_pipeline.py::test_candidate_reordering_identity_final_geometry_and_chunking`

本轮再次从 `d28a74d4d7ed10b9f018d82bd492ff1ed20c10cf` 导出独立快照，确认导入文件来自该快照，然后执行同一测试，仍出现16/16最终候选ID不一致。没有修改旧精定位来掩盖失败。当前两份完整输出见新artifact目录下 `pytest_output.txt` 和 `baseline_regression.txt`。

## 3. 官方教师文件的身份依据

本轮下载并实际加载的是**非register版 DINOv2 ViT-S/14，官方LVD-142M预训练权重**，不是随机初始化教师或ViT-L替代物。

- 指定源码提交：`7764ea0f912e53c92e82eb78a2a1631e92725fc8`。
- 复用本地干净源码目录 `.build/dinov2_source`，配置目录 `external/semantic_teacher_v1/dinov2` 为指向它的本地链接；加载器再次检查commit和跟踪文件状态。
- 从该提交的官方 GitHub raw 地址获取 `dinov2/hub/backbones.py` 和 `utils.py`，与本地两文件逐字节比较一致。官方 `_DINOV2_BASE_URL` 和模型名拼接给出下述URL。
- 权重直接通过HTTPS下载自 [Meta官方权重地址](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth)，最终URL未跳转。
- 文件长度：88,283,115字节。下载后的8MiB分片MD5计算得到multipart ETag `0bd1417efc23bdb1d69200156f5a22bc-11`，与官方响应一致。
- SHA256：`b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`，已固定到新模块配置。
- 原教师加载器严格加载所有参数，实际输出patch场 `[1,384,18,18]`。

身份判断来自指定官方源码的URL、官方HTTPS文件及响应完整性核对，不是仅给未知本地权重计算哈希。没有声称找到一个另行发布的官方SHA256清单；该SHA256是本次核对官方文件后固定的字节指纹。完整URL、官方响应headers、源码文件证明和ETag在 `official_download_receipt.json`。

新 `FrozenDinoTeacher` 在反序列化前要求固定SHA256匹配，缺少或不匹配直接报错；仅“形状可严格加载”不再足以接受另一个权重。原 `semantic_teacher.py` 完整保留。新包装器调用旧加载器时去除作为预期值的同名字段，避免与旧加载器自行记录的实测 `weights_sha256` 重复，再分别记录预期值与实测值。

权重和本地源码链接位于git忽略的 `external/`，没有把88MB权重提交到仓库。其他机器需要配置同版本本地源码和上述官方文件；加载时仍会核验指纹。

## 4. 真实教师、合成输入的零更新验收

新增脚本 `scripts/verify_four_branch_teacher.py`：默认要求语义开启、训练授权为false，拒绝已有输出目录，不读取数据集、不创建优化器、不保存训练checkpoint。实际运行命令：

```bash
.venv/bin/python scripts/verify_four_branch_teacher.py \
  --output artifacts/four_branch_acceptance_20261203/real_teacher
```

该验收只使用真实预训练**教师权重**；原结构、context、新SAR适配器和生成器为随机初始化测试实例，128/256定位器由原类构造并冻结。光学和SAR输入是合成且具有相同像素布局的图像，不是实际跨模态样本。GT和trusted mask只用于损失及离线评估，不进入预测。

实际检查结果：

| 部分 | 有梯度参数数 | 梯度范数 | 参数/缓冲状态 |
| --- | --- | --- | --- |
| 原结构模型 | 0 | 0 | 哈希不变，eval |
| 原context | 0 | 0 | 哈希不变，eval |
| 原128/256定位器 | 0 | 0 | 哈希不变，eval |
| 官方DINO教师 | 0 | 0 | 哈希不变，始终eval |
| 新SAR适配器 | 4 | 1.0394479084583907 | 哈希不变 |
| 新生成器 | 69 | 7.393647686267113 | 哈希不变 |

梯度均有限；图像输入无梯度。教师前向hook实际计数1；精定位与后端/竞争拦截计数0；优化器构造计数0，更新0。光学场 `[1,384,18,18]`，SAR场 `[1,384,32,32]`。有4个实际有效蒸馏中心样本，蒸馏损失 `0.9981940984725952`。教师本身按设计冻结/no_grad；“反向连通”指梯度到达SAR适配器及新生成器，不是给教师求梯度。

脚本在调用者一侧显式构造17×17公共控制点，用 `sample_support(source_mask, x) AND sample_support(target_mask, GT(x))` 形成统一有效域；不规则mask下289点中281点有效，同一mask供4分支使用。这验证调用层能遵循有效域协议，但不替代今后真实数据评价入口的逐项核对。

完整分组前后哈希、梯度、教师身份、损失、mask规则在 `real_teacher/teacher_acceptance.json`；同批四分支输出格式在 `real_teacher/evaluation_format.json`。调用计数基于hook及函数拦截；返回的静态0字段不作为验收证据。

## 5. 修改范围和后续边界

本轮只修改新模块的重叠统计、教师身份检查、相关配置/测试；新增真实教师验收脚本与凭据。原生成器 `four_branch_affine.py`、拟合 `four_branch_geometry.py`、新损失 `four_branch_loss.py`、入口 `four_branch_entry.py` 均与06967ec字节一致。原结构、候选、精定位、后端、训练文件未改。初版报告只增加历史状态说明并更正指标名称。

当前可确认：四槽与冻结设计保留，指标修正、历史日志核对及真实教师零更新前反向验收均完成。当前不能确认真实光学/SAR性能、生产结构checkpoint连通性、真实可见性mask、GPU吞吐或最终实验数据评价协议。旧精定位基线失败仍未修复；最佳分支监督的闲置风险也未解决。

不开展有限步真实更新冒烟或正式训练。本轮所有优化器更新保持0；任何后续更新仍需用户明确许可。
