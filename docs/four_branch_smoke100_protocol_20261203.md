# 四分支100次实际更新冒烟：运行前锁定协议

基点：`7fe51dca96851a4cac19f0b35e0252d48e5a344a`。用户明确授权本轮仅执行100次主链实际optimizer更新，完成后停止，不开展完整训练、验证或封存测试。本文与入口/配置/测试先固定提交，再运行；运行提交号和相对基点差异写入执行包凭据及最终交付。

## 固定训练条件

配置：`configs/four_branch_smoke100_20261203.json`。沿用同8对训练样本、原初始化seed2026120304、epoch1增强、固定4批×2对循环、原A/R身份散列候选规则和日程 `R,R,A,A,R,A,A,R`。样本/增强和全部模块初始state_dict与上轮零更新receipt核对。只读取冻结训练manifest、freeze receipt和16张选定图像；拒绝验证/测试/混合manifest和未选图像。

模型、四槽、偏好、温度、ε=.1、全部损失权重/候选容差/拟合阈值保持基点不变；精定位不改且拦截调用，不增加最终选择。仅新生成器及新SAR适配器进入optimizer，原结构/context/R/128-256定位器/官方DINO全部冻结eval。

## 优化器与预算

| 项目 | 锁定值 |
| --- | --- |
| 优化器 | AdamW |
| lr / weight_decay | .001 / .0001 |
| betas / eps | (.9,.999) / 1e-8 |
| 梯度裁剪 | norm1.0，只在有有效监督时backward后执行 |
| 学习率日程 | constant，无warmup、衰减或监测选参 |
| 实现 | foreach=false、fused=false，明确锁定实现，不改AdamW数学 |
| 配置依据 | 既有 `configs/candidate_relation_disambiguation.json:training_entry` 的lr/decay/betas/clip/constant，显式记录eps和实现flag |
| 主链目标 | 100次实际optimizer.step |
| 主链安全上限 | 150次循环，达上限仍不足100则未完成，不放宽监督 |
| 设备 | 原cuda:6 RTX5090、UUID c32175d3-7e65-83aa-a3f6-fb85fe6a6c17 |
| 数值 | FP32、AMP/TF32关闭、matmul highest、CPU2线程、cudnn benchmark=false/deterministic=true，全局strict deterministic=false |

主链独立记录loop、actual_updates、natural_skips，并用optimizer step post-hook独立核验实际调用数。不是以循环数或损失是否为0推断更新数。

整批没有任何正权重损失的有效监督时，跳过backward/clip/step：检查候选集合监督项数、有效几何职责、有效蒸馏样本，不用loss数值==0作资格判断。无监督跳过也推进数据批次和主链循环计数。

## 人工无监督与恢复探针

第50次更新后，主optimizer已有momentum；用同批真实预测，把query/control/trusted监督mask全部关闭，仅验证跳过路径。比对模型与optimizer完整摘要，要求step hook增量0、权重/动量/step状态均不变。人工探针单独1次loop/0更新，不能记为主链自然跳过。

第50次主更新保存检查点，正常主链继续51、52并另存连续参考，再继续到100。主链结束后，在独立模型存储和独立optimizer上从磁盘50重载，恢复Python/NumPy/torch CPU/当前CUDA RNG、数据/候选日程、配置/源身份和全部计数，重放同51、52批。额外2次真实更新单独记为replay，不计入主链100；主模型/optimizer不受回放修改。

预定容差：模型/optimizer浮点张量atol1e-6、rtol1e-4；逐步loss atol1e-5、rtol1e-4；样本、候选指纹、日程、RNG与整数计数严格一致。CPU单元测试使用精确比较。CUDA存在非确定反向累加，不宣称逐位一致，不依据观察结果放宽容差。回放检查失败也不会追加主链更新或隐式重跑。

单元测试的微型CPU恢复用例会产生3次合成AdamW更新，独立记录于 `synthetic_test_updates.jsonl`，不混入真实GPU主链或回放计数；其余跳过/计数测试不进行真实更新。

## 状态、冻结与固定监测

所有新参数和optimizer按25次实际更新保存，另存0、50、连续52、100及最终主链包。检查点保存新生成器/SAR适配器完整state_dict、完整optimizer、随机状态、日程/样本/候选规则、loop/update/skip/探针计数和冻结检查点身份/参数缓冲摘要。冻结权重沿用实际文件和SHA，不复制88MB教师到每个新checkpoint；恢复需要这些固定源文件，加载前验证。

每批核验原模块eval、requires_grad=false、grad=None；每10次及各探针/监测边界完整参数和buffer哈希复核，源文件运行前后SHA复核。每步记录四查询梯度和主要模块梯度；终点逐参数比较真实变化，核验查询4行均有实际变化，不要求每个参数每步非零。

固定训练监测只在0和100执行，同8对/增强/候选/公共GT有效控制点。分别报告软/硬GT误差、<=3px成功率、有效率、软硬差分位数、拒配/概率/支持/覆盖、职责/查询梯度/参数变化、源点一致率/边集合Jaccard/公共有效域变换差异。无效计失败；保留四槽；不选一个作最终输出。监测求梯度只作诊断，不step；不按中间结果调整配置或追加预算。

本轮只做固定8对训练样本上的工程冒烟。100次和单一seed不证明性能、泛化、多样性或分支职责长期均衡；不要求4分支获胜次数相等。结束后交付原始日志、代码/配置提交、各链计数、冻结/恢复凭据及0/100对照，停止。
