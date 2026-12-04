# 4×1真实100次更新冒烟：运行前锁定

本轮仅检查真实更新的工程正确性。基点ec4889b1bbc6acfc3d5342a73e513f91298bab74；不修改已有模型、损失、候选、定位和后端数学文件。不运行正式训练、完整开发评价、封存测试、融合或选择器。主链结束并完成审计后停止审查。

- 严格加载已交付4×1零步，SHA256 a48bd245059163e0a46c6e4a0bdf06ba047a48032921cea5ace7671ed6610133；不继承训练终点或上轮检查的梯度。
- 所有冻结检查点、设备UUID、FP32/float64求解、无AMP/TF32、无梯度累积等沿用锁定配置；加载前验证文件SHA，strict加载后264项值核验。
- 优化器完全沿用独立1×1：AdamW，lr0.001，weight_decay0.0001，betas(0.9,0.999)，eps1e-8，clip1.0，foreach=false，fused=false，恒定日程。只按实际更新推进scheduler。
- 同一8对训练样本、4个2对批次，原epoch1增强与固定A/R日程；每循环依次取loops%4，不重抽样、不改变候选context。实际每次输入指纹必须等于真实零更新检查归档。
- 主链目标100次实际更新，最大150循环。无监督不step，不推进scheduler；自然跳过与更新分开计。无AMP，溢出跳步计0。达到上限不足100则保存未完成并停止，不追加预算。
- 保存initial、25、50、52、75、100更新状态。每批核验冻结eval/grad/hash；记录查询和主要模块梯度。终点逐参数及模块组核验真实变化；不要求每参数每步非零。
- 第50步后单独人工清空所有监督掩码，以真实损失调用和已累积AdamW动量验证不step，模型/优化器/scheduler摘要不变。恢复原RNG，不消耗主链数据游标。计1人工探针循环、0更新、1跳过。
- 保存模型、优化器、scheduler、RNG、固定样本/增强/候选日程、游标、所有计数、AMP空状态。主链完成后，从真实序列化50步检查点单独回放同样的51/52两批。2次额外更新只计replay，不混入主链100；随后精确恢复主链100状态，并核验摘要与计数。
- 恢复预定容差：模型/优化器/scheduler atol1e-6、rtol1e-4；loss atol1e-5、rtol1e-4。RNG、离散日程及计数必须完全相同。记录实际最大差，不宣称CUDA逐位确定性。
- 只在0与100步用同一eval/inference模式、同一17×17原公共有效控制域监测8对，原图像素单位，GT投影RMSE≤3px，无效计失败。保存软GT误差、硬粗GT误差、软硬差、有效/拒配/支持/概率/失败阶段，以及成熟64→128与原后端后的最终GT误差及成功数。域摘要必须相同。监测不更新且不消耗训练RNG。
- 访问守卫只允许选定16张训练影像及train元数据，禁止开发/封存/其他影像。256对象只严格加载，禁止执行。

本地测试只含配置/时钟/跳过/容差检查，测试优化器更新0。实际运行最多100主链+2恢复回放更新；人工探针0更新。若任何阶段失败，保存现场并停止，不隐式重启。

```sh
PYTHONPATH=. /mnt/sda/zhushihao/Semantically-guided-disambiguation-matching/.venv/bin/python \
  -u -m scripts.smoke_cardinality_4x1_100 \
  --config configs/cardinality_4x1_smoke100_20261204.json \
  --source-manifest execution_source.json
```

正式5000次训练尚未授权启动。后续须重新加载锁定零步、创建全新优化器和正式日程，不能续用本轮冒烟状态。工程合格、8对优化响应、泛化性能三个结论不得互相替代。

## 第100步后审计异常及定点续接

7347927主链100步及两次监测已完成，随后SAR模块分组汇总因前缀额外拼接一个点而误计变化0，产生AssertionError；真实sar_adapter逐参数变化已保存且非零。主链更新、冻结和计数未受影响。原失败记录、100步状态和监测全部保留，不覆盖。

修正仅涉及审计分组前缀，并新增有真实SAR键名的回归测试。独立完成入口只允许读取该特定失败状态：严格重载冻结权重，验证已保存100步与failure_state一致，读取既有零步/终点，不增加主链更新、不重复监测；仅执行此前未运行的2次50→52恢复回放，最后重新载入100步状态。原目录逐文件SHA运行前后必须一致。原异常计入other_failures=1，不能写成无异常运行。

```sh
PYTHONPATH=. /mnt/sda/zhushihao/Semantically-guided-disambiguation-matching/.venv/bin/python \
  -u -m scripts.complete_cardinality_4x1_smoke_audit \
  --original-run /mnt/sda/zhushihao/cardinality_4x1_smoke100_20261204_7347927/run \
  --source-manifest execution_source.json
```
