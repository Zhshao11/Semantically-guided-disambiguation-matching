# 结构区域路由v1：代码审查入口

本提交只交付模块、配置、接口接入及数值测试。**等待用户审查后才能训练；当前没有训练、优化器更新、模型checkpoint或效果实验。** 区域来自结构特征，不称语义区域，也不把有区域槽解释为已学到语义。

## 文件入口

| 文件 | 审查内容 |
| --- | --- |
| `sdgm/structure_region_routing.py` | 局部软分配、掩码池化、空槽、区域兼容、点级有界偏置、四候选、单独的稠密损失 |
| `sdgm/region_routing_config.py` | 历史训练logit尺度的哈希核验；学习／固定空间分配版本的共同权重初始化 |
| `configs/structure_region_routing.json` | 64槽、邻域、坐标、强度、损失、候选契约、冻结范围、后续比较协议及未训练状态 |
| `sdgm/matching_foundation.py` | 仅在候选生成处新增`R/R_fixed`，分析结果单独返回；共用下游不读取区域信息 |
| `tests/test_structure_region_routing.py` | 独立NumPy公式、有效性、梯度、坐标、四槽接口、关闭回退及共用下游回归 |
| `scripts/audit_structure_region_routing.py` | 只用合成特征做一次前向/反向，记录梯度和参数哈希；没有优化器或数据集读取 |

现有基座固定版本为`810f95ddd0aeff33d5c12b86ff8e515d91132892`；本次新增代码的固定提交号见交付消息。原结构、上下文头、共享精定位器、几何决策和估计均不在本模块训练范围内。

## 1. 点→区域：维度、局部性与空槽

每侧8×8固定锚点、共64槽。对于H×W特征网格，锚点是`((rx+.5)*W/8-.5, (ry+.5)*H/8-.5)`，间距分别为W/8、H/8。当前32×32网格上锚点间距4个粗网格单位，即32个原图像素。

每个点只允许分配到最近锚点索引周围的3×3槽，边界截断后可为4或6槽。距离惩罚逐轴除以该轴间距。内容项为各模态独立的1×1卷积`D→64`；固定空间消融把内容项设为0，保留完全相同的空间先验。

`assignment`为`[B,P,R]`，softmax严格沿最后的R维。无效点整行置0；有效点归属和为1，不沿P归一化，不强制等面积。

区域特征先由各模态`phi: D→64`逐点投影，再用`A.transpose(1,2) @ phi(F)`聚合，分母沿P求和。数值实现用`mass.clamp_min(1e-6)`；质量不超过1e-6的槽显式无效，池化向量置0。兼容矩阵中涉及无效槽的项也置0，不能把空槽视为正常区域。分配图仍表示逐点软归属，不因槽质量阈值而被重新强迫均衡。

掩码外特征先置0，包含NaN或极大值也不影响有效聚合。掩码内非有限特征报错。掩码只表示给定的图像支持，不代表SAR物理可见性。

## 2. 区域→区域→点

区域向量分别经过独立`W_o/W_s:64→64`，L2归一化后计算完整`64×64`余弦兼容矩阵。唯一有效性屏蔽来自空槽；没有同编号对应假设、跨图空间距离限制、跨图硬top-k或一一匹配。

源点归属由源分配图双线性采样，沿用现有`align_corners=False`和特征边界延拓。原图坐标映射到32网格为`(x-3.5)/8`。**基座显式传入`source_query_valid=sample_support(原图源掩码,X,image_hw)`，与原A路径相同；不能用粗分配图插值支持另行决定源点是否可匹配。** 越界或非有限坐标仍无效。

部分粗分配支持插值后，沿R重新归一化；完全没有粗分配证据的原图有效点仍可检索，区域分配与偏置为0，退回基础结构分数。分析中`source_valid`表示源点可匹配，`routing_source_valid`表示可取得区域证据，`coarse_source_valid`保留完整粗支持的保守诊断。若单独调用模块且省略`source_query_valid`，保留粗mask完整插值支持作为兼容兜底；只有粗mask不能还原原图孔洞，接入基座或新的trainer时必须显式传入原图查询有效性。

点对支持为`A_o(X) @ C @ A_s.transpose(1,2)`，覆盖全部目标位置。这里只是区域对点的搜索偏好；候选位置始终是目标粗网格的具体像素坐标，不用锚点中心替代。

均值只在有效目标网格上计算；无效源查询偏置为0。最终无效源／目标的稠密分数为`-inf`。全无效输入的候选和损失均安全处理，不产生NaN。

## 3. 有界偏置和尺度来源

基础结构分数仍是归一化描述子点积除原温度0.1。该logit已经包含温度，损失不再额外除温度。

历史固定训练监测的结构logit行内RMS标准差为1.4346930859021165，来源及SHA-256在配置中核验；没有使用验证集重新校准。第一版令：

- `alpha_max = 0.1 × 1.4346930859021165 ≈ 0.1434693`；
- `alpha = alpha_max × sigmoid(raw_strength)`；
- 初始比例0.1，所以初始alpha≈0.01434693，为非零值；
- `route_temperature=0.1`，仅作用于区域支持的tanh，不改变基础结构logit。

偏置为`alpha*tanh((T-valid_target_mean(T))/route_temperature)`，绝对值不超过alpha。限制幅度并不保证@4不会下降；保留前2结构峰也不等于保留全部原4结构命中。

## 4. 外部候选四槽契约

```python
output = router(F_o, F_s, X, mask_o, mask_s, S_struct,
                source_query_valid=native_query_valid)
# output['candidate_xy']:    B,N,4,2
# output['candidate_score']: B,N,4 —— 原基础结构logit
# output['candidate_valid']: B,N,4
```

先保留2个原结构NMS峰，再从全部有效目标网格的融合分数补2个峰，沿用现有顺序24px NMS。结构优先，跨来源抑制/去重；回填指从剩余网格继续取融合峰，不重新放宽NMS或复制点。确实耗尽则`indices=-1,valid=False,xy=0,score=0`。原生1024网格保持不变，另测试了只存在一个目标位置时的四槽占位语义。

`candidate_score`全部从候选所在位置的`S_struct`重新取值，包括区域补充峰；`candidate_fused_score`和`candidate_origin`单独作分析，0表示结构、1表示融合补充、−1表示无效。可选`candidate_descriptors`从原目标结构特征图按原采样法读取并L2归一化，仍为D维，不使用新区域向量替代。

`routing_enabled=False`，或有效alpha恰好为0时，显式执行原四结构候选路径。测试覆盖同分、无效目标、零上限和数值为0的强度，要求候选坐标/索引/分数/有效性精确一致，不依赖“2＋2应该相同”。

当前完整基座只读取点坐标和候选有效性，不消费区域信息。原A/B候选路径保留；新区域适配器将基础分数放入旧`scores`字段，把完整区域分析单独放入`candidate_analysis`。没有把C、T、分配或槽描述子接给精定位、选择或拒配。

## 5. 稠密训练损失及冻结边界

```python
from sdgm.structure_region_routing import retrieval_mass_loss
out = router(F_o, F_s, X, mask_o, mask_s, S_struct,
             source_query_valid=native_query_valid)
loss, status = retrieval_mass_loss(out, geometry['positive'], geometry['supervised'])
# 正集合必须由现有8原图像素规则生成；geometry仅到这里。
if status['skip_update']:
    # 后续获准的trainer应跳过optimizer.step()。
    pass
```

损失用有效目标全网格的logsumexp减正邻域logsumexp，沿所有有效查询平均。GT图外、正集合为空、源点无效或目标全空均排除；无有效监督时返回有限、可反传的0及`skip_update=True`。没有附加均衡、语义、KL、几何或困难负例损失。

输入结构特征与结构logit在模块内部detach，避免误把梯度传到冻结前端。内容分配、phi、W和raw_strength均有合成梯度检查。硬候选NMS无梯度；监督直接作用于候选前的`mixed_scores`。推理签名没有GT或变换参数。预留的独立语义kwargs在v1显式拒绝非空输入，避免静默使用／忽略后却称为语义机制。

## 6. 固定空间分配消融与基座接入

```python
from sdgm.region_routing_config import load_region_config, build_region_variants
config = load_region_config('configs/structure_region_routing.json')
variants = build_region_variants(config)
learned = variants['region_learned']
spatial = variants['region_spatial']
```

固定空间版本由学习版本深拷贝后去掉两个内容头。phi/W/alpha初值逐项一致，但参数存储独立。固定空间分配只依赖锚点、距离和mask；区域描述子及跨图兼容仍依赖结构内容。这个按要求设置的消融移除了内容头，**不是等参数量对照**。

审核并训练后，可在原`run_matching`的同一个下游调用：

```python
# A/B仍按原方式调用；R/R_fixed需显式传相应模块。
result = run_matching(model, context, shared_refiner, projection,
    optical, sar, optical_valid, sar_valid,
    method='R', config=foundation_config, region_router=learned.to(device))
# 固定空间消融使用method='R_fixed'和spatial。
```

当前随机初始化只用于接口测试，不能据它评估候选或配准效果。本次没有生成可用于效果实验的训练权重。

## 7. 本轮已做与待批准事项

专项测试覆盖独立NumPy分配/聚合/损失、空槽、掩码外值、全无效输入、坐标插值、非零新分支梯度、冻结输入无梯度、稠密监督、原结构旁路、去重和耗尽、关闭精确回退、远处兼容区域检索以及完整共用下游回归。

后续补测复现了旧提交在不规则原图源mask下的真实差异，现已修复。新增测试包括：源/目标内部孔洞和边界缺口、缺口附近连续查询、无粗证据的原图有效小岛；关闭路由后候选有效性、有效候选坐标、最终采纳点和几何结果一致。受控局部证据用例要求两路均得到有效单位仿射，另有真实冻结前端/局部头的回归。双批次手工分配和余弦兼容矩阵逐项独立核验`A_o C A_sᵀ`、有效目标均值、tanh偏置及融合分数，不依赖最终选峰判断正确性。

合成审计命令只有前向与一次backward，没有optimizer、数据集读取、训练循环或checkpoint导出：

```bash
export PYTHONPATH=.
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/test_structure_region_routing.py
.venv/bin/python scripts/audit_structure_region_routing.py
```

默认审计输出为`reports/structure_region_routing_review_20261129`，已存在时须另设`--output`。参数哈希检查反向前后相同，`optimizer_steps=0`。梯度可达和接口通过不代表区域路由有效。

用户代码审查通过后再确定训练预算并训练。之后统一冻结现有下游，比较A原4结构、B现有上下文、R学习区域、R_fixed固定空间区域；主结果仍为开发协议下RMSE≤3px成功率、含拒配失败率、配对family区间及耗时。区域占用、熵、空槽、路由幅值与候选覆盖作为解释。若适配精定位器，需另训三路共用的一个版本，再统一重评。正式论文协议仍待确认，封存测试不在本轮范围内。
