# 结构区域路由v1：固定代码审查交付

**当前状态：等待用户代码审查，尚未训练或开展效果实验。** 只完成实现、合成数值测试及接口回归；测试通过不代表区域路由有效，也不构成创新性或语义区域的证据。

仓库：https://github.com/Zhshao11/Semantically-guided-disambiguation-matching

新增代码的固定提交号见交付消息与delivery_sync_receipt.json；作为不变下游参照的版本为810f95ddd0aeff33d5c12b86ff8e515d91132892。

## 审查入口

| 文件 | 重点 |
| --- | --- |
| [核心模块](../../sdgm/structure_region_routing.py) | 分配/池化维度、空槽、兼容矩阵、T返回点对、有界偏置、4候选与基础分数、独立损失 |
| [配置](../../configs/structure_region_routing.json) | 64固定锚点、3×3局部槽、幅值参考、8px监督、冻结范围和后续对照 |
| [配置核验与消融初始化](../../sdgm/region_routing_config.py) | 训练logit尺度来源哈希；固定空间消融其余权重拷贝一致 |
| [基座适配](../../sdgm/matching_foundation.py) | 仅新增R/R_fixed候选入口和分析旁路；不把区域信息送入下游 |
| [专项测试](../../tests/test_structure_region_routing.py) | 独立公式、有效性、梯度、坐标、关闭回退、候选预算及下游回归 |
| [合成审计脚本](../../scripts/audit_structure_region_routing.py) | 一次forward/backward，零优化器更新，无真实数据读取 |
| [设计与接口说明](../../docs/structure_region_routing_review.md) | 逐条设计解释、API、未来比较和限制 |

## 实现边界

- 仅结构特征：局部软点归属→64区域槽→完整跨图区域余弦兼容→点对有界偏置。没有跨图坐标门控、区域top-k、区域一一匹配或等面积约束。
- 各点对R维softmax；掩码加权池化沿P求和。空槽显式无效，Z和涉及它的C项为0。全无效输入安全返回4个无效占位，损失有限且可反向。
- 外部保留2结构峰，再按原24px顺序NMS从全目标网格补2融合峰；耗尽则无效，不复制、不放宽半径。关闭路由明确使用原4结构路径。
- candidate_score只返回原结构logit，candidate_fused_score、来源及所有区域中间量另存分析。可选描述子仍采样原目标结构特征，维度不变。
- 候选前的稠密融合logit使用现有8px正集合概率质量损失，不额外除结构温度。无有效监督返回skip_update=True，未来trainer需跳过优化器更新。
- 固定空间消融移除内容头，其余phi/W/alpha权重逐项相同、参数不共享；这是指定的内容分配消融，不宣称等容量。

## 数值与接口证据

118项全套测试通过，其中20项区域专项测试。已有27条警告来自无地理参考的栅格测试，无新区域警告。

最终合成数值审计见final_check/numerical_review.json：未读真实影像，未评价验证/测试，未生成模型checkpoint。两个版本均记录optimizer_steps=0、parameter_updates=0；反向前后参数哈希完全一致，输入结构特征和logit无梯度。

学习分配版参数41,217，固定空间版参数24,705。两者alpha初值均为0.01434693，上限0.14346930。参考训练logit标准差为1.4346930859021165，幅值上限为其10%，初始强度为上限10%；来源不涉及验证校准。

| 梯度组（合成输入，未更新） | 学习分配 | 固定空间 |
| --- | ---: | ---: |
| phi_optical | 0.0016747441 | 0.0016771966 |
| phi_sar | 0.0022008728 | 0.0021989985 |
| compatibility_optical | 0.0011798665 | 0.0011801253 |
| compatibility_sar | 0.001204055 | 0.0012040546 |
| raw_strength | 3.4638804e-05 | 3.4899764e-05 |
| content_optical | 9.6825774e-06 | 无内容头 |
| content_sar | 5.1093491e-05 | 无内容头 |

这些数值仅证明梯度路径可达，不证明学习充分或评分有效。区域占用、分配熵及空槽分别记录在合成审计中，没有把它们加入辅助损失。

integration_static_verification.json另行对照固定基座：原A/B生成器数学主体未变，共用消歧至重采样的AST及原返回字段未变；local_refinement.py、multicandidate_geometry.py、coarse.py和semantic_supplement.py逐字节未变。基座只新增可选region_router参数、候选入口及candidate_analysis旁路。专项测试还验证路由关闭后整个共用流程的候选、精定位、选择和几何结果精确一致。

## 下一步状态

没有开始训练；训练预算尚未选定，等待用户审查。审查通过后再在训练集拟合区域分支，并以同一冻结下游比较原4结构、既有上下文、学习区域、固定空间区域。主要看完整基座3px开发成功率、含拒配失败率、family配对区间及耗时，候选覆盖和区域统计作解释。正式论文协议仍待确认，OS最终测试及UBCv2继续封存。

```bash
export PYTHONPATH=.
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/test_structure_region_routing.py
.venv/bin/python scripts/audit_structure_region_routing.py --output reports/new_region_numerical_review
```

原始数值检查保留在根目录，最终固定代码的审计以final_check/为准。新输出目录不能覆盖旧审计。上述命令均不训练。
