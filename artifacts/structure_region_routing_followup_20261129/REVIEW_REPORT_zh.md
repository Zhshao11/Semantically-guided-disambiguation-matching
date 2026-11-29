# 区域路由审查补测：源有效性契约与独立区域返回点公式

**两项检查完成，并修复复现出的源点有效性差异。未训练，optimizer_steps=0、parameter_updates=0，没有生成模型权重或运行数据集效果实验。** 全套123项测试通过，其中25项区域专项测试；27条既有警告来自无地理参考的测试栅格。

基于先前审查提交4dcce89c0232e4b6207c8a010f3248367ca77a6f。本次固定提交号见交付消息；仓库为https://github.com/Zhshao11/Semantically-guided-disambiguation-matching。

## 1. 不规则源掩码关闭回归

构造源/目标的内部孔洞、边界缺口，并固定16个查询，包括缺口附近连续坐标、边缘坐标、明确无效点，以及原图有效但四周粗分配支持全空的小岛。受控局部证据不使用区域路由或GT，令正确候选可产生一致几何，要求最终必须得到有效单位仿射，不允许以“两路都失败”通过回归。

旧代码先行测试失败：4个原图有效查询被R额外拒绝，16个候选有效位不一致（64位中25%）；见before_fix.log。这是人工构造用例的复现，不意味着现有OS数据已出现相同问题。

修复为两层契约：

- `source_valid`：原图源点是否可匹配。基座统一用`sample_support(source_support, X, image_hw)`，显式以`source_query_valid`传入R；与A最终掩码相同。越出原图／非有限坐标即使被错误声明有效也仍拒绝。
- `routing_source_valid`：是否取得有效区域分配证据。局部粗支持不完整时，对已有归属重新归一化；全部为空时分配为0，T、偏置为0，显式取原4结构候选而非依赖2＋2等价，保留原图有效查询的结构检索，不因此额外拒配。
- `coarse_source_valid`：保留完整粗支持的保守诊断。它不再替代基座的原图查询契约。单独使用模块且不传`source_query_valid`时，仍以此作为兼容兜底；新的基座／trainer需显式传入原图查询有效性。

关闭路由后，A/R的候选有效性、有效候选坐标、最终采纳点／槽位／对应坐标、有效单位仿射和注册有效区一致。另补真正的冻结结构前端与局部头、同样不规则mask与连续查询的完整回归；再检查开启路由时部分／全空区域证据也不会额外改变源点准入。

无效占位不作为对应使用：旧A在无效源点上可能仍保留未定义的候选／局部计算数值，R明确置0。两者无效位一致，比较候选坐标和局部证据时只在声明有效的契约范围内比较，不要求未使用的占位值相同。

## 2. 独立核验A_o C A_sᵀ及融合链

手工设置2个批次、每批3个查询、2个光学区域、3个SAR区域、4个目标位置。两批的归属、可实现的余弦兼容矩阵、基础分数和有效目标子集均不同，包含无效源查询和目标空位。

测试独立以四层Python/NumPy循环累加`sum_r sum_t A_o[b,i,r]*C[b,r,t]*A_s[b,j,t]`，逐批次计算有效目标均值，再以独立NumPy tanh求偏置与融合分数。没有调用模块的bmm来构造期望结果，也不依赖最终NMS或候选命中。

依次核验完整C、T、有效目标均值、tanh偏置、融合logit及无效位置−inf。两个批次的数值刻意不同，使跨批次广播／混合不能靠相同输入被掩盖。此项在修复源契约前已经通过，补足的是此前未独立验证的核心公式链。

## 3. 相关文件

| 文件 | 改动 |
| --- | --- |
| [核心模块](../../sdgm/structure_region_routing.py) | 显式原图源点准入，区域证据与源点有效性分离 |
| [基座适配](../../sdgm/matching_foundation.py) | 从现有原图support计算并传入source_query_valid |
| [测试](../../tests/test_structure_region_routing.py) | 新增5项检查：不规则关闭、开启准入、越界保护、真实前端回归及双批次独立公式 |
| [配置](../../configs/structure_region_routing.json) | 记录source_validity_contract |
| [接口说明](../../docs/structure_region_routing_review.md) | 更新调用示例与不完整区域证据处理说明 |

verification.json对照固定旧提交，确认`run_matching`函数AST未变；coarse.py、local_refinement.py、multicandidate_geometry.py、semantic_supplement.py逐字节未变。修改限定为候选适配和区域源点契约，未改变下游决策、窗口、迭代、几何阈值或基础检索分数。

最终数值审计见final_numerical/numerical_review.json（numerical/保留前一修复版本的审计），确认新增区域参数梯度可达，反向前后参数哈希相同、输入冻结特征／logit无梯度。当前提交继续等待用户代码审查，不启动训练或正式比较。

```bash
export PYTHONPATH=.
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/test_structure_region_routing.py
# 需新的审计目录；仅forward/backward，不更新参数。
.venv/bin/python scripts/audit_structure_region_routing.py --output reports/new_region_followup_review
```
