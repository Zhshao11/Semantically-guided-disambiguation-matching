# 匹配基座接口与开发范围

本模块把候选生成与完整下游分开。当前权重及窗口适用于原生256、uint8单波段光学/SAR；不同输入或新数据源需要显式适配，不能默认继承本开发评价协议。

## 推理链路

```mermaid
flowchart TD
    I[光学 / SAR与显式有效区] --> F[同一冻结前端：stride2 / 4 / 8]
    F --> A[A：4结构候选]
    F --> B[B：2结构+2结构上下文]
    A --> G[共用多候选几何：最多8个解释]
    B --> G
    G --> L[全部候选查询stride4局部证据]
    L --> R[围绕连续预测重新查询stride2证据]
    R --> S[局部证据+几何：选择或拒配]
    S --> H[鲁棒仿射估计与退化检测]
    H --> W[SAR重采样至光学坐标系]
```

几何粗阶段不把每个源点锁死到某个槽位。保留的不同解释在精定位后重新利用局部质量与几何相容性竞争；全部有效候选都获得相同窗口与两层查询预算。近似并列的不同全局解释允许整对拒绝。

## Python接口

核心入口为`sdgm.matching_foundation.run_matching`：

```python
result = run_matching(
    model, context, shared_refiner, projection,
    optical, sar, source_support, target_support,
    method="A",  # 或"B"；下游不读取该标记
    config=config,
)
```

影像张量为`[1,1,256,256]`、float32、`uint8/127.5-1`。支持掩码为同尺寸bool，不代表真实SAR可见性，不通过像素值是否为0生成。接口没有GT、矩阵、标签或教师参数。候选生成只使用影像特征和显式有效区。

| 返回字段 | 含义 |
| --- | --- |
| `candidates`, `candidate_valid` | `[144,4,2]`原图候选坐标及有效性 |
| `coarse_hypotheses` | 保留的多个光学→SAR仿射矩阵 |
| `refined`, `refined_valid` | 同样四槽位的连续精定位与有效性 |
| `local_probability` | 同一共享质量头输出；尚未作概率校准 |
| `selected_slots` | 每源点0–3或−1拒配 |
| `selected_valid`, `selected_xy` | 最终选择；无效项必须读取mask后使用 |
| `final` | `valid/reason/matrix/inliers`及拟合诊断 |
| `registered_sar`, `registered_valid` | SAR在光学网格的重采样与有效区；失败时为None |
| `timings` | 特征、候选、几何、精定位、选择、鲁棒拟合、重采样的同步耗时 |

`final.matrix`使用零基像素中心、x/y坐标和列向量，映射光学→SAR。重采样时直接在SAR查询`H*x_optical`；OpenCV设置`WARP_INVERSE_MAP`，不能再次把矩阵方向倒转。

## 局部精定位

已有三次平均池化决定实际网格中心为`s*k+(s-1)/2`，其中s为2、4、8。新增头不替换冻结编码器，也不假设已有高分辨率特征已满足跨模态精定位精度。

第一层在实际stride4、64通道特征上查询9×9网格，原图半径16px、间距4px；第二层在实际stride2、32通道特征上围绕第一层预测重新查询9×9网格，半径4px、间距1px。共享学习投影后计算局部匹配代价，以概率加权位置加上限幅±0.5px残差产生连续坐标。这里的插值只用于读取已存在的特征场，不能增加观测分辨率，也不同于对粗坐标直接放大/插值。

A/B共同使用一个局部精定位器，训练时同一批源点的两路4候选池等权监督。候选全部由冻结生成器产生，GT只用于训练损失与评价，不能注入候选、移动前向窗口或把光学特征搬到SAR。

## 单对命令

```bash
export PYTHONPATH=.
.venv/bin/python scripts/match_image_pair.py \
  --optical /path/to/native256_optical.png \
  --sar /path/to/native256_sar.png \
  --optical-mask /path/to/optical_valid.png \
  --sar-mask /path/to/sar_valid.png \
  --method both --output /path/to/new_pair_output
```

未提供mask时明确视为全图有效，零像素仍有效。命令拒绝隐式放大、RGB转灰度和覆盖输出目录。结果包含两路的变换/失败原因、候选与精定位、注册影像及有效区。该入口不读取训练/验证清单，无需GT，可用于检查封存测试之外的自有开发样本。

## 当前证据与限制

固定开发使用一个首登记上下文种子、一个共享精定位训练种子和952对既有OS验证图像。候选覆盖约提升4.74个百分点，但3px开发配准成功率仅净增11对，family区间跨0；当前精定位和选择仍有明显残差。条件配准误差须和拒配率共同阅读，全部尝试对都计入成功率分母。

完整结果见`artifacts/matching_foundation_20261129/REPORT_zh.md`。正式论文需要另行确认数据源/底图精度、方法、模型、划分、门槛与计时协议。当前流程不认证1–2px真实监督，也不自动适用于非仿射变形、完整SAR物理可见性或更大原生输入。封存OS最终测试和UBCv2不在本轮使用范围内。
