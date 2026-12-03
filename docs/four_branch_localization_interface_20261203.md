# 四分支冻结后接入精定位：接口审计与固定选择

基点：交付`88cef517cff8be4eaa2f4bd429f58fe851ddbf94`；正式训练实际代码`975e9de449b2a24202ba8ff7da6a7d2a922acd8a`，祖先关系已核验。终点`endpoint_5000.pt` SHA256为`7ef7e3972ede4e202a4c8ce8e8842ebe1634ae02f45ce0a2615a6a96c5183697`，与服务器归档索引相等。

## 成熟旧路径：本轮固定使用

`sdgm/local_refinement.py:frozen_pyramid`从原编码器导出原生256输入的stride4/stride2图：64×64×64、128×128×32。`LocalEvidenceRefiner.project`使用已训练两侧1×1投影到32维，不新增层。`LocalEvidenceRefiner.forward(maps, source, centers, candidate_valid, source_support, target_support)`接受任意外部目标中心[B,N,K,2]，返回first/refined/valid/probability、stage4/stage2局部证据及残差；没有GT参数、没有隐藏循环状态。

原入口为`matching_foundation.run_matching`：冻结编码→候选→粗几何→全候选旧定位→`multicandidate_geometry.choose_after_refinement`→`robust_affine`。原入口本身存在跨粗假设竞争，不能直接整入口用于本轮。外部包装逐分支调用同一定位器，筛选时仅传该分支一个hypothesis及每源一个对应，不传其他分支；调用原函数即可保留其置信度、8px几何gate和最多3次分支内LS规则。跨分支排序、竞争、去重及选择均不执行。

输入约定：光学源像素中心(x,y)→SAR目标像素中心，全部外部坐标、位移以原生256像素计；align_corners=False，零填充。stride4特征中心偏移1.5，stride2偏移0.5；旧sample_map直接以原图坐标构造归一化采样网格。保留旧native支持检查，不改为新共享路径的额外feature-mask规则。

分支h：保留生成器selected_candidate/selected_valid和hard_valid；仅对其原已接受源点，用A_h*x初始化目标查询中心，K=1。不将投影本身视作定位输出。一级围绕该中心半径16px、间隔4px（81点）查询真实64图证据，softmax温度0.1，得到first；二级围绕同分支first半径4px、间隔1px（81点）查询真实128图证据，加入原tanh残差（上限0.5px）。源坐标不动；分支不交换位移、掩码或对应。没有可交换的神经隐藏状态。

定位器资格为candidate_valid AND 两级窗口active AND 最终目标native支持；原quality sigmoid≥0.5及原选择gate8px用于后端资格。每分支单独以其粗仿射作为唯一hypothesis调用原choose_after_refinement；每源最多一个对应。原robust_affine接收该分支筛选后的source/target/quality权重：2048次采样、原三角面积和线性奇异值检查、3px内点阈值、至少6内点、3轮IRLS、源bbox面积≥255²的0.05，私有seed2026112902。失败显式返回，不回退粗仿射。

权重：结构`reports/os_continuation_diagnostic_20261126/run/last.pt`，SHA`40aefd473566fa5c14557b9d9198bf26e8b2b753b35cb435bda589b28b6f19bc`；旧定位器`reports/matching_foundation_20261129/training/shared_refiner.pt`的head，SHA`67c97608d8251a22435ebfd1c83ae0f2fa566a0ae38f6e9658cfc1657ffd3b68`。`scripts/run_matching_foundation.py:train`保存2000步终点，投影／残差／quality均在该训练优化器中，源码有各组梯度检查。本轮运行前再核对实际文件、steps、config并strict加载全部参数，临时构造初值不参与推理。上下文与区域候选模块、DINO及SAR适配器沿用正式生成器完整来源，不扩大可训练范围；本轮所有参数冻结，无优化器。

## 后来的共享路径：本轮不使用

`SharedTwoScaleLocator`是实际128→256，最初256投影随机初始化；其默认review版不等于已训练定位器。`AdaptableSharedLocator`另有projection256_only／projection256_and_residual真实5000步终点，确有训练记录，不能笼统说全部未训练。两者refine_stage的optional_hypothesis_context非None仍抛NotImplemented；共享晚选入口先共享定位再按假设筛选，不符合本轮逐分支条件定位要求。本轮不使用此路径、不选其已验证结果较好的模式，也不混用其quality中性权重规则。

## 归档矩阵缺口

正式训练952对逐对归档仅保存分支身份、hard_valid、GT误差、选边／概率／覆盖统计、候选fingerprint及公共控制域fingerprint，没有affine_hard或任何[4,2,3]矩阵数组；全部31份运行文件的索引也无输出矩阵包。不能声称已与历史粗矩阵逐元素比较。

可行补充方案：用固定终点与原版本同一推理数学做只读重放，逐对核对候选／公共域摘要、槽身份、有效标记、RMSE及成功标记，并把本轮矩阵完整归档；包装器再与独立原四分支.forward参考逐矩阵比较。原有逐对归档只读不覆盖。此方案能补充可信参考，但不等同于核对不存在的历史矩阵；是否接受该替代需明确。

## 重新拟合诊断

原质量资格依赖定位后的局部证据，定位前没有同一quality。因此不伪造完全独立的“仅重新拟合”旧流程。接口可用同一最终资格mask、相同quality权重及同一后端，对原生成器选中的原始候选坐标再拟合一次，作为固定终端资格下的坐标替换诊断；它依赖定位后的mask/权重，不把全链变化全部归因于定位网络。完整保存原始选中对应、仿射初始化、两级对应、最终后端输入及各mask/权重。

## 矩阵参考已获用户确认，正式评价完成

用户明确接受本轮只读补存矩阵作为配对参考。实际执行`e1c5f19bfe21736e6d0aa855b6408462bf1014c8`，直接使用锁定参考矩阵和有效标记初始化，完整评价952对已完成。历史矩阵缺失限制保留，没有重复已有21项检查和独立粗复现。最终结果与所有阶段凭据见`artifacts/four_branch_localization_20261203/REPORT.md`；前述“待确认”描述仅记录前置审计当时状态。
