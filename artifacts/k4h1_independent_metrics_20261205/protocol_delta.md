# 与旧K4/H1八项报表的区别

本轮只重算历史完整集K4/H1，使用用户新提供的独立实现，不回改旧记录或小数据集B0--B3结果。

- 新I为原生匹配/精化/原生筛选及公共有效性过滤之后、公共RANSAC之前的实际端点；来自旧补测NPZ的final_source/final_target/final_scores。旧initial_*是rawK4池，不是新I，禁止用于新分母。
- 新O为公共RANSAC接受后返回掩码选中的I原始行；不是全部RANSAC前对应，也不是从估计矩阵生成的点。少于6内点等失败时O空。
- 新B=C(I)、NCM=C(O)，C为GT端点误差严格<3px后按目标坐标精确去重；NOM保留O的全部原始行。Recall=NCM/B（B0时0）、Precision=NCM/NOM（NOM0时0），两者对全部1696对宏平均。保证Recall在[0,100%]。
- SR为独立16×16共同有效探针RMSE严格<5px，完整失败分母；RMSE为所有有限有效逐对误差的算术均值。它们不由对应正确点计数代替。
- Params为原含教师实际部署全部参数；GFLOPs以用户FlopCounter、2FLOPs/MAC对固定24对真实验证输入完整原生forward计数并均值。旧两次随机合成输入FLOPs不作为本轮结果。
- Speed为用户benchmark_speed的360次正式串行循环总对数/总循环秒，包含循环与记录小开销；旧sum(逐次E2E秒)或中位延迟倒数不作为新FPS。固定24对、3轮、每对预热3/重复5，速度先于FLOPs。
- 精度重算仅使用缓存，不新增封存测试观察；资源只读取指定24对官方val，checkpoint、精度、模型、阈值保持历史部署。无训练、选模或新测试影像前向。
