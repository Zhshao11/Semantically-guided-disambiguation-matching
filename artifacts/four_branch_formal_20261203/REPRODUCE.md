# 固定运行复现

实际训练代码：`975e9de449b2a24202ba8ff7da6a7d2a922acd8a`，结果汇总提交不等于运行代码。

```sh
git checkout 975e9de449b2a24202ba8ff7da6a7d2a922acd8a
# 在独立目录配置 reports/ 与 external/ 为已锁定来源；生成/核对 execution_source.json。
/mnt/sda/zhushihao/Semantically-guided-disambiguation-matching/.venv/bin/python -u -m scripts.train_four_branch_formal --config configs/four_branch_formal_20261203.json --source-manifest execution_source.json
```

服务器实际目录：`/mnt/sda/zhushihao/four_branch_formal_20261203_975e9de`。
源码清单见execution_source.json，配置及权重SHA见run/locked_config.json与run/initialization_receipt.json。只允许在已审查配置/来源下新开正式运行；本交付不授权追加本次预算。

已完成后的纯只读核验：

```sh
.venv/bin/python -m scripts.audit_four_branch_formal --run artifacts/four_branch_formal_20261203/run --output artifacts/four_branch_formal_20261203/analysis
```

此审计不构建优化器、不运行模型前向。恢复只允许使用本次正式状态并显式指定`--resume`，不可从冒烟状态恢复。
