# 有界冒烟交付审计

配置基点 `33db5e17e9981244d31f35baa11a6cf31ac12fec`，实际执行提交 `5218844e5f23fde1a72654c4e2b8c87e707f56a7`。四组各100次主更新及2次恢复额外更新已完成，所有进程停止。此目录只保存离线证据、审计工具和汇总，不包含训练入口或新增更新授权。

完整报告、291个原始证据文件、原始日志／节点数组及归档位于工作区 `outputs/candidate_smoke100_20261204/`；32个checkpoint原件保留在该目录 `execution_delivery_mapping.json` 指明的远端位置，其大小和SHA256列在 `evidence_index.json`。零更新的初次入口失败另存于交付包的 `preflight_40e5b1a/`。

仅从现存证据重新生成审计汇总（无模型、影像或优化器读取）：

```sh
.venv/bin/python artifacts/candidate_smoke100_20261204/summarize_evidence.py ../outputs/candidate_smoke100_20261204
.venv/bin/python artifacts/candidate_smoke100_20261204/render_report.py ../outputs/candidate_smoke100_20261204
```

上述工具只读取已保存JSON／NPZ和日志；不得用审计结果触发补跑、调参或正式训练。
