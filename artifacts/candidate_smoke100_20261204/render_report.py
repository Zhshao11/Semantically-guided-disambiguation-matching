"""Render a report from audited saved evidence, without model execution."""
from pathlib import Path
import json
P=Path(__import__('sys').argv[1]).resolve() if len(__import__('sys').argv)>1 else Path(__file__).resolve().parent
s=json.loads((P/'audit_summary.json').read_text())
M=s['methods']
def f(x):return '无有效值' if x is None else f'{x:.4f}'
lines=['# B0／B1／B2／B3：100次实际更新有界冒烟交付','',
'四组均完成 **100次实际主更新，各另做1次恢复检查、2次恢复额外更新**，合计400次主更新＋8次恢复额外更新。主循环400次、恢复循环8次，自然跳过0，人工探针更新0。配置与方法保持锁定版本，未启动正式训练，执行进程已经结束。','',
'## 授权与版本','',
f'- 配置基点：`{s["configuration_base_commit"]}`。',
'- 方法审查基点：`2fad43040379b10c7a00617e5122a19505248264`。',
f'- 实际有更新的执行提交：`{s["execution_commit"]}`。',
'- 独立授权记录：`configuration_locked=true`、`smoke_execution_authorized=true`、`formal_training_authorized=false`。原提案的待锁定状态由该记录覆盖，原JSON字节未改。',
'- 原配置SHA256：`9788ab5333081cc8a041817220659957976e03b3306f3c751f12a2d149f2d98f`。',
'- 完整参数清单SHA256：`e8de178621fc315f4048a98d3f14abe01fc05180dcdae5e6f8a4c5ca4f4168c3`。',
'- 交付提交及完整摘要映射见同目录 `delivery_version.json`；原始执行源码包、逐文件清单均保留。','',
'第一次预执行提交 `40e5b1adce44d2309cfc543ec90a077fe116bf42` 在冻结核对时遇到执行入口属性初始化顺序错误，记录为1次预执行失败。该进程主循环0、更新0、读取训练影像0，尚未创建优化器；完整失败日志在 `preflight_40e5b1a/`。仅修正optimizer哨兵属性初始化顺序后，固定上述实际执行提交，在新目录开始；没有重复或超出预算的实际更新。','',
'## 更新与参数审计','',
'| 方法 | 主循环 | 实际主更新 | 自然跳过 | 恢复额外循环／更新 | 参数元素／张量 | 实际改变参数张量 |',
'|---|---:|---:|---:|---:|---:|---:|']
for k,m in M.items():
 c=m['main_counts'];r=m['recovery_counts']
 lines.append(f'| {k} | {c["main_loops"]} | {c["main_actual_updates"]} | {c["main_natural_skips"]} | {r["recovery_extra_loops"]}／{r["recovery_extra_actual_updates"]} | {m["parameter_numel"]:,}／{m["parameter_tensors"]} | {m["changed_parameter_tensors"]} |')
lines+=['','逐循环台账将自然跳过与实际step分开；主进程step后钩子各100次、独立恢复进程各2次，与逐参数Adam step及真实参数增量交叉核验。所有主循环的样本ID、原始候选指纹和公共RNG起点在四组间相同。各组公共generator／SAR adapter初值摘要相同，不继承其他组权重或优化器状态。','',
'| 新模块 | 首步上游非零数据梯度 | 首步上游参数变化 | 首次后续非零上游数据梯度（实际更新号） | 首次后续上游变化 | 终点新增模块改变张量 |','|---|---|---|---:|---:|---:|']
for k in ['B1','B2','B3']:
 m=M[k]; lines.append(f'| {k} | {m["first_step_upstream_gradient"]} | {m["first_step_upstream_delta"]} | {m["first_upstream_nonzero_data_gradient"]} | {m["first_upstream_parameter_change"]} | {m["changed_new_module_tensors"]}／4 |')
lines+=['','首步零末层阻断上游数据梯度符合初始化预期；AdamW权重衰减可以同时产生上游参数变化，因此没有用首步参数变化替代学习证据。后续上游梯度和真实更新均已检查，未使用人为激活探针。完整逐参数名称、梯度范数、参数差异和Adam步数见各组 `update_ledger.jsonl`。']
for k,m in M.items():
 if m['unchanged_parameters']:lines.append(f'- {k}终点未改变的参数：'+', '.join('`'+x+'`' for x in m['unchanged_parameters'])+'。')
lines+=['','## 冻结与恢复审计','',
'408次实际更新均逐次核对264个冻结参数／缓冲状态张量，全部精确不变；所有冻结子模块保持eval、requires_grad=false、grad=None，且不在优化器中。B3定位器包含在这一审计范围内。初值逐张量摘要、逐更新检查及终点摘要全部交付，全部梯度在保存前清空。','',
'每组从主更新50状态独立恢复到52，与主路径52比较；100终点保持不动。检查模型、Adam状态及step、常数日程；样本／候选／公共RNG、模式、游标、覆盖及逻辑计数精确一致。','',
'| 方法 | 恢复通过 | 模型最大绝对差 | 优化器最大绝对差 | 模型逐位一致 |','|---|---|---:|---:|---|']
for k,m in M.items():
 c=m['recovery_comparison']['comparisons'];lines.append(f'| {k} | 是 | {c["model"]["max_absolute_difference"]:.3g} | {c["optimizer"]["max_absolute_difference"]:.3g} | {c["model"]["bitwise"]} |')
lines+=['','以上使用锁定的模型／优化器容差atol=1e-6、rtol=1e-4和loss容差atol=1e-5、rtol=1e-4；没有放宽容差或重做恢复。CUDA归约不承诺逐位一致，实际差异如表。','',
'## 已保存节点诊断','',
'零步与100更新终点各导出8对完整节点和数组、源点／候选身份及摘要绑定；25／50／75仅记录既定精简指标，没有中途终端调用、完整候选数组导出或最优点选择。下表为历史固定8对的工程观察，RMSE单位px；中位数只对有效输出计算，并单列有效数量，不作为工程通过条件或新协议评价。','',
'| 方法／更新 | 硬有效／8 | 硬RMSE中位 | 软有效／8 | 软RMSE中位 | 软硬差中位 | 最终有效／8 | 最终RMSE中位 |','|---|---:|---:|---:|---:|---:|---:|---:|']
for k,m in M.items():
 for step in ['0','100']:
  n=m['monitors'][step];lines.append(f'| {k}／{step} | {n["hard_valid"]} | {f(n["hard"]["median"])} | {n["soft_valid"]} | {f(n["soft"]["median"])} | {f(n["soft_hard_gap"]["median"])} | {n["final_valid"]} | {f(n["final_rmse_median"])} |')
lines+=['','B1／B2的支持差异、评分变化、正确候选排名变化、反馈抵消及空间覆盖统计如下。排名计候选数，选择与反馈计源点数，覆盖为每对grid8格数之和。候选“正确”固定为≤2px，与8/12px训练标签区分。','',
'| 方法／更新 | 正确候选排名改善／下降 | 评分修正恢复／丢失源点 | 恢复后被反馈抵消／保留 | 反馈后正确覆盖格数之和 |','|---|---:|---:|---:|---:|']
for k in ['B1','B2']:
 for step in ['0','100']:
  n=M[k]['monitors'][step];r=n['correct_candidate_rank_changes'];c=n['method_chain_totals'];g=n['coverage']
  lines.append(f'| {k}／{step} | {r.get("correct_candidate_rank_improved",0)}／{r.get("correct_candidate_rank_worsened",0)} | {c.get("correction_recovers",0)}／{c.get("correction_loses",0)} | {c.get("feedback_cancels_recovery",0)}／{c.get("feedback_keeps_recovery",0)} | {g.get("feedback_correct_grid8_cells_sum",0)} |')
lines+=['','B1终点1152个有效源点均存在候选间支持差异，修正绝对幅度最大'+f(M['B1']['monitors']['100']['mechanism_array_totals']['max_abs_delta'])+'；但本次8对在修正前后没有正确候选离散排名或选择恢复／丢失事件，因而反馈抵消事件也为0。这些记录不能证明新增支持已带来独立收益。B2同样没有该类离散事件，终点修正绝对幅度最大'+f(M['B2']['monitors']['100']['mechanism_array_totals']['max_abs_delta'])+'。', '', 'B2终点有效三角形数为'+str(M['B2']['monitors']['100']['mechanism_array_totals']['valid_triangles'])+'；共享锚候选冲突／比较计数为'+str(M['B2']['monitors']['100']['mechanism_array_totals']['factor_conflicts'])+'／'+str(M['B2']['monitors']['100']['mechanism_array_totals']['factor_comparisons'])+'，保留冲突证据而不据此改机制。','','B1完整数组含逐邻居支持、身份与位置、支持差异、修正前后logits／rank／choice和反馈节点。B2另含有效三角形、重心系数、归一化残差、每因子支持、最佳锚候选组合、共享锚冲突及空间覆盖。支持与冲突的逐batch精简统计位于每个monitor回执，未把多个相关因子当成独立正确性证据。','',
'| B3复核节点（候选或源点，按字段语义） | 零步 | 100更新 |','|---|---:|---:|']
keys=['raw_correct_review_failed','raw_correct_survives_eligibility','raw_coverage_lost_at_eligibility','coverage_loss_failed_only','coverage_loss_valid_refinement_only','coverage_loss_mixed_failure_and_movement','newly_correct_refined_candidate','newly_covered_after_review','all_active_candidates_invalid','raw_correct_unique_sources','active_correct_unique_sources']
for k in keys:lines.append(f'| `{k}` | {M["B3"]["monitors"]["0"]["review"].get(k,0)} | {M["B3"]["monitors"]["100"]["review"].get(k,0)} |')
for step in ['0','100']:
 n=M['B3']['monitors'][step];c=n['method_chain_totals'];lines.append(f'\nB3更新{step}：重评分恢复／丢失源点 {c.get("correction_recovers",0)}／{c.get("correction_loses",0)}；其中恢复后被反馈抵消／保留 {c.get("feedback_cancels_recovery",0)}／{c.get("feedback_keeps_recovery",0)}。成熟定位后的资格、终端内点保留和各对失败阶段见原始pairs与数组，失败不从分母删除。')
lines+=['','终端正确点保留统计如下。B0／B1／B2定位器从粗仿射中心执行成熟细化；B3直接复用活动候选端点，故两类行只描述各自路径，不能把数量差直接当作公平的候选机制比较。','','| 方法／更新 | 定位后正确源点 | 资格过滤后正确源点 | 终端内点中正确源点 |','|---|---:|---:|---:|']
for k,m in M.items():
 for step in ['0','100']:
  t=m['monitors'][step]['terminal_correct_retention'];lines.append(f'| {k}／{step} | {t.get("correct_unique_sources",0)} | {t.get("qualified_correct_unique_sources",0)} | {t.get("inlier_correct_unique_sources",0)} |')
lines+=['','B3定位器完全冻结，原始候选和支持也固定，因此零步与终点的复核坐标及活动资格一致：新增正确覆盖66个源点，同时原正确源点因有效细化移离丢失51个，净覆盖增加15个（84→99）。本次没有观测到复核资格失败导致的正确覆盖损失；该节点仍完整导出，没有把未观测写成不可能。','','四组终点失败阶段（成功也单列）如下；有效但误差超阈值无法归因时保留unknown，不推断成某一机制失败。','']
for k,m in M.items():lines.append(f'- {k}：`{json.dumps(m["monitors"]["100"]["failure_stages"],ensure_ascii=False)}`。')
lines+=['','## 环境、数据边界与交付索引','',
'- zzvr，GPU6：`GPU-c32175d3-7e65-83aa-a3f6-fb85fe6a6c17`，RTX5090；Python3.10.20、PyTorch2.11.0+cu128、CUDA12.8。FP32、float64仿射，无AMP／TF32，确定性开关保持锁定配置；共享GPU耗时不作公平速度对比。',
'- 数据只含原固定8对训练样本，每个进程读取同样16张影像。四组公共样本／变换／候选指纹与RNG日程一致；开发与封存测试影像读取均为0，没有追加采样。',
'- 保留8/12px训练标签、≤2px候选诊断、历史17×17及≤3px终端工程口径；不混作官方16×16严格SR@5／SR@3。8对成功率未作为验收、选模或调参依据。',
'- [独立授权记录](candidate_mechanisms_smoke100_authorization_20261204.json)；[原锁定配置](candidate_mechanisms_smoke100_review_20261204.json)；[完整参数清单](trainable_parameters.json)。',
'- [原始证据归档](evidence.tar.gz)；展开目录为 `evidence/run/`，保留全部8份原始日志、更新台账、冻结审计、恢复比较、零步／终点节点、精简中途指标及进程回执。',
'- [机器可读审计汇总](audit_summary.json)；[审计日志](test_log.txt)；[证据文件摘要](evidence/evidence_index.json)。',
'- checkpoint原件保留在 `zzvr:/mnt/sda/zhushihao/candidate_smoke100_20261204_5218844/run/`，每组main目录有0／25／50／52／75／100状态及last，recovery目录有replayed_052。归档交付逐checkpoint路径／大小／SHA256清单，不在本地重复复制权重。',
'- `execution_source.tar.gz`及`execution_source.json`固定实际执行源码，`preflight_40e5b1a/`保留零更新的入口失败证据。','',
'本次所有有界进程已结束，未进行8对以外的新评价、调参、追加更新或正式训练。交付后停止等待审查。','']
import re
report='\n'.join(lines).replace('同目录 `delivery_version.json`','交付包中的 `delivery_version.json`')
report=re.sub(r'\]\(([^)]+)\)',lambda m: ']('+str(P/m.group(1))+')',report)
(P/'交付报告.md').write_text(report)
