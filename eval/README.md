# 评测代码导航

[主实验结果](../docs/评估报告/项目效果总报告.md) · [评分方法](../docs/modules/06-evaluation.md) · [报告索引](../docs/评估报告/README.md)

统一命令入口为 [runner.py](runner.py)。在仓库根目录使用 `.\.venv\Scripts\python -X utf8 -m eval --help` 查看命令。第一次阅读建议先选下表中的一个问题，从实现跳到离线测试。复验历史数值需要相应题集与数据快照。

| 要核对的结果 | 先读 | 对照测试 |
| --- | --- | --- |
| 40 题中哪些任务算成功 | [留出结果](optimization/optimization_holdout_results.py) · [评分导入](evidence/review_score_import.py) | [评分与材料完整性](../tests/evaluation/test_review_score_import.py) |
| 表格表示是否影响排序 | [同池候选比较](retrieval/retrieval_representation_comparison.py) | [输入与排序对照](../tests/retrieval/test_retrieval_representation_comparison.py) |
| 找到表格后，目标事实是否进入生成输入 | [证据交付审计](retrieval/retrieval_delivery_audit.py) | [可见性判定](../tests/retrieval/test_retrieval_delivery_audit.py) |
| 引用、答案与边界如何检查 | [检索指标](retrieval_metrics.py) · [辅助评审](llm_judge.py) · [挑战集](challenge.py) | [检索计分](../tests/retrieval/test_retrieval_metrics.py) · [挑战集判定](../tests/evaluation/test_challenge_eval.py) |

## 扩展集：先验证数据，再按同题比较

`python -m eval expanded --help` 提供基线、问答和双工具对照等动作。共同参数 `--data` 指向本地题集，`--sidecar` 指向行表映射，`--output` 指向全新目录。题集、逐题回答和账户用量只存本地。

- `baseline`：核对题集与本地索引哈希，用原问题跑纯 BM25；在只读事务中查询合并净利润。参考 SQL 匹配数说明数据可查，不代表模型生成 SQL 正确。
- `pilot` / `full`：前者按题序取每类首题，后者使用完整题集。两者都会调用供应商，必须指定本轮 `optimization-preflight` 输出 `--preflight` 和 HTTP 调用上限 `--max-calls`。上限按请求数计，不是费用上限。共用 `a1_j2` 检索参数，按题交替 A1 单 Agent 与 A3 多 Agent，均关闭可靠性纠错和整答缓存。不同组使用独立 SQLite 文件，不同任务使用独立会话，追问沿用本题会话。直接 RAG 只跑共享子集。双工具题仅将互相独立的任务并发执行，并根据实际时间重叠记录验证执行情况。
- `pairs --pair-count 12`：按清单顺序配对单表题和财务题，分别输出公开输入与私有参考，不调用模型。`parallel --pair-count 12` 按相同顺序运行 A1/A3，需指定 `--preflight` 与 `--max-calls`。仅显式独立的任务并发；并行与否看 `overlap` 实际时间交集。双工具题复用既有样本，不增加独立题分母。分段不清的回答保留给复核流程。
- `score --records <本次采集目录>`：从原始回答离线复算，产出 `summary.json`、`details.json` 和 `review_queue.json`。当前规则评分器可识别相邻的金额/单位字段和常见编号小节，逐字段绑定指标、年份、A/E 属性及表名；双工具回答按财务与研报小节分别评分，任何一项明确未命中则整题未命中，其余有歧义的保留复核。它仍不替代语义评审，`match` 不等于人工正确率，`review` 不能从全量分母中剔除。来源文本命中不等同于引用支撑。时延仅统计完成且供应商响应正常的任务，含冷启动影响；Token 按各服务返回值合计，不能直接换算为计费金额。

检索按原始候选位置计 Hit@10、MRR@10 与全部原表命中率。正文、重复行和无映射点均占名次。`hybrid` 为混合召回，`rerank` 为模型原始排序，`selected` 为覆盖约束选择后（旧记录无此项）。混合召回与精排是不同阶段，精排前可能包含重排候选构建、原表聚合等处理，不能把差异归因于单一模型。评测实现见 [采集与复算](expanded.py)、[规则评分](expanded_scoring.py) 和 [离线样例](../tests/evaluation/test_expanded_scoring.py)。

2026-12-17 的全量离线重评与 A1/A3 同题、分题型、双工具和检索结果见[问答效果与技术取舍](../docs/评估报告/项目效果总报告.md#扩展评测与单多-agent-效率)。原始回答及逐条复算结果保存在本地评测目录，不随仓库发布。

## 离线诊断与历史对照

| 要定位的问题 | 实现与复核 |
| --- | --- |
| 回答中的数字是否有表格或 SQL 原值支持 | [逐条核对断言](../src/core/claim_faithfulness.py) · [样例测试](../tests/evidence/test_claim_faithfulness.py) |
| 回答是否遗漏或替换了问题点名的公司 | [实体覆盖检查](../src/core/entity_coverage.py) · [样例测试](../tests/retrieval/test_entity_coverage.py) |
| 表格结构还原是否准确 | [TEDS 计算](../src/tools/data_scripts/table_teds.py) · [边界样例](../tests/data/test_table_teds.py) |
| 早期 24 题检索消融如何计分 | [历史复算脚本](retrieval/rag_retrieval_optimize.py) · [样本与适用范围](../docs/评估报告/项目效果总报告.md#历史检索消融) |

前两项由离线实验调用，保留原有导入路径。24 题复算依赖当时的候选列表、标注和索引，不能直接用当前服务配置复现。

## 不连接外部服务的检查

在仓库根目录、安装开发依赖后运行。第一条检查候选表排序与实际送入模型的单元格；第二条检查人工评分导入和留出结果统计。

```powershell
.\.venv\Scripts\python -X utf8 -m pytest tests/retrieval/test_retrieval_representation_comparison.py tests/retrieval/test_retrieval_delivery_audit.py -q
.\.venv\Scripts\python -X utf8 -m pytest tests/evaluation/test_review_score_import.py tests/optimization/test_optimization_holdout_results.py -q
```

## 按任务找实现

| 任务 | 目录 |
| --- | --- |
| 核对数据、准备题集、运行配对比较 | [基础核验](foundation/) · [问答链路](pipeline/) · [开发与留出](optimization/) |
| 定位检索、工具调用和引用问题 | [检索](retrieval/) · [Agent](agent/) · [证据与复核](evidence/) |
| 验证服务和运行成本 | [本机交付](delivery/) · [性能基准](benchmarks/) · [外部服务集成](integration/) |

[离线测试](../tests/README.md)使用本地样例。真实评测另需题集、索引和快照。部分历史优化准备命令依赖本机 `docs/项目归档/评测输入/` 中未随仓库发布的方案文件，不能仅凭公开仓库复跑。目录迁移改变了实现文件路径和指纹，旧清单只用于核对当时的版本；新实验应重新生成清单。应用入口见 [src 导航](../src/README.md)。
