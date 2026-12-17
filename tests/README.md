# 离线测试

[项目首页](../README.md) · [模块实现](../docs/README.md) · [评测工具](../eval/README.md)

第一次看项目，建议先跑[首页的快速自检](../README.md#从哪里开始)：用本地样例验证同源父表恢复、Agent 会话隔离和 SQL 校验。下表每一行都链接到一个代表性测试。

在仓库根目录运行 `pytest` 默认只收集 `tests/`。修改代码时可先按模块运行，再跑全量：

```powershell
.\.venv\Scripts\python -X utf8 -m pytest tests/retrieval/ tests/evidence/ -q
.\.venv\Scripts\python -X utf8 -m pytest -q
```

| 范围 | 建议从这里读起 |
| --- | --- |
| [数据与索引](data/) | [合并单元格与分组](data/test_table_struct.py) |
| [检索与精排](retrieval/) | [同源父表恢复](retrieval/test_source_tables.py) |
| [证据与引用](evidence/) | [回答必需项](evidence/test_evidence_contracts.py) |
| [Agent 与会话](agent/) | [会话隔离](agent/test_agent_state_isolation.py) |
| [财务与 SQL](finance/) | [原生 SQL 校验](finance/test_sql_validator.py) · [财务原值](finance/test_financial_facts.py) |
| [接口与服务](serving/) | [SSE 与 API 契约](serving/test_api_contracts.py) |
| [提示词](prompts/) | [版本注册](prompts/test_prompt_registry.py) |
| [评测工具](evaluation/) | [评分导入](evaluation/test_review_score_import.py) |
| [开发与留出](optimization/) | [留出结果统计](optimization/test_optimization_holdout_results.py) |

公开测试使用临时语料目录和样例数据，覆盖分块参数、答案先验、误拒答判定和挑战集解析。依赖真实登记表、历史回答和挑战集原件的 6 项核验仅在本地单独运行。需要外部服务的检查放在 [eval/integration](../eval/integration/)，真实问答数据见[评测总报告](../docs/评估报告/项目效果总报告.md)。
