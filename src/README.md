# 从入口读源码

[项目首页](../README.md) · [系统时序图](../docs/架构总览.md) · [按模块读实现](../docs/README.md)

先看 [API 的 `chat_stream`](app/api.py) 如何接收请求，再看 [RAGPipeline 的 `agent_query`](pipelines/rag_pipeline.py) 如何读取会话、选择规划器和保存答案。从这里按问题分支阅读：

| 分支 | 建议阅读顺序 |
| --- | --- |
| 读研报 | [混合检索](core/retrievers.py) → [实体筛选](filters/entity_gate.py) → [原表恢复](core/source_tables.py) → [上下文组织](core/table_evidence.py) |
| 查财务数据 | [财务工具](tools/native_financial.py) → [SQL 校验](tools/sql_validator.py) → [数值与差额](tools/financial_facts.py) |
| 多轮与工具选择 | [会话隔离](memory/runtime.py) → [单 Agent](agents/langgraph_planner.py) 或 [多 Agent](agents/langgraph_multi_agent.py) → [需求核对](core/evidence_contracts.py) |
| 解释数字出处 | [表格结构](data/table_struct.py) → [单元格锚点](data/row_facts.py) → [工具材料](agents/tool_payload.py) → [单 Agent 最终来源](agents/final_sources.py) |

这些路径是按职责组织的阅读顺序。实际调用取决于[本机配置](config/local_profiles.json)和[全局配置](config/rag_config.py)。模型提示词集中在 [prompts](prompts/)，外部工具接入见 [MCP Server](mcp_server.py)。
