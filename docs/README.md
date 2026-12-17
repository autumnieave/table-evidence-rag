# 文档导航

[项目首页](../README.md) → [一个跨期问题](case-study.md) → [调用关系](架构总览.md) → [评测结论](评估报告/项目效果总报告.md)

## 按模块读代码

| 模块 | 输入 → 输出 | 源码起点 |
| --- | --- | --- |
| [01 文档与数据](modules/01-data.md) | 研报与财报 → 检索块、财务记录 | [table_struct.py](../src/data/table_struct.py) |
| [02 检索](modules/02-retrieval.md) | 问题 → 候选行、原表、生成材料 | [retrievers.py](../src/core/retrievers.py) |
| [03 编排与会话](modules/03-agent.md) | 当前问题与历史 → 子任务、工具结果 | [rag_pipeline.py](../src/pipelines/rag_pipeline.py) |
| [04 财务计算](modules/04-finance.md) | 查询条件 → 原值、换算与差额 | [native_financial.py](../src/tools/native_financial.py) |
| [05 服务与引用](modules/05-serving.md) | 工具结果 → 答案、来源、前端事件 | [api.py](../src/app/api.py) |
| [06 评测](modules/06-evaluation.md) | 问题、参考与轨迹 → 逐题评分、方案比较 | [runner.py](../eval/runner.py) |

## 按任务找资料

- **直接看源码**：[后端调用路径](../src/README.md) · [前端](../qa-frontend/README.md) · [评测代码](../eval/README.md) · [离线测试](../tests/README.md)
- **启动或接入**：[部署与前置条件](DEPLOYMENT.md) · [API 与 SSE](API_CONTRACT.md) · [MCP](modules/05-serving.md#mcp-工具)
- **检查效果**：[结果摘要](评估报告/项目效果总报告.md) · [关键报告索引](评估报告/README.md) · [问题台账](问题记录/badcase_台账.md)
- **复核实验**：[检索与 Agent 对照](experiments/README.md) · [30 题 RAG 问答](评估报告/项目效果总报告.md#直接调用-rag-能否答全) · [历史检索消融](评估报告/项目效果总报告.md#历史检索消融) · [表格与缓存测试](evidence/table-and-cache.md)

## 新文档放在哪里

当前行为写入对应模块；调用边界变化同步更新[架构总览](架构总览.md)。首页按层展示关键结果，模块页说明方法和错例，[效果总报告](评估报告/项目效果总报告.md)说明样本、对照条件和取舍。能支撑结论的专项实验放在 `experiments/`，同一项实验的结果、失败案例和复验合并记录。准备稿、临时日志、截图和原始评分留在本地。
