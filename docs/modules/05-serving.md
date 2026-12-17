# 05 · 从工具结果到浏览器引用

[财务查询](04-finance.md) · [模块索引](../README.md) · [下一步：分层评测](06-evaluation.md)

[React 前端](../../qa-frontend/src/App.jsx)通过 [FastAPI](../../src/app/api.py) 接收阶段信息、正文和来源。`/chat` 与 `/chat/stream` 共用[请求模型](../../src/app/schemas.py)，前者返回 JSON，后者按 [SSE 契约](../API_CONTRACT.md)发送事件。

```json
{
  "question": "对比仁和药业 2023 年和 2024 年全年营业总收入，按元列出差额。",
  "user_id": "demo-session-01",
  "mode": "agent"
}
```

同一对话沿用 `user_id`，新对话换用新标识。它用于区分会话，不能代替用户身份认证。

## 为什么工具有出处，回答却没有引用

一次浏览器验收中，研报工具返回了证据编号，最终模型只返回普通正文，原解析器得到空的 `references`。排查要逐层比较：

1. **工具提供了什么？** [tool_payload.py](../../src/agents/tool_payload.py) 对工具材料做投影，区分本轮实际提供给模型的来源与未展示的候选。
2. **终稿选了什么？** 单 Agent 开启精简材料时，[final_sources.py](../../src/agents/final_sources.py) 按合法编号或唯一来源找回原件。缺引用时最多追加一次来源选择，不改写答案数值；没有指定原文或匹配不唯一时说明限制。
3. **浏览器能打开什么？** [referenceGroups.js](../../qa-frontend/src/referenceGroups.js) 区分答案引用与其他检索材料。验收要检查非空来源、点击后是否打开指定报告，以及正文是否获得原表支持。

这套补选逻辑仅适用于相应配置。来源可点击并不自动证明每句话都有证据。[真实复验](../评估报告/A1J2六轮真实SSE验收与交付缺口_20261216.md)

## MCP 工具

[独立 stdio 服务](../../src/mcp_server.py)复用研报和财务能力。在根目录运行：

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python -m mcp_server
```

`search_financial_reports` 调用研报问答；`query_financial_data` 接受自然语言而不接受原始 SQL；`search_tools` 返回关键词匹配的工具摘要。调用这些工具不需要经过浏览器的规划器。

## 运行方式

[Redis + Lua 滑动窗口](../../src/utils/api_security.py)支持共享计数和内存降级。[本机固定配置](../../src/config/local_profiles.json)使用内存限流、SQLite 会话与检查点，并关闭整答缓存。评估服务吞吐时应分别记录缓存命中和真实生成。

## 响应耗时与缓存吞吐

| 请求路径 | 测量条件 | 结果 |
| --- | --- | --- |
| [真实 Agent 问答](../评估报告/最终同版本Agent双组比较_20261208.md) | 非流式 `/chat`，关闭整答缓存，有限纠正关／开各 65 轮 | P50 **7.625 → 8.719 s**，P95 **25.006 → 22.973 s** |
| [历史精确缓存命中](../evidence/table-and-cache.md#173-四档阶梯结果) | 单进程，Locust 同机压测，20 并发、30 秒 | 成功吞吐 **161.85 QPS**，P95 **181.30 ms**，4,794 次 HTTP 200 |

开启纠正后，中位耗时增加而尾延迟下降。缓存压测走已有答案返回路径，不能据此估计模型生成吞吐。浏览器端还需核对来源：[三题定向复验](../评估报告/A1J2六轮真实SSE验收与交付缺口_20261216.md)中两道研报题完成来源核对，一道缺原文题正确限定回答范围。

[终稿来源测试](../../tests/agent/test_agent_final_sources.py) · [SSE 契约测试](../../tests/serving/test_api_contracts.py) · [MCP 测试](../../tests/serving/test_mcp_server.py)
