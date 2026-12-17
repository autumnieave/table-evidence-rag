# 历史多 Agent 编排：迁移前的对照

2026 年 8 月，主管分派财务和研报任务，再由汇总节点生成回答。当时的财务查询依赖 Dify，现已改用[原生 SQL](../modules/04-finance.md)。

一次复合问题执行经过 `parse → query_financial → search_reports → generate`，耗时 89.8 秒，返回图表及 20 条引用。8 题回归子集含 6 道财务题，复核的 7 条 SQL 均通过；B2002、B2004 未产生 SQL。

这是旧工具与编排的连通性记录，未按当前要求逐题核对来源和完成度。新版结果见[单 Agent 与串行多 Agent 留出对照](../experiments/Agent双组留出人评结果与P0收口_20261216.md)。
