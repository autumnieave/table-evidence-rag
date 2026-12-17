# 金融智能问数 · Table Evidence RAG

用自然语言查财报、读研报、做跨期比较。LangGraph 按问题指定的来源调度研报 RAG 和财务 SQL，回答时保留**原表、行项目、期间和单位**，供用户核对。

[系统架构](docs/架构总览.md) · [模块实现](docs/README.md) · [评测与错例](docs/评估报告/项目效果总报告.md) · [本地运行](docs/DEPLOYMENT.md) · [API](docs/API_CONTRACT.md)

**数据规模：**研报 **473 篇**；财报 PDF **1,432 份**（1,252 份正式材料、180 份测试材料）；Qdrant 索引快照 **57,178 个检索点**；MySQL 财务四表覆盖 **80 家公司**。[数据准备与统计口径](docs/modules/01-data.md)

## 核心结果

本次对比集包含 **124 道任务**，覆盖 59 篇研报、96 张表和 40 家财务查询公司；两组使用相同检索配置。多 Agent 由主控 Agent 拆分任务，互不依赖的研报查询与财务查询可以同时处理，最后汇总结果。

| 指标 | 单 Agent | 多 Agent |
| --- | ---: | ---: |
| 整题正确率 | 109/124（87.9%） | **115/124（92.7%）** |
| 其中可回答题 | 103/112（92.0%） | 105/112（93.8%） |
| 其中多轮任务 | 9/12（75.0%） | 11/12（91.7%） |
| 其中证据不足题 | 6/12（50.0%） | 10/12（83.3%） |
| 任务耗时 P50 / P95 | 28.94 / 65.53 秒 | **11.29 / 26.95 秒** |
| 模型服务请求 / 上报 Token 总量 | 747 / 325 万 | 413 / 184 万（减少 44.7% / 43.5%） |

在共享的 60 道研报题上，三种链路均答对 **54/60**。多 Agent 的正确率结果综合规则评分、语义复核和作者抽检；耗时与调用量为本地离线任务实测。更多[逐类指标与评测方法](docs/评估报告/项目效果总报告.md)。

## 表格检索结果

针对财报和研报中表格多、指标行分散、跨表问题容易漏证据的情况，将检索拆成召回、表级精排和覆盖选择。在 **60 道研报题**上，Top 10 结果包含全部目标表的比例为：

| 阶段 | 混合召回 | 表级精排 | 覆盖选择 |
| --- | ---: | ---: | ---: |
| 目标表齐全率@10 | 80% | 95% | **100%** |
| 首张目标表 MRR@10 | 0.6863 | **0.9367** | 0.9806 |

这组检索指标与上方 124 题端到端问答结果分开统计。查看[检索评估和逐题结果](docs/评估报告/项目效果总报告.md#从候选表到目标单元格)。

## 合成示例：从研报表格核对分业务毛利率

> 根据《示例药业分业务盈利分析》，非处方药业务的毛利率从 2023 年到 2024 年变化了多少个百分点？请列出两年的原值和出处。

示例中的公司、研报和数据均为虚构。展开来源卡片，可对照「处方药」和「非处方药」两行，核对答案取自哪一行、哪两列。

| 证据来源 | 2023 年 | 2024 年 | 毛利率变化 |
| --- | ---: | ---: | ---: |
| 第 12 页表 3「非处方药」行 | 54.2% | 57.8% | **提高 3.6 个百分点** |

<details>
<summary>查看合成问答与来源卡片</summary>

![合成示例中非处方药业务毛利率从 54.2% 升至 57.8%，来源卡片展示对应表格](docs/examples/report-answer.webp)

</details>

[真实问答复验记录](docs/评估报告/A1J2六轮真实SSE验收与交付缺口_20261216.md#三题来源复验)

## 系统怎么工作

```mermaid
flowchart LR
    U[问题与会话] --> A[主控 Agent 拆解任务]
    A -->|研报子任务| R[研报 Agent]
    A -->|财务子任务| S[财务 Agent]
    D[(Qdrant + BM25)] --> R
    M[(MySQL 财务四表)] --> S
    R --> E[原表与引用]
    S --> F[原值与单位换算]
    E --> O[汇总结果]
    F --> O
    O --> W[FastAPI SSE / React]
```

| 想了解的技术问题 | 实现入口 |
| --- | --- |
| 表格解析、合并单元格与来源锚点 | [01 · 文档解析与数据准备](docs/modules/01-data.md) |
| Dense/BM25 混合检索、精排与表格还原 | [02 · 混合检索与表格还原](docs/modules/02-retrieval.md) |
| LangGraph 路由、并行子任务与多轮会话 | [03 · Agent 编排与会话](docs/modules/03-agent.md) |
| 财务 SQL、单位换算与确定性计算 | [04 · 财务查询与计算](docs/modules/04-finance.md) |
| FastAPI、SSE 与来源展示 | [05 · 流式服务与来源展示](docs/modules/05-serving.md) |
| 分层评测、回归与错例分析 | [06 · 分层评测与复核](docs/modules/06-evaluation.md) |

## 从哪里开始

**没有数据或模型密钥**：可直接阅读上面的案例，也可在仓库根目录用 Python 3.11 运行离线测试。以下命令使用 PowerShell。

```powershell
python -m venv .venv
.\.venv\Scripts\python -X utf8 -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -X utf8 -m pytest tests/retrieval/test_source_tables.py tests/agent/test_agent_state_isolation.py tests/finance/test_sql_validator.py -q
```

**使用自己的数据**：按[运行指南](docs/DEPLOYMENT.md)手动启动后端和前端，或使用 Compose。

**已有项目固定快照和来源清单**：在模型、前端依赖、Qdrant 和 MySQL 就绪后运行：

```powershell
.\.venv\Scripts\python -X utf8 -m scripts.local_app check
.\.venv\Scripts\python -X utf8 -m scripts.local_app start
```

浏览器访问 `http://localhost:5173`。本项目完成本地服务化验证，原始文档、向量库、数据库快照和人工评分原件不随仓库分发。

[后端源码](src/README.md) · [前端](qa-frontend/README.md) · [评测代码](eval/README.md) · [测试目录](tests/README.md) · [专项实验](docs/experiments/README.md) · [MIT License](LICENSE)
