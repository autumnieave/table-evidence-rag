# 表格还原与缓存压测：历史实验节选

以下保留 2026-11-09 原报告的第 15、17 节。当前配置与问答结果见[效果总报告](../评估报告/项目效果总报告.md)。

## 15. 优化项：标准 TEDS 对齐（2026-11-09）

### 15.1 改前状态

- 旧指标为项目自研的「TEDS 简化版」：树只有 `表 → 行 → 格` 三层，单元格相似度使用数值归一 + 字符级相似度，且不把 HTML `rowspan` / `colspan` 纳入树结构。
- 旧口径在 10 表 / 142 行 Gold Set 上为 **1.000000**，用于同一解析器版本间的相对比较，但不能宣称与论文 TEDS 同值。

### 15.2 新口径

- 依赖：`apted>=1.0.3`。
- 实现：`src/tools/data_scripts/table_teds.py`
  - 将 Gold 与解析结果统一序列化为 `<table><tr><td>` HTML；合并区域只在左上角输出一个 `td`，被覆盖格不重复输出；
  - `td` 节点标签携带 `rowspan`、`colspan` 与文本，因此合并几何和内容都进入编辑距离；
  - 使用 APTED 计算树编辑距离，严格按 `TEDS = 1 - EditDist / max(|T_gold|, |T_pred|)` 归一；
  - 树节点数口径为 `table + tr + td`，插入 / 删除 / 重命名均为单位代价。
- 旧算法保留为 `legacy_teds()` 仅供历史对照；当前 `teds()` 与 Gold 报告主指标均使用标准口径。

### 15.3 重跑结果

命令：`.\.venv\Scripts\python.exe src\tools\data_scripts\table_teds.py`

报告：`训练结果数据/gold_set/teds_report.json`（运行时资产，未入 Git）

| 表号 | 分桶 | 标准 TEDS | 旧简化版 TEDS |
| ---: | --- | ---: | ---: |
| 19 | no_metric | 1.000000 | 1.000000 |
| 4 | key_value | 1.000000 | 1.000000 |
| 1 | key_value | 1.000000 | 1.000000 |
| 8 | colspan_title | 0.962963 | 1.000000 |
| 5 | colspan_title | 0.982456 | 1.000000 |
| 16 | merged_cell | 1.000000 | 1.000000 |
| 18 | merged_cell | 1.000000 | 1.000000 |
| 12 | first_row_header | 1.000000 | 1.000000 |
| 11 | first_row_header | 1.000000 | 1.000000 |
| 13 | sliced_long | 1.000000 | 1.000000 |
| **汇总** | **10 表 / 142 行** | **0.994542** | **1.000000** |

### 15.4 差异解释

- 只有表 8、表 5 各发生 1 次单元格文本重命名，其他表均为 1.0；合并单元格几何没有出现错配。
- 表 8：树节点 27 个，1 次重命名，`1 - 1/27 = 0.962963`。原因为 Gold 首列表头为空，解析器按既有规则补成占位名 `项目`。
- 表 5：树节点 57 个，1 次重命名，`1 - 1/57 = 0.982456`。同样是空表头被补成 `项目`。
- 因此下降不是检索/解析结构退化，而是标准 TEDS 不再宽容「空表头 vs 占位表头」；旧简化版把该差异视为等价。该结论已通过 `tests/data/test_table_teds.py` 的公式与合并几何注入破坏测试锁定。

### 15.5 局限与回滚

- 受控 Gold Set 仅 10 表 / 142 行，属于边界测试集，不代表全库泛化能力；对外只写 **标准 TEDS 0.99（0.9945）**，不写成 1.0。
- 本项只改评测算法与文档，不改解析、检索、生成主链路。
- 回滚：revert 本项 commit；运行时报告可重新生成，不影响线上索引或向量库。

## 17. 优化项：单机容量阶梯压测与并发拐点（2026-11-09）

### 17.1 测试目标与安全隔离

- 目标：在不触发云端 LLM 的前提下，测出 `POST /chat` 缓存命中路径的单机吞吐上限、延迟拐点与 backend 资源占用。
- 安全隔离：预热一条固定 Query 的**精确查询缓存**（`X-Cache-Status=exact_hit`），四档压测使用同一 `question` 与 `user_id`，请求不进入检索、Embedding、Rerank 或 LLM 生成。
- 证据：四档 `exact.hit` 增量与 HTTP 200 数一致；`semantic.lookups` 始终为 0，证明没有走 Semantic Cache 的 embedding 路径。
- 限流配置仅通过进程环境临时覆盖：`API_AUTH_ENABLED=false`、`API_RATE_LIMIT_PER_MINUTE=9999`、`USER_RATE_LIMIT_ENABLED=false`。未修改 `.env`、compose 或业务代码。
- 压测脚本：`eval/benchmarks/locustfile.py`；新增 `LOCUST_WAIT_MIN` / `LOCUST_WAIT_MAX` 环境变量，默认仍为 0.1–0.4s，本次设为 0，避免客户端等待掩盖服务端容量。

### 17.2 环境

| 项目 | 实测值 |
| --- | --- |
| 宿主 CPU | Intel Core i5-10210U，4 核 / 8 线程 |
| 宿主物理内存 | 7.84 GiB |
| Docker 可见资源 | 8 CPU / 3.746 GiB |
| backend | 单容器、单 Uvicorn 进程，端口 18000 |
| Redis / Qdrant | Redis Stack、Qdrant 均正常；Qdrant collection 可用 |
| 压测客户端 | Locust 2.47.0，与 backend 同机 |
| 每档时长 | 30s；档间冷却 5s；ramp-up 等于并发数 |

### 17.3 四档阶梯结果

运行目录：`训练结果数据/stage5_measure/capacity_20261109_221557/`
（运行时数据，未入 Git；汇总文件为 `capacity_stairs_summary.json`）

| 并发 | 成功 QPS | P50 | P95 | P99 | 均值 | HTTP 200 | 429 | 5xx/超时 | CPU 均值 | CPU 峰值 | 内存峰值 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 152.88 | 60.69 ms | 82.05 ms | 135.75 ms | 64.81 ms | 4,542 | 0 | 0 | 57.22% | 63.15% | 22.89% |
| 20 | **161.85** | 114.11 ms | 181.30 ms | 350.22 ms | 123.02 ms | 4,794 | 0 | 0 | 64.57% | 70.21% | 22.94% |
| 30 | 154.08 | 173.73 ms | 387.95 ms | 494.01 ms | 193.31 ms | 4,587 | 0 | 0 | 57.11% | 61.79% | 22.96% |
| 50 | 151.37 | 300.76 ms | 551.77 ms | 671.57 ms | 327.84 ms | 4,526 | 0 | 0 | 66.33% | 75.64% | 23.02% |

补充：

- 1 秒峰值 QPS 分别为 179 / 198 / 208 / 189；四档均无异常。
- backend 内存从约 877.9 MiB 增至 882.8 MiB，基本稳定，未出现泄漏式增长。
- CPU 峰值 75.64%，未打满单核；内存仅占 Docker 限额约 23%，因此瓶颈不是内存。

### 17.4 容量拐点结论

1. **吞吐饱和点约在 20 并发**：10 并发已达 152.88 QPS，20 并发升至 161.85 QPS（+5.9%）；30 与 50 并发分别回落到 154.08 / 151.37 QPS，继续加并发不再提升吞吐。
2. **延迟拐点在 20→30 并发**：P50 由 114.11 ms 升至 173.73 ms（1.52×），P95 由 181.30 ms 升至 387.95 ms（2.14×），P99 由 350.22 ms 升至 494.01 ms；同期吞吐反而下降，说明请求开始排队。
3. **50 并发进入明显高延迟区**：P50 300.76 ms、P95 551.77 ms、P99 671.57 ms，但仍是 0 错误、0 超时，说明系统是“劣化”而非“崩溃”。
4. **推荐运行区间**：若以 P95 < 200 ms 为交互目标，单机安全并发约为 **20**；30 并发可作为短时突发上限，但 P95 已接近 400 ms；50 并发不建议作为常规运行点。
5. **瓶颈判断**：CPU 峰值仅 75.64%、内存稳定，说明不是资源耗尽型崩溃。结合双 Locust Worker 复核（50 并发、2 Worker 仍为 149.92 QPS、P95 550 ms），可排除单进程压测客户端瓶颈；当前瓶颈更可能在单 Uvicorn 事件循环、同步 SQLite 缓存查询与同机资源争用，需 profiling 才能进一步拆分。

### 17.5 双 Worker 复核

为避免单进程 Locust 成为假瓶颈，额外执行 50 并发、2 个 Locust Worker、30s：

| 指标 | 单客户端 50 并发 | 双 Worker 50 并发 |
| --- | ---: | ---: |
| 成功 QPS | 151.37 | 149.92 |
| P50 | 300.76 ms | 310.00 ms |
| P95 | 551.77 ms | 550.00 ms |
| P99 | 671.57 ms | 620.00 ms |
| 失败数 | 0 | 0 |

两次结果在吞吐与延迟上高度一致，说明约 150 QPS 的平台区来自服务端，而不是 Locust 单进程限速。分布式复核使用 Locust master 聚合 CSV，因为自定义 request 监听器在 master 上收不到 Worker 的聚合 request 事件。

### 17.6 复现命令

```powershell
$env:API_AUTH_ENABLED = "false"
$env:API_RATE_LIMIT_PER_MINUTE = "9999"
$env:USER_RATE_LIMIT_ENABLED = "false"
docker compose up -d

$env:PYTHONUTF8 = "1"
$env:LOCUST_QUESTION = "片仔癀2023年肝病用药毛利率是多少？请结合研报简要说明。"
$env:LOCUST_USER_ID = "capacity-stable-user"
$env:LOCUST_WAIT_MIN = "0"
$env:LOCUST_WAIT_MAX = "0"

# 先预热同一 Query 的精确缓存；然后逐档执行
.\.venv\Scripts\python -m locust -f eval/benchmarks/locustfile.py --host http://localhost:18000 `
  --headless -u 10 -r 10 -t 30s --only-summary --csv 训练结果数据/stage5_measure/capacity_10u
# 20 / 30 / 50 并发同理替换 -u 与 -r，并在每档后冷却 5s
```

### 17.7 局限与回滚

- 本结果衡量的是**精确缓存命中路径**的应用层容量，不代表冷启动检索 + 云端 LLM 生成容量；后者需要上游配额与独立 mock，不能与本次数据混用。
- 压测客户端与 backend 同机，CPU/网络存在争用；双 Worker 只能排除 Locust 单进程限速，不能完全消除同机干扰。
- 测试使用合成响应作为缓存夹具，业务内容不代表真实答案；夹具在测试后从未跟踪的 `database/query_cache.db` 删除。
- 回滚：revert 本项 commit；`LOCUST_WAIT_MIN/MAX` 未设置时默认行为不变。运行时 CSV / JSON 位于 `训练结果数据/`，已被 Git 忽略。
