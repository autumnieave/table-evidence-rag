# 部署与运行

[返回首页](../README.md) · [本机配置对照](架构总览.md) · [接口契约](API_CONTRACT.md)

## 1. 选择入口

| 已有条件 | 运行方式 | 端口 |
| --- | --- | --- |
| 只有源码 | [离线示例与测试](../README.md#从哪里开始)，无需密钥、向量库和 MySQL | 无 |
| 有自己的模型配置和数据 | 第 2 节手动开发，或第 4 节 Compose | 手动后端 8000，前端 5173；Compose 后端 18000，前端 8080 |
| 有本项目固定快照与来源清单 | 第 3 节本机启动器 | 后端 18000，前端 5173 |

## 2. 使用自己的数据开发

在仓库根目录运行 PowerShell，使用 Python 3.11、Node.js 24 和 npm。已有 `.venv` 和依赖时可跳过安装。只在没有 `.env` 时复制模板。

```powershell
python -m venv .venv
.\.venv\Scripts\python -X utf8 -m pip install -r requirements-dev.txt
npm ci --prefix qa-frontend
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

- 在 [环境模板](../.env.example) 对应的本机配置中填写 DashScope 密钥及 MySQL 只读连接。真实问答会调用外部模型。
- 研报侧需要原始 Markdown、元数据目录和 Qdrant。已有匹配索引可直接使用；首次建库先核对[数据目录配置](../src/config/rag_config.py)，启动 Qdrant（如 `docker compose up -d qdrant`），再调用 `.\.venv\Scripts\python cli.py --build`。已有数据无需强制重建。
- 财务侧需要独立准备 MySQL 和业务数据，参考[建表脚本](../database/schema.sql)。只建表不会得到示例里的财务记录。原始语料、数据库快照及来源清单不随仓库发布。

手动启动后端：

```powershell
.\.venv\Scripts\python -m uvicorn app.api:app --app-dir src --reload --port 8000
```

另开一个终端，在仓库根目录检查服务并启动前端。`/health` 只检查应用是否响应；验证研报和财务查询需要分别准备索引和数据：

```powershell
Invoke-RestMethod http://localhost:8000/health
$env:VITE_API_URL = 'http://localhost:8000'
npm run dev --prefix qa-frontend
```

## 3. 使用固定本机配置

[公开配置](../src/config/local_profiles.json)只包含三套运行参数。固定启动器另需与数据快照对应的财务来源清单。没有该清单时，`check` 中的 `source_manifest_sha256` 为 `false`，`start` 不会启动服务；可以运行离线测试，或按第 2 节使用自己的数据。

有已核验的清单时，在根目录 `.env` 设置 `FINANCIAL_SOURCE_MANIFEST_PATH` 和 `FINANCIAL_SOURCE_MANIFEST_SHA256`（进程环境同名变量优先）。若要单独固定本机快照，在 `src/config/local_profiles.local.json` 写入以下两个字段并替换示例值。此文件不进入 Git 和 Docker；存在时整对优先，不从环境补齐缺项。相对路径从仓库根目录解析。

```json
{
  "FINANCIAL_SOURCE_MANIFEST_PATH": "data_corpus/financial_source_manifest.json",
  "FINANCIAL_SOURCE_MANIFEST_SHA256": "替换为已核验清单的 SHA-256 小写十六进制值"
}
```

```powershell
.\.venv\Scripts\python -X utf8 -m scripts.local_app check
.\.venv\Scripts\python -X utf8 -m scripts.local_app start
```

默认使用 `reliable`。`check` 和 `start` 都接受 `--profile baseline` 或 `--profile a1_j2`；切换前先用 `Ctrl+C` 停止本轮服务。切换后在前端新建对话。各配置独立保存会话、检查点和日志；响应头 `X-Local-Profile` 标识运行配置，`runtime.json` 记录非敏感参数。直接启动 Uvicorn、CLI 或 Docker 不会加载这些覆盖项。

## 4. Docker Compose 全栈

```powershell
# 一次性构建并启动全部服务（qdrant + redis + backend + frontend）
docker compose up -d --build

# 前端入口 http://localhost:8080 ，后端文档 http://localhost:18000/docs
docker compose logs -f backend             # 查看后端日志
docker compose ps                          # 查看各服务状态
docker compose down                        # 停止（保留数据卷）
```

说明：

- 后端镜像通过 `.dockerignore` 排除大数据目录（`<数据目录>/`、`qdrant_storage/` 等），仅打包源码；
- `./database` 以卷挂载：SQLite 会话记忆与 BM25 索引缓存在容器外持久化；`./result` 挂载图表输出；
- 环境变量在 `.env` 中维护，compose 以 `${VAR:-default}` 注入；
- 若宿主机已有 Qdrant 数据（`qdrant_storage/`），首次启动前可先在本地执行 `.\.venv\Scripts\python cli.py --build` 预构建，再把 `qdrant_storage/` 一并交给容器（或直接在容器内 build，注意 `<数据目录>/` 未入镜像，需另挂载）。

## 5. 环境变量清单

完整注释版见 `.env.example`，常用项：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `DASHSCOPE_API_KEY` | 无 | **必填**，DashScope 密钥 |
| `MYSQL_HOST` / `MYSQL_PORT` | `127.0.0.1` / `3306` | MySQL 财务库（原生 SQL 链路） |
| `QDRANT_HOST` / `QDRANT_PORT` | `localhost` / `6333` | Qdrant 地址（compose 内为 `qdrant`） |
| `QDRANT_COLLECTION_NAME` | `research_reports_v3_full` | 向量集合名，需与已准备的索引一致 |
| `LLM_MODEL` | `qwen3.5-plus` | 生成模型 |
| `EMBEDDING_MODEL` | `text-embedding-v2` | 向量模型 |
| `RERANK_MODEL` | `qwen3-rerank` | 精排模型 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1024` / `100` | 正文分块长度与重叠字符数；修改后需重建索引 |
| `MEMORY_BACKEND` | `sqlite` | `sqlite` / `redis` / `none` |
| `MEMORY_REDIS_URL` | `redis://localhost:6379/0` | redis 后端连接串 |
| `HYBRID_ENABLED` | `true` | 混合检索（向量 + BM25 + RRF 融合）默认开关 |
| `BM25_INDEX_PATH` | `database/bm25_index.pkl` | BM25 缓存路径（按 集合名+点数 自动重建） |
| `CITATION_CORPUS_ROOT` | `<数据根目录>/全部数据/正式数据/附件5：研报数据` | L1 引用核验语料根目录（正式数据全量 473 篇） |
| `CITATION_MATCH_MODE` | `comma` | 引用数字匹配口径（raw / comma / loose） |
| `AGENT_PLANNER_BACKEND` | 代码默认 `handwritten`；本机启动器及 Compose 默认 `langgraph` | Agent 规划器后端：`handwritten`（自研，回退路径）/ `langgraph`（LangGraph 编排）。当前环境配合 `AGENT_LANGGRAPH_MULTI_AGENT=true` 运行 supervisor-workers 多 Agent 主链路 |
| `AGENT_ENABLE_THINKING` | `false` | Agent 循环思考模式（推理模型默认关闭，避免耗尽 max_tokens） |
| `AGENT_SQL_VALIDATE` | `true` | SQL 输出守卫开关（静态校验 + MySQL 编译，失败带错误提示重问） |
| `AGENT_NATIVE_RETRY` | `2` | 原生 SQL 生成失败重试次数 |
| `LLM_TIMEOUT` | `300` | LLM 调用超时（秒，Agent 长轨迹兜底） |
| `MYSQL_HOST/PORT/USER/PASSWORD/DATABASE` | `127.0.0.1:3306` / `rag_reader` / `financial_database` | SQL 守卫编译终审连接（仅允许只读账号，root 会被运行时拒绝；建号脚本见 `database/create_readonly_user.sql`） |
| `FINANCIAL_SOURCE_MANIFEST_PATH` / `FINANCIAL_SOURCE_MANIFEST_SHA256` | 空 | 可选的本地财务来源清单及SHA256；未配置、文件不可读或哈希不匹配时，利润原值保持未认证状态 |

### 财务来源清单与离线数据工具

财务来源清单只认证清单中逐表、字段、公司、期间及实时原值均匹配的累计利润记录，不自动认证单季差分或跨期可比性。清单与原始评测资产不随仓库分发。

本地运行时可在环境变量中显式设置清单路径和SHA256。默认`docker-compose.yml`没有透传这两项，也没有挂载清单；若需在容器中启用，须通过本地Compose覆盖文件显式添加只读文件挂载，并将`FINANCIAL_SOURCE_MANIFEST_PATH`设为容器内路径，同时传入匹配的`FINANCIAL_SOURCE_MANIFEST_SHA256`。仅填写宿主机`.env`中的路径不会自动让容器读取该文件；不配置时维持未认证边界。

`src/tools/data_scripts/pdf处理+校验入库.py`和`sql_validator_selftest.py`均通过`RAGConfig`读取`MYSQL_HOST/PORT/USER/PASSWORD/DATABASE`，不再内置root账号或弱密码。SQL自测使用只读账号即可；PDF入库脚本执行写入，需在独立数据导入进程中显式配置具有所需写权限的账号，不能为运行该脚本而扩大服务查询账号的权限。本文档整理不执行数据导入、自测查库或任何权限变更。

## 6. 常见问题

| 现象 | 原因 / 处理 |
| --- | --- |
| 启动报 Qdrant 连接失败 | 先 `docker compose up -d qdrant`；或改 `QDRANT_HOST/PORT` 指向已有服务 |
| `--build/--rebuild` 找不到研报目录 | `MARKDOWN_DIR` 等路径默认指向 `<数据目录>/`，确认该目录在宿主机存在且 `.env` 未覆盖错误 |
| Agent 财务查询报"MySQL schema/连接加载失败" | MySQL 未启动或 `MYSQL_*` 配置错误；普通 RAG 不受影响 |
| 回答为空 / 极短 | `LLM_MODEL` 为推理模型时必须关闭思考（代码已带 `enable_thinking: False`）；或检查 `MAX_TOKENS` |
| `MEMORY_BACKEND=redis` 连不上 | 确认 Redis 已启动（compose 含 redis 服务），或改回 `sqlite` |
| 前端访问 API 404 | 前端经 Nginx 反代 `/api` 到 backend；本地联调时确认 `VITE_API_URL` 与后端端口一致 |
| Docker 构建包含大文件 | `.dockerignore` 已排除 `<数据目录>/ qdrant_storage/ .venv/` 等；如仍异常检查 `.dockerignore` 是否被改动 |
| Windows 控制台中文乱码 | 使用 `python -X utf8` 或确保终端为 UTF-8；CLI 已对 stdout 做 UTF-8 reconfigure |

## 7. 数据与持久化

- **向量索引**：Qdrant 数据在 `qdrant_storage/`（compose 卷挂载）
- **会话记忆**：SQLite `database/chat_memory.db`（默认）或 Redis
- **BM25 索引缓存**：`database/bm25_index.<集合名>.<点数>.pkl`，点数变化自动重建
- **图表输出**：`result/`
- 以上运行时数据均已被 `.gitignore` 排除，不入库
