# 智能问数前端：React 19 + Vite

[项目首页](../README.md) · [流式服务与来源展示](../docs/modules/05-serving.md) · [前后端联调](../docs/DEPLOYMENT.md)

## 功能

- 统一 Agent 入口：[App.jsx](src/App.jsx) 向 `POST /chat/stream` 发送 `mode=agent`，后端按配置选择规划器，调用财务 SQL 或研报 RAG 工具
- 流式输出：按 [SSE 事件](../docs/API_CONTRACT.md)展示进度和正文，接收引用与图表
- 多会话管理：最多 5 个对话（localStorage 持久化），会话按 `user_id` 与后端记忆对齐
- 引用核验：[referenceGroups.js](src/referenceGroups.js) 区分答案引用与其他检索材料，支持从正文跳到对应来源
- 结果图表：Agent 财务查询生成的 ECharts 图表展示（`/result` 静态资源）
- 自研 RAG 问答（`/chat` mode=rag）与多轮澄清（`/chat/clarify`）保留在后端，供 CLI 与本地回归使用

## 本地开发

在 `qa-frontend` 目录运行以下 PowerShell 命令。手动启动的后端使用 8000 端口，固定快照启动器使用 18000 端口。

```powershell
npm ci
$env:VITE_API_URL = 'http://localhost:8000'
npm run dev
```

## 检查、测试与生产构建

```bash
npm run lint -- --max-warnings=0  # ESLint 检查，警告也会导致失败
npm test                         # 运行 tests/ 下的 Node.js 测试
npm run build                    # 产物 dist/，由 Docker Compose 的 Nginx 镜像托管（见 docker-compose.yml）
```

`VITE_API_URL` 为空时使用同源相对路径，适用于通过 Nginx 转发 API 的部署方式。
