"""本机前后端启动管理，仅在用户提问后走原有模型与工具链路。"""

from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from typing import Any
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from config.local_profile import (
    BACKEND_PORT, FRONTEND_PORT, LocalLaunch, environment_value, verify_source_manifest,
)


def port_open(host: str, port: int) -> bool:
    """检查服务端口可达性，不发送模型或SQL请求。"""
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def preflight(launch: LocalLaunch) -> dict[str, Any]:
    """只读检查本机依赖、来源清单和端口，返回不含凭据的检查结果。"""
    root = launch.root
    environment = launch.environment
    python = root / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    checks = {
        "python": python.is_file(),
        "node": shutil.which("node", path=environment.get("PATH")) is not None,
        "vite": (root / "qa-frontend/node_modules/vite/bin/vite.js").is_file(),
        "api_key_configured": bool(environment.get("DASHSCOPE_API_KEY", "").strip()),
        "mysql_credentials_configured": all(
            environment.get(name, "").strip()
            for name in ("MYSQL_HOST", "MYSQL_USER", "MYSQL_PASSWORD", "MYSQL_DATABASE")
        ),
        "source_manifest_sha256": verify_source_manifest(launch),
        "backend_port_available": not port_open("localhost", BACKEND_PORT),
        "frontend_port_available": not port_open("localhost", FRONTEND_PORT),
    }
    for name, fallback in (
        ("MARKDOWN_DIR", "data_corpus/全部数据/正式数据/附件5：研报数据/个股研报-解析结果-2.0"),
        ("INDUSTRY_MARKDOWN_DIR", "data_corpus/全部数据/正式数据/附件5：研报数据/行业研报-解析结果-2.0"),
        ("CITATION_CORPUS_ROOT", "data_corpus/全部数据/正式数据/附件5：研报数据"),
    ):
        path = Path(environment.get(name, fallback))
        checks[name.lower()] = (path if path.is_absolute() else root / path).is_dir()
    try:
        mysql_port = int(environment.get("MYSQL_PORT", "3306"))
        checks["mysql_tcp"] = port_open(environment.get("MYSQL_HOST", "127.0.0.1"), mysql_port)
    except ValueError:
        checks["mysql_tcp"] = False
    opener = build_opener(ProxyHandler({}))
    collection_url = (
        f"http://127.0.0.1:6333/collections/{environment['QDRANT_COLLECTION_NAME']}"
    )
    try:
        with opener.open(collection_url, timeout=3) as response:
            collection = json.load(response)["result"]
        checks["qdrant_collection"] = collection.get("status") == "green"
        points = collection.get("points_count")
    except (OSError, URLError, ValueError, KeyError):
        checks["qdrant_collection"] = False
        points = None
    return {
        **launch.public_settings(), "ready": all(checks.values()), "checks": checks,
        "qdrant_points": points, "model_calls": 0,
        "scope": "MySQL仅检查TCP；清单仅核验哈希；不替代数据正确性或只读权限验收",
    }


def verify_candidate_pipeline(pipeline: Any, launch: LocalLaunch) -> dict[str, Any]:
    """核对候选实际规划器及SQLite连接身份；不运行图节点、模型或业务工具。"""
    from langgraph.checkpoint.sqlite import SqliteSaver
    from memory.store import SQLiteMemoryStore

    for name, expected in launch.overrides.items():
        if environment_value(getattr(pipeline.config, name, None)) != environment_value(expected):
            raise ValueError(f"候选Pipeline配置未生效：{name}")
    planner = pipeline._get_agent_planner()
    if type(planner).__name__ != "LangGraphPlanner":
        raise ValueError("候选实际规划器不是LangGraphPlanner")
    if pipeline.query_cache is not None:
        raise ValueError("候选答案缓存未关闭")
    if not isinstance(pipeline.memory_store, SQLiteMemoryStore):
        raise ValueError("候选会话记忆不是SQLite")
    memory_path = pipeline.memory_store._conn().execute("PRAGMA database_list").fetchone()[2]
    if Path(memory_path).resolve() != Path(launch.environment["MEMORY_DB_PATH"]).resolve():
        raise ValueError("候选会话记忆路径不符")
    saver = planner._checkpointer
    if not isinstance(saver, SqliteSaver) or planner._graph.checkpointer is not saver:
        raise ValueError("候选检查点未使用指定SQLite后端")
    checkpoint_path = saver.conn.execute("PRAGMA database_list").fetchone()[2]
    if Path(checkpoint_path).resolve() != Path(
        launch.environment["AGENT_LANGGRAPH_CHECKPOINT_PATH"]
    ).resolve():
        raise ValueError("候选检查点路径不符")
    return {
        "planner_class": type(planner).__name__,
        "memory_backend": "sqlite", "memory_path": memory_path,
        "checkpoint_backend": "sqlite", "checkpoint_path": checkpoint_path,
        "answer_caches_disabled": True,
        "verification_scope": "配置与实际对象、连接核验；未执行问答",
    }


def serve_backend(launch: LocalLaunch) -> None:
    """通过原FastAPI装配启动后端，并核对实际配置与声明一致。"""
    import uvicorn
    from app.api import app, config

    for name, expected in launch.overrides.items():
        if hasattr(config, name) and environment_value(getattr(config, name)) != environment_value(expected):
            raise ValueError(f"本机配置未生效：{name}")
    runtime_pipeline = None
    if launch.profile == "a1_j2":
        from app.api import pipeline

        runtime_pipeline = verify_candidate_pipeline(pipeline, launch)
    launch.state_dir.mkdir(parents=True, exist_ok=True)
    (launch.state_dir / "runtime.json").write_text(
        json.dumps({
            **launch.public_settings(),
            "effective_overrides": {
                name: getattr(config, name) if hasattr(config, name) else launch.environment[name]
                for name in launch.overrides
            },
            "configuration_verified": True,
            "runtime_pipeline": runtime_pipeline,
            "process_id": os.getpid(),
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    @app.middleware("http")
    async def runtime_identity(request: Any, call_next: Any) -> Any:
        """用响应头标识当前启动配置，不暴露凭据或内部证据。"""
        response = await call_next(request)
        response.headers["X-Local-Profile"] = launch.profile
        response.headers["X-Local-Version"] = launch.version
        if runtime_pipeline is not None:
            response.headers["X-Local-Planner"] = runtime_pipeline["planner_class"]
        return response

    uvicorn.run(app, host="127.0.0.1", port=BACKEND_PORT, log_level="warning")


def wait_ready(
    process: subprocess.Popen[Any], url: str, profile: str | None = None,
    timeout: float = 180,
) -> None:
    """等待自己启动的服务响应；进程退出、配置不符或超时均停止。"""
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("本机服务启动失败，请检查本轮日志")
        try:
            with opener.open(Request(url), timeout=1) as response:
                if response.status == 200:
                    if profile is not None and response.headers.get("X-Local-Profile") != profile:
                        raise RuntimeError("端口上的后端不是所选本机配置")
                    return
        except (OSError, URLError):
            pass
        time.sleep(0.2)
    raise RuntimeError("本机服务启动超时，请检查本轮日志")


def stop_services(processes: list[subprocess.Popen[Any]]) -> None:
    """只关闭本启动器创建的进程，不按端口查杀其他程序。"""
    for process in reversed(processes):
        if process.poll() is None:
            process.terminate()
    for process in reversed(processes):
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def run_local(launch: LocalLaunch, duration: float | None = None) -> int:
    """启动原后端和Vite；退出或任一子进程失败时回收本轮服务。"""
    checks = preflight(launch)
    if not checks["ready"]:
        failures = [name for name, passed in checks["checks"].items() if not passed]
        print(f"预检未通过：{', '.join(failures)}；未启动服务。", flush=True)
        return 1
    print(
        f"预检通过：配置={launch.profile}，版本={launch.version}，"
        f"Qdrant点数={checks['qdrant_points']}。正在启动本机服务。",
        flush=True,
    )
    launch.state_dir.mkdir(parents=True, exist_ok=True)
    (launch.root / "result").mkdir(exist_ok=True)
    python = launch.root / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    node = shutil.which("node", path=launch.environment.get("PATH"))
    commands = [
        (
            [str(python), "-X", "utf8", "-m", "scripts.local_app", "backend",
             "--profile", launch.profile],
            launch.root, "backend.log",
            f"http://127.0.0.1:{BACKEND_PORT}/health", launch.profile,
        ),
        (
            [str(node), "node_modules/vite/bin/vite.js", "--host", "localhost",
             "--port", str(FRONTEND_PORT), "--strictPort"],
            launch.root / "qa-frontend", "frontend.log",
            f"http://localhost:{FRONTEND_PORT}", None,
        ),
    ]
    processes: list[subprocess.Popen[Any]] = []
    try:
        with ExitStack() as stack:
            try:
                for command, directory, log_name, url, profile in commands:
                    log = stack.enter_context((launch.state_dir / log_name).open("ab"))
                    process = subprocess.Popen(
                        command, cwd=directory, env=launch.environment,
                        stdout=log, stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                    )
                    processes.append(process)
                    wait_ready(process, url, profile)
                print(
                    f"本机问数已就绪：{launch.public_settings()['frontend_url']}；"
                    f"配置={launch.profile}。按Ctrl+C停止；日志：{launch.state_dir}",
                    flush=True,
                )
                deadline = time.monotonic() + duration if duration is not None else None
                while deadline is None or time.monotonic() < deadline:
                    if any(process.poll() is not None for process in processes):
                        raise RuntimeError("本机服务已退出，请检查本轮日志")
                    time.sleep(0.2)
            finally:
                stop_services(processes)
    except KeyboardInterrupt:
        return 0
    finally:
        print("本轮启动的服务已停止；原环境文件保持不变。", flush=True)
    return 0
