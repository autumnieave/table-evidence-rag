"""真实产品实例与SQLite持久化预检；仅允许本机Qdrant元信息读取，禁止付费与业务写入。"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import re
import socket
import sqlite3
from typing import Any, Callable, Iterator
from unittest.mock import patch
from urllib.parse import quote, urlsplit
from zoneinfo import ZoneInfo

import httpx
import requests

from eval.benchmark_assets import dump_json, file_sha256
from eval.optimization.optimization_prepare import PLANNER_CLASSES, ROOT
from eval.optimization.optimization_replay import AGENT_ARMS
from eval.optimization.optimization_schedule import close_pipeline_resources, isolated_pipeline_config


USERS = ("factory-probe-primary", "factory-probe-secondary")


@contextmanager
def factory_network_guard(host: str, port: int, collection: str) -> Iterator[dict[str, Any]]:
    """只放行指定本机集合的GET元信息；阻断其他HTTP及非本机套接字，不记录请求正文或凭据。"""
    if host not in {"localhost", "127.0.0.1", "::1"} or port != 6333:
        raise ValueError("factory_probe_requires_local_qdrant")
    audit: dict[str, Any] = {"allowed_http_reads": [], "blocked_attempts": []}
    allowed_paths = {"/", "/collections", "/collections/" + quote(collection, safe="")}
    http_send, request_send = httpx.Client.send, requests.Session.send
    connect, connect_ex = socket.socket.connect, socket.socket.connect_ex

    def check_http(method: str, url: Any) -> None:
        parsed = urlsplit(str(url))
        path = parsed.path or "/"
        allowed = (
            method == "GET" and parsed.scheme == "http"
            and parsed.hostname == host and parsed.port == port
            and path in allowed_paths and not parsed.query
            and parsed.username is None and parsed.password is None
        )
        if not allowed:
            audit["blocked_attempts"].append("http_not_qdrant_metadata_get")
            raise RuntimeError("factory_probe_network_request_blocked")
        audit["allowed_http_reads"].append({"method": method, "path": path})

    def send_http(client: Any, request: Any, **kwargs: Any) -> Any:
        check_http(request.method, request.url)
        return http_send(client, request, **kwargs)

    def send_request(session: Any, request: Any, **kwargs: Any) -> Any:
        check_http(request.method, request.url)
        return request_send(session, request, **kwargs)

    async def deny_async(*args: Any, **kwargs: Any) -> Any:
        audit["blocked_attempts"].append("async_http")
        raise RuntimeError("factory_probe_async_network_blocked")

    def check_address(address: Any) -> None:
        if (
            not isinstance(address, tuple) or len(address) < 2
            or address[0] not in {"127.0.0.1", "::1", "localhost"} or address[1] != port
        ):
            audit["blocked_attempts"].append("socket_not_local_qdrant")
            raise RuntimeError("factory_probe_socket_blocked")

    def guarded_connect(client: Any, address: Any) -> Any:
        check_address(address)
        return connect(client, address)

    def guarded_connect_ex(client: Any, address: Any) -> Any:
        check_address(address)
        return connect_ex(client, address)

    with (
        patch.object(httpx.Client, "send", send_http),
        patch.object(requests.Session, "send", send_request),
        patch.object(httpx.AsyncClient, "send", deny_async),
        patch.object(socket.socket, "connect", guarded_connect),
        patch.object(socket.socket, "connect_ex", guarded_connect_ex),
    ):
        yield audit


def create_product_pipeline(config: Any) -> Any:
    """调用完整产品构造器，失败时释放已创建资源；不替换真实模型客户端、存储或规划器。"""
    from pipelines.rag_pipeline import RAGPipeline

    pipeline = RAGPipeline.__new__(RAGPipeline)
    try:
        RAGPipeline.__init__(pipeline, config)
        return pipeline
    except BaseException:
        close_pipeline_resources(pipeline)
        raise


def verify_factory_instance(pipeline: Any, arm: str, directory: Path) -> Any:
    """核对实际规划器、缓存及磁盘连接，内存回退或文件路径偏离均失败。"""
    from langgraph.checkpoint.sqlite import SqliteSaver
    from memory.store import SQLiteMemoryStore

    planner = pipeline._get_agent_planner()
    config = pipeline.config
    if type(planner).__name__ != PLANNER_CLASSES[arm]:
        raise ValueError("factory_actual_planner_mismatch")
    if tuple(getattr(config, name, None) for name in (
        "AGENT_PLANNER_BACKEND", "AGENT_LANGGRAPH_MULTI_AGENT",
        "AGENT_PARALLEL_TOOLS", "AGENT_RELIABILITY_ENABLED",
    )) != AGENT_ARMS[arm]:
        raise ValueError("factory_arm_flags_mismatch")
    if (
        config.QUERY_CACHE_ENABLED is not False or config.SEMANTIC_CACHE_ENABLED is not False
        or pipeline.query_cache is not None
    ):
        raise ValueError("factory_cache_not_disabled")
    if not isinstance(pipeline.memory_store, SQLiteMemoryStore):
        raise ValueError("factory_memory_backend_fallback")
    paths = {
        "MEMORY_DB_PATH": directory / "memory.sqlite3",
        "AGENT_LANGGRAPH_CHECKPOINT_PATH": directory / "checkpoints.sqlite3",
        "QUERY_CACHE_DB": directory / "disabled_query_cache.sqlite3",
    }
    if any(Path(getattr(config, name)).resolve() != path.resolve() for name, path in paths.items()):
        raise ValueError("factory_state_paths_not_isolated")
    memory_path = pipeline.memory_store._conn().execute("PRAGMA database_list").fetchone()[2]
    if Path(memory_path).resolve() != paths["MEMORY_DB_PATH"].resolve():
        raise ValueError("factory_memory_connection_path_mismatch")
    if arm != "A0":
        saver = getattr(planner, "_checkpointer", None)
        if not isinstance(saver, SqliteSaver) or planner._graph.checkpointer is not saver:
            raise ValueError("factory_checkpoint_backend_fallback")
        checkpoint_path = saver.conn.execute("PRAGMA database_list").fetchone()[2]
        if Path(checkpoint_path).resolve() != paths["AGENT_LANGGRAPH_CHECKPOINT_PATH"].resolve():
            raise ValueError("factory_checkpoint_connection_path_mismatch")
    return planner


def checkpoint_probe(
    planner: Any, identity: str, marker: str | None = None, *, write: bool = False,
) -> bool:
    """用合成标记验证真实Saver及编译图的状态读取；不执行图节点、模型或工具。"""
    from langgraph.checkpoint.base import empty_checkpoint

    saver = planner._checkpointer
    config = {"configurable": {"thread_id": identity, "checkpoint_ns": ""}}
    if write:
        if marker is None:
            raise ValueError("checkpoint_probe_write_requires_marker")
        checkpoint = empty_checkpoint()
        checkpoint["channel_values"] = {
            "user_id": identity, "messages": [{"role": "user", "content": marker}],
        }
        checkpoint["channel_versions"] = {"user_id": "1", "messages": "1"}
        saver.put(config, checkpoint, {"source": "input", "step": -1, "parents": {}}, {})
    actual = saver.get_tuple(config)
    graph_state = planner._graph.get_state(config)
    if marker is None:
        return actual is None and not graph_state.values
    expected = [{"role": "user", "content": marker}]
    return (
        actual is not None and actual.checkpoint["channel_values"].get("messages") == expected
        and graph_state.values.get("messages") == expected
    )


def release_and_verify(pipeline: Any) -> dict[str, Any]:
    """关闭持有资源并检查原SQLite句柄及模型客户端状态；不通过重开连接假装已释放。"""
    handles = [pipeline.memory_store._conn()]
    for name in ("_langgraph_planner", "_langgraph_multi_planner"):
        connection = getattr(getattr(pipeline, name, None), "_sqlite_conn", None)
        if connection is not None:
            handles.append(connection)
    errors = close_pipeline_resources(pipeline)
    closed = 0
    for connection in handles:
        try:
            connection.execute("SELECT 1")
        except sqlite3.ProgrammingError:
            closed += 1
    model_closed = pipeline.llm_generator.client.is_closed()
    remote = pipeline.qdrant_client.client._client
    qdrant_http_closed = remote.openapi_client.client._client.is_closed
    return {
        "cleanup_errors": errors, "sqlite_handles": len(handles), "closed_sqlite_handles": closed,
        "model_http_client_closed": model_closed,
        "qdrant_http_client_closed": qdrant_http_closed,
        "verified": not errors and closed == len(handles) and model_closed and qdrant_http_closed,
    }


def run_factory_preflight(
    base_config: Any, output: Path, *, factory: Callable[[Any], Any] = create_product_pipeline,
) -> dict[str, Any]:
    """创建五组真实专用实例，验证重建实例读回、跨身份/组/任务隔离与释放；仅写新评估目录。"""
    if output.exists():
        raise ValueError("output_already_exists")
    if (
        base_config.MEMORY_BACKEND != "sqlite"
        or base_config.AGENT_LANGGRAPH_CHECKPOINT_BACKEND != "sqlite"
        or base_config.AGENT_LANGGRAPH_CHECKPOINT is not True
    ):
        raise ValueError("factory_probe_requires_enabled_sqlite_profile")
    if base_config.QDRANT_HOST not in {"localhost", "127.0.0.1", "::1"} or int(base_config.QDRANT_PORT) != 6333:
        raise ValueError("factory_probe_requires_local_qdrant")
    output.mkdir(parents=True)
    protected = {
        str(Path(path).resolve()): file_sha256(Path(path)) if Path(path).is_file() else None
        for path in (
            ROOT / ".env", base_config.MEMORY_DB_PATH,
            base_config.AGENT_LANGGRAPH_CHECKPOINT_PATH, base_config.QUERY_CACHE_DB,
        )
    }
    instances: dict[str, Any] = {}
    records = []
    releases = []
    errors = []
    with factory_network_guard(
        base_config.QDRANT_HOST, int(base_config.QDRANT_PORT), base_config.QDRANT_COLLECTION_NAME,
    ) as network:
        try:
            for arm in AGENT_ARMS:
                directory = output / "state" / arm
                config = isolated_pipeline_config(base_config, arm, directory)
                pipeline = factory(config)
                instances[arm] = pipeline
                planner = verify_factory_instance(pipeline, arm, directory)
                for identity in USERS:
                    state = pipeline._load_conversation(identity)
                    if state.history:
                        raise ValueError("factory_new_directory_not_empty")
                    marker = f"{arm}:{identity}:synthetic-persistence-marker"
                    state.history = [{"role": "user", "content": marker}]
                    state.pending_question = marker
                    state.financial_context = {"probe": marker}
                    pipeline._save_conversation(state)
                    if pipeline._load_conversation(identity).to_dict() != state.to_dict():
                        raise ValueError("factory_memory_write_read_mismatch")
                    if arm != "A0" and not checkpoint_probe(planner, identity, marker, write=True):
                        raise ValueError("factory_checkpoint_write_read_mismatch")
                records.append({
                    "arm": arm, "planner": type(planner).__name__,
                    "actual_arm_flags": list(AGENT_ARMS[arm]),
                    "memory_backend": type(pipeline.memory_store).__name__,
                    "checkpoint_backend": "not_applicable" if arm == "A0" else type(planner._checkpointer).__name__,
                    "cache_disabled": True, "initial_write_read": True,
                })
            for attribute in ("memory_store", "llm_generator", "qdrant_client", "agent_planner"):
                if len({id(getattr(pipeline, attribute)) for pipeline in instances.values()}) != len(AGENT_ARMS):
                    raise ValueError("factory_mutable_components_shared")
            for pipeline in instances.values():
                releases.append(release_and_verify(pipeline))
            instances.clear()
            for record in records:
                arm = record["arm"]
                directory = output / "state" / arm
                pipeline = factory(isolated_pipeline_config(base_config, arm, directory))
                instances[arm] = pipeline
                planner = verify_factory_instance(pipeline, arm, directory)
                for identity in USERS:
                    marker = f"{arm}:{identity}:synthetic-persistence-marker"
                    state = pipeline._load_conversation(identity)
                    if (
                        state.history != [{"role": "user", "content": marker}]
                        or state.pending_question != marker or state.financial_context != {"probe": marker}
                    ):
                        raise ValueError("factory_reopened_memory_or_group_isolation_failed")
                    if arm != "A0" and not checkpoint_probe(planner, identity, marker):
                        raise ValueError("factory_reopened_checkpoint_or_group_isolation_failed")
                unknown = "factory-probe-never-written"
                if pipeline._load_conversation(unknown).history:
                    raise ValueError("factory_unknown_identity_leaked")
                if arm != "A0" and not checkpoint_probe(planner, unknown):
                    raise ValueError("factory_unknown_checkpoint_leaked")
                pipeline.reset_conversation(USERS[0])
                if pipeline._load_conversation(USERS[0]).history or not pipeline._load_conversation(USERS[1]).history:
                    raise ValueError("factory_reset_identity_isolation_failed")
                if arm != "A0":
                    if not checkpoint_probe(planner, USERS[0]):
                        raise ValueError("factory_reset_checkpoint_failed")
                    marker = f"{arm}:{USERS[1]}:synthetic-persistence-marker"
                    if not checkpoint_probe(planner, USERS[1], marker):
                        raise ValueError("factory_reset_changed_other_identity")
                record.update(reopened_disk_state=True, identity_and_group_isolation=True, reset_isolation=True)
            for pipeline in instances.values():
                releases.append(release_and_verify(pipeline))
            instances.clear()
            for record in records:
                arm = record["arm"]
                directory = output / "fresh_task" / arm
                pipeline = factory(isolated_pipeline_config(base_config, arm, directory))
                instances[arm] = pipeline
                planner = verify_factory_instance(pipeline, arm, directory)
                if any(pipeline._load_conversation(identity).history for identity in USERS):
                    raise ValueError("factory_cross_task_memory_leaked")
                if arm != "A0" and not all(checkpoint_probe(planner, identity) for identity in USERS):
                    raise ValueError("factory_cross_task_checkpoint_leaked")
                record["task_directory_isolation"] = True
        except Exception as exc:
            failure = {"stage": "factory_persistence_probe", "error_type": type(exc).__name__}
            if re.fullmatch(r"(factory_|checkpoint_probe_)[a-z_]+", str(exc)):
                failure["reason"] = str(exc)
            errors.append(failure)
        finally:
            for pipeline in instances.values():
                try:
                    releases.append(release_and_verify(pipeline))
                except Exception as exc:
                    cleanup = close_pipeline_resources(pipeline)
                    errors.append({
                        "stage": "resource_verification", "error_type": type(exc).__name__,
                        "cleanup_errors": cleanup,
                    })
    if len(records) != 5 or len(releases) != 15 or not all(item["verified"] for item in releases):
        errors.append({"stage": "incomplete_or_failed_factory_release"})
    if network["blocked_attempts"]:
        errors.append({"stage": "unexpected_network_attempt"})
    for filename, expected in protected.items():
        path = Path(filename)
        actual = file_sha256(path) if path.is_file() else None
        if actual != expected:
            errors.append({"stage": "original_environment_or_state_changed"})
    summary = {
        "status": "factory_persistence_preflight_passed" if not errors else "factory_persistence_preflight_failed",
        "checked_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "arms": records, "instance_releases": releases, "network": network, "errors": errors,
        "real_provider_attempts": 0, "index_business_database_mutations": 0,
        "question_or_gold_dataset_read": False, "ready_for_paid_run": False,
        "business_success_rate": None, "latency_p95_seconds": None,
        "protected_original_files_sha256": protected,
        "models": {
            name: getattr(base_config, name, None) for name in (
                "LLM_MODEL", "EMBEDDING_MODEL", "RERANK_MODEL",
                "SUPERVISOR_MODEL", "AGGREGATOR_MODEL",
            )
        },
        "scope": "完整产品构造与真实SQLite存取；同进程销毁后重建实例，不认证操作系统进程重启或模型作答。检查点为合成状态，未运行图节点。",
    }
    dump_json(output / "summary.json", summary)
    dump_json(output / "manifest.json", {
        "implementation_sha256": {
            str(path.relative_to(ROOT)): file_sha256(path)
            for path in (
                Path(__file__), ROOT / "eval/optimization/optimization_schedule.py", ROOT / "eval/runner.py",
                ROOT / "src/pipelines/rag_pipeline.py", ROOT / "src/memory/store.py",
                ROOT / "src/memory/conversation.py", ROOT / "src/agents/langgraph_planner.py",
                ROOT / "src/agents/langgraph_multi_agent.py", ROOT / "src/config/local_profiles.json",
            )
        },
        "files_sha256": {
            str(path.relative_to(output)): file_sha256(path)
            for path in output.rglob("*") if path.is_file()
        },
        "ready_for_paid_run": False,
    })
    return summary


def cmd_optimization_factory(args: argparse.Namespace) -> int:
    """读取已验收本机配置，输出不含密钥的实例及持久化预检报告。"""
    from config.local_profile import build_local_launch
    from config.rag_config import RAGConfig

    launch = build_local_launch(ROOT, "reliable")
    with patch.dict(os.environ, launch.environment):
        summary = run_factory_preflight(RAGConfig(), Path(args.out_dir))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(bool(summary["errors"]))
