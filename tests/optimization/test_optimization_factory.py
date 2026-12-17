"""实例工厂与网络保护的离线回归；不依赖本机数据库或供应商。"""

import asyncio
import json
from pathlib import Path
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
import requests

from config.rag_config import RAGConfig
from eval.optimization.optimization_factory import (
    checkpoint_probe, create_product_pipeline, factory_network_guard,
    run_factory_preflight, verify_factory_instance,
)
from eval.optimization.optimization_schedule import close_pipeline_resources, isolated_pipeline_config


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch) -> RAGConfig:
    """保留真实产品构造与SQLite，仅用本地替身替换Qdrant网络连接。"""
    from qdrant_client import QdrantClient

    monkeypatch.setattr(
        "pipelines.rag_pipeline.QdrantClientWrapper",
        lambda config: SimpleNamespace(client=QdrantClient(
            host="127.0.0.1", port=6333, check_compatibility=False,
        )),
    )
    return RAGConfig(
        DASHSCOPE_API_KEY="synthetic-not-a-real-key", QDRANT_HOST="127.0.0.1", QDRANT_PORT=6333,
        MEMORY_BACKEND="sqlite", AGENT_LANGGRAPH_CHECKPOINT_BACKEND="sqlite",
        AGENT_LANGGRAPH_CHECKPOINT=True,
    )


@pytest.mark.parametrize("method,url", [
    ("POST", "http://127.0.0.1:6333/collections/test"),
    ("PUT", "http://127.0.0.1:6333/collections/new"),
    ("DELETE", "http://127.0.0.1:6333/collections/test"),
    ("GET", "https://dashscope.aliyuncs.com/api/v1/models"),
    ("GET", "http://127.0.0.1:6333/collections/other"),
    ("GET", "http://127.0.0.1:6333/collections/test?extra=true"),
])
def test_guard_blocks_writes_other_collections_and_provider_before_send(method: str, url: str) -> None:
    with factory_network_guard("127.0.0.1", 6333, "test") as audit:
        with httpx.Client() as client, pytest.raises(RuntimeError, match="request_blocked"):
            client.request(method, url)
    assert len(audit["blocked_attempts"]) == 1
    assert audit["allowed_http_reads"] == []


def test_guard_allows_only_bound_metadata_and_restores_http_send() -> None:
    original = httpx.Client.send
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"result": []}))
    with factory_network_guard("127.0.0.1", 6333, "test") as audit:
        with httpx.Client(transport=transport) as client:
            for path in ("", "/", "/collections", "/collections/test"):
                assert client.get("http://127.0.0.1:6333" + path).status_code == 200
    assert httpx.Client.send is original
    assert len(audit["allowed_http_reads"]) == 4 and not audit["blocked_attempts"]


def test_guard_also_covers_requests_and_raw_socket() -> None:
    with factory_network_guard("127.0.0.1", 6333, "test") as audit:
        with pytest.raises(RuntimeError, match="request_blocked"):
            requests.post("https://provider.invalid", json={"api_key": "never-send"})
        with socket.socket() as connection, pytest.raises(RuntimeError, match="socket_blocked"):
            connection.connect(("192.0.2.1", 443))
        with socket.socket() as connection, pytest.raises(RuntimeError, match="socket_blocked"):
            connection.connect_ex(("127.0.0.1", 3306))

    assert len(audit["blocked_attempts"]) == 3


def test_guard_blocks_async_send_without_breaking_windows_loop_initialization() -> None:
    async def attempt() -> None:
        async with httpx.AsyncClient() as client:
            await client.get("https://provider.invalid")

    with asyncio.Runner() as runner:
        runner.get_loop()
        with factory_network_guard("127.0.0.1", 6333, "test") as audit:
            with pytest.raises(RuntimeError, match="async_network_blocked"):
                runner.run(attempt())
    assert audit["blocked_attempts"] == ["async_http"]


def test_partial_constructor_failure_closes_already_created_client(
    config: RAGConfig, monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = SimpleNamespace(close=Mock())
    monkeypatch.setattr(
        "pipelines.rag_pipeline.QdrantClientWrapper", lambda config: SimpleNamespace(client=connection),
    )
    monkeypatch.setattr("pipelines.rag_pipeline.LLMGenerator", Mock(side_effect=ValueError("synthetic")))
    with pytest.raises(ValueError, match="synthetic"):
        create_product_pipeline(config)
    connection.close.assert_called_once()


def test_cleanup_continues_after_error_deduplicates_and_does_not_expose_message() -> None:
    broken = SimpleNamespace(close=Mock(side_effect=RuntimeError("secret-never-print")))
    healthy = SimpleNamespace(close=Mock())
    pipeline = SimpleNamespace(
        agent_planner=broken, memory_store=broken,
        llm_generator=SimpleNamespace(client=healthy),
        qdrant_client=SimpleNamespace(client=healthy),
    )
    assert close_pipeline_resources(pipeline) == [
        {"resource": "agent_planner", "error_type": "RuntimeError"},
    ]
    broken.close.assert_called_once()
    healthy.close.assert_called_once()


def test_real_sqlite_groups_reopen_isolate_and_release_without_business_calls(
    config: RAGConfig, tmp_path: Path,
) -> None:
    result = run_factory_preflight(config, tmp_path / "run")
    assert result["errors"] == []
    assert len(result["arms"]) == 5 and len(result["instance_releases"]) == 15
    assert all(item["reopened_disk_state"] and item["task_directory_isolation"] for item in result["arms"])
    assert sum(item["closed_sqlite_handles"] for item in result["instance_releases"]) == 27
    assert result["network"]["blocked_attempts"] == []
    assert result["real_provider_attempts"] == result["index_business_database_mutations"] == 0
    assert result["ready_for_paid_run"] is False and result["business_success_rate"] is None
    manifest = json.loads((tmp_path / "run/manifest.json").read_text(encoding="utf-8"))
    assert "summary.json" in manifest["files_sha256"]
    with pytest.raises(ValueError, match="output_already_exists"):
        run_factory_preflight(config, tmp_path / "run")


@pytest.mark.parametrize("change", [
    {"MEMORY_BACKEND": "redis"},
    {"AGENT_LANGGRAPH_CHECKPOINT_BACKEND": "memory"},
    {"AGENT_LANGGRAPH_CHECKPOINT": False},
    {"QDRANT_HOST": "external.invalid"},
])
def test_invalid_profile_rejected_before_output_or_factory(
    config: RAGConfig, tmp_path: Path, change: dict,
) -> None:
    for name, value in change.items():
        setattr(config, name, value)
    factory = Mock()
    with pytest.raises(ValueError):
        run_factory_preflight(config, tmp_path / "run", factory=factory)
    factory.assert_not_called()
    assert not (tmp_path / "run").exists()


def test_memory_fallback_is_failure_and_still_releases_model_client(
    config: RAGConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("pipelines.rag_pipeline.create_memory_store", lambda **kwargs: None)
    created = []

    def factory(settings: object) -> object:
        pipeline = create_product_pipeline(settings)
        created.append(pipeline)
        return pipeline

    result = run_factory_preflight(config, tmp_path / "run", factory=factory)
    assert result["status"].endswith("_failed")
    assert created[0].llm_generator.client.is_closed()


def test_checkpoint_reopen_check_does_not_rewrite_or_hide_absence(
    config: RAGConfig, tmp_path: Path,
) -> None:
    settings = isolated_pipeline_config(config, "A1", tmp_path)
    pipeline = create_product_pipeline(settings)
    try:
        planner = verify_factory_instance(pipeline, "A1", tmp_path)
        assert checkpoint_probe(planner, "first")
        assert not checkpoint_probe(planner, "first", "expected")
        assert checkpoint_probe(planner, "first")
        assert checkpoint_probe(planner, "first", "expected", write=True)
        assert checkpoint_probe(planner, "first", "expected")
        assert not checkpoint_probe(planner, "second", "expected")
    finally:
        assert close_pipeline_resources(pipeline) == []
