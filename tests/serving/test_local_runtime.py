"""本机启动预检、服务身份与失败退出的离线验证。"""

from contextlib import nullcontext
from io import BytesIO
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app import local_runtime
from config.local_profile import build_local_launch


def test_preflight_reports_blockers_without_starting_services(tmp_path, monkeypatch) -> None:
    launch = build_local_launch(tmp_path, inherited={})
    monkeypatch.setattr(local_runtime, "port_open", lambda host, port: port == 18000)
    monkeypatch.setattr(local_runtime.shutil, "which", lambda *args, **kwargs: None)
    opener = Mock()
    opener.open.side_effect = OSError("unavailable")
    monkeypatch.setattr(local_runtime, "build_opener", lambda *args: opener)
    result = local_runtime.preflight(launch)
    assert not result["ready"]
    assert not result["checks"]["backend_port_available"]
    assert not result["checks"]["source_manifest_sha256"]
    assert not result["checks"]["qdrant_collection"]
    assert result["model_calls"] == 0
    assert not launch.state_dir.exists()


def test_start_does_not_launch_on_failed_preflight(tmp_path, monkeypatch) -> None:
    launch = build_local_launch(tmp_path, inherited={})
    monkeypatch.setattr(local_runtime, "preflight", lambda _: {
        "ready": False, "checks": {"source_manifest_sha256": False},
    })
    spawn = Mock()
    monkeypatch.setattr(local_runtime.subprocess, "Popen", spawn)
    assert local_runtime.run_local(launch) == 1
    spawn.assert_not_called()
    assert not launch.state_dir.exists()


def test_readiness_rejects_another_server_profile(monkeypatch) -> None:
    process = Mock()
    process.poll.return_value = None
    response = Mock()
    response.status = 200
    response.headers = {"X-Local-Profile": "baseline"}
    opener = Mock()
    opener.open.return_value = nullcontext(response)
    monkeypatch.setattr(local_runtime, "build_opener", lambda *args: opener)
    with pytest.raises(RuntimeError, match="不是所选本机配置"):
        local_runtime.wait_ready(process, "http://localhost/health", "reliable")


def test_readiness_stops_when_child_has_exited() -> None:
    process = Mock()
    process.poll.return_value = 1
    with pytest.raises(RuntimeError, match="启动失败"):
        local_runtime.wait_ready(process, "http://localhost/health")


def test_frontend_failure_closes_all_created_services(tmp_path, monkeypatch) -> None:
    launch = build_local_launch(tmp_path, inherited={})
    monkeypatch.setattr(local_runtime, "preflight", lambda _: {
        "ready": True, "qdrant_points": 57178,
    })
    monkeypatch.setattr(local_runtime.shutil, "which", lambda *args, **kwargs: "node")
    processes = [Mock(), Mock()]
    for process in processes:
        process.poll.return_value = None
    spawn = Mock(side_effect=processes)
    monkeypatch.setattr(local_runtime.subprocess, "Popen", spawn)
    monkeypatch.setattr(local_runtime, "wait_ready", Mock(side_effect=[None, RuntimeError("frontend")]))
    with pytest.raises(RuntimeError, match="frontend"):
        local_runtime.run_local(launch)
    for process in processes:
        process.terminate.assert_called_once()
        process.wait.assert_called_once()
    for call in spawn.call_args_list:
        assert call.kwargs["env"]["VITE_API_URL"] == "http://localhost:18000"
        assert "shell" not in call.kwargs
    assert not (tmp_path / ".env").exists()


def test_interrupt_during_startup_closes_created_backend(tmp_path, monkeypatch) -> None:
    launch = build_local_launch(tmp_path, inherited={})
    monkeypatch.setattr(local_runtime, "preflight", lambda _: {
        "ready": True, "qdrant_points": 57178,
    })
    monkeypatch.setattr(local_runtime.shutil, "which", lambda *args, **kwargs: "node")
    process = Mock()
    process.poll.return_value = None
    monkeypatch.setattr(local_runtime.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(local_runtime, "wait_ready", Mock(side_effect=KeyboardInterrupt))
    assert local_runtime.run_local(launch) == 0
    process.terminate.assert_called_once()


def test_stop_kills_only_its_unresponsive_child() -> None:
    process = Mock()
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired("child", 8), 0]
    local_runtime.stop_services([process])
    process.terminate.assert_called_once()
    process.kill.assert_called_once()


def test_preflight_uses_direct_collection_read_only(tmp_path, monkeypatch) -> None:
    launch = build_local_launch(tmp_path, inherited={"MYSQL_HOST": "127.0.0.1"})
    monkeypatch.setattr(local_runtime, "port_open", lambda host, port: port == 3306)
    monkeypatch.setattr(local_runtime, "verify_source_manifest", lambda _: True)
    opener = Mock()
    opener.open.side_effect = lambda *args, **kwargs: BytesIO(
        b'{"result":{"status":"green","points_count":57178}}'
    )
    monkeypatch.setattr(local_runtime, "build_opener", lambda *args: opener)
    result = local_runtime.preflight(launch)
    assert result["checks"]["qdrant_collection"]
    assert result["qdrant_points"] == 57178
    opener.open.assert_called_once_with(
        "http://127.0.0.1:6333/collections/research_reports_v3_full", timeout=3,
    )


def test_backend_rejects_incorrect_effective_configuration(tmp_path, monkeypatch) -> None:
    launch = build_local_launch(tmp_path, inherited={})
    monkeypatch.setitem(sys.modules, "app.api", SimpleNamespace(
        app=Mock(), config=SimpleNamespace(AGENT_RELIABILITY_ENABLED=False),
    ))
    run = Mock()
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=run))
    with pytest.raises(ValueError, match="AGENT_RELIABILITY_ENABLED"):
        local_runtime.serve_backend(launch)
    run.assert_not_called()
    assert not (launch.state_dir / "runtime.json").exists()


def test_backend_saves_only_public_runtime_configuration(tmp_path, monkeypatch) -> None:
    import json

    launch = build_local_launch(tmp_path, inherited={
        "DASHSCOPE_API_KEY": "private-test-key", "MYSQL_PASSWORD": "private-test-password",
    })
    application = Mock()
    config = SimpleNamespace(**launch.overrides, DASHSCOPE_API_KEY="private-test-key")
    monkeypatch.setitem(sys.modules, "app.api", SimpleNamespace(app=application, config=config))
    run = Mock()
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=run))
    local_runtime.serve_backend(launch)
    saved = (launch.state_dir / "runtime.json").read_text(encoding="utf-8")
    assert "private-test" not in saved
    result = json.loads(saved)
    assert result["configuration_verified"]
    assert result["effective_overrides"]["AGENT_RELIABILITY_ENABLED"] is True
    run.assert_called_once_with(application, host="127.0.0.1", port=18000, log_level="warning")


@pytest.fixture
def candidate_pipeline(tmp_path, monkeypatch):
    from config.rag_config import RAGConfig
    from memory.store import SQLiteMemoryStore
    from pipelines.rag_pipeline import RAGPipeline

    launch = build_local_launch(tmp_path, "a1_j2", {})
    for name, value in launch.environment.items():
        monkeypatch.setenv(name, value)
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = RAGConfig()
    pipeline.llm_generator = SimpleNamespace(client=Mock())
    pipeline._langgraph_planner = None
    pipeline._langgraph_multi_planner = None
    pipeline.query_cache = None
    pipeline.memory_store = SQLiteMemoryStore(launch.environment["MEMORY_DB_PATH"])
    try:
        yield launch, pipeline
    finally:
        if pipeline._langgraph_planner is not None:
            pipeline._langgraph_planner.close()
        pipeline.memory_store.close()


def test_candidate_backend_checks_actual_planner_connections_without_model_calls(
    candidate_pipeline, monkeypatch,
) -> None:
    import json

    launch, pipeline = candidate_pipeline
    monkeypatch.setitem(sys.modules, "app.api", SimpleNamespace(
        app=Mock(), config=pipeline.config, pipeline=pipeline,
    ))
    run = Mock()
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=run))
    local_runtime.serve_backend(launch)
    runtime = json.loads((launch.state_dir / "runtime.json").read_text(encoding="utf-8"))
    assert runtime["runtime_pipeline"]["planner_class"] == "LangGraphPlanner"
    assert runtime["runtime_pipeline"]["checkpoint_backend"] == "sqlite"
    assert runtime["runtime_pipeline"]["answer_caches_disabled"]
    assert runtime["effective_overrides"]["TABLE_QUERY_ROWS_ENABLED"] is True
    assert not pipeline.llm_generator.client.mock_calls
    assert pipeline._langgraph_multi_planner is None
    run.assert_called_once()


@pytest.mark.parametrize("failure", ["planner", "config", "cache", "memory", "checkpoint"])
def test_candidate_backend_rejects_runtime_drift_before_serving(
    candidate_pipeline, monkeypatch, failure,
) -> None:
    from langgraph.checkpoint.memory import MemorySaver
    from memory.store import SQLiteMemoryStore

    launch, pipeline = candidate_pipeline
    planner = pipeline._get_agent_planner()
    if failure == "planner":
        monkeypatch.setattr(pipeline, "_get_agent_planner", lambda: SimpleNamespace())
    elif failure == "config":
        monkeypatch.setattr(pipeline.config, "TABLE_QUERY_ROWS_ENABLED", False)
    elif failure == "cache":
        pipeline.query_cache = Mock()
    elif failure == "memory":
        pipeline.memory_store.close()
        pipeline.memory_store = SQLiteMemoryStore(str(launch.state_dir / "wrong-memory.sqlite"))
    else:
        planner._checkpointer = MemorySaver()
    monkeypatch.setitem(sys.modules, "app.api", SimpleNamespace(
        app=Mock(), config=pipeline.config, pipeline=pipeline,
    ))
    run = Mock()
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=run))
    with pytest.raises(ValueError):
        local_runtime.serve_backend(launch)
    run.assert_not_called()
    assert not (launch.state_dir / "runtime.json").exists()
    assert not pipeline.llm_generator.client.mock_calls
