"""共同候选的真实代码接线及线程调用归属；外部服务全部由本地替身提供。"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier, Lock
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from qdrant_client import models

from eval.optimization.optimization_budget import OptimizationProviderMeter
from eval.optimization.optimization_joint_replay import run_joint_wiring_replay
from eval.optimization.optimization_runtime_replay import mock_budget, mock_pipeline
from eval.optimization.optimization_schedule import build_independent_schedule, execute_isolated_pipeline_task
from pipelines.rag_pipeline import RAGPipeline
from tools.native_financial import native_financial_query
from utils.observability import RequestTrace, get_trace, reset_trace, set_trace


def test_joint_actual_query_planners_model_material_and_direct_branch(tmp_path: Path) -> None:
    result = run_joint_wiring_replay(tmp_path / "joint")
    assert result["errors"] == [] and result["cases"] == 8
    assert result["network_attempts"] == result["real_provider_attempts"] == 0
    assert result["business_accuracy"] is None and result["heldout_or_gold_read"] is False
    records = json.loads((tmp_path / "joint" / "records.json").read_text(encoding="utf-8"))
    direct = next(row for row in records if row["arm"] == "A2" and row["branch"] == "direct")
    assert direct["actual_generator_calls"] == 0 and direct["actual_model_material"] == []
    for record in records:
        assert record["source_input_unchanged"]
        if record["branch"] == "multiturn":
            assert record["wiring"]["conversation_rounds"] == 2
            assert len({row["trace_id"] for row in record["thread_observations"]}) == 2
    with pytest.raises(ValueError, match="output_already_exists"):
        run_joint_wiring_replay(tmp_path / "joint")


@pytest.mark.parametrize("failure", [None, "factory", "query", "cleanup"])
def test_task_trace_covers_setup_turn_cleanup_and_restores_parent(tmp_path: Path, failure: str | None) -> None:
    pipeline, metadata = mock_pipeline(SimpleNamespace(rerank=lambda **kwargs: []))
    item = build_independent_schedule(
        [{"task_id": "SYNTH_TRACE", "query": "合成问题"}],
        ("R_current",), family="retrieval", run_id="trace",
    )[0]
    seen = []

    def note(phase: str) -> None:
        seen.append((phase, get_trace()))

    def close() -> None:
        note("cleanup")
        if failure == "cleanup":
            raise RuntimeError("synthetic_cleanup")

    def query(*args: object, **kwargs: object) -> dict:
        note("query")
        if failure == "query":
            raise TimeoutError("synthetic_query")
        return {"content": "合成"}

    def factory(config: object) -> object:
        note("factory")
        if failure == "factory":
            raise RuntimeError("synthetic_factory")
        pipeline.config = config
        pipeline.query = query
        pipeline.memory_store = SimpleNamespace(close=close)
        return pipeline

    parent = RequestTrace("parent")
    token = set_trace(parent)
    try:
        if failure == "factory":
            with pytest.raises(RuntimeError, match="synthetic_factory"):
                execute_isolated_pipeline_task(pipeline.config, factory, item, tmp_path, metadata)
        else:
            result = execute_isolated_pipeline_task(pipeline.config, factory, item, tmp_path, metadata)
            assert result["status"] == ("completed" if failure is None else "failed")
            assert result["task_trace_id"] == f"{item['user_id']}-setup"
        assert get_trace() is parent
    finally:
        reset_trace(token)
    for phase, trace in seen:
        assert trace.extra["task_id"] == item["task_id"] and trace.extra["arm"] == "R_current"
        assert trace.extra["phase"] == ("turn" if phase == "query" else "setup_cleanup")
        assert trace.extra.get("turn") == (1 if phase == "query" else None)


def test_parent_table_scroll_workers_receive_same_task_scope() -> None:
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = SimpleNamespace(QDRANT_COLLECTION_NAME="synthetic")
    pipeline._table_agg_cache = {}
    pipeline._table_agg_lock = Lock()
    hits = [{
        "payload": {
            "source": "合成.md", "parent_id": f"parent{index}", "table_id": f"t{index}",
            "is_table_row": True, "content": f"合成行{index}", "row_index": 0,
        },
    } for index in range(2)]
    rendezvous = Barrier(2)
    observed = []

    def scroll(**kwargs: object) -> tuple:
        observed.append(get_trace())
        rendezvous.wait(timeout=5)
        return [SimpleNamespace(payload=hit["payload"]) for hit in hits], None

    pipeline.qdrant_client = SimpleNamespace(models=models, client=SimpleNamespace(scroll=scroll))
    trace = RequestTrace("synthetic-parent-scroll", extra={"task_id": "SYNTH_SCROLL", "arm": "A2"})
    token = set_trace(trace)
    try:
        documents, _, _, _ = pipeline._aggregate_parent_table(
            hits, [hit["payload"]["content"] for hit in hits],
        )
    finally:
        reset_trace(token)
    assert len(documents) == 2 and len(observed) == 2
    assert all(item is trace for item in observed)


def test_financial_parallel_workers_and_retry_http_keep_isolated_scope(tmp_path: Path) -> None:
    rendezvous = Barrier(4)
    observed = []
    guard = Lock()
    meter = OptimizationProviderMeter(
        {**mock_budget(tmp_path), "require_request_scope": True}, tmp_path / "usage", execution="offline_mock",
    )

    def request_model(kind: str) -> str:
        trace = get_trace()
        with guard:
            observed.append((kind, trace))
        rendezvous.wait(timeout=5)
        with httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"usage": {"total_tokens": 2}}),
        )) as client:
            for attempt in range(2 if kind == "analysis" else 1):
                client.post("https://dashscope.aliyuncs.com/api/v1/synthetic", json={
                    "model": "qwen-flash", "max_tokens": 8,
                    "messages": [{"role": "user", "content": f"{kind}:{attempt}"}],
                })
        return "合成分析"

    def financial(task: str, arm: str) -> dict:
        rag = SimpleNamespace(config=SimpleNamespace(
            MYSQL_USER="rag_reader", MYSQL_HOST="unused", MYSQL_PASSWORD="unused", MYSQL_DATABASE="unused",
        ))
        trace = RequestTrace(f"trace-{task}", extra={"task_id": task, "arm": arm, "turn": 1, "phase": "turn"})
        token = set_trace(trace)
        try:
            return json.loads(native_financial_query(rag, "列出合成样本记录"))
        finally:
            reset_trace(token)

    with (
        patch("tools.native_financial._load_schema_conn", return_value=({}, object())),
        patch("pymysql.connect"),
        patch("tools.typo_normalizer.load_company_abbrs", return_value=[]),
        patch("tools.native_financial._standardize_metrics", return_value=None),
        patch("tools.native_financial._generate_sql", return_value=("SELECT 1", [])),
        patch("tools.native_financial._execute_sql", return_value=[{"synthetic_metric": 1}]),
        patch("tools.native_financial._generate_analysis", side_effect=lambda *args: request_model("analysis")),
        patch("tools.native_financial._generate_chart", side_effect=lambda *args: request_model("chart") and None),
        meter.capture_http() as network,
        ThreadPoolExecutor(max_workers=2) as executor,
    ):
        futures = [
            executor.submit(financial, "SYNTH_ONE", "A1"),
            executor.submit(financial, "SYNTH_TWO", "A2"),
        ]
        results = [future.result() for future in futures]
    assert all(result["content"] == "合成分析" for result in results)
    assert not network["blocked_socket_attempts"]
    assert len(observed) == 4 and all(trace is not None for _, trace in observed)
    requests = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (tmp_path / "provider_requests").glob("*.json")
    ]
    usage = {
        data["call_id"]: data for data in (
            json.loads(path.read_text(encoding="utf-8")) for path in (tmp_path / "usage").glob("*.json")
        )
    }
    assert len(requests) == len(usage) == 6
    assert len({record["call_id"] for record in requests}) == 6
    for task, arm in (("SYNTH_ONE", "A1"), ("SYNTH_TWO", "A2")):
        task_requests = [record for record in requests if record["request_scope"]["task_id"] == task]
        assert len(task_requests) == 3
        for record in task_requests:
            assert record["trace_id"] == f"trace-{task}"
            assert record["request_scope"] == {"task_id": task, "arm": arm, "turn": 1, "phase": "turn"}
            assert record["request_scope"] == usage[record["call_id"]]["request_scope"]
    assert get_trace() is None
