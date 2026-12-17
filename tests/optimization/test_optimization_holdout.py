"""留出联合采集的严格范围、预算、线程及失败分母；全部使用合成题和HTTP替身。"""

from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from threading import Event, Thread
from zoneinfo import ZoneInfo

import httpx
import pytest

from config.rag_config import RAGConfig
from eval.benchmark_budget import ProviderBudgetExceeded
from eval.benchmark_assets import dump_json, file_sha256
from eval.optimization.optimization_budget import validate_optimization_budget
from eval.optimization.optimization_holdout import (
    LIMITS, QUOTAS, SCOPE, HoldoutProviderMeter, build_protocol, candidate_config,
    collect_family, drain_child_threads, prepare_holdout, verify_holdout,
)
from eval.optimization.optimization_runtime_replay import mock_budget
from eval.optimization.optimization_schedule import isolated_pipeline_config
from utils.observability import RequestTrace, reset_trace, set_trace


def _tasks() -> list[dict]:
    return [
        {"task_id": f"SYNTH-{category}-{index}", "category": category,
         "turns": ["合成问题"] * (2 if category == "multi_turn" else 1),
         "mode": "agent", "endpoint": "/chat"}
        for category, count in QUOTAS.items() for index in range(count)
    ]


def _budget(root: Path) -> dict:
    return {
        **mock_budget(root), **LIMITS, "phase": "holdout", "scope": SCOPE,
        "stage": "joint_sealed_holdout", "require_request_scope": True,
        "authorized_total_cny": 90, "max_input_proxy_per_attempt": 200000,
        "planned_runs": {"retrieval": 36, "agent": 80, "agent_turns": 88},
    }


def test_fixed_holdout_schedule_fair_pairing_and_isolated_multiturn() -> None:
    tasks = _tasks()
    original = deepcopy(tasks)
    protocol = build_protocol(tasks)
    assert tasks == original
    retrieval, agent = protocol["retrieval_schedule"], protocol["agent_schedule"]
    assert len(retrieval) == 36 and len(agent) == 80
    assert len({row["user_id"] for row in agent}) == 80
    assert len({row["state_namespace"] for row in agent}) == 80
    assert sum(len(row["turns"]) for row in agent) == 88
    assert [row["arm"] for row in retrieval[:4]] == ["J0", "J2", "J2", "J0"]
    assert {row["arm"] for row in agent} == {"A1", "A2"}
    for task in tasks:
        paired = [row for row in agent if row["task_id"] == task["task_id"]]
        assert len(paired) == 2
        assert paired[0]["turns"] == paired[1]["turns"] == task["turns"]
    assert protocol["agent_retrieval"] == "J2"


@pytest.mark.parametrize("change", ["extra_gold", "drop_task", "extra_turn", "changed_quota"])
def test_changed_or_leaking_holdout_scope_is_rejected(change: str) -> None:
    tasks = _tasks()
    if change == "extra_gold":
        tasks[0]["gold"] = "不能泄漏"
    elif change == "drop_task":
        tasks.pop()
    elif change == "extra_turn":
        tasks[0]["turns"].append("额外轮次")
    else:
        tasks[0]["category"] = "sql"
    with pytest.raises(ValueError):
        build_protocol(tasks)


def test_agent_arms_share_j2_and_do_not_change_base_config(tmp_path: Path) -> None:
    base = RAGConfig()
    base.MEMORY_BACKEND = base.AGENT_LANGGRAPH_CHECKPOINT_BACKEND = "sqlite"
    base.AGENT_LANGGRAPH_CHECKPOINT = True
    base.ADAPTIVE_EVIDENCE_ENABLED = False
    original = (base.TABLE_REQUIRED_FACTS_ENABLED, base.TABLE_QUERY_ROWS_ENABLED, base.AGENT_PARALLEL_TOOLS)
    candidate = candidate_config(base)
    for arm in ("A1", "A2"):
        config = isolated_pipeline_config(candidate, arm, tmp_path / arm)
        assert config.TABLE_REQUIRED_FACTS_ENABLED and config.TABLE_QUERY_ROWS_ENABLED
        assert config.TABLE_EVIDENCE_REPAIR_ENABLED and config.AGENT_TOOL_PAYLOAD_COMPACT
        assert not config.AGENT_PARALLEL_TOOLS and not config.AGENT_RELIABILITY_ENABLED
        assert not config.QUERY_CACHE_ENABLED and not config.SEMANTIC_CACHE_ENABLED
    assert original == (base.TABLE_REQUIRED_FACTS_ENABLED, base.TABLE_QUERY_ROWS_ENABLED, base.AGENT_PARALLEL_TOOLS)


@pytest.mark.parametrize("key,value", [
    ("scope", "development"), ("require_request_scope", False),
    ("max_cost_cny", 81), ("max_provider_attempts", 1101),
    ("authorized_total_cny", 30), ("planned_runs", {"agent": 80}),
])
def test_holdout_cannot_reuse_development_or_exceed_new_authorization(
    tmp_path: Path, key: str, value: object,
) -> None:
    with pytest.raises(ValueError, match="joint_holdout_scope"):
        validate_optimization_budget({**_budget(tmp_path), key: value}, "offline_mock")


def test_joint_meter_refuses_old_development_budget_before_creating_ledger(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="new_joint_authorization"):
        HoldoutProviderMeter(mock_budget(tmp_path), tmp_path / "usage", execution="offline_mock")
    assert not (tmp_path / "usage").exists()


def test_joint_meter_scopes_response_artifacts_and_shared_retry_ledger(tmp_path: Path) -> None:
    budget = _budget(tmp_path)
    meter = HoldoutProviderMeter(budget, tmp_path / "provider_usage", execution="offline_mock")
    token = set_trace(RequestTrace("synthetic-retrieval", extra={
        "task_id": "SYNTH", "arm": "J2", "turn": 1, "phase": "turn",
    }))
    try:
        with meter.capture_http(), httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"usage": {"total_tokens": 4}, "result": "合成"}),
        )) as client:
            with pytest.raises(ProviderBudgetExceeded, match="unscoped_retrieval_role"):
                client.post("https://dashscope.aliyuncs.com/test", json={"model": "qwen3.5-plus", "max_tokens": 8})
            assert meter.shared.snapshot()["attempts"] == 0
            with meter.role("synthetic-retrieval", "embedding"):
                for attempt in range(2):
                    client.post("https://dashscope.aliyuncs.com/test", json={
                        "model": "text-embedding-v2", "input": {"texts": ["合成"]},
                    })
    finally:
        reset_trace(token)
    assert meter.shared.snapshot()["attempts"] == 2
    restored = HoldoutProviderMeter(budget, tmp_path / "provider_usage", execution="offline_mock")
    assert restored.shared.snapshot()["attempts"] == 2
    for path in (tmp_path / "provider_usage").glob("*.json"):
        value = json.loads(path.read_text())
        assert value["request_scope"] == {"task_id": "SYNTH", "arm": "J2", "turn": 1, "phase": "turn"}
        assert (tmp_path / "provider_requests" / path.name).exists()
        assert (tmp_path / "provider_responses" / path.name).exists()
        assert value["usage"] == {"total_tokens": 4}


def test_background_threads_finish_before_cleanup_or_meter_exit() -> None:
    child_ready, release = Event(), Event()
    finished = []

    def late_work() -> None:
        child_ready.set()
        release.wait(2)
        finished.append("child")

    with drain_child_threads():
        worker = Thread(target=late_work)
        worker.start()
        assert child_ready.wait(2)
        release.set()
    assert finished == ["child"] and not worker.is_alive()


def test_failure_stops_all_later_tasks_and_preserves_plan_denominator(tmp_path: Path) -> None:
    meter = HoldoutProviderMeter(_budget(tmp_path), tmp_path / "usage", execution="offline_mock")
    attempted = []
    schedule = [
        {"sequence": index + 1, "task_id": f"SYNTH{index}", "arm": "J2",
         "query": "合成", "case_id": f"case{index}"} for index in range(4)
    ]

    def execute(item: dict, state: Path) -> dict:
        attempted.append(item["task_id"])
        return {"status": "failed", "error_type": "synthetic_integration_failure"}

    result = collect_family(
        "retrieval", schedule, tmp_path / "collection", meter, execute,
        {"retrieval": {"cny": "0.10", "attempts": 10}},
    )
    assert result["planned"] == 4 and result["failed"] == 1 and result["budget_not_started"] == 3
    assert attempted == ["SYNTH0"] and result["business_success_rate"] is None
    records = json.loads((tmp_path / "collection/records.json").read_text())["items"]
    assert len(records) == 4
    assert (tmp_path / "collection/case-001/capture.json").exists()
    assert not (tmp_path / "collection/case-002").exists()


def test_joint_freeze_hashes_sealed_references_without_parsing_and_blocks_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import eval.optimization.optimization_holdout as module

    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "implementation_hashes", lambda: {"synthetic.py": "a" * 64})
    monkeypatch.setattr(module, "dependency_versions", lambda: {"python": "synthetic"})
    config = RAGConfig(
        MEMORY_BACKEND="sqlite", AGENT_LANGGRAPH_CHECKPOINT_BACKEND="sqlite",
        AGENT_LANGGRAPH_CHECKPOINT=True, ADAPTIVE_EVIDENCE_ENABLED=False,
        FINANCIAL_SOURCE_MANIFEST_PATH=str(tmp_path / "financial.json"),
    )
    public, sealed = tmp_path / "public.json", tmp_path / "sealed-private.json"
    dump_json(public, {"items": _tasks()})
    sealed.write_bytes(b"sealed-not-json-must-not-be-parsed")
    sidecar, prices_dir = tmp_path / "sidecar", tmp_path / "prices"
    sidecar.mkdir()
    prices_dir.mkdir()
    cache = tmp_path / "cache.pkl"
    cache.write_bytes(b"trusted-offline-fixture")
    mapping = {
        "cache_path": str(cache), "cache_sha256": file_sha256(cache),
        "files_sha256": {}, "sources": [],
    }
    dump_json(sidecar / "manifest.json", mapping)
    monkeypatch.setattr(module, "verify_corpus_sidecar", lambda directory: mapping)
    snapshot, acceptance = tmp_path / "sql.json", tmp_path / "accepted.json"
    dump_json(snapshot, {"synthetic": True})
    dump_json(Path(config.FINANCIAL_SOURCE_MANIFEST_PATH), {"synthetic": True})
    dump_json(acceptance, {"cases": 8, "errors": [], "real_provider_attempts": 0})
    prices = {
        "checked_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "source": "https://help.aliyun.com/zh/model-studio/model-pricing",
        "models": {
            name: {"conservative_per_million": rates}
            for name, rates in _budget(tmp_path)["prices_per_million"].items()
        },
    }
    dump_json(prices_dir / "prices.json", prices)
    (prices_dir / "official_pricing.html").write_bytes(b"offline-only-html")
    monkeypatch.setattr(module, "parse_official_prices", lambda html: prices)
    output = tmp_path / "freeze"
    prepared = prepare_holdout(
        output, config, public, sidecar, snapshot, prices_dir, [sealed], acceptance,
        "明确授权本批80元1100次，离线替身测试不执行", datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat(),
    )
    assert not prepared["reference_contents_read"] and prepared["provider_attempts"] == 0
    binding, approval = verify_holdout(output, config)
    assert binding["sealed_reference_sha256"][str(sealed.resolve())] == file_sha256(sealed)
    assert approval["max_cost_cny"] == 80 and approval["require_request_scope"]
    sealed.write_bytes(b"changed-sealed-not-json")
    with pytest.raises(ValueError, match="holdout_input_changed"):
        verify_holdout(output, config)
    assert not (output / "collection").exists()
