"""统一Agent协议回归：不改旧输入、不泄露金标、不绕过P0执行边界。"""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from eval.agent.agent_protocol import (
    PILOT_GROUPS, agent_public_tasks, build_agent_protocol, prepare_agent_qualification,
    finalize_agent_qualification,
)
from eval.benchmark_assets import file_sha256
from eval.pipeline.pipeline_benchmark import PreflightError, preflight, public_tasks, run_current
from eval.pipeline.pipeline_holdout import verify_qualification


def _dataset() -> dict[str, Any]:
    items = []
    for category, count in (
        ("single_table", 15), ("cross_period_or_table", 15), ("sql", 5),
        ("mixed_tools", 5), ("multi_turn", 5), ("insufficient_evidence", 15),
    ):
        for _ in range(count):
            task_id = f"HOLD{len(items) + 1:02d}"
            mode = "agent" if category in {"sql", "mixed_tools", "multi_turn"} else "rag"
            items.append({
                "task_id": task_id, "split": "holdout", "category": category,
                "turns": [task_id] + (["沿用上一轮"] if category == "multi_turn" else []),
                "endpoint": "/chat", "mode": mode,
                "answerable": category != "insufficient_evidence",
                "facts": [{"value": "PRIVATE_GOLD"}], "source_scope": {"file": "PRIVATE_SOURCE"},
            })
    return {"items": items}


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _qualification(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, Any]]:
    dataset, snapshot = tmp_path / "dataset.json", tmp_path / "snapshot.json"
    _write(dataset, _dataset())
    _write(snapshot, {"immutable": "snapshot"})
    source = tmp_path / "src" / "component.py"
    source.parent.mkdir()
    source.write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "eval").mkdir()
    (tmp_path / "tests").mkdir()
    baseline = tmp_path / "baseline.json"
    _write(baseline, {
        "version": "exposed_task_comparison_qualification_v1",
        "dataset_sha256": file_sha256(dataset), "snapshot_sha256": file_sha256(snapshot),
        "bound_files_sha256": {"dataset.json": file_sha256(dataset)},
        "source_material_sha256": {}, "dependency_sha256": {},
        "unresolved_task_ids": [], "data_gap_task_ids": [], "fixed_denominator": 60,
    })
    config = SimpleNamespace(AGENT_PLANNER_BACKEND="langgraph", AGENT_LANGGRAPH_MULTI_AGENT=True)
    record = prepare_agent_qualification(baseline, tmp_path, dataset, snapshot, config)
    path = tmp_path / "new_qualification.json"
    _write(path, record)
    return path, dataset, snapshot, record


def test_agent_projection_preserves_old_inputs_and_excludes_gold() -> None:
    dataset = _dataset()
    before = deepcopy(dataset)
    legacy = public_tasks(dataset)
    projected = agent_public_tasks(dataset)
    assert dataset == before
    assert sum(task["mode"] == "rag" for task in legacy) == 45
    assert sum(task["mode"] == "agent" for task in projected) == 60
    assert [task["turns"] for task in projected] == [task["turns"] for task in legacy]
    assert "PRIVATE" not in str(projected)


def test_fixed_pilot_has_distinct_tasks_and_keeps_multiturn() -> None:
    protocol = build_agent_protocol(_dataset())
    assert protocol["task_count"] == 60 and protocol["http_turn_count"] == 65
    assert len(set(protocol["pilot_task_ids"])) == 12
    assert protocol["pilot_http_turn_count"] == 17
    assert set(protocol["pilot_groups"]["multi_turn"]) == {f"HOLD{number}" for number in range(41, 46)}
    assert protocol["budget"]["paid_model_calls_in_P0"] == 0
    assert PILOT_GROUPS["precision_or_source_boundary"] == ["HOLD29", "HOLD36"]


def test_b0_http_requests_keep_session_per_task_and_isolate_from_legacy() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"content": "offline answer"}, headers={"X-Cache-Status": "miss"})

    task = agent_public_tasks(_dataset(), ["HOLD41"])[0]
    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://offline") as client:
        result = run_current(task, client, "fixed", arm="B0")
        run_current(task, client, "fixed")
    assert result["arm"] == "B0" and result["business_success"] is None
    assert calls[0]["user_id"] == calls[1]["user_id"] == "bench-fixed-B0-HOLD41"
    assert calls[2]["user_id"] != calls[0]["user_id"]
    assert all(call["mode"] == "agent" for call in calls)


def test_b0_rejects_direct_rag_input() -> None:
    with pytest.raises(PreflightError, match="invalid_http"):
        run_current(public_tasks(_dataset())[0], None, "offline", arm="B0")


def test_qualification_checks_projected_inputs_and_business_drift(tmp_path: Path) -> None:
    path, dataset, snapshot, record = _qualification(tmp_path)
    tasks = agent_public_tasks(_dataset())
    qualified = verify_qualification(path, tmp_path, dataset, snapshot, "B0", tasks)
    assert qualified["verified"] is True
    assert qualified["execution_gate"] == "P0_preparation_only_P1_budget_and_runtime_freeze_pending"
    with pytest.raises(ValueError, match="public_task_input_changed"):
        verify_qualification(path, tmp_path, dataset, snapshot, "B0", public_tasks(_dataset()))
    (tmp_path / "src" / "component.py").write_text("VALUE = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bound_file_changed"):
        verify_qualification(path, tmp_path, dataset, snapshot, "B0", tasks)


def test_qualification_does_not_allow_pilot_to_replace_60_task_denominator(tmp_path: Path) -> None:
    path, dataset, snapshot, record = _qualification(tmp_path)
    with pytest.raises(ValueError, match="full_arm_task_set"):
        verify_qualification(
            path, tmp_path, dataset, snapshot, "B0",
            agent_public_tasks(_dataset(), record["protocol"]["pilot_task_ids"]),
        )


def test_qualification_rejects_snapshot_and_protocol_changes(tmp_path: Path) -> None:
    path, dataset, snapshot, record = _qualification(tmp_path)
    record["protocol"]["budget"]["authorization"] = "bypass"
    _write(path, record)
    with pytest.raises(ValueError, match="protocol_or_matrix_changed"):
        verify_qualification(path, tmp_path, dataset, snapshot, "B0", agent_public_tasks(_dataset()))
    with pytest.raises(ValueError, match="dataset_or_snapshot_changed"):
        _write(snapshot, {"changed": True})
        prepare_agent_qualification(
            tmp_path / "baseline.json", tmp_path, dataset, snapshot, SimpleNamespace(),
        )


def test_b0_preflight_blocks_p0_draft_even_with_healthy_runtime() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(
                200, json={"status": "ok", "collection": "research_reports_v3_full"},
                headers={"X-Benchmark-Runtime": "offline"},
            )
        return httpx.Response(200, json={"exact": None, "semantic": None})

    runtime = {
        "runtime_id": "offline", "selected_config": {}, "agent_config": {},
        "process_overrides": {"QUERY_CACHE_ENABLED": "false", "SEMANTIC_CACHE_ENABLED": "false"},
    }
    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://offline") as client:
        result = preflight(
            client, {"collection": "research_reports_v3_full", "reported_points": 57178}, "B0", runtime,
            tasks=agent_public_tasks(_dataset()), sql_qualification={"verified": True},
            holdout_qualification={
                "verified": True, "selected_config": {}, "agent_config": {},
                "execution_gate": "P0_preparation_only_P1_budget_and_runtime_freeze_pending",
            },
        )
    assert result["runtime_ready"] is False
    assert result["blockers"] == ["P0_preparation_only_P1_budget_and_runtime_freeze_pending"]


def test_P1_requires_bounded_budget_and_preserves_gold_binding(tmp_path: Path) -> None:
    from eval.benchmark_budget import MODELS

    path, dataset, snapshot, draft = _qualification(tmp_path)
    limits = {
        "authorization": "P1_B0_only", "paid_model_calls_in_P0": 0,
        "max_cost_cny": 10, "max_provider_requests": 500,
        "price_source": "fixture", "checked_at": "2026-12-04",
        "prices_per_million": {model: {"input": 1, "output": 1} for model in MODELS},
    }
    ready = finalize_agent_qualification(draft, limits)
    assert ready["dataset_sha256"] == draft["dataset_sha256"]
    assert ready["business_and_prompt_sha256"] == draft["business_and_prompt_sha256"]
    assert draft["execution_gate"] is not None
    _write(path, ready)
    result = verify_qualification(path, tmp_path, dataset, snapshot, "B0", agent_public_tasks(_dataset()))
    assert result["verified"] is True and result["execution_gate"] is None
    assert result["budget"] == limits
    limits["max_cost_cny"] = None
    with pytest.raises(ValueError, match="invalid_P1_budget"):
        finalize_agent_qualification(draft, limits)
