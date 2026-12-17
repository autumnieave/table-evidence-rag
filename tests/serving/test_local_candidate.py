"""单Agent本机验收的公开选题、独立批准、材料冻结与状态隔离测试。"""

from datetime import datetime
import json
from pathlib import Path
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pytest

from eval.delivery import local_candidate
from eval.benchmark_budget import MODELS, ProviderMeter, ProviderBudgetExceeded, validate_foundation_budget


@pytest.fixture
def candidate_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(local_candidate, "ROOT", tmp_path)
    for name in (
        "eval/templates/local_delivery_live_browser.cjs",
        "qa-frontend/src/App.jsx",
        "qa-frontend/src/referenceGroups.js",
        ".env",
        "qa-frontend/.env",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("OFFLINE_FIXTURE\n", encoding="utf-8")
    binding = tmp_path / "binding"
    binding.mkdir()
    tasks = [
        {"task_id": f"T{index}", "category": category, "mode": "agent",
         "turns": [f"公开问题{index}"] + (["继续查下一年并计算差额"] if category == "multi_turn" else []),
         "historical_answer_not_for_model": "PRIVATE_SAVED_ANSWER"}
        for index, category in enumerate(local_candidate.CATEGORIES, 1)
    ]
    tasks.append({**tasks[0], "task_id": "LATER", "turns": ["同类后题，不按得分选取"]})
    snapshot = tmp_path / "snapshot.json"
    snapshot.write_text("{}", encoding="utf-8")
    (binding / "protocol.json").write_text(json.dumps({
        "scope": "joint_holdout_j0_j2_a1_a2_20261216", "tasks": tasks,
    }, ensure_ascii=False), encoding="utf-8")
    (binding / "binding.json").write_text(json.dumps({
        "locations": {"sql_snapshot": str(snapshot)},
    }), encoding="utf-8")
    return binding, tmp_path / "prepared", tasks


def test_preparation_uses_first_public_tasks_without_answers_or_network(
    candidate_inputs, monkeypatch,
) -> None:
    import requests

    binding, output, tasks = candidate_inputs
    network = Mock(side_effect=AssertionError("network forbidden"))
    monkeypatch.setattr(requests, "get", network)
    summary = local_candidate.prepare_candidate(binding, output)
    assert summary["status"] == "prepared_pending_new_budget_approval"
    assert summary["model_calls"] == 0
    frozen = local_candidate.load_candidate(output)
    schedule = frozen["schedule"]
    assert [item["task_id"] for item in schedule] == ["T1", "T2", "T3", "T4", "T4", "T5"]
    assert [item["turn"] for item in schedule] == [1, 1, 1, 1, 2, 1]
    assert "PRIVATE_SAVED_ANSWER" not in json.dumps(frozen)
    assert schedule[3]["session_group"] == schedule[4]["session_group"]
    network.assert_not_called()
    assert not (output / "shared_budget.sqlite3").exists()
    assert not (output / "state").exists()


def test_source_recheck_freezes_only_three_named_public_tasks_without_network(
    candidate_inputs, monkeypatch,
) -> None:
    import requests

    binding, output, tasks = candidate_inputs
    tasks[0].update(task_id="NEW01", category="single_table")
    tasks[1].update(task_id="NEW09", category="cross_period_or_table")
    tasks[4].update(task_id="NEW35", category="insufficient_evidence")
    (binding / "protocol.json").write_text(json.dumps({
        "scope": "joint_holdout_j0_j2_a1_a2_20261216", "tasks": tasks,
    }, ensure_ascii=False), encoding="utf-8")
    network = Mock(side_effect=AssertionError("network forbidden"))
    monkeypatch.setattr(requests, "get", network)

    result = local_candidate.prepare_candidate(
        binding, output, task_ids=local_candidate.SOURCE_RECHECK_TASKS,
    )

    frozen = local_candidate.load_candidate(output)
    proposal = json.loads((output / "真实SSE演示预算草案.json").read_text(encoding="utf-8"))
    assert result == {
        "status": "prepared_pending_new_budget_approval", "tasks": 3, "turns": 3,
        "model_calls": 0, **local_candidate.SOURCE_RECHECK_LIMITS,
    }
    assert [item["task_id"] for item in frozen["schedule"]] == ["NEW01", "NEW09", "NEW35"]
    assert proposal["task_ids"] == ["NEW01", "NEW09", "NEW35"]
    assert proposal["api_turns"] == 3 and proposal["tasks"] == 3
    assert proposal["authorization"] == local_candidate.SOURCE_RECHECK_AUTHORIZATION
    assert proposal["approved"] is False and proposal["old_budgets_reused"] is False
    assert "PRIVATE_SAVED_ANSWER" not in json.dumps(frozen)
    assert not (output / "shared_budget.sqlite3").exists()
    network.assert_not_called()


def test_source_recheck_rejects_expanded_or_reordered_task_selection(candidate_inputs) -> None:
    binding, output, _ = candidate_inputs
    for task_ids in [
        ("NEW01", "NEW09", "NEW35", "NEW38"),
        ("NEW09", "NEW01", "NEW35"),
    ]:
        with pytest.raises(ValueError, match="task_scope_changed"):
            local_candidate.prepare_candidate(binding, output, task_ids=task_ids)


@pytest.mark.parametrize(
    "target", ["proposal", "public_input", "implementation", "delivery_implementation"],
)
def test_frozen_preparation_rejects_tampered_inputs(candidate_inputs, target) -> None:
    binding, output, tasks = candidate_inputs
    local_candidate.prepare_candidate(binding, output)
    if target == "proposal":
        path = output / "真实SSE演示预算草案.json"
        path.write_text("{}", encoding="utf-8")
    elif target == "public_input":
        path = binding / "protocol.json"
        path.write_text("{}", encoding="utf-8")
    elif target == "delivery_implementation":
        path = Path(local_candidate.ROOT) / "eval/templates/local_delivery_live_browser.cjs"
        path.write_text("CHANGED = true;\n", encoding="utf-8")
    else:
        source = binding.parent / "src"
        source.mkdir()
        (source / "changed.py").write_text("CHANGED = True\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        local_candidate.load_candidate(output)


def test_execute_requires_new_approval_before_any_network_or_output(
    tmp_path, monkeypatch,
) -> None:
    import requests

    network = Mock(side_effect=AssertionError("network forbidden"))
    monkeypatch.setattr(requests, "get", network)
    with pytest.raises(ValueError, match="new_budget_approval"):
        local_candidate.authorize_candidate(tmp_path / "missing", tmp_path / "execute", "")
    network.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("source_recheck", [False, True])
def test_authorization_preserves_scope_and_limits_in_execution_budget(
    candidate_inputs, monkeypatch, source_recheck,
) -> None:
    import requests

    binding, prepared, tasks = candidate_inputs
    task_ids = None
    if source_recheck:
        for index, task_id in ((0, "NEW01"), (1, "NEW09"), (4, "NEW35")):
            tasks[index]["task_id"] = task_id
        (binding / "protocol.json").write_text(json.dumps({
            "scope": "joint_holdout_j0_j2_a1_a2_20261216", "tasks": tasks,
        }, ensure_ascii=False), encoding="utf-8")
        task_ids = local_candidate.SOURCE_RECHECK_TASKS
    local_candidate.prepare_candidate(binding, prepared, task_ids=task_ids)
    frozen = local_candidate.load_candidate(prepared)
    network = Mock(return_value=Mock(content=b"offline pricing fixture"))
    monkeypatch.setattr(requests, "get", network)
    monkeypatch.setattr(local_candidate, "parse_official_prices", lambda _: {
        "source": "offline_fixture",
        "models": {
            model: {"conservative_per_million": {"input": 1, "output": 2}}
            for model in MODELS
        },
    })
    monkeypatch.setattr(
        local_candidate, "candidate_launch",
        lambda _: Mock(overrides=frozen["configuration"]),
    )

    output = prepared.parent / "execution"
    approval = local_candidate.authorize_candidate(prepared, output, "批准")
    budget = json.loads((output / "budget.json").read_text(encoding="utf-8"))
    proposal = json.loads((prepared / "真实SSE演示预算草案.json").read_text(encoding="utf-8"))
    assert approval["authorization"] == budget["authorization"] == proposal["authorization"]
    for name in ("max_cost_cny", "max_provider_requests"):
        assert budget[name] == proposal[name]
    validate_foundation_budget(budget)
    network.assert_called_once_with(local_candidate.PRICE_URL, timeout=30)
    assert not (output / "shared_budget.sqlite3").exists()


@pytest.mark.parametrize("mutation", ["missing_category", "duplicate_task", "extra_turn"])
def test_schedule_rejects_ambiguous_or_expanded_scope(candidate_inputs, mutation) -> None:
    binding, output, tasks = candidate_inputs
    tasks = tasks[:5]
    if mutation == "missing_category":
        tasks.pop()
    elif mutation == "duplicate_task":
        tasks[1]["task_id"] = tasks[0]["task_id"]
    else:
        tasks[0]["turns"].append("未经批准的额外问题")
    with pytest.raises(ValueError):
        local_candidate.candidate_schedule(tasks)


def test_candidate_execution_state_is_separate_from_daily_state(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(local_candidate, "ROOT", tmp_path)
    launch = local_candidate.candidate_launch(tmp_path / "execute")
    daily = local_candidate.build_local_launch(tmp_path, "a1_j2")
    assert launch.profile == daily.profile
    assert launch.overrides["AGENT_LANGGRAPH_MULTI_AGENT"] is False
    for name in ("MEMORY_DB_PATH", "AGENT_LANGGRAPH_CHECKPOINT_PATH",
                 "QUERY_CACHE_DB", "OBSERVABILITY_LOG_DIR"):
        assert launch.environment[name] != daily.environment[name]
        assert Path(launch.environment[name]).is_relative_to(tmp_path / "execute")
    assert not (tmp_path / "execute").exists()


def candidate_budget(tmp_path: Path) -> dict:
    """返回离线预算参数，不构造真实调用资格或访问供应商。"""
    today = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    return {
        "authorization": local_candidate.AUTHORIZATION, "approved": True,
        "approval_text": "批准", "approval_date": today, "checked_at": today,
        **local_candidate.LIMITS, "region": "cn-beijing",
        "provider_host": "dashscope.aliyuncs.com", "price_source": "offline_fixture",
        "prices_per_million": {model: {"input": 1, "output": 2} for model in MODELS},
        "shared_ledger": str(tmp_path / "budget.sqlite"), "capture_provider_body": True,
        "proposal_sha256": "1" * 64, "execution_binding_sha256": "2" * 64,
    }


@pytest.mark.parametrize("name,value", [("max_cost_cny", 8.01), ("max_provider_requests", 61)])
def test_new_scope_cannot_exceed_proposed_limits(tmp_path, name, value) -> None:
    budget = candidate_budget(tmp_path)
    budget[name] = value
    with pytest.raises(ValueError, match="invalid_foundation_budget"):
        validate_foundation_budget(budget)


@pytest.mark.parametrize(
    "field,value", [("max_cost_cny", 2.01), ("max_provider_requests", 31)],
)
def test_source_recheck_budget_has_independent_lower_cap(tmp_path, field, value) -> None:
    budget = candidate_budget(tmp_path)
    budget.update(
        authorization=local_candidate.SOURCE_RECHECK_AUTHORIZATION,
        max_cost_cny=2, max_provider_requests=30,
    )
    budget[field] = value
    with pytest.raises(ValueError, match="invalid_foundation_budget"):
        validate_foundation_budget(budget)


def test_new_scope_shared_ledger_does_not_reset_after_restart(tmp_path) -> None:
    budget = candidate_budget(tmp_path)
    budget["max_provider_requests"] = 1
    first = ProviderMeter(budget, tmp_path / "first")
    first.reserve({"model": "qwen-flash", "max_tokens": 10})
    second = ProviderMeter(budget, tmp_path / "second")
    with pytest.raises(ProviderBudgetExceeded, match="exhausted"):
        second.reserve({"model": "qwen-flash", "max_tokens": 10})
    assert second.shared.snapshot()["attempts"] == 1


@pytest.mark.parametrize("endpoint", ["/health", "/chat/stream"])
def test_candidate_identity_supports_http_and_sse_under_chinese_root(
    tmp_path, monkeypatch, endpoint: str,
) -> None:
    from typing import Any

    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from fastapi.testclient import TestClient

    monkeypatch.setattr(local_candidate, "ROOT", tmp_path / "本机六轮真实验收")
    app = FastAPI()

    @app.get("/health")
    async def health() -> dict[str, bool]:
        return {"ok": True}

    @app.post("/chat/stream")
    async def stream() -> Any:
        return StreamingResponse(
            iter(['data: {"type":"done"}\n\n']), media_type="text/event-stream",
        )

    runtime_id = local_candidate.install_candidate_identity(app)
    with TestClient(app) as client:
        response = client.get(endpoint) if endpoint == "/health" else client.post(endpoint)
    assert response.status_code == 200
    assert response.headers["X-Benchmark-Runtime"] == runtime_id
    assert runtime_id.isascii()
    assert "验收" not in runtime_id
    if endpoint == "/chat/stream":
        assert response.headers["content-type"].startswith("text/event-stream")
        assert 'data: {"type":"done"}' in response.text
