"""六题新授权、共享预算及冻结边界的纯离线回归。"""

from copy import deepcopy
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.benchmark_budget import MODELS, ProviderBudgetExceeded, ProviderMeter, validate_foundation_budget
from eval.evidence.evidence_execute import verify_execution_scope
from eval.evidence.evidence_comparison import build_preparation, ARMS, verify_preflight_runtimes
from eval.benchmark_runtime import AGENT_CONFIG_FIELDS, EVIDENCE_CONFIG_FIELDS
from eval.pipeline.pipeline_benchmark import CONFIG_FIELDS
from tests.evidence.test_evidence_comparison import _fixture


@pytest.mark.parametrize("fault", ["none", "business", "prompt", "schedule", "cache", "reliability"])
def test_execution_keeps_approved_business_and_fixed_scope(tmp_path: Path, fault: str) -> None:
    historical, prices, config = _fixture(tmp_path)
    prepared = build_preparation(tmp_path, historical, prices, config)
    prepared["implementation_sha256"] = {"src/business.py": "a", "src/prompts/rag.py": "b", "eval/old.py": "c"}
    current = {**prepared["implementation_sha256"], "eval/execute.py": "new", "tests/check.py": "new"}
    if fault == "business":
        current["src/business.py"] = "different"
    elif fault == "prompt":
        current["src/prompts/rag.py"] = "different"
    elif fault == "schedule":
        prepared["schedule"].reverse()
    elif fault == "cache":
        for arm in ARMS:
            prepared["arms"][arm]["QUERY_CACHE_ENABLED"] = True
    elif fault == "reliability":
        for arm in ARMS:
            prepared["arms"][arm]["AGENT_RELIABILITY_ENABLED"] = True
    if fault == "none":
        verify_execution_scope(prepared, current)
    else:
        with pytest.raises(ValueError):
            verify_execution_scope(prepared, current)


def _budget(directory: Path) -> dict:
    today = date.today().isoformat()
    return {
        "authorization": "E0_E1_evidence_20261208", "approved": True,
        "approval_text": "批准", "approval_date": today,
        "proposal_sha256": "a" * 64, "execution_binding_sha256": "b" * 64,
        "max_cost_cny": 5, "max_provider_requests": 200,
        "prices_per_million": {model: {"input": 1, "output": 1} for model in MODELS},
        "shared_ledger": str(directory / "shared.sqlite3"),
        "capture_provider_body": True, "provider_host": "dashscope.aliyuncs.com",
        "region": "cn-beijing", "price_source": "offline_fixture", "checked_at": today,
    }


@pytest.mark.parametrize("field,value", [("max_cost_cny", 5.01), ("max_provider_requests", 201), ("approved", False)])
def test_new_scope_rejects_unapproved_or_larger_budget(tmp_path: Path, field: str, value: object) -> None:
    budget = _budget(tmp_path)
    budget[field] = value
    with pytest.raises(ValueError):
        validate_foundation_budget(budget)


@pytest.mark.parametrize("field", ["approval_date", "checked_at"])
def test_new_scope_rejects_stale_price_or_approval_date(tmp_path: Path, field: str) -> None:
    budget = _budget(tmp_path)
    budget[field] = "2000-01-01"
    with pytest.raises(ValueError):
        validate_foundation_budget(budget)


def test_new_scope_shares_atomic_cost_across_both_arms(tmp_path: Path) -> None:
    budget = _budget(tmp_path)
    budget["max_provider_requests"] = 2
    first = ProviderMeter(budget, tmp_path / "first/provider_usage")
    second = ProviderMeter(budget, tmp_path / "second/provider_usage")
    payload = {"model": "qwen-flash", "max_tokens": 5, "messages": []}
    first.reserve(payload)
    second.reserve(payload)
    with pytest.raises(ProviderBudgetExceeded):
        first.reserve(payload)
    assert first.shared.snapshot()["attempts"] == second.shared.snapshot()["attempts"] == 2


def test_paid_runtime_requires_budgeted_marker_and_matching_config(tmp_path: Path) -> None:
    historical, prices, config = _fixture(tmp_path)
    prepared = build_preparation(tmp_path, historical, prices, config)
    runtimes = {}
    for arm in ARMS:
        fields = prepared["arms"][arm]
        runtimes[arm] = {
            "startup_verified": True, "provider_access": "budgeted",
            "sql_runtime": {"verified": True, "snapshot_sha256": prepared["snapshot_sha256"]},
            "selected_config": {key: fields[key] for key in CONFIG_FIELDS},
            "agent_config": {key: fields[key] for key in AGENT_CONFIG_FIELDS},
            "evidence_config": {key: fields[key] for key in EVIDENCE_CONFIG_FIELDS},
            "business_source_sha256": {"src/runtime.py": "a"}, "prompt_sha256": {},
        }
    verify_preflight_runtimes(runtimes, prepared, provider_access="budgeted")
    broken = deepcopy(runtimes)
    broken[ARMS[0]]["provider_access"] = "not_metered"
    with pytest.raises(ValueError):
        verify_preflight_runtimes(broken, prepared, provider_access="budgeted")


def test_execute_command_is_network_free_without_run(monkeypatch: pytest.MonkeyPatch) -> None:
    from eval.evidence import evidence_execute

    def reject(*args: object, **kwargs: object) -> None:
        raise AssertionError("preview_must_not_authorize")

    monkeypatch.setattr(evidence_execute, "authorize_execution", reject)
    assert evidence_execute.cmd_evidence_comparison_execute(SimpleNamespace(run=False)) == 0


def test_technical_summary_reports_missing_usage_separately(tmp_path: Path) -> None:
    from eval.evidence.evidence_review import technical_summary
    from eval.pipeline.pipeline_benchmark import write_json

    budget = _budget(tmp_path)
    write_json(tmp_path / "budget.json", budget)
    for arm in ARMS:
        write_json(tmp_path / arm / "capture/provider_usage/reported.json", {
            "model": "qwen-flash", "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            "http_status": 200,
        })
        write_json(tmp_path / arm / "capture/provider_usage/missing.json", {
            "model": "text-embedding-v2", "usage": None, "http_status": 503,
        })
        write_json(tmp_path / "turns" / (arm + ".json"), {
            "arm": arm, "elapsed_seconds": 10, "response": {"references": [{}, {}]},
        })
    summary = technical_summary(tmp_path)
    for row in summary["per_arm"].values():
        assert row["supplier_attempts"] == 2 and row["usage_missing_calls"] == 1
        assert row["reported_input_tokens"] == 100 and row["reported_output_tokens"] == 20
        assert row["reported_usage_list_price_estimate_cny"] == pytest.approx(0.00012)
        assert row["references_returned"] == 2


def test_anonymous_review_uses_actual_context_and_keeps_gold_out_of_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from eval.evidence import evidence_review
    from eval.benchmark_assets import file_sha256
    from eval.evidence.evidence_comparison import TASK_IDS
    from eval.pipeline.pipeline_benchmark import read_json, write_json

    monkeypatch.setattr(evidence_review, "ROOT", tmp_path)
    dataset = tmp_path / "训练结果数据/评测计划_20261126/留出60题_人工审核金标_v1_20261128.json"
    write_json(dataset, {"items": [
        {"task_id": task_id, "turns": ["公开问题"], "answerable": True,
         "facts": [{"fact_id": "F1", "value": "GOLD_ONLY"}]}
        for task_id in TASK_IDS
    ]})
    prepared_dir, run = tmp_path / "prepared", tmp_path / "run"
    write_json(prepared_dir / "运行资格与比较协议.json", {
        "bound_files_sha256": {str(dataset.relative_to(tmp_path)): file_sha256(dataset)},
    })
    write_json(run / "protocol.json", {"run_id": "fixture"})
    for number, task_id in enumerate(TASK_IDS):
        for arm in ARMS:
            trace = task_id + arm
            write_json(run / "turns" / (trace + ".json"), {
                "sequence": number, "task_id": task_id, "arm": arm, "trace_id": trace,
                "http_status": 200, "error_type": None,
                "response": {"content": "实际回答", "references": [{"text": "REFERENCE_ONLY"}]},
            })
            capture = run / arm / "capture"
            write_json(capture / (trace + "_input.json"), {
                "stage": "rag_generation", "trace_id": trace, "recorded_at": "fixture",
                "kwargs": {"contexts": ["ACTUAL_INPUT"]},
            })
            write_json(capture / "provider_requests" / (trace + ".json"), {
                "trace_id": trace, "request_json": {"model": "qwen-flash", "messages": [{"content": "ACTUAL_HTTP"}]},
            })
    write_json(run / ARMS[0] / "capture/provider_requests/no_trace.json", {
        "trace_id": None, "request_json": {"model": "qwen-flash", "messages": [{"content": "UNBOUND_ORIGINAL"}]},
    })
    output = tmp_path / "review"
    summary = evidence_review.prepare_review(run, prepared_dir, output)
    assert summary["generation_materials"] == 12
    data = read_json(output / "人工复核模板.json")
    assert data["supplier_calls_without_trace"] == 1
    assert "UNBOUND_ORIGINAL" not in str(data["tasks"])
    assert read_json(output / "未关联供应商请求_原件集合.json")["calls"][0]["trace_id"] is None
    for task in data["tasks"]:
        assert task["reference"]["facts"][0]["value"] == "GOLD_ONLY"
        for answer in task["answers"]:
            assert answer["materials"] == [{"material_id": 1, "text": "ACTUAL_INPUT", "relevance": None}]
            assert answer["provider_messages"][0]["messages"][0]["content"] == "ACTUAL_HTTP"
            assert "arm" not in answer and answer["completion"] is None
    with pytest.raises(ValueError, match="exists"):
        evidence_review.prepare_review(run, prepared_dir, output)
