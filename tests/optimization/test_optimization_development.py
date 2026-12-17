"""完整开发预算与独立授权回归；使用合成文件和本地替身，不调用外部服务。"""

from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime
from html import escape
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pytest

from config.rag_config import RAGConfig
from eval.benchmark_assets import dump_json, file_sha256
from eval.optimization.optimization_binding import parse_official_prices, prepare_execution_binding, verify_execution_binding
from eval.optimization.optimization_development import (
    estimate_development_budget, prepare_development_binding, run_approved_development,
    validate_development_approval, verify_development_binding,
)
from eval.optimization.optimization_prepare import PLANNER_CLASSES
from eval.retrieval.retrieval_routes import deny_network


def read(path: Path) -> dict:
    """读取合成测试文件。"""
    return json.loads(path.read_text(encoding="utf-8"))


def write_rows(path: Path, values: list[dict]) -> None:
    """写入合成逐任务记录。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(value, ensure_ascii=False) + "\n" for value in values), encoding="utf-8")


def fixture_prices() -> bytes:
    """生成只用于离线解析的四模型阶梯报价。"""
    parts = ['<meta charset="utf-8"><h4>北京</h4><table>']
    for model, prices in (
        ("qwen3.5-plus", (("0.8", "4.8", "4.8"), ("2", "12", "12"), ("4", "24", "24"))),
        ("qwen-flash", (("0.15", "1.5"), ("0.6", "6"), ("1.2", "12"))),
        ("text-embedding-v2", (("0.7",),)),
        ("qwen3-rerank", (("0.5",),)),
    ):
        for index, tier in enumerate(prices):
            name = model if index == 0 else "128K<Token≤256K" if index == 1 else "256K<Token≤1M"
            parts.append("<tr><td>" + escape(name) + "</td>" + "".join("<td>" + price + " 元</td>" for price in tier) + "</tr>")
    return ("".join(parts) + "</table>").encode("utf-8")


@pytest.fixture
def completed_pilot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """构造与固定组数相同的完整小样，封存参考故意不是JSON，避免误读金标。"""
    paths = {name: tmp_path / name for name in ["prepared", "scored", "reviewed", "sidecar", "online", "factory"]}
    for path in paths.values():
        path.mkdir()
    categories = ["single_table"] * 4 + ["cross_period_or_table"] * 5 + ["sql"] * 3
    categories += ["mixed_tools"] * 3 + ["multi_turn"] * 2 + ["insufficient_evidence"] * 3
    agent = [{
        "task_id": f"SYNTH{index}", "category": category, "mode": "agent", "endpoint": "/chat",
        "turns": ["合成问题"] * (2 if category == "multi_turn" else 1),
    } for index, category in enumerate(categories)]
    dump_json(paths["prepared"] / "agent_development_public.json", {"items": agent})
    dump_json(paths["scored"] / "retrieval_development_public.json", {
        "items": [{"task_id": f"RET{index}", "query": "合成检索"} for index in range(20)],
    })
    for name in ["holdout_reviewed_public.json", "holdout_reviewed_private.json", "retrieval_gold_reviewed.json"]:
        (paths["reviewed"] / name).write_bytes(b"sealed-not-json")
    (paths["scored"] / "retrieval_scoring_private.json").write_bytes(b"sealed-not-json")
    cache = tmp_path / "cache.pkl"
    cache.write_bytes(pickle.dumps({"synthetic": True}))
    source = tmp_path / "source.md"
    source.write_text("合成原文", encoding="utf-8")
    for name in ["points.jsonl", "tables.jsonl"]:
        (paths["sidecar"] / name).write_text("", encoding="utf-8")
    mapping = {
        "cache_path": str(cache), "cache_sha256": file_sha256(cache),
        "files_sha256": {name: file_sha256(paths["sidecar"] / name) for name in ["points.jsonl", "tables.jsonl"]},
        "sources": [{"path": str(source), "sha256": file_sha256(source)}],
    }
    dump_json(paths["sidecar"] / "manifest.json", mapping)
    snapshot = tmp_path / "snapshot.json"
    dump_json(snapshot, {"synthetic": True})
    financial = tmp_path / "financial.json"
    dump_json(financial, {"snapshot_path": str(snapshot), "snapshot_sha256": file_sha256(snapshot)})
    config = RAGConfig(
        DASHSCOPE_API_KEY="offline-only", AGENT_TOOL_PAYLOAD_COMPACT=True,
        FINANCIAL_SOURCE_MANIFEST_PATH=str(financial), FINANCIAL_SOURCE_MANIFEST_SHA256=file_sha256(financial),
    )
    for key, status in [("online", "online_readonly_preflight_passed"), ("factory", "factory_persistence_preflight_passed")]:
        dump_json(paths[key] / "summary.json", {"status": status, "errors": [], "network": {"blocked_attempts": []}})
        dump_json(paths[key] / "manifest.json", {"files_sha256": {
            "summary.json": file_sha256(paths[key] / "summary.json"),
        }})
    monkeypatch.setattr("eval.optimization.optimization_binding.verify_corpus_sidecar", lambda path: mapping)
    for module in ["eval.optimization.optimization_binding", "eval.optimization.optimization_development"]:
        monkeypatch.setattr(module + ".implementation_hashes", lambda: {"src/synthetic.py": "a" * 64})
        monkeypatch.setattr(module + ".dependency_versions", lambda: {"python": "fixture", "packages": {}})
    prior = tmp_path / "prior"
    prepare_execution_binding(
        config, paths["prepared"], paths["scored"], paths["reviewed"], paths["sidecar"],
        paths["online"], paths["factory"], prior, fixture_prices(),
    )
    protocol = read(prior / "protocol.json")
    pilot = prior / "approved_pilot"
    usage = []

    def add_usage(model: str, trace_id: str | None) -> None:
        call_id = f"synthetic-{len(usage):03d}"
        usage.append({
            "call_id": call_id, "model": model, "trace_id": trace_id,
            "reserved_cny": 0.1, "cumulative_reserved_cny": (len(usage) + 1) / 10,
            "http_status": 200, "usage_status": "reported",
            "usage": {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10},
        })
        dump_json(pilot / f"provider_requests/{call_id}.json", {"call_id": call_id})

    for model in parse_official_prices(fixture_prices())["models"]:
        add_usage(model, None)
    retrieval = []
    for item in protocol["pilot_retrieval_schedule"]:
        retrieval.append({**item, "status": "completed", "result": {"input_pool_sha256": "shared-synthetic-pool"}})
        add_usage("text-embedding-v2", None)
    agents = []
    for item in protocol["pilot_agent_schedule"]:
        turns = []
        for number, _ in enumerate(item["turns"], 1):
            identifier = f"{item['user_id']}-turn{number}"
            turns.append({"trace_id": identifier, "status": "completed"})
            add_usage("qwen3.5-plus", identifier)
        agents.append({**item, "status": "completed", "result": {
            "actual_planner_class": PLANNER_CLASSES[item["arm"]], "cache_hit": False,
            "remaining_turns_not_attempted": 0, "turns": turns,
            "runtime_capture": {
                "caches_explicitly_off": True, "configuration": {"AGENT_TOOL_PAYLOAD_COMPACT": True},
            },
        }})
    write_rows(pilot / "retrieval/traces.jsonl", retrieval)
    write_rows(pilot / "agent/traces.jsonl", agents)
    for item in usage:
        dump_json(pilot / f"provider_usage/{item['call_id']}.json", item)
    dump_json(pilot / "summary.json", {
        "status": "pilot_collected_review_required", "errors": [], "holdout_opened": False,
        "ledger": {"stopped": None}, "real_provider_attempts": len(usage),
    })
    dump_json(pilot / "manifest.json", {"files_sha256": {
        path.relative_to(pilot).as_posix(): file_sha256(path) for path in pilot.rglob("*") if path.is_file()
    }})
    return config, prior, tmp_path / "development"


def approved(directory: Path) -> dict:
    """仅为校验测试构造批准副本，不将其用于真实供应商请求。"""
    value = read(directory / "budget_proposal_not_approval.json")
    value.update(
        approved=True, approval_text="synthetic-test-only",
        approval_date=datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat(),
    )
    return value


def test_estimate_uses_planned_turns_and_explicitly_limits_extrapolation(completed_pilot: tuple) -> None:
    _, prior, _ = completed_pilot
    estimate = estimate_development_budget(prior)
    assert estimate["scenario_reserved_cny"] == "23.4"
    assert estimate["scenario_attempts"] == 234
    assert estimate["proposed_max_cost_cny"] == 30
    assert estimate["proposed_max_provider_attempts"] == 300
    assert [row["planned_turns"] for row in estimate["agent_by_arm"]] == [22] * 5
    assert len(estimate["uncovered_pilot_categories"]) == 3
    assert estimate["not_a_guarantee_or_invoice"] is True


def test_prepare_is_offline_preserves_pilot_and_binds_new_unapproved_scope(completed_pilot: tuple) -> None:
    config, prior, output = completed_pilot
    original = file_sha256(prior / "binding.json")
    with deny_network() as blocked:
        summary = prepare_development_binding(config, prior, output)
    assert blocked == [] and summary["real_provider_attempts"] == 0
    assert summary["scope"] == {
        "retrieval_runs": 120, "agent_runs": 100, "agent_turns": 110,
        "holdout_opened": False, "extra_judge_calls": 0,
    }
    assert read(output / "budget_proposal_not_approval.json")["approved"] is False
    assert read(output / "binding.json")["stage"] == "full_development"
    assert read(output / "binding.json")["completed_pilot"]["product_implementation_unchanged"] is True
    verify_development_binding(output, config)
    assert file_sha256(prior / "binding.json") == original
    assert not (output / "approved_development").exists()
    assert not list(output.rglob("*.sqlite3"))
    with pytest.raises(ValueError, match="output_already_exists"):
        prepare_development_binding(config, prior, output)
    with pytest.raises(ValueError, match="execution_implementation_changed"):
        verify_execution_binding(output, config)


def test_unapproved_development_never_constructs_client_or_ledger(completed_pilot: tuple) -> None:
    config, prior, output = completed_pilot
    prepare_development_binding(config, prior, output)
    factory = Mock()
    with pytest.raises(ValueError, match="approval_required"):
        run_approved_development(output, output / "budget_proposal_not_approval.json", config, factory=factory)
    factory.assert_not_called()
    assert not (output / "approved_development").exists()


@pytest.mark.parametrize("change", [
    {"stage": "pilot_only"}, {"max_cost_cny": 31}, {"max_provider_attempts": 301},
    {"approval_date": "2020-01-01"}, {"protocol_sha256": "b" * 64},
    {"execution_binding_sha256": "c" * 64}, {"unbound_extra": True},
])
def test_changed_or_stale_development_approval_is_rejected(completed_pilot: tuple, change: dict) -> None:
    config, prior, output = completed_pilot
    prepare_development_binding(config, prior, output)
    approval = approved(output)
    validate_development_approval(output, approval, config)
    approval.update(deepcopy(change))
    with pytest.raises(ValueError, match="development_approval_not_bound"):
        validate_development_approval(output, approval, config)


@pytest.mark.parametrize("change", ["pilot_original", "pilot_binding", "estimate", "sealed", "source_config", "price"])
def test_mutated_prerequisite_or_protocol_is_blocked(completed_pilot: tuple, change: str) -> None:
    config, prior, output = completed_pilot
    prepare_development_binding(config, prior, output)
    approval = approved(output)
    if change == "pilot_original":
        (prior / "approved_pilot/summary.json").write_text("{}", encoding="utf-8")
    elif change == "pilot_binding":
        (prior / "binding.json").write_text("{}", encoding="utf-8")
    elif change == "estimate":
        (output / "budget_estimate.json").write_text("{}", encoding="utf-8")
    elif change == "sealed":
        sealed = next(iter(read(output / "binding.json")["sealed_reference_sha256"]))
        Path(sealed).write_text("changed", encoding="utf-8")
    elif change == "source_config":
        config.RETRIEVAL_K += 1
    else:
        proposal = read(output / "budget_proposal_not_approval.json")
        proposal["prices_per_million"]["qwen3.5-plus"]["input"] = 0.01
        (output / "budget_proposal_not_approval.json").write_text(json.dumps(proposal), encoding="utf-8")
        approval = approved(output)
    with pytest.raises(ValueError, match="execution_|development_budget_spec_changed"):
        validate_development_approval(output, approval, config)


def test_incomplete_or_noncompact_pilot_cannot_be_promoted(completed_pilot: tuple) -> None:
    config, prior, output = completed_pilot
    summary = read(prior / "approved_pilot/summary.json")
    summary["status"] = "pilot_stopped_review_required"
    (prior / "approved_pilot/summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="preparation_manifest_output_changed"):
        prepare_development_binding(config, prior, output)
    assert not output.exists()


def test_product_change_requires_new_pilot_but_evaluator_change_is_rebound(
    completed_pilot: tuple, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, prior, output = completed_pilot
    monkeypatch.setattr("eval.optimization.optimization_development.implementation_hashes", lambda: {"src/synthetic.py": "b" * 64})
    with pytest.raises(ValueError, match="pilot_product_implementation_changed"):
        prepare_development_binding(config, prior, output)
    assert not output.exists()


@pytest.mark.parametrize("failed", [False, True])
def test_full_collection_uses_only_full_schedules_and_always_postchecks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed: bool,
) -> None:
    directory = tmp_path / "bound"
    directory.mkdir()
    dump_json(directory / "approval.json", {})
    dump_json(directory / "binding.json", {})
    sidecar = tmp_path / "sidecar"
    sidecar.mkdir()
    (sidecar / "points.jsonl").write_text("", encoding="utf-8")
    cache = tmp_path / "cache.pkl"
    cache.write_bytes(pickle.dumps({"synthetic": True}))
    dump_json(directory / "protocol.json", {
        "development_start_headroom": {"cny": "0.5", "attempts": 20},
        "retrieval_development_schedule": [{"marker": "retrieval-full"}],
        "agent_development_schedule": [{"marker": "agent-full"}],
        "pilot_retrieval_schedule": [{"marker": "must-not-run"}],
        "pilot_agent_schedule": [{"marker": "must-not-run"}],
    })
    monkeypatch.setattr("eval.optimization.optimization_development.validate_development_approval", lambda *args: {
        "locations": {"sidecar": str(sidecar), "sql_snapshot": "synthetic", "cache": str(cache)},
    })
    verify = Mock(return_value={})
    monkeypatch.setattr("eval.optimization.optimization_development.verify_development_binding", verify)
    preflight = Mock(return_value={"errors": []})
    monkeypatch.setattr("eval.optimization.optimization_pilot.run_optimization_preflight", preflight)
    for name in ["bm25_search_provider", "qdrant_search_provider", "rerank_search_provider"]:
        monkeypatch.setattr("eval.optimization.optimization_pilot." + name, Mock())
    monkeypatch.setattr("eval.optimization.optimization_pilot.run_model_connectivity", Mock(return_value={"verified": True}))
    close = Mock(return_value=[])
    monkeypatch.setattr("eval.optimization.optimization_pilot.close_pipeline_resources", close)
    meter = SimpleNamespace(
        capture_http=lambda: nullcontext(), check_task_headroom=Mock(),
        shared=SimpleNamespace(snapshot=lambda: {"attempts": 4}),
    )
    monkeypatch.setattr("eval.optimization.optimization_pilot.OptimizationProviderMeter", lambda *args, **kwargs: meter)
    schedule = Mock(return_value={"errors": [], "failed": int(failed), "budget_not_started": 0})
    monkeypatch.setattr("eval.optimization.optimization_pilot.run_independent_schedule", schedule)
    pipeline = SimpleNamespace(qdrant_client=SimpleNamespace(client=Mock()), rerank_client=Mock())
    with deny_network() as blocked:
        result = run_approved_development(
            directory, directory / "approval.json", SimpleNamespace(QDRANT_COLLECTION_NAME="synthetic"),
            factory=lambda config: pipeline,
        )
    assert blocked == [] and preflight.call_count == 2
    assert schedule.call_args_list[0].args[0] == [{"marker": "retrieval-full"}]
    assert schedule.call_args_list[1].args[0] == [{"marker": "agent-full"}]
    assert result["status"] == ("development_stopped_review_required" if failed else "development_collected_review_required")
    assert result["full_development_authorized"] is True
    assert result["holdout_opened"] is False and result["automatic_expansion"] is False
    assert result["business_success_rate"] is None
    assert (directory / "approved_development/manifest.json").exists()
    assert not (directory / "approved_pilot").exists()
    verify.assert_called_once()
    close.assert_called_once()
