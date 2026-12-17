"""按需证据配对准备的范围、预算与运行配置核验，不访问外部服务。"""

from copy import deepcopy
from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.evidence.adaptive_comparison import ARMS, build_adaptive_preparation
from eval.benchmark_assets import file_sha256
from eval.benchmark_runtime import ADAPTIVE_CONFIG_FIELDS, AGENT_CONFIG_FIELDS, EVIDENCE_CONFIG_FIELDS
from eval.evidence.evidence_comparison import TASK_IDS, build_preparation, verify_preflight_runtimes
from eval.pipeline.pipeline_benchmark import CONFIG_FIELDS


def _fixture(root: Path) -> tuple[Path, Path, SimpleNamespace]:
    config = SimpleNamespace(
        AGENT_PLANNER_BACKEND="langgraph", AGENT_LANGGRAPH_MULTI_AGENT=True,
        LLM_MODEL="qwen3.5-plus", EMBEDDING_MODEL="text-embedding-v2", RERANK_MODEL="qwen3-rerank",
        SUPERVISOR_MODEL="qwen-flash", AGGREGATOR_MODEL="qwen-flash",
        TABLE_EVIDENCE_REPAIR_ENABLED=False, EVIDENCE_SELECTION_ENABLED=False,
        ADAPTIVE_EVIDENCE_ENABLED=False, ADAPTIVE_EVIDENCE_MODEL="qwen-flash",
        ADAPTIVE_EVIDENCE_MAX_ROUNDS=1, ADAPTIVE_EVIDENCE_MAX_CANDIDATES=100,
        ADAPTIVE_EVIDENCE_MAX_INPUT_CHARS=48000, ADAPTIVE_EVIDENCE_MAX_CANDIDATE_CHARS=4000,
        ADAPTIVE_EVIDENCE_MAX_CONTEXT_CHARS=20000, ADAPTIVE_EVIDENCE_MAX_SECONDS=90,
        ADAPTIVE_EVIDENCE_MAX_OUTPUT_TOKENS=1536,
    )
    dataset = root / "dataset.json"
    dataset.write_text(json.dumps({"items": [{
        "task_id": task_id, "split": "holdout", "category": "single_table",
        "endpoint": "/chat", "mode": "rag", "turns": [task_id + "公开问题"],
        "facts": ["PRIVATE_GOLD"], "source_scope": "PRIVATE_SCOPE",
    } for task_id in TASK_IDS]}, ensure_ascii=False), encoding="utf-8")
    shared = {name: getattr(config, name, None) for name in (*CONFIG_FIELDS, *AGENT_CONFIG_FIELDS)}
    shared.update(AGENT_RELIABILITY_ENABLED=False, AGENT_CONTRACT_SHADOW=False,
                  QUERY_CACHE_ENABLED=False, SEMANTIC_CACHE_ENABLED=False)
    historical = root / "historical.json"
    historical.write_text(json.dumps({
        "version": "current_snapshot_agent_pair_preparation_v1",
        "dataset_sha256": file_sha256(dataset), "snapshot_sha256": "a" * 64,
        "bound_files_sha256": {"dataset.json": file_sha256(dataset)},
        "source_material_sha256": {}, "dependency_sha256": {}, "arms": {"C0_current": shared},
    }), encoding="utf-8")
    prices = root / "prices.json"
    prices.write_text(json.dumps({
        "checked_at": date.today().isoformat(), "price_source": "https://help.aliyun.com/zh/model-studio/model-pricing",
        "pricing_file_sha256": "b" * 64, "region": "cn-beijing", "provider_host": "dashscope.aliyuncs.com",
        "comparison": {"prices_per_million": {
            model: {"input": 1.0, "output": 12.0}
            for model in ("qwen3.5-plus", "qwen-flash", "text-embedding-v2", "qwen3-rerank")
        }},
    }), encoding="utf-8")
    return historical, prices, config


def test_preparation_changes_only_adaptive_switch_and_keeps_original_inputs(tmp_path: Path) -> None:
    historical, prices, config = _fixture(tmp_path)
    original = historical.read_bytes(), prices.read_bytes(), vars(config).copy()
    prepared = build_adaptive_preparation(tmp_path, historical, prices, config)
    first, second = [prepared["arms"][arm] for arm in ARMS]
    assert {name for name in first if first[name] != second[name]} == {"ADAPTIVE_EVIDENCE_ENABLED"}
    assert first["ADAPTIVE_EVIDENCE_ENABLED"] is False and second["ADAPTIVE_EVIDENCE_ENABLED"] is True
    assert first["TABLE_EVIDENCE_REPAIR_ENABLED"] is first["EVIDENCE_SELECTION_ENABLED"] is True
    assert not any(first[name] for name in (
        "QUERY_CACHE_ENABLED", "SEMANTIC_CACHE_ENABLED", "AGENT_RELIABILITY_ENABLED", "AGENT_CONTRACT_SHADOW",
    ))
    assert len(prepared["schedule"]) == 12
    assert len({item["session_suffix"] for item in prepared["schedule"]}) == 12
    assert [item["arm"] for item in prepared["schedule"][:4]] == [ARMS[0], ARMS[1], ARMS[1], ARMS[0]]
    assert "PRIVATE_" not in json.dumps(prepared["schedule"])
    assert original == (historical.read_bytes(), prices.read_bytes(), vars(config))
    assert prepared["paid_execution_authorized"] is False
    assert prepared["budget_proposal"]["approved"] is False
    assert prepared["budget_proposal"]["max_cost_cny"] == 5
    assert prepared["budget_proposal"]["max_provider_requests"] == 200
    assert prepared["selection_judge_budget"]["counted_in_shared_provider_budget"] is True


@pytest.mark.parametrize("field,value", [
    ("ADAPTIVE_EVIDENCE_MAX_ROUNDS", 3),
    ("ADAPTIVE_EVIDENCE_MAX_INPUT_CHARS", 96000),
    ("ADAPTIVE_EVIDENCE_MODEL", "different-model"),
])
def test_budget_or_model_drift_requires_new_protocol(tmp_path: Path, field: str, value: object) -> None:
    historical, prices, config = _fixture(tmp_path)
    setattr(config, field, value)
    with pytest.raises(ValueError, match="agreed_default_budget"):
        build_adaptive_preparation(tmp_path, historical, prices, config)


def test_selection_model_must_have_price_record(tmp_path: Path) -> None:
    historical, prices, config = _fixture(tmp_path)
    data = json.loads(prices.read_text(encoding="utf-8"))
    del data["comparison"]["prices_per_million"]["qwen-flash"]
    prices.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="model_price_missing"):
        build_adaptive_preparation(tmp_path, historical, prices, config)


def test_new_comparison_freezes_changed_dependencies_without_rewriting_old_record(tmp_path: Path) -> None:
    historical, prices, config = _fixture(tmp_path)
    dependency = tmp_path / "requirements-dev.txt"
    dependency.write_text("pytest\n", encoding="utf-8")
    old_digest = file_sha256(dependency)
    data = json.loads(historical.read_text(encoding="utf-8"))
    data["dependency_sha256"] = {"requirements-dev.txt": old_digest}
    historical.write_text(json.dumps(data), encoding="utf-8")
    original = historical.read_bytes()
    dependency.write_text("pytest\nmarkdown-it-py>=3.0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="holdout_bound_file_changed"):
        build_preparation(tmp_path, historical, prices, config)
    prepared = build_adaptive_preparation(tmp_path, historical, prices, config)
    assert prepared["dependency_sha256"] == {"requirements-dev.txt": file_sha256(dependency)}
    assert prepared["dependency_changes_since_historical"] == [{
        "file": "requirements-dev.txt", "historical_sha256": old_digest,
        "current_sha256": file_sha256(dependency),
    }]
    assert historical.read_bytes() == original


@pytest.mark.parametrize("fault", ["none", "missing", "enabled", "budget", "common_fix"])
def test_runtime_proof_checks_adaptive_fields_and_common_fixes(tmp_path: Path, fault: str) -> None:
    historical, prices, config = _fixture(tmp_path)
    prepared = build_adaptive_preparation(tmp_path, historical, prices, config)
    runtimes = {}
    for arm in ARMS:
        fields = prepared["arms"][arm]
        runtimes[arm] = {
            "startup_verified": True, "provider_access": "denied_external_http",
            "sql_runtime": {"verified": True, "snapshot_sha256": prepared["snapshot_sha256"]},
            "selected_config": {name: fields[name] for name in CONFIG_FIELDS},
            "agent_config": {name: fields[name] for name in AGENT_CONFIG_FIELDS},
            "evidence_config": {name: fields[name] for name in EVIDENCE_CONFIG_FIELDS},
            "adaptive_config": {name: fields[name] for name in ADAPTIVE_CONFIG_FIELDS},
            "business_source_sha256": {"src/real.py": "a" * 64},
            "prompt_sha256": {"src/prompts/real.py": "b" * 64},
        }
    changed = deepcopy(runtimes)
    if fault == "missing":
        changed[ARMS[1]].pop("adaptive_config")
    elif fault == "enabled":
        changed[ARMS[1]]["adaptive_config"]["ADAPTIVE_EVIDENCE_ENABLED"] = False
    elif fault == "budget":
        changed[ARMS[1]]["adaptive_config"]["ADAPTIVE_EVIDENCE_MAX_ROUNDS"] = 2
    elif fault == "common_fix":
        changed[ARMS[0]]["evidence_config"]["TABLE_EVIDENCE_REPAIR_ENABLED"] = False
    if fault == "none":
        verify_preflight_runtimes(changed, prepared)
    else:
        with pytest.raises(ValueError, match="runtime_mismatch"):
            verify_preflight_runtimes(changed, prepared)


def test_prepare_cli_cannot_authorize_or_run_paid_requests() -> None:
    from eval.runner import build_parser

    args = build_parser().parse_args([
        "adaptive-comparison-prepare", "--historical-preparation", "old.json",
        "--pricing-proposal", "prices.json", "--out-dir", "new",
    ])
    assert args.preflight is False and not hasattr(args, "run") and not hasattr(args, "approved")


@pytest.mark.parametrize("fault", ["none", "source", "schedule", "common_fix", "budget", "cache"])
def test_paid_execution_preserves_single_switch_and_business_freeze(tmp_path: Path, fault: str) -> None:
    from eval.evidence.evidence_execute import verify_execution_scope

    historical, prices, config = _fixture(tmp_path)
    prepared = build_adaptive_preparation(tmp_path, historical, prices, config)
    prepared["implementation_sha256"] = {"src/business.py": "frozen", "eval/old.py": "old"}
    current = {**prepared["implementation_sha256"], "eval/execute.py": "new"}
    if fault == "source":
        current["src/business.py"] = "changed"
    elif fault == "schedule":
        prepared["schedule"].reverse()
    else:
        for arm in ARMS:
            if fault == "common_fix":
                prepared["arms"][arm]["TABLE_EVIDENCE_REPAIR_ENABLED"] = False
            elif fault == "budget":
                prepared["arms"][arm]["ADAPTIVE_EVIDENCE_MAX_ROUNDS"] = 2
            elif fault == "cache":
                prepared["arms"][arm]["QUERY_CACHE_ENABLED"] = True
    if fault == "none":
        verify_execution_scope(prepared, current)
    else:
        with pytest.raises(ValueError):
            verify_execution_scope(prepared, current)


def test_approval_is_saved_separately_with_new_shared_scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from eval.evidence import evidence_execute
    from eval.pipeline.pipeline_benchmark import read_json, write_json

    historical, prices, config = _fixture(tmp_path)
    prepared = build_adaptive_preparation(tmp_path, historical, prices, config)
    current = {"src/business.py": "frozen"}
    prepared["implementation_sha256"] = current
    directory = tmp_path / "prepared"
    write_json(directory / "运行资格与比较协议.json", prepared)
    write_json(directory / "新预算提案.json", prepared["budget_proposal"])
    write_json(directory / "manifest.json", {"files": [
        {"file": path.name, "sha256": file_sha256(path)}
        for path in directory.glob("*.json")
    ]})
    monkeypatch.setattr(evidence_execute, "ROOT", tmp_path)
    monkeypatch.setattr(evidence_execute, "implementation_files", lambda: current)
    with pytest.raises(ValueError, match="wrong_protocol"):
        evidence_execute.authorize_execution(directory, tmp_path / "wrong")
    output = tmp_path / "execute"
    evidence_execute.authorize_execution(directory, output, "adaptive_evidence_pair_preparation_v1")
    assert read_json(directory / "新预算提案.json")["approved"] is False
    assert read_json(output / "批准与执行冻结.json")["approved"] is True
    budget = read_json(output / "budget.json")
    assert budget["authorization"] == "A0_A1_adaptive_evidence_20261208"
    assert budget["approval_date"] == date.today().isoformat()
    assert budget["max_cost_cny"] == 5 and budget["max_provider_requests"] == 200
    assert not (output / "shared_budget.sqlite3").exists()


@pytest.mark.parametrize("field,value", [("approved", False), ("max_cost_cny", 5.01), ("max_provider_requests", 201)])
def test_adaptive_paid_budget_cannot_exceed_approval(tmp_path: Path, field: str, value: object) -> None:
    from eval.benchmark_budget import validate_foundation_budget
    from tests.evidence.test_evidence_execute import _budget

    budget = _budget(tmp_path)
    budget["authorization"] = "A0_A1_adaptive_evidence_20261207"
    budget[field] = value
    with pytest.raises(ValueError):
        validate_foundation_budget(budget)


def test_adaptive_calls_share_one_attempt_limit(tmp_path: Path) -> None:
    from eval.benchmark_budget import ProviderBudgetExceeded, ProviderMeter
    from tests.evidence.test_evidence_execute import _budget

    budget = _budget(tmp_path)
    budget.update(authorization="A0_A1_adaptive_evidence_20261207", max_provider_requests=2)
    first = ProviderMeter(budget, tmp_path / "first/provider_usage")
    second = ProviderMeter(budget, tmp_path / "second/provider_usage")
    payload = {"model": "qwen-flash", "max_tokens": 1536, "messages": [{"role": "user", "content": "证据判定"}]}
    first.reserve(payload)
    second.reserve(payload)
    with pytest.raises(ProviderBudgetExceeded):
        second.reserve(payload)
    assert first.shared.snapshot()["attempts"] == second.shared.snapshot()["attempts"] == 2


def test_adaptive_review_keeps_actual_materials_and_separate_export_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from eval.evidence import evidence_review
    from eval.pipeline.pipeline_benchmark import read_json, write_json

    monkeypatch.setattr(evidence_review, "ROOT", tmp_path)
    dataset = tmp_path / "训练结果数据/评测计划_20261126/留出60题_人工审核金标_v1_20261128.json"
    write_json(dataset, {"items": [
        {"task_id": task_id, "turns": ["公开问题"], "answerable": True, "facts": [{"fact_id": "F1", "value": "GOLD_ONLY"}]}
        for task_id in TASK_IDS
    ]})
    directory, run, output = tmp_path / "prepared", tmp_path / "run", tmp_path / "review"
    write_json(directory / "运行资格与比较协议.json", {
        "version": "adaptive_evidence_pair_preparation_v1", "arm_order": list(ARMS),
        "bound_files_sha256": {str(dataset.relative_to(tmp_path)): file_sha256(dataset)},
    })
    write_json(run / "protocol.json", {"run_id": "fixture", "arm_order": list(ARMS)})
    for index, task_id in enumerate(TASK_IDS):
        for arm in ARMS:
            trace = task_id + arm
            write_json(run / "turns" / (trace + ".json"), {
                "sequence": index, "task_id": task_id, "arm": arm, "trace_id": trace,
                "http_status": 200, "error_type": None, "response": {"content": "实际回答", "references": []},
            })
            for stage in ("rag_generation", "rag_evidence_judge"):
                write_json(run / arm / "capture" / f"{trace}_{stage}_input.json", {
                    "stage": stage, "trace_id": trace, "recorded_at": "fixture",
                    "kwargs": {"contexts": ["GENERATION_ONLY"]} if stage == "rag_generation" else {},
                    "args": [{"materials": ["JUDGE_ONLY"]}] if stage == "rag_evidence_judge" else [],
                })
    evidence_review.prepare_review(run, directory, output)
    data = read_json(output / "人工复核模板.json")
    assert data["experiment"] == "adaptive_evidence"
    assert all(answer["materials"] == [{"material_id": 1, "text": "GENERATION_ONLY", "relevance": None}]
               for task in data["tasks"] for answer in task["answers"])
    assert "JUDGE_ONLY" not in json.dumps(data)
    assert "按需证据六题集中人工复核_20261207.json" in (output / "集中人工复核.html").read_text(encoding="utf-8")


def test_adaptive_execute_defaults_to_network_free_preview() -> None:
    from eval.runner import build_parser
    from eval.evidence.evidence_execute import cmd_evidence_comparison_execute

    args = build_parser().parse_args(["adaptive-comparison-execute", "--prepared-dir", "old", "--out-dir", "new"])
    assert args.run is False and args.preparation_version == "adaptive_evidence_pair_preparation_v1"
    assert cmd_evidence_comparison_execute(args) == 0
