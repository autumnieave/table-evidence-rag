"""新授权的共享预算及评分换算离线回归，不访问供应商。"""

from concurrent.futures import ProcessPoolExecutor
from datetime import date
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from eval.agent.agent_comparison import FINAL_ARMS, FINAL_VERSION
from eval.benchmark_assets import file_sha256
from eval.benchmark_budget import MODELS, ProviderBudgetExceeded, ProviderMeter, SharedReservationLedger, validate_foundation_budget
from eval.foundation.foundation_execute import authorize_final_comparison, cmd_final_comparison_execute, compare_selected_fields, verify_pair_runtimes


def scoped_budget(directory: Path) -> dict:
    """返回本次范围的离线测试副本。"""
    return {
        "authorization": "A2_two_reports_20261207", "approved": True,
        "approval_text": "批准", "approval_date": date.today().isoformat(),
        "proposal_sha256": "a" * 64, "execution_binding_sha256": "b" * 64,
        "max_cost_cny": 2, "max_provider_requests": 2,
        "prices_per_million": {"qwen-long": {"input": 0.5, "output": 2}, "qwen3.5-flash": {"input": 1.2, "output": 12}},
        "shared_ledger": str(directory / "budget.sqlite3"),
        "capture_provider_body": True, "provider_host": "dashscope.aliyuncs.com",
        "region": "cn-beijing", "price_source": "offline", "checked_at": date.today().isoformat(),
    }


def reserve_in_process(budget: dict) -> bool:
    """独立进程尝试预留，耗尽是确定结果，不自动重试。"""
    try:
        SharedReservationLedger(budget).reserve(0.7)
        return True
    except ProviderBudgetExceeded:
        return False


def test_shared_budget_survives_restart_and_counts_both_runtimes(tmp_path: Path) -> None:
    """多个进程及重新实例化共用上限，不各得一份额度。"""
    budget = scoped_budget(tmp_path)
    ledger = SharedReservationLedger(budget)
    with ProcessPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(reserve_in_process, [budget] * 4))
    assert sum(outcomes) == 2
    assert ledger.snapshot()["attempts"] == 2
    assert SharedReservationLedger(budget).snapshot()["reserved_cny"] == pytest.approx(1.4)


def test_shared_budget_rejects_reset_by_changing_approved_limit(tmp_path: Path) -> None:
    budget = scoped_budget(tmp_path)
    SharedReservationLedger(budget).reserve(0.2)
    with pytest.raises(ValueError, match="fingerprint"):
        SharedReservationLedger({**budget, "max_cost_cny": 1.5})


def test_failed_call_retains_reservation_and_unbounded_extraction_is_blocked(tmp_path: Path) -> None:
    budget = scoped_budget(tmp_path)
    meter = ProviderMeter(budget, tmp_path / "capture/provider_usage")
    with pytest.raises(ProviderBudgetExceeded, match="max_tokens"):
        meter.reserve({"model": "qwen3.5-flash"})
    assert meter.shared.snapshot()["attempts"] == 0
    record = meter.reserve({"model": "qwen-long", "max_tokens": 512, "messages": []})
    meter.finish(record, error="TimeoutError")
    other = ProviderMeter(budget, tmp_path / "other/provider_usage")
    other.reserve({"model": "qwen3.5-flash", "max_tokens": 5000, "messages": []})
    with pytest.raises(ProviderBudgetExceeded, match="exhausted"):
        other.reserve({"model": "qwen-long", "max_tokens": 512})
    assert json.loads((tmp_path / "capture/provider_usage" / f"{record['call_id']}.json").read_text())["usage"] is None


def test_field_scoring_preserves_cash_yuan_and_consolidated_parent_difference() -> None:
    reference = {"reports": [{"report_id": "report", "fields": [
        {"sheet": "现金流量表", "field": "net_cash_flow", "original_yuan": "-123456.78"},
        {"sheet": "利润表", "field": "net_profit", "original_yuan": "163704180.97"},
        {"sheet": "核心业绩指标表", "field": "net_profit_10k_yuan", "original_yuan": "165905306.72"},
    ]}]}
    records = {"report": {
        "现金流量表": {"net_cash_flow": "-123456.78"},
        "利润表": {"net_profit": "16370.42"},
        "核心业绩指标表": {"net_profit_10k_yuan": "16590.53"},
    }}
    result = compare_selected_fields(records, reference)
    assert [item["status"] for item in result] == ["matched"] * 3
    assert result[0]["target_unit"] == "元"
    records["report"]["利润表"]["net_profit"] = "16590.53"
    assert compare_selected_fields(records, reference)[1]["status"] == "mismatched"


def test_missing_fields_remain_in_original_denominator() -> None:
    reference = {"reports": [{"report_id": "report", "fields": [
        {"sheet": "利润表", "field": "net_profit", "original_yuan": "100"},
    ]}]}
    assert compare_selected_fields({}, reference)[0]["status"] == "missing"


def test_cost_exhaustion_is_visible_to_both_groups_before_numeric_cap(tmp_path: Path) -> None:
    budget = scoped_budget(tmp_path)
    first, second = SharedReservationLedger(budget), SharedReservationLedger(budget)
    first.reserve(1.9)
    with pytest.raises(ProviderBudgetExceeded):
        second.reserve(0.2)
    assert first.snapshot()["stopped"] == "shared_provider_budget_exhausted"
    with pytest.raises(ProviderBudgetExceeded):
        first.reserve(0.01)


def final_budget(directory: Path) -> dict:
    """构造独立最终范围；上限不与历史比较或抽取共用。"""
    today = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    return {
        **scoped_budget(directory), "authorization": "F0_F1_final_20261208",
        "max_cost_cny": 30, "max_provider_requests": 1000,
        "prices_per_million": {model: {"input": 1, "output": 1} for model in MODELS},
        "approval_date": today, "checked_at": today,
    }


@pytest.mark.parametrize("field,value", [
    ("max_cost_cny", 30), ("max_cost_cny", 31),
    ("max_provider_requests", 1000), ("max_provider_requests", 1001),
])
def test_final_scope_has_own_budget_ceiling(tmp_path: Path, field: str, value: int) -> None:
    budget = {**final_budget(tmp_path), field: value}
    if value in (31, 1001):
        with pytest.raises(ValueError, match="invalid_foundation_budget"):
            validate_foundation_budget(budget)
    else:
        validate_foundation_budget(budget)


def test_final_runtime_compares_evidence_and_adaptive_configuration() -> None:
    configs = {
        arm: {
            "AGENT_RELIABILITY_ENABLED": arm == FINAL_ARMS[1],
            "ADAPTIVE_EVIDENCE_ENABLED": False, "EVIDENCE_SELECTION_ENABLED": True,
        } for arm in FINAL_ARMS
    }
    prepared = {"version": FINAL_VERSION, "arms": configs, "snapshot_sha256": "same-snapshot"}
    runtimes = {
        arm: {
            "startup_verified": True, "sql_runtime": {"verified": True, "snapshot_sha256": "same-snapshot"},
            "selected_config": {}, "agent_config": {"AGENT_RELIABILITY_ENABLED": arm == FINAL_ARMS[1]},
            "evidence_config": {"EVIDENCE_SELECTION_ENABLED": True},
            "adaptive_config": {"ADAPTIVE_EVIDENCE_ENABLED": False},
            "business_source_sha256": {}, "prompt_sha256": {},
        } for arm in FINAL_ARMS
    }
    verify_pair_runtimes(runtimes, prepared)
    runtimes[FINAL_ARMS[1]]["adaptive_config"]["ADAPTIVE_EVIDENCE_ENABLED"] = True
    with pytest.raises(ValueError, match="configuration_changed"):
        verify_pair_runtimes(runtimes, prepared)


@pytest.mark.parametrize("mutation", ["none", "implementation", "proposal_binding", "old_scope"])
def test_final_authorization_binds_new_scope_before_creating_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    monkeypatch.setattr("eval.foundation.foundation_execute.ROOT", tmp_path)
    monkeypatch.setattr("eval.foundation.foundation_execute.implementation_files", lambda: {"src/one.py": "fixed"})
    prepared = {
        "version": FINAL_VERSION, "http_turns_total": 130,
        "configuration_differences": ["AGENT_RELIABILITY_ENABLED"],
        "implementation_sha256": {"src/one.py": "changed" if mutation == "implementation" else "fixed"},
        "bound_files_sha256": {}, "source_material_sha256": {}, "dependency_sha256": {},
        "arms": {arm: {
            "AGENT_RELIABILITY_ENABLED": arm == FINAL_ARMS[1],
            "ADAPTIVE_EVIDENCE_ENABLED": False, "QUERY_CACHE_ENABLED": False,
            "SEMANTIC_CACHE_ENABLED": False, "AGENT_CONTRACT_SHADOW": False,
        } for arm in FINAL_ARMS},
    }
    preparation_path, proposal_path = tmp_path / "prepared.json", tmp_path / "proposal.json"
    preparation_path.write_text(json.dumps(prepared), encoding="utf-8")
    proposal = {
        **final_budget(tmp_path), "version": "final_agent_pair_budget_proposal_v1", "approved": False,
        "preparation_sha256": file_sha256(preparation_path),
        "http_turns_total": 130, "additional_diagnostic_or_judge_calls": 0,
        "old_budgets_reused": False, "pricing_files_sha256": {},
    }
    if mutation == "proposal_binding":
        proposal["preparation_sha256"] = "different"
    elif mutation == "old_scope":
        proposal["authorization"] = "C0_C1_shared_20261207"
    proposal_path.write_text(json.dumps(proposal), encoding="utf-8")
    output = tmp_path / "execution"
    if mutation != "none":
        with pytest.raises(ValueError, match="changed"):
            authorize_final_comparison(preparation_path, proposal_path, output)
        assert not output.exists()
    else:
        approval = authorize_final_comparison(preparation_path, proposal_path, output)
        budget = json.loads((output / "comparison_budget.json").read_text(encoding="utf-8"))
        assert approval["version"] == "final_agent_pair_user_approval_v1"
        assert budget["authorization"] == "F0_F1_final_20261208"
        assert budget["execution_binding_sha256"] == file_sha256(output / "批准与执行冻结.json")
        assert not (output / "comparison_shared_budget.sqlite3").exists()
        assert json.loads(proposal_path.read_text(encoding="utf-8"))["approved"] is False


def test_final_execution_without_run_only_previews(tmp_path: Path) -> None:
    output = tmp_path / "untouched"
    assert cmd_final_comparison_execute(SimpleNamespace(
        run=False, stage="comparison", out_dir=str(output),
    )) == 0
    assert not output.exists()
