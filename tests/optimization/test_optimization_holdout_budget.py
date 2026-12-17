"""完整预算包含两项实验、额外轮次和重试余量，缺归属不能冒称成本可核实。"""

from decimal import Decimal

import pytest

from eval.optimization.optimization_holdout_budget import build_holdout_budget_scenario


def fixture() -> tuple:
    """构造已完成开发批次的合成费用，不读取真实题文或答案。"""
    estimate = {
        "agent_by_arm": [
            {"arm": arm, "max_observed_reserved_cny_per_turn": cost, "max_observed_attempts_per_turn_ceiling": attempts}
            for arm, cost, attempts in (("A1", "1.2231295", 8), ("A2", "0.1422554", 4))
        ],
        "connectivity_reserved_cny": "0.0276186",
    }
    records = [
        {"case_id": f"{arm}-{index}", "arm": arm, "status": "completed"}
        for arm in ("J0", "J2") for index in range(20)
    ]
    usage = [
        {"trace_id": row["case_id"], "reserved_cny": "0.01"}
        for row in records for _ in range(4)
    ]
    return estimate, records, usage


def test_whole_scope_budget_stops_without_spending_or_changing_comparison() -> None:
    result = build_holdout_budget_scenario(*fixture())
    assert result["fits_existing_authorization"] is False and result["approved"] is False
    assert [row["arm"] for row in result["agent"]] == ["A1", "A2"]
    assert [row["scenario_turns"] for row in result["agent"]] == [44, 44]
    assert result["retrieval"]["planned_runs"] == 36
    assert result["base_scenario_attempts"] == 528 + 144 + 4
    expected = Decimal("60.0769356") + Decimal("1.44") + Decimal("0.0276186")
    assert Decimal(result["base_scenario_reserved_cny"]) == expected
    assert Decimal(result["buffered_scenario_reserved_cny"]) == expected * Decimal("1.25")
    assert result["proposed_new_batch_max_cost_cny_not_approved"] == 80
    assert result["proposed_new_batch_max_attempts_not_approved"] == 900
    assert result["heldout_content_read"] is False and result["new_provider_attempts"] == 0


@pytest.mark.parametrize("change", ["missing_run", "failed_run", "missing_trace"])
def test_incomplete_historical_attribution_cannot_produce_complete_estimate(change: str) -> None:
    estimate, records, usage = fixture()
    if change == "missing_run":
        records.pop()
    elif change == "failed_run":
        records[0]["status"] = "failed"
    else:
        usage[0]["trace_id"] = None
        usage[1]["trace_id"] = None
    with pytest.raises(ValueError, match="incomplete"):
        build_holdout_budget_scenario(estimate, records, usage)
