"""评分边界须区分OR替代来源与AND跨表，缺行和未运行不能被洗掉。"""

from copy import deepcopy

import pytest

from core.source_tables import parse_source_tables
from eval.optimization.optimization_scoring import (
    evidence_group_metrics, revise_development_task, verify_same_source_revenue_alternative,
)
from eval.optimization.optimization_retrieval import query_scope


def test_or_alternative_does_not_require_all_tables_or_inflate_primary_coverage() -> None:
    result = evidence_group_metrics(["source-b#t1"] * 4, ["source-a#t1", "source-b#t1"],
                                    [["source-a#t1", "source-b#t1"]])
    assert result["primary_table_metrics"]["recall"] == 0.5
    assert result["gold_tables"] == 2
    assert result["satisfied_groups"] == 1
    assert result["all_required_groups_hit"] is True


def test_and_cross_table_missing_source_remains_failure() -> None:
    result = evidence_group_metrics(["other-source#t1", "source-a#t1"],
                                    ["source-a#t1", "source-b#t1"], [["source-a#t1"], ["source-b#t1"]])
    assert result["primary_table_metrics"]["recall"] == 0.5
    assert result["group_recall"] == 0.5
    assert result["all_required_groups_hit"] is False
    assert result["group_reciprocal_rank"] == 0.5


def test_same_source_alternative_only_satisfies_its_own_group() -> None:
    result = evidence_group_metrics(["source-a#t2"], ["source-a#t5", "source-b#t1"],
                                    [["source-a#t5", "source-a#t2"], ["source-b#t1"]])
    assert result["primary_table_metrics"]["recall"] == 0
    assert result["satisfied_groups"] == 1
    assert result["all_required_groups_hit"] is False


@pytest.mark.parametrize("status", ["not_run", "budget_not_started"])
def test_unexecuted_has_null_metrics_with_denominator(status: str) -> None:
    result = evidence_group_metrics([], ["source#t1"], [["source#t1"]], status=status)
    assert result["gold_tables"] == result["required_groups"] == 1
    assert result["primary_table_metrics"] is None
    assert result["group_recall"] is None


def test_completed_failure_retains_missing_row_denominator() -> None:
    result = evidence_group_metrics([], ["missing#t1", "missing#t2"], [["missing#t1"], ["missing#t2"]],
                                    status="failed")
    assert result["gold_tables"] == result["required_groups"] == 2
    assert result["primary_table_metrics"]["recall"] == 0
    assert result["all_required_groups_hit"] is False


def test_groups_cannot_drop_primary_gold_or_double_credit() -> None:
    with pytest.raises(ValueError, match="overlapping_or_dropped"):
        evidence_group_metrics([], ["missing"], [["other"]])
    with pytest.raises(ValueError, match="overlapping_or_dropped"):
        evidence_group_metrics([], ["primary"], [["primary", "alias"], ["alias"]])
    with pytest.raises(ValueError, match="ranking_without_completed"):
        evidence_group_metrics(["primary"], ["primary"], [["primary"]], status="not_run")


def test_topk_deduplicates_before_limiting_and_excludes_late_hit() -> None:
    result = evidence_group_metrics(["noise", "noise", "gold"], ["gold"], [["gold"]], k=1)
    assert result["primary_table_metrics"]["hit"] == 0
    assert evidence_group_metrics(["noise", "noise", "gold"], ["gold"], [["gold"]], k=2)["group_hit"] == 1


def test_market_cap_revision_preserves_value_without_fabricating_year() -> None:
    task = {"qid": "BLIND|11", "question": "2024年的A市值", "metric": "A市值",
            "period": "2024A", "value": "375.18", "unit": "亿元"}
    original = deepcopy(task)
    grid = parse_source_tables("<table><tr><td>A市值(亿元)</td><td>375.18</td></tr></table>")[0]["grid"]
    revised, change = revise_development_task(task, grid)
    assert task == original
    assert revised["period"] == "report_snapshot"
    assert revised["value"] == "375.18"
    assert query_scope(revised["question"], {})["years"] == []
    assert change["new_human_review_claimed"] is False
    with pytest.raises(ValueError, match="unexpected_market_cap"):
        revise_development_task({**task, "value": "375"}, grid)


def test_growth_revision_requires_section_not_just_same_percent() -> None:
    task = {"qid": "BLIND|14", "question": "2023年营业收入", "metric": "营业收入",
            "period": "2023A", "value": "7.6", "unit": "%"}
    raw = ("<table><tr><td>指标</td><td>2023A</td><td>2024A</td></tr>"
           "<tr><td>成长能力</td><td></td><td></td></tr>"
           "<tr><td>营业收入(%)</td><td>7.6</td><td>32.7</td></tr></table>")
    revised, _ = revise_development_task(task, parse_source_tables(raw)[0]["grid"])
    assert revised["metric"] == "营业收入增长率"
    assert revised["value"] == task["value"]
    with pytest.raises(ValueError, match="growth_section"):
        revise_development_task(task, parse_source_tables(raw.replace("成长能力", "构成占比"))[0]["grid"])


def test_equivalent_table_requires_source_metric_unit_period_and_review_basis() -> None:
    task = {
        "task_id": "NEW02",
        "human_confirmation": {"approved": True, "initial_review_notes": {"依据": "PDF第2页同值"}},
        "facts_candidate": [{"source_sha256": "source", "metric_label": "营业收入",
                             "period_label": "2024A", "unit_candidate": "百万元",
                             "actuality_candidate": "actual", "value_raw": "40,033"}],
    }
    raw = ("<table><tr><td>指标</td><td>2024A</td><td>2025E</td></tr>"
           "<tr><td>营业收入(百万元)</td><td>40,033</td><td>41,762</td></tr></table>")
    grid = parse_source_tables(raw)[0]["grid"]
    assert verify_same_source_revenue_alternative(task, grid, "source#t2")["value_text"] == "40,033"
    with pytest.raises(ValueError, match="not_supported"):
        verify_same_source_revenue_alternative(task, grid, "foreign#t2")
    for before, after in [("百万元", "万元"), ("2024A", "2024E"), ("40,033", "40,034")]:
        with pytest.raises(ValueError, match="mismatch|not_supported"):
            verify_same_source_revenue_alternative(task, parse_source_tables(raw.replace(before, after))[0]["grid"],
                                                  "source#t2")
