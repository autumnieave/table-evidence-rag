"""求职专项预检：真实路径、固定分母、金标隔离与新预算均须可验证。"""

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from eval.optimization.optimization_prepare import (
    check_next_task_budget, prepare_optimization, source_shortlist,
    table_ranking_metrics, validate_execution_records, verify_public_tasks,
)


def public_task() -> dict[str, Any]:
    """返回不含答案参考的公开任务。"""
    return {"task_id": "DEV01", "category": "sql", "turns": ["查公司年度收入"],
            "mode": "agent", "endpoint": "/chat"}


def record() -> dict[str, Any]:
    """构造真实执行类可核对的完成记录。"""
    return {"task_id": "DEV01", "arm": "A1", "cache_hit": False,
            "status": "completed", "actual_planner_class": "LangGraphPlanner"}


def budget() -> dict[str, Any]:
    """构造本批次的独立批准预算。"""
    return {"batch_id": "optimization_20261215", "approved": True,
            "max_cost_cny": "1", "max_provider_attempts": 10}


def test_table_metrics_use_all_gold_and_deduplicate_rows() -> None:
    result = table_ranking_metrics(["same-table"] * 12 + ["second"], ["same-table", "second", "missing"], k=2)
    assert result["hit_tables"] == 2 and result["gold_tables"] == 3
    assert result["recall"] == 2 / 3 and result["all_tables_hit"] is False
    assert table_ranking_metrics(["wrong-report"], ["correct-report#t2"])["hit"] == 0


def test_missing_gold_does_not_get_perfect_recall() -> None:
    result = table_ranking_metrics(["table-a"], ["table-a", "table-b"])
    assert result["recall"] == 0.5
    assert table_ranking_metrics([], ["table-b"])["recall"] == 0


@pytest.mark.parametrize("ranked,gold,k", [([], [], 10), ([""], ["gold"], 10), ([], ["gold"], 0)])
def test_table_metrics_reject_invalid_denominators(ranked: list[str], gold: list[str], k: int) -> None:
    with pytest.raises(ValueError, match="invalid_table_ranking"):
        table_ranking_metrics(ranked, gold, k)


def test_actual_backend_fallback_cannot_masquerade_as_configured_group() -> None:
    actual = {**record(), "actual_planner_class": "AgentPlanner"}
    assert "backend_fallback_or_unverified" in validate_execution_records([actual], [actual])


def test_missing_and_duplicate_records_are_both_rejected() -> None:
    first = record()
    second = {**first, "task_id": "DEV02"}
    errors = validate_execution_records([first, second], [first, deepcopy(first)])
    assert errors == ["duplicate_record", "missing_record"]


def test_failed_and_budget_stopped_tasks_remain_in_denominator() -> None:
    tasks = [record(), {**record(), "task_id": "DEV02"}]
    results = [{**tasks[0], "status": "failed"}, {**tasks[1], "status": "budget_not_started"}]
    assert validate_execution_records(tasks, results) == []
    assert len(results) == 2


@pytest.mark.parametrize("cache_hit", [True, None])
def test_cache_hit_or_missing_cache_evidence_blocks_comparison(cache_hit: bool | None) -> None:
    actual = {**record(), "cache_hit": cache_hit}
    assert "cache_not_verified_off" in validate_execution_records([actual], [actual])


@pytest.mark.parametrize("field", ["facts", "source_scope", "expected_answer", "gold_tables"])
def test_public_projection_rejects_private_gold(field: str) -> None:
    with pytest.raises(ValueError, match="gold_or_metadata_leakage"):
        verify_public_tasks([{**public_task(), field: "PRIVATE"}])


def test_public_projection_accepts_multiturn_and_rejects_duplicates() -> None:
    task = {**public_task(), "turns": ["查上年收入", "今年相比增减多少"]}
    verify_public_tasks([task])
    with pytest.raises(ValueError, match="invalid_public_task"):
        verify_public_tasks([task, task])


def test_budget_reserves_whole_next_task_and_accepts_exact_boundary() -> None:
    check_next_task_budget(budget(), "0.75", 8, "0.25", 2)
    with pytest.raises(ValueError, match="insufficient_budget"):
        check_next_task_budget(budget(), "0.76", 8, "0.25", 2)
    with pytest.raises(ValueError, match="insufficient_budget"):
        check_next_task_budget(budget(), "0.75", 9, "0.25", 2)


@pytest.mark.parametrize("update", [
    {"approved": False}, {"batch_id": "retrieval_S2_old"},
    {"max_cost_cny": None}, {"max_cost_cny": "NaN"}, {"max_provider_attempts": True},
])
def test_historical_or_unapproved_or_invalid_budget_cannot_start(update: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="new_batch_budget_not_approved"):
        check_next_task_budget({**budget(), **update}, "0", 0, "0.1", 1)


def test_source_candidate_is_not_certified_when_old_holdout_manifest_does_not_name_it(tmp_path: Path) -> None:
    exposure = {"exact_byte_groups": [
        {"status": "scan_catalog_or_repository_only_requires_review", "paths": ["a.md"], "sha256": "a"},
        {"status": "scan_catalog_or_repository_only_requires_review", "paths": ["b.md"], "sha256": "b"},
    ]}
    result = source_shortlist(exposure, {"sources": [{"markdown_path": "a.md"}]}, tmp_path)
    assert result["subsequently_used_in_old_60"] == 1
    assert result["certified_unseen_documents"] == 0
    assert result["remaining_candidates"][0]["human_confirmation"] is None


def test_preparation_never_overwrites_an_existing_output(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="output_already_exists"):
        prepare_optimization(tmp_path, tmp_path)
