"""真实候选排名、来源身份与缺失口径的离线回归。"""

from copy import deepcopy

import pytest

from eval.benchmark_assets import sha256
from eval.pipeline.pipeline_retrieval_audit import (
    STAGES, context_source, gold_mapping_gaps, ranked_context_sources,
    source_rank_metrics, summarize_source_metrics, verified_candidate_sources,
)


def test_duplicate_sources_keep_original_candidate_positions() -> None:
    ranked = ["other.md"] * 9 + ["target.md"]
    metrics = source_rank_metrics(ranked, {"target.md"})
    assert metrics["hit"] is True
    assert metrics["first_relevant_rank_within_cutoff"] == 10
    assert metrics["reciprocal_rank"] == 0.1
    assert source_rank_metrics(["other.md"] + ranked, {"target.md"})["hit"] is False


def test_any_source_hit_does_not_mean_all_sources_or_answer_success() -> None:
    metrics = source_rank_metrics(["first.md"], {"first.md", "second.md"})
    assert metrics["hit"] is True
    assert metrics["all_sources"] is False
    assert metrics["covered_sources"] == ["first.md"]


def test_missing_ranking_is_unknown_but_recorded_empty_ranking_is_miss() -> None:
    missing = source_rank_metrics(None, {"target.md"})
    empty = source_rank_metrics([], {"target.md"})
    assert missing["hit"] is None
    assert missing["reciprocal_rank"] is None
    assert empty["available"] is True
    assert empty["hit"] is False
    assert empty["reciprocal_rank"] == 0


def test_context_source_uses_metadata_and_rejects_report_name_in_body() -> None:
    document = "【公司：公司甲｜代码：1｜报告：source.md】\n引用target.md"
    assert context_source(document, {"source.md", "target.md"}) == "source.md"
    with pytest.raises(ValueError, match="source_prefix"):
        context_source("正文\n【报告：target.md】", {"target.md"})
    with pytest.raises(ValueError, match="source_prefix"):
        context_source("【报告：unknown.md】", {"source.md"})


def test_rerank_uses_output_order_and_verifies_input_binding() -> None:
    inputs = ["【报告：first.md】\n甲", "【报告：second.md】\n乙"]
    record = {
        "parent_expanded_rerank_inputs": inputs,
        "rerank_outputs": [
            {"index": 1, "document": inputs[1]}, {"index": 0, "document": inputs[0]},
        ],
    }
    assert ranked_context_sources(record, {"first.md", "second.md"}) == ["second.md", "first.md"]
    record["rerank_outputs"][0]["index"] = 0
    with pytest.raises(ValueError, match="binding_mismatch"):
        ranked_context_sources(record, {"first.md", "second.md"})


@pytest.mark.parametrize("index", [-1, True, 2])
def test_rerank_rejects_invalid_indices(index: int) -> None:
    record = {
        "parent_expanded_rerank_inputs": ["【报告：source.md】"],
        "rerank_outputs": [{"index": index, "document": "【报告：source.md】"}],
    }
    with pytest.raises(ValueError, match="binding_mismatch"):
        ranked_context_sources(record, {"source.md"})


def test_candidate_binding_allows_text_sanitization_but_not_source_substitution() -> None:
    candidate = {"id": 1, "payload": {"filename": "source.md", "content": "原始内容"}}
    point = {
        "filename": "source.md", "payload_content_sha256": sha256("原始内容".encode()),
        "mapping_status": "exact_prose_substring",
    }
    filtered = deepcopy(candidate)
    filtered["payload"]["content"] = "清洗后内容"
    record = {STAGES[0]: [candidate], STAGES[1]: [filtered]}
    ranked, counts = verified_candidate_sources(record, {"1": point})
    assert ranked[STAGES[1]] == ["source.md"]
    assert counts["exact_prose_substring"] == 1
    filtered["payload"]["filename"] = "target.md"
    with pytest.raises(ValueError, match="filtered_candidate_source"):
        verified_candidate_sources(record, {"1": point})
    candidate["payload"]["content"] = "篡改原文"
    with pytest.raises(ValueError, match="raw_candidate_point"):
        verified_candidate_sources(record, {"1": point})


def test_summary_does_not_turn_missing_a3_into_zero_percent() -> None:
    rows = [
        {"arm": arm, "task_id": "HOLD01", **{
            stage: source_rank_metrics(None if arm == "A3" else [], {"target.md"})
            for stage in STAGES
        }} for arm in ("A0", "A1", "A2", "A3")
    ]
    groups = summarize_source_metrics(rows)
    assert groups[0]["source_hit_at_10"] == 0
    assert groups[-1]["source_hit_at_10"] is None
    assert groups[-1]["source_mrr_at_10"] is None
    assert groups[-1]["missing_task_ids"] == ["HOLD01"]
    assert groups[-1]["expected_tasks"] == 1


def test_unique_table_candidate_is_not_certified_gold() -> None:
    support = {
        "source_id": "I01", "status": "unique_table_candidate_pdf_value_present",
        "entity_metric_period_cell_verified": False,
        "candidates": [{"table_id": "source-sha#t1"}],
    }
    mapping = {"items": [{"task_id": "HOLD01", "facts": [{"fact_id": "F01", "supports": [support]}]}]}
    gaps = gold_mapping_gaps(mapping, {"HOLD01"})
    assert len(gaps) == 1
    assert gaps[0]["entity_metric_period_cell_verified"] is False
    with pytest.raises(ValueError, match="task_matrix"):
        gold_mapping_gaps(mapping, {"HOLD01", "HOLD02"})


def test_period_context_and_derived_results_are_not_missing_source_value_cells() -> None:
    mapping = {"items": [{"task_id": "HOLD01", "facts": [{
        "fact_id": "F03", "supports": [
            {"support_role": "derived_input"}, {"support_role": "period_context"},
        ],
    }]}]}
    assert gold_mapping_gaps(mapping, {"HOLD01"}) == []
