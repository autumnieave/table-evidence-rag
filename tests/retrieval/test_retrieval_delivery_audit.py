"""历史排序交付审计的来源、行列、单位及金标隔离边界。"""

from copy import deepcopy
import hashlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from core.table_evidence import restore_table_evidence
from eval.retrieval.retrieval_delivery_audit import audit_delivery, cell_visibility, project_delivery, score_delivery
from eval.runner import build_parser


def _fixture() -> tuple[list[dict], dict, dict, dict]:
    document = (
        "图表1：合成估值\n<table><tr><td>指标</td><td>2024A</td><td>2025E</td></tr>"
        "<tr><td>市盈率(倍)</td><td>12.34</td><td>11.11</td></tr>"
        "<tr><td>市净率(倍)</td><td>2.34</td><td>2.11</td></tr></table>"
    )
    hits = restore_table_evidence([{
        "id": "p1", "payload": {
            "source": "合成公司.md", "file_path": "合成公司.md", "stockName": "合成公司",
            "is_table_row": True, "parent_id": "合成公司.md_tables",
            "content": "指标: 市盈率(倍); 2024A: 12.34; 2025E: 11.11",
        },
    }], lambda source: document)
    binding = hits[0]["payload"]["source_table_binding"]
    identifier = binding["source_text_sha256"] + "#t1"
    mapping = {
        "candidate_current_table_id": identifier, "ordinal": 1,
        "source_sha256": binding["source_text_sha256"],
        "table_raw_sha256": binding["table_text_sha256"],
    }
    task = {
        "qid": "DEV01", "question": "合成公司2024年市净率是多少？",
        "stock": "合成公司", "metric": "市净率", "period": "2024A", "unit": "倍",
        "current_mapping": [mapping],
    }
    cell = {
        "data_row_index": 1, "column_index": 1, "row_label": "市净率(倍)",
        "column_header": "2024A", "value_text": "2.34",
    }
    return hits, mapping, task, cell


def _project(hits: list[dict]) -> dict:
    config = SimpleNamespace(
        CITATION_CORPUS_ROOT=None, CITATION_CHECK_ON_QUERY=False,
        RERANK_TOP_N=10, RERANK_OVERSAMPLE=2, GENERATOR_CONTEXT_TOP_N=10,
        RERANK_MAX_PER_FILE=2, EVIDENCE_SELECTION_ENABLED=True, ADAPTIVE_EVIDENCE_ENABLED=False,
        TABLE_RERANK_REPRESENTATION="current",
    )
    result = project_delivery(
        "合成公司2024年市净率是多少？", hits,
        {"whole_table": [{"index": index, "relevance_score": 0.9} for index in range(len(hits))]},
        config,
    )
    for candidate in result["candidates"]:
        binding = candidate.get("binding") or {}
        candidate["frozen_table_id"] = binding.get("source_text_sha256", "") + "#t1"
    return result


def test_parent_reference_and_numeric_substring_are_not_model_evidence() -> None:
    hits, mapping, task, cell = _fixture()
    projected = _project(hits)
    candidate = projected["candidates"][0]
    assert "12.34" in candidate["context"] and "2.34" in candidate["context"]
    assert cell_visibility(candidate, mapping, cell, task)["cell_with_header_visible"] is False
    assert candidate["complete_parent_in_context"] is False
    assert candidate["context_sha256"] == hashlib.sha256(candidate["context"].encode()).hexdigest()


def test_same_table_exact_row_column_and_unit_are_visible() -> None:
    hits, mapping, task, cell = _fixture()
    candidate = _project(hits)["candidates"][0]
    target = {**cell, "data_row_index": 0, "row_label": "市盈率(倍)", "value_text": "12.34"}
    result = cell_visibility(candidate, mapping, target, task)
    assert result["cell_with_header_visible"] and result["entity_metadata_match"]
    assert result["actual_forecast_explicit"] and result["unit_explicit_in_cell_labels"]


@pytest.mark.parametrize("field", ["source_text_sha256", "table_text_sha256", "table_index"])
def test_wrong_source_or_table_cannot_certify_cell(field: str) -> None:
    hits, mapping, task, cell = _fixture()
    candidate = _project(hits)["candidates"][0]
    candidate["binding"][field] = "changed"
    target = {**cell, "data_row_index": 0, "row_label": "市盈率(倍)", "value_text": "12.34"}
    result = cell_visibility(candidate, mapping, target, task)
    assert not result["table_bound"] and not result["cell_with_header_visible"]


def test_whole_parent_requires_complete_original_context() -> None:
    hits, mapping, task, cell = _fixture()
    evidence = hits[0]["payload"]["table_evidence"]
    evidence["projection"] = "whole_parent_preserved"
    hits[0]["payload"]["content"] = evidence["parent_markdown"]
    candidate = _project(hits)["candidates"][0]
    assert cell_visibility(candidate, mapping, cell, task)["cell_with_header_visible"]
    candidate["complete_parent_in_context"] = False
    assert not cell_visibility(candidate, mapping, cell, task)["cell_with_header_visible"]


def test_snapshot_key_value_card_needs_no_synthetic_column_name_or_fiscal_year() -> None:
    hits, mapping, task, cell = _fixture()
    candidate = _project(hits)["candidates"][0]
    candidate["evidence"]["projection"] = "whole_parent_preserved"
    candidate["complete_parent_in_context"] = True
    candidate["context"] = "公司：合成公司\n| A市值(亿元) | 375.18 |"
    target = {**cell, "row_label": "A市值(亿元)", "column_header": "列2", "value_text": "375.18"}
    result = cell_visibility(candidate, mapping, target, {**task, "period": "report_snapshot", "unit": "亿元"})
    assert result["cell_with_header_visible"] and result["snapshot_scope_without_fiscal_period"]
    assert not result["actual_forecast_explicit"] and not result["period_header_visible"]


def test_source_byte_hash_and_decoded_text_hash_are_separately_bound() -> None:
    hits, mapping, task, cell = _fixture()
    candidate = _project(hits)["candidates"][0]
    target = {**cell, "data_row_index": 0, "row_label": "市盈率(倍)", "value_text": "12.34"}
    mapping["decoded_source_sha256"] = mapping["source_sha256"]
    mapping["source_sha256"] = hashlib.sha256(b"raw-file-with-CRLF\r\n").hexdigest()
    assert cell_visibility(candidate, mapping, target, task)["cell_with_header_visible"]
    mapping["decoded_source_sha256"] = "wrong-decoded-source"
    assert not cell_visibility(candidate, mapping, target, task)["cell_with_header_visible"]


def test_units_and_actuality_do_not_follow_from_a_visible_numeric_value() -> None:
    hits, mapping, task, cell = _fixture()
    candidate = _project(hits)["candidates"][0]
    target = {**cell, "data_row_index": 0, "row_label": "市盈率(倍)", "value_text": "12.34"}
    candidate["evidence"]["headers"][1] = "2024"
    candidate["context"] = candidate["context"].replace("2024A", "2024")
    result = cell_visibility(candidate, mapping, {**target, "column_header": "2024"}, {**task, "unit": "百万元"})
    assert result["cell_with_header_visible"]
    assert not result["actual_forecast_explicit"] and not result["unit_explicit_in_cell_labels"]


def test_scorer_distinguishes_table_hit_from_missing_target_row() -> None:
    hits, mapping, task, cell = _fixture()
    projected = _project(hits)
    entry = {"table_id": mapping["candidate_current_table_id"], "cells": [cell]}
    result = score_delivery(projected, task, [entry])["views"]["whole_table"]
    assert result["stages"]["historical_top10"]["table_hit"]
    assert not result["stages"]["after_citation_filter"]["cell_with_header_visible"]
    assert result["diagnosis"] == "selected_table_target_row_not_delivered"


def test_projection_uses_no_gold_and_citation_filter_can_remove_selected_material() -> None:
    hits, mapping, task, cell = _fixture()
    before = deepcopy(hits)
    with patch("pipelines.rag_pipeline.RAGPipeline._filter_citations", return_value=[]):
        projected = _project(hits)
    assert hits == before
    assert projected["views"]["whole_table"]["after_selection"] == [0]
    assert projected["views"]["whole_table"]["after_citation_filter"] == []
    entry = {"table_id": mapping["candidate_current_table_id"], "cells": [cell]}
    result = score_delivery(projected, task, [entry])["views"]["whole_table"]
    assert result["diagnosis"] == "downstream_selection_or_citation_loss"


def test_cli_registers_offline_audit_and_existing_output_is_not_overwritten(tmp_path) -> None:
    args = build_parser().parse_args([
        "retrieval-delivery-audit", "--prepared-dir", "prepared", "--rerank-dir", "rerank",
        "--gold-dir", "gold", "--out-dir", str(tmp_path),
    ])
    assert args.func.__name__ == "cmd_retrieval_delivery_audit"
    with pytest.raises(ValueError, match="new_delivery_audit_output"):
        audit_delivery(tmp_path, tmp_path, tmp_path, tmp_path)


@pytest.mark.parametrize("required_facts,query_rows", [(False, False), (True, False), (False, True), (True, True)])
def test_factorial_policies_share_original_material_and_only_postselection_sees_added_row(
    required_facts: bool, query_rows: bool,
) -> None:
    hits, mapping, task, cell = _fixture()
    original = deepcopy(hits)
    config = SimpleNamespace(
        CITATION_CORPUS_ROOT=None, CITATION_CHECK_ON_QUERY=False,
        RERANK_TOP_N=10, RERANK_OVERSAMPLE=2, GENERATOR_CONTEXT_TOP_N=10,
        RERANK_MAX_PER_FILE=2, EVIDENCE_SELECTION_ENABLED=True, ADAPTIVE_EVIDENCE_ENABLED=False,
        TABLE_RERANK_REPRESENTATION="current", TABLE_REQUIRED_FACTS_ENABLED=required_facts,
        TABLE_QUERY_ROWS_ENABLED=query_rows,
    )
    parent = (
        "图表1：合成估值\n<table><tr><td>指标</td><td>2024A</td><td>2025E</td></tr>"
        "<tr><td>市盈率(倍)</td><td>12.34</td><td>11.11</td></tr>"
        "<tr><td>市净率(倍)</td><td>2.34</td><td>2.11</td></tr></table>"
    )
    views = ("representative", "header_and_hit_row", "whole_table")
    with patch("pipelines.rag_pipeline.read_unique_source", return_value=parent):
        projected = project_delivery(task["question"], hits, {
            view: [{"index": 0, "relevance_score": 0.9}] for view in views
        }, config)
    projected["candidates"][0]["frozen_table_id"] = mapping["candidate_current_table_id"]
    entry = {"table_id": mapping["candidate_current_table_id"], "cells": [cell]}
    scored = score_delivery(projected, task, [entry])
    assert hits == original and "市净率" not in projected["candidates"][0]["context"]
    for view in views:
        stages = scored["views"][view]["stages"]
        assert not stages["historical_top10"]["cell_with_header_visible"]
        assert stages["after_citation_filter"]["cell_with_header_visible"] is query_rows
        assert bool(projected["views"][view]["removed_context_chars"]) is query_rows
        assert projected["views"][view]["added_context_chars"] == 0
        if query_rows:
            candidate = projected["views"][view]["generation_overrides"]["0"]
            candidate["context"] = candidate["context"].replace("| 市净率(倍) | 2.34 | 2.11 |", "市净率(倍) 2.34 2.11")
            assert not cell_visibility(candidate, mapping, cell, task)["cell_with_header_visible"]


def test_cli_registers_factorial_and_previous_baseline_verification() -> None:
    args = build_parser().parse_args([
        "retrieval-delivery-audit", "--prepared-dir", "prepared", "--rerank-dir", "rerank",
        "--gold-dir", "gold", "--out-dir", "output", "--delivery-variants", "--baseline-dir", "old",
    ])
    assert args.delivery_variants and args.baseline_dir == "old"
