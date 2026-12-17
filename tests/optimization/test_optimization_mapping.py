"""表级评分不得被文件父ID、同值异列或重复行误导。"""

import json
from pathlib import Path
import pickle
from types import SimpleNamespace
from typing import Any

import pytest

from core.source_tables import parse_source_tables
from eval.benchmark_assets import file_sha256, replay_legacy_rows, sha256, table_blocks
from eval.optimization.optimization_mapping import (
    _legacy_cells, build_cached_corpus_sidecar, diagnose_snapshot_gaps,
    map_optimization_gold, map_source_points,
)


CONTENT = (
    "<table><tr><td>指标</td><td>2023A</td><td>2024A</td></tr>"
    "<tr><td>毛利率%</td><td>12%</td><td>13%</td></tr></table>\n"
    "<table><tr><td>指标</td><td>2023A</td><td>2024A</td></tr>"
    "<tr><td>毛利率%</td><td>12%</td><td>13%</td></tr></table>\n正文。"
)


def documents(content: str = CONTENT) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """两个同内容原表共用旧父ID，正确行号仍可区分。"""
    blocks = table_blocks(content, sha256(content.encode("utf-8")))
    _, rows = replay_legacy_rows(content, blocks)
    return [
        {"id": str(index), "payload": {
            "filename": "report.md", "content": row["text"],
            "is_table_row": True, "row_index": index, "parent_id": "report.md_tables",
            "stockName": "合成公司",
        }} for index, row in enumerate(rows)
    ], blocks


def test_legacy_replay_resolves_same_file_different_tables() -> None:
    docs, blocks = documents()
    result = map_source_points(docs, CONTENT, blocks)
    assert len({item["table_id"] for item in result}) == 2
    assert all(item["mapping_status"] == "exact_legacy_replay" for item in result)


def test_ambiguous_text_without_legacy_row_index_never_uses_parent_id() -> None:
    docs, blocks = documents()
    docs[0]["payload"].pop("row_index")
    result = map_source_points(docs[:1], CONTENT, blocks)[0]
    assert result["mapping_status"] == "ambiguous_row_text"
    assert result["table_id"] is None


def test_unique_text_fallback_and_mismatch_are_kept() -> None:
    content = CONTENT.replace("<td>13%</td></tr></table>\n正文", "<td>14%</td></tr></table>\n正文")
    docs, blocks = documents(content)
    docs[0]["payload"]["row_index"] = 999
    docs[1]["payload"]["content"] = "未知行"
    result = map_source_points(docs, content, blocks)
    assert result[0]["mapping_status"] == "unique_normalized_row_text"
    assert result[1]["mapping_status"] == "row_content_or_index_mismatch"
    assert result[1]["table_id"] is None


def test_legacy_gold_requires_matching_metric_period_and_value() -> None:
    grid = parse_source_tables(CONTENT)[0]["grid"]
    task = {"anchor": {"col_index": 2, "row_index": 0}, "metric": "毛利率",
            "period": "2024A", "value": "13"}
    assert _legacy_cells(task, grid)[0]["value_text"] == "13%"
    assert _legacy_cells({**task, "period": "2024E"}, grid) == []
    assert _legacy_cells({**task, "metric": "净利率"}, grid) == []
    assert _legacy_cells({**task, "value": "-13"}, grid) == []


def test_bare_year_matches_year_without_certifying_actuality_or_forecast() -> None:
    content = CONTENT.replace("2024A", "2024")
    grid = parse_source_tables(content)[0]["grid"]
    task = {"anchor": {"col_index": 2, "row_index": 0}, "metric": "毛利率",
            "period": "2024A", "value": "13"}
    result = _legacy_cells(task, grid)
    assert result[0]["actuality_explicit_in_header"] is False
    assert _legacy_cells({**task, "period": "2024E"}, grid) == []


def test_snapshot_sidecar_binds_hash_and_preserves_all_points(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "report.md").write_text(CONTENT, encoding="utf-8", newline="")
    docs, _ = documents()
    docs.append({"id": "prose", "payload": {"filename": "report.md", "content": "正文。"}})
    cache_path = tmp_path / "cache.pkl"
    cache_path.write_bytes(pickle.dumps(SimpleNamespace(docs=docs)))
    digest = file_sha256(cache_path)
    output = tmp_path / "sidecar"
    manifest = build_cached_corpus_sidecar(corpus, cache_path, output, "synthetic")
    assert manifest["cache_sha256"] == digest == file_sha256(cache_path)
    assert manifest["counts"]["points"] == len(docs)
    assert manifest["counts"]["mapped_table_rows"] == len(docs) - 1
    assert manifest["gold_or_task_dataset_read"] is False
    assert manifest["live_index_alignment_verified"] is False
    assert manifest["model_calls"] == manifest["index_mutations"] == 0
    with pytest.raises(ValueError, match="output_already_exists"):
        build_cached_corpus_sidecar(corpus, cache_path, output, "synthetic")


def test_gold_mapping_never_drops_missing_or_ambiguous_gold(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "report.md"
    source.write_text(CONTENT, encoding="utf-8", newline="")
    docs, blocks = documents()
    cache_path = tmp_path / "cache.pkl"
    cache_path.write_bytes(pickle.dumps(SimpleNamespace(docs=docs)))
    sidecar = tmp_path / "sidecar"
    build_cached_corpus_sidecar(corpus, cache_path, sidecar, "synthetic")
    prepared, reviewed = tmp_path / "prepared", tmp_path / "reviewed"
    prepared.mkdir()
    reviewed.mkdir()
    task = {"qid": "DEV", "metric": "毛利率", "period": "2024A", "value": "13",
            "unit": "%", "question": "2024年的毛利率是多少？",
            "anchor": {"row_index": 0, "col_index": 2}, "current_mapping": [{
                "historical_table_id": "report.md#t1",
                "candidate_current_table_id": blocks[0]["table_id"],
                "source_path": str(source.relative_to(tmp_path)),
                "source_sha256": file_sha256(source), "table_raw_sha256": blocks[0]["raw_sha256"],
            }, {"historical_table_id": "missing.md#t9", "candidate_current_table_id": "missing#t9"}]}
    (prepared / "retrieval_development_private.json").write_text(json.dumps({"items": [task]}))
    (reviewed / "holdout_reviewed_private.json").write_text('{"items":[]}')
    (reviewed / "retrieval_gold_reviewed.json").write_text('{"gold_tables":{}}')
    (reviewed / "manifest.json").write_text("{}")
    output = tmp_path / "gold"
    result = map_optimization_gold(tmp_path, prepared, reviewed, sidecar, output)
    assert result["counts"]["development"]["gold_table_instances"] == 2
    assert result["counts"]["development"]["verified_table_instances"] == 1
    assert result["all_table_instances_verified"] is False
    assert result["statuses"]["table_not_in_snapshot_corpus"] == 1
    with pytest.raises(ValueError, match="output_already_exists"):
        map_optimization_gold(tmp_path, prepared, reviewed, sidecar, output)
    (reviewed / "manifest.json").write_text(json.dumps({
        "files_sha256": {"holdout_reviewed_private.json": "changed"},
    }))
    with pytest.raises(ValueError, match="accepted_review_files_changed"):
        map_optimization_gold(tmp_path, prepared, reviewed, sidecar, tmp_path / "changed")


def test_duplicate_snapshot_ids_are_rejected(tmp_path: Path) -> None:
    docs, _ = documents()
    cache_path = tmp_path / "cache.pkl"
    cache_path.write_bytes(pickle.dumps(SimpleNamespace(docs=[docs[0], docs[0]])))
    with pytest.raises(ValueError, match="invalid_or_duplicate_snapshot_points"):
        build_cached_corpus_sidecar(tmp_path, cache_path, tmp_path / "new", "synthetic")


def test_equal_row_from_another_source_cannot_close_target_source_gap(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    target_content = CONTENT + "\n目标来源。"
    (corpus / "target.md").write_text(target_content, encoding="utf-8", newline="")
    (corpus / "other.md").write_text(CONTENT, encoding="utf-8", newline="")
    docs, _ = documents()
    for document in docs:
        document["payload"]["filename"] = "other.md"
    docs.append({"id": "target-prose", "payload": {
        "filename": "target.md", "content": "目标来源。", "is_table_row": False,
    }})
    cache_path = tmp_path / "cache.pkl"
    cache_path.write_bytes(pickle.dumps(SimpleNamespace(docs=docs)))
    sidecar = tmp_path / "sidecar"
    build_cached_corpus_sidecar(corpus, cache_path, sidecar, "synthetic")
    identifier = table_blocks(target_content, sha256(target_content.encode("utf-8")))[0]["table_id"]
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({
        "must_not_be_loaded_by_inference": True, "items": [{
            "status": "cell_or_row_point_missing", "split": "holdout", "task_id": "TEST",
            "table_id": identifier, "table_point_count": 0, "cells": [{
                "point_ids": [], "raw_row_indices": [1], "row_label": "毛利率%",
                "column_header": "2024A", "value_text": "13%",
            }],
        }],
    }), encoding="utf-8")
    output = tmp_path / "audit"
    result = diagnose_snapshot_gaps(sidecar, mapping, output)
    issue = json.loads((output / "gaps_private.json").read_text(encoding="utf-8"))["items"][0]
    assert issue["reason"] == "table_has_no_mapped_rows"
    assert issue["cells"][0]["same_source_equal_row_points"] == []
    assert issue["cells"][0]["other_source_equal_row_count"] > 0
    assert result["all_gold_and_denominators_preserved"] is True
