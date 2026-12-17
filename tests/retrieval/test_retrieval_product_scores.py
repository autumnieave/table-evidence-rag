"""真实产品独立计分的片段排名、原表绑定、实际生成材料及费用边界。"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from core.evidence_context import build_evidence_context
from core.table_evidence import restore_table_evidence
from eval.benchmark_assets import dump_json, file_sha256
from eval.provider_capture import write_provider_request
from eval.retrieval.retrieval_product_scores import (
    TableCatalog, percentile, provider_costs, rank_metrics, score_capture, score_product,
)
from eval.retrieval.retrieval_product_runtime import sanitize_product_material
from eval.runner import build_parser


def _fixture() -> tuple[dict, dict, list[dict], TableCatalog]:
    text = (
        "图表1：合成估值\n<table><tr><td>指标</td><td>2024A</td><td>2025E</td></tr>"
        "<tr><td>市盈率(倍)</td><td>12.34</td><td>11.11</td></tr>"
        "<tr><td>市净率(倍)</td><td>2.34</td><td>2.11</td></tr></table>"
    )
    original = {"id": 1, "payload": {
        "source": "合成公司.md", "stockName": "合成公司", "is_table_row": True,
        "parent_id": "合成公司.md_tables", "content": "指标: 市盈率(倍); 2024A: 12.34; 2025E: 11.11",
    }}
    hits = restore_table_evidence([original], lambda source: text)
    binding = hits[0]["payload"]["source_table_binding"]
    table_id = binding["source_text_sha256"] + "#t1"
    catalog = TableCatalog([{
        "id": 1, "table_id": table_id,
        "payload_content_sha256": hashlib.sha256(original["payload"]["content"].encode()).hexdigest(),
    }], [{
        "filename": "合成公司.md", "raw_sha256": binding["table_text_sha256"],
        "ordinal": 1, "table_id": table_id,
    }], {"合成公司.md": binding["source_text_sha256"]})
    task = {
        "qid": "DEV01", "question": "合成公司2024年市净率是多少？",
        "stock": "合成公司", "metric": "市净率", "period": "2024A", "unit": "倍",
        "current_mapping": [{
            "candidate_current_table_id": table_id, "ordinal": 1,
            "source_sha256": "raw_file_bytes_differ_from_decoded_text",
            "decoded_source_sha256": binding["source_text_sha256"],
            "table_raw_sha256": binding["table_text_sha256"],
        }],
    }
    cells = [{"table_id": table_id, "cells": [{
        "data_row_index": 1, "column_index": 1, "row_label": "市净率(倍)",
        "column_header": "2024A", "value_text": "2.34",
    }]}]
    documents = [hits[0]["payload"]["content"]]
    ranking = [{"index": 0, "relevance_score": 0.9}]
    reference = {"evidence_id": "R0123456789ab-E1", "paper_path": "合成公司.md"}
    capture = {
        "stages": [
            {"stage": "HybridRetriever.retrieve", "output": [original]},
            {"stage": "rerank", "output": ranking},
            {"stage": "_select_evidence", "arguments": {"args": [
                task["question"], ranking, hits, documents, {}, {},
            ]}, "output": ranking},
            {"stage": "_filter_citations", "arguments": {"args": [[reference]]}, "output": [reference]},
        ],
        "generator_intercepted": True, "actual_generator_arguments": {"contexts": [
            f"[{reference['evidence_id']}]\n" + build_evidence_context(documents[0], hits[0]["payload"]),
        ]},
        "before_generation_ms": 12.0, "before_generation_observed_ms": 14.0,
        "serial_observer_overhead_ms": 2.0,
    }
    return capture, task, cells, catalog


def test_actual_fragment_rank_retains_duplicates_and_unmapped_positions() -> None:
    result = rank_metrics(["other", "other", None, "target"], ["target"], 4)
    assert result["first_gold_candidate_rank"] == 4
    assert result["reciprocal_rank"] == 0.25
    assert not rank_metrics(["other"] * 10 + ["target"], ["target"], 10)["hit"]
    assert result["hit_tables"] == 1


def test_alternative_tables_are_coverage_not_multiple_independent_answers() -> None:
    result = rank_metrics(["target"], ["target", "alternative"], 10)
    assert result["hit"] and not result["all_registered_tables_hit"]
    assert result["gold_tables"] == 2


def test_changed_point_content_or_invalid_binding_cannot_reuse_point_identity() -> None:
    capture, _, _, catalog = _fixture()
    original = deepcopy(capture["stages"][0]["output"][0])
    assert catalog.resolve(original)
    original["payload"]["content"] = "changed"
    assert catalog.resolve(original) is None
    original = deepcopy(capture["stages"][0]["output"][0])
    original["payload"]["source_table_binding"] = {"source_text_sha256": "wrong"}
    assert catalog.resolve(original) is None


def test_valid_table_hash_cannot_be_attached_to_another_source() -> None:
    capture, _, _, catalog = _fixture()
    restored = deepcopy(capture["stages"][2]["arguments"]["args"][2][0])
    assert catalog.resolve(restored)
    restored["payload"]["source"] = "另一家公司.md"
    assert catalog.resolve(restored) is None


def test_table_hit_and_numeric_substring_do_not_prove_target_row_delivery() -> None:
    capture, task, cells, catalog = _fixture()
    result = score_capture(capture, task, cells, catalog)
    assert result["rerank_top10"]["hit"] and result["final_table_hit"]
    assert not result["final_cell_visible"]
    assert result["actual_generator_cell_visible"] is False
    assert result["diagnosis"] == "registered_table_selected_target_cell_not_visible"


def test_projection_and_actual_generator_context_are_checked_together() -> None:
    capture, task, cells, catalog = _fixture()
    payload = capture["stages"][2]["arguments"]["args"][2][0]["payload"]
    evidence = deepcopy(payload["table_evidence"])
    evidence.update(projection="original_rows_with_headers", delivered_rows=[{
        "row_index": 1, "headers": ["指标", "2024A", "2025E"], "cells": ["市净率(倍)", "2.34", "2.11"],
    }])
    document = "| 指标 | 2024A | 2025E |\n| --- | --- | --- |\n| 市净率(倍) | 2.34 | 2.11 |"
    metadata = {"0": {"table_evidence": evidence}}
    capture["stages"].insert(3, {
        "stage": "_project_selected_table_rows", "output": [[document], metadata],
    })
    capture["actual_generator_arguments"]["contexts"] = [
        "[R0123456789ab-E1]\n" + build_evidence_context(document, payload),
    ]
    result = score_capture(capture, task, cells, catalog)
    assert result["final_cell_visible"] and result["actual_generator_cell_visible"]
    capture["actual_generator_arguments"]["contexts"][0] += "\n额外经过规则核验的运算"
    assert score_capture(capture, task, cells, catalog)["final_cell_visible"]
    capture["actual_generator_arguments"]["contexts"][0] = "[R0123456789ab-E1]\n无关文字"
    with pytest.raises(ValueError, match="not_captured_material"):
        score_capture(capture, task, cells, catalog)


def test_redacted_financial_headers_are_recovered_from_bound_source_only(tmp_path: Path) -> None:
    capture, task, cells, catalog = _fixture()
    source = (
        "图表1：合成估值\n<table><tr><td>指标</td><td>2024A</td><td>2025E</td></tr>"
        "<tr><td>市盈率(倍)</td><td>12.34</td><td>11.11</td></tr>"
        "<tr><td>市净率(倍)</td><td>2.34</td><td>2.11</td></tr></table>"
    )
    path = tmp_path / "合成公司.md"
    path.write_text(source, encoding="utf-8")
    catalog.source_paths["合成公司.md"] = path
    payload = capture["stages"][2]["arguments"]["args"][2][0]["payload"]
    payload["table_evidence"]["headers"] = "[REDACTED]"
    target = deepcopy(cells)
    target[0]["cells"][0].update(data_row_index=0, row_label="市盈率(倍)", value_text="12.34")
    result = score_capture(capture, task, target, catalog)
    assert result["final_cell_visible"]
    assert payload["table_evidence"]["headers"] == "[REDACTED]"
    assert not score_capture(capture, task, cells, catalog)["final_cell_visible"]
    payload["table_evidence"]["cells"][1] = "999"
    with pytest.raises(ValueError, match="redacted_row_not_verified"):
        score_capture(capture, task, target, catalog)


def test_redacted_headers_cannot_be_inferred_from_gold_or_parent_reference() -> None:
    capture, task, cells, catalog = _fixture()
    payload = capture["stages"][2]["arguments"]["args"][2][0]["payload"]
    payload["table_evidence"]["headers"] = "[REDACTED]"
    with pytest.raises(ValueError, match="headers_not_recoverable"):
        score_capture(capture, task, cells, catalog)


def test_capture_keeps_financial_columns_but_redacts_http_headers_and_keys() -> None:
    original = {
        "headers": {"Authorization": "credential"},
        "table_evidence": {
            "projection": "original_rows_with_headers", "headers": ["指标", "2024A"], "cells": [],
            "delivered_rows": [{"row_index": 1, "headers": ["指标", "2024A"], "cells": ["净利率", "13"]}],
        },
        "api_key": "credential",
    }
    result = sanitize_product_material(original)
    assert result["headers"] == "[REDACTED]" and result["api_key"] == "[REDACTED]"
    assert result["table_evidence"]["headers"] == ["指标", "2024A"]
    assert result["table_evidence"]["delivered_rows"][0]["headers"] == ["指标", "2024A"]
    assert original["headers"] == {"Authorization": "credential"}


def test_deterministic_result_is_not_an_actual_generator_input() -> None:
    capture, task, cells, catalog = _fixture()
    capture["generator_intercepted"] = False
    capture["actual_generator_arguments"] = None
    capture["deterministic_result"] = {"calculation_contract": {"version": "point_v1"}}
    result = score_capture(capture, task, cells, catalog)
    assert result["actual_generator_cell_visible"] is None
    assert result["deterministic_contract"] == "point_v1"


def test_citation_removal_can_remove_a_previously_retrieved_target() -> None:
    capture, task, cells, catalog = _fixture()
    capture["stages"][-1]["output"] = []
    capture["actual_generator_arguments"] = None
    capture["generator_intercepted"] = False
    result = score_capture(capture, task, cells, catalog)
    assert result["rerank_top10"]["hit"] and not result["final_table_hit"]
    assert result["diagnosis"] == "selection_or_citation_loss"


def test_unknown_reference_cannot_be_attached_to_selected_material() -> None:
    capture, task, cells, catalog = _fixture()
    capture["stages"][-1]["output"] = [{"evidence_id": "unknown"}]
    with pytest.raises(ValueError, match="unknown_final_reference"):
        score_capture(capture, task, cells, catalog)


def test_empty_latency_is_missing_and_percentile_uses_linear_interpolation() -> None:
    assert percentile([], 0.95) is None
    assert percentile([10.0, 20.0], 0.95) == 19.5


def test_provider_cost_is_usage_based_and_artifacts_must_align(tmp_path: Path) -> None:
    payload = {"model": "qwen-flash", "max_tokens": 256}
    usage = {
        "call_id": "call1", "trace_id": "case1", "case_id": "case1", "role": "filter",
        "model": "qwen-flash", "http_status": 200,
        "usage": {"prompt_tokens": 100, "completion_tokens": 10},
    }
    write_provider_request(tmp_path / "provider_requests", payload, usage)
    dump_json(tmp_path / "provider_usage/call1.json", usage)
    response = {
        "call_id": "call1", "case_id": "case1", "role": "filter", "http_status": 200,
        "response_json": {"usage": usage["usage"]},
    }
    dump_json(tmp_path / "provider_responses/call1.json", response)
    prices = {"models": {"qwen-flash": {"conservative_per_million": {"input": 1.2, "output": 12}}}}
    result = provider_costs(tmp_path, prices)
    assert result["usage_list_price_estimate_cny"] == "0.00024"
    response["response_json"]["usage"] = {"prompt_tokens": 999}
    (tmp_path / "provider_responses/call1.json").write_text(json.dumps(response), encoding="utf-8")
    with pytest.raises(ValueError, match="artifacts_not_aligned"):
        provider_costs(tmp_path, prices)


def test_tampered_raw_artifact_is_rejected_before_gold_loading(tmp_path: Path) -> None:
    run = tmp_path / "prepared/approved_product"
    dump_json(run / "summary.json", {"status": "product_collected"})
    dump_json(run / "manifest.json", {"files_sha256": {"summary.json": file_sha256(run / "summary.json")}})
    (run / "summary.json").write_text(json.dumps({"status": "changed"}), encoding="utf-8")
    with pytest.raises(ValueError, match="result_manifest_changed"):
        score_product(run.parent, tmp_path / "gold-does-not-exist", tmp_path / "new-output")


def test_score_cli_is_offline_and_refuses_existing_output(tmp_path: Path) -> None:
    args = build_parser().parse_args([
        "retrieval-product-score", "--prepared-dir", "prepared", "--gold-dir", "gold",
        "--out-dir", str(tmp_path),
    ])
    assert args.func.__name__ == "cmd_retrieval_product_scores"
    with pytest.raises(ValueError, match="new_product_score_output_required"):
        score_product(tmp_path, tmp_path, tmp_path)
