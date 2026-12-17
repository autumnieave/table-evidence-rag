"""用历史排序诊断表格事实交付，投影阶段与开发金标计分严格分开。"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import copy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle
import re
from typing import Any
from unittest.mock import patch

from config.rag_config import RAGConfig
from core.source_tables import parse_source_tables
from core.table_evidence import _markdown_row
from eval.benchmark_assets import dump_json, file_sha256
from eval.optimization.optimization_binding import implementation_hashes
from eval.optimization.optimization_results import verify_files
from eval.retrieval.retrieval_representation_comparison import validate_ranking, verify_prepared_source
from eval.retrieval.retrieval_routes import deny_network
from pipelines.citation_validator import CitationValidator
from pipelines.rag_pipeline import RAGPipeline
from utils.observability import RequestTrace, reset_trace, set_trace


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _compact(value: Any) -> str:
    return re.sub(r"\s+", "", str(value)).casefold()


def project_delivery(
    query: str, hits: list[dict[str, Any]], rankings: dict[str, list[dict[str, Any]]],
    config: Any,
) -> dict[str, Any]:
    """只用问题、候选及历史排序运行产品后置选择和引用过滤，不接收金标。"""
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = config
    pipeline.citation_validator = CitationValidator(corpus_root=config.CITATION_CORPUS_ROOT)
    documents = [hit["payload"]["content"] for hit in hits]
    contexts = pipeline._build_candidate_contexts(hits, documents, {}, {})
    candidates = []
    for index, (hit, context) in enumerate(zip(hits, contexts)):
        payload = hit["payload"]
        evidence = payload.get("table_evidence") or {}
        candidates.append({
            "index": index, "point_id": str(hit["id"]), "context": context,
            "context_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
            "source": payload.get("source"), "stock_name": payload.get("stock_name") or payload.get("stockName"),
            "binding": payload.get("source_table_binding"),
            "evidence": {key: evidence.get(key) for key in (
                "projection", "row_index", "headers", "cells",
            )},
            "parent_only_sha256": hashlib.sha256(
                str(evidence.get("parent_markdown") or "").encode("utf-8"),
            ).hexdigest(),
            "complete_parent_in_context": bool(evidence.get("parent_markdown")) and (
                str(evidence["parent_markdown"]) in context
            ),
        })
    views = {}
    for view, ranking in rankings.items():
        supplied = ranking[:config.RERANK_TOP_N * config.RERANK_OVERSAMPLE]
        trace = RequestTrace("offline-table-delivery", mode="rag")
        token = set_trace(trace)
        try:
            selected = pipeline._select_evidence(query, supplied, hits, documents, {}, {})
            delivered_docs, metadata = pipeline._project_selected_table_rows(
                query, hits, documents, {}, {}, selected,
            )
        finally:
            reset_trace(token)
        delivered_contexts = pipeline._build_candidate_contexts(hits, delivered_docs, metadata, {})
        generation_overrides = {}
        for index, meta in metadata.items():
            evidence = meta["table_evidence"]
            context = delivered_contexts[index]
            generation_overrides[str(index)] = {
                **candidates[index], "context": context,
                "context_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
                "evidence": {key: evidence.get(key) for key in (
                    "projection", "row_index", "headers", "cells", "delivered_rows",
                )},
            }
        references = [
            {**pipeline._build_reference_for_doc(item["index"], hits, delivered_docs, metadata),
             "evidence_id": str(item["index"])}
            for item in selected
        ]
        filtered = pipeline._filter_citations(references, verbose=False)
        views[view] = {
            "historical_top10": [item["index"] for item in ranking[:10]],
            "supplied_top20": [item["index"] for item in supplied],
            "after_selection": [item["index"] for item in selected],
            "after_citation_filter": [int(item["evidence_id"]) for item in filtered],
            "generation_overrides": generation_overrides,
            "added_context_chars": sum(
                max(0, len(delivered_contexts[item["index"]]) - len(contexts[item["index"]])) for item in selected
            ),
            "removed_context_chars": sum(
                max(0, len(contexts[item["index"]]) - len(delivered_contexts[item["index"]])) for item in selected
            ),
            "selected_context_chars": sum(len(delivered_contexts[item["index"]]) for item in selected),
            "selection_details": selected,
            "delivery_audits": trace.extra.get("table_delivery_runs", []),
            "citation_statuses": dict(Counter(
                (item.get("citation") or {}).get("status", "check_disabled") for item in filtered
            )),
        }
    return {"query": query, "candidates": candidates, "views": views}


def cell_visibility(
    candidate: dict[str, Any], mapping: dict[str, Any], cell: dict[str, Any],
    task: dict[str, Any],
) -> dict[str, Any]:
    """要求同一原表、行列及原值一致；不以数字子串或引用父表认证事实入模。"""
    binding = candidate.get("binding") or {}
    evidence = candidate["evidence"]
    bound = (
        binding.get("source_text_sha256") == mapping.get("decoded_source_sha256", mapping["source_sha256"])
        and binding.get("table_text_sha256") == mapping["table_raw_sha256"]
        and binding.get("table_index") == mapping["ordinal"] - 1
    )
    projection = evidence.get("projection")
    column = cell["column_index"]
    text = _compact(candidate["context"])
    if projection in {"original_row_with_headers", "original_rows_with_headers"}:
        rows = (evidence.get("delivered_rows") or []) if projection == "original_rows_with_headers" else [evidence]
        delivered = any(
            row_evidence.get("row_index") == cell["data_row_index"]
            and column < min(len(row), len(headers))
            and row[column] == cell["value_text"]
            and headers[column] == cell["column_header"]
            and bool(row) and row[0] == cell["row_label"]
            and all(_compact(value) in text for value in (row[0], row[column], headers[column]))
            and (
                projection == "original_row_with_headers"
                or (_compact(_markdown_row(row)) in text and _compact(_markdown_row(headers)) in text)
            )
            for row_evidence in rows
            for row, headers in [(row_evidence.get("cells") or [], row_evidence.get("headers") or [])]
        )
    elif projection == "whole_parent_preserved":
        labels = ("row_label", "value_text") if task["period"] == "report_snapshot" else (
            "row_label", "column_header", "value_text",
        )
        delivered = candidate.get("complete_parent_in_context", False) and all(
            _compact(cell[key]) in text for key in labels
        )
    else:
        delivered = False
    visible = bound and delivered
    unit_terms = {
        "%": ("%", "％", "百分比"), "倍": ("倍",),
        "百万元": ("百万元", "百万人民币", "人民币百万"),
        "亿元": ("亿元",), "元/股": ("元/股", "每股收益(元)", "eps(元)"),
    }.get(task["unit"], (task["unit"],))
    local_unit = _compact(cell["row_label"] + "|" + cell["column_header"])
    return {
        "table_bound": bound, "cell_with_header_visible": visible,
        "entity_metadata_match": candidate.get("stock_name") == task["stock"],
        "entity_literal_visible": _compact(task["stock"]) in text,
        "period_header_visible": visible and _compact(cell["column_header"]) in text,
        "actual_forecast_explicit": visible and bool(re.search(r"20\d{2}[AE]", cell["column_header"], re.I)),
        "snapshot_scope_without_fiscal_period": visible and task["period"] == "report_snapshot",
        "unit_explicit_in_cell_labels": visible and any(_compact(term) in local_unit for term in unit_terms),
        "unit_literal_in_context": visible and any(_compact(term) in text for term in unit_terms),
        "unit_check_is_literal_not_semantic_certification": True,
        "projection": projection or "unbound",
    }


def score_delivery(
    projected: dict[str, Any], task: dict[str, Any], cells: list[dict[str, Any]],
) -> dict[str, Any]:
    """独立对已经冻结的开发投影计分；备选同值原表不作为多个必答事实。"""
    by_id = {
        mapping["candidate_current_table_id"]: mapping for mapping in task["current_mapping"]
    }
    candidates = projected["candidates"]
    details = []
    for entry in cells:
        if len(entry["cells"]) != 1:
            raise ValueError("one_verified_target_cell_per_development_table_required")
        cell = entry["cells"][0]
        matching = [candidate for candidate in candidates if candidate["frozen_table_id"] == entry["table_id"]]
        mapping = by_id[entry["table_id"]]
        observed = [
            {"index": candidate["index"], **cell_visibility(candidate, mapping, cell, task)}
            for candidate in matching
        ]
        details.append({
            "table_id": entry["table_id"], "target": cell,
            "source_file_sha256": mapping["source_sha256"],
            "decoded_source_sha256": mapping.get("decoded_source_sha256", mapping["source_sha256"]),
            "in_pool": bool(matching), "observed": observed,
        })
    views = {}
    for view, selection in projected["views"].items():
        stages = {}
        for stage in ("historical_top10", "after_selection", "after_citation_filter"):
            indices = set(selection[stage])
            stage_details = details
            if stage != "historical_top10" and selection.get("generation_overrides"):
                stage_details = []
                for detail in details:
                    observed = [
                        {"index": candidate["index"], **cell_visibility(
                            selection["generation_overrides"].get(str(candidate["index"]), candidate),
                            by_id[detail["table_id"]], detail["target"], task,
                        )}
                        for candidate in candidates if candidate["frozen_table_id"] == detail["table_id"]
                    ]
                    stage_details.append({**detail, "observed": observed})
            selected_tables = [
                detail for detail in stage_details
                if any(item["index"] in indices for item in detail["observed"])
            ]
            visible = [
                item for detail in stage_details for item in detail["observed"]
                if item["index"] in indices and item["cell_with_header_visible"]
            ]
            stages[stage] = {
                "table_hit": bool(selected_tables), "selected_registered_tables": len(selected_tables),
                "cell_with_header_visible": bool(visible),
                "visible_registered_table_cells": len(visible),
                "entity_metadata_match": any(item["entity_metadata_match"] for item in visible),
                "actual_forecast_explicit": any(item["actual_forecast_explicit"] for item in visible),
                "snapshot_scope_without_fiscal_period": any(item["snapshot_scope_without_fiscal_period"] for item in visible),
                "unit_explicit_in_cell_labels": any(item["unit_explicit_in_cell_labels"] for item in visible),
                "unit_literal_in_context": any(item["unit_literal_in_context"] for item in visible),
            }
        final = stages["after_citation_filter"]
        reason = (
            "visible_cell_requires_separate_unit_actuality_review" if final["cell_with_header_visible"]
            else "selected_table_target_row_not_delivered" if final["table_hit"]
            else "downstream_selection_or_citation_loss" if stages["historical_top10"]["table_hit"]
            else "historical_ranking_below_top10" if any(detail["in_pool"] for detail in details)
            else "target_table_absent_from_pool"
        )
        views[view] = {"stages": stages, "diagnosis": reason}
    return {
        "task_id": task["qid"], "question": task["question"],
        "metric": task["metric"], "period": task["period"], "unit": task["unit"],
        "tables": details, "views": views,
    }


def _summarize_views(projections: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        view: {
            "stages": {
                stage: {
                    key + "_tasks": sum(row["views"][view]["stages"][stage][key] for row in rows)
                    for key in (
                        "table_hit", "cell_with_header_visible", "entity_metadata_match",
                        "actual_forecast_explicit", "snapshot_scope_without_fiscal_period",
                        "unit_explicit_in_cell_labels", "unit_literal_in_context",
                    )
                } for stage in ("historical_top10", "after_selection", "after_citation_filter")
            },
            "diagnoses": dict(Counter(row["views"][view]["diagnosis"] for row in rows)),
            "added_context_chars": sum(item["views"][view]["added_context_chars"] for item in projections),
            "removed_context_chars": sum(item["views"][view]["removed_context_chars"] for item in projections),
            "maximum_selected_context_chars": max(item["views"][view]["selected_context_chars"] for item in projections),
            "projection_reasons": dict(Counter(
                candidate["reason"] for item in projections
                for audit in item["views"][view]["delivery_audits"] for candidate in audit["items"]
            )),
        } for view in projections[0]["views"]
    }


def _compare_baseline(projections: list[dict[str, Any]], baseline: Path) -> None:
    verify_files(baseline, _read(baseline / "manifest.json"))
    previous = _read(baseline / "projected_materials.json")["items"]
    current = [item for item in projections if item.get("policy") == "baseline"]
    if len(previous) != len(current):
        raise ValueError("previous_delivery_baseline_denominator_changed")
    for old, new in zip(previous, current):
        if (old["task_id"], old["query"], old["candidates"]) != (new["task_id"], new["query"], new["candidates"]):
            raise ValueError("previous_delivery_baseline_material_changed")
        for view, selection in old["views"].items():
            if any(selection[key] != new["views"][view][key] for key in selection):
                raise ValueError("previous_delivery_baseline_selection_changed")


def audit_delivery(
    prepared: Path, rerank: Path, gold_dir: Path, output: Path, *,
    delivery_variants: bool = False, baseline_dir: Path | None = None,
) -> dict[str, Any]:
    """验证冻结原件、投影历史排序，再独立读取开发金标；不执行模型或留出。"""
    if output.exists():
        raise ValueError("new_delivery_audit_output_required")
    with deny_network() as network:
        cases = verify_prepared_source(prepared)
        run = rerank / "approved_representation"
        verify_files(run, _read(run / "manifest.json"))
        binding = _read(prepared / "binding.json")
        search = Path(binding["pool_source_binding"])
        search_binding = _read(search / "binding.json")
        search_run = search / "approved_search"
        verify_files(search_run, _read(search_run / "manifest.json"))
        sidecar = Path(search_binding["sidecar"])
        side_manifest = _read(sidecar / "manifest.json")
        cache = Path(side_manifest["cache_path"])
        if file_sha256(cache) != side_manifest["cache_sha256"]:
            raise ValueError("delivery_cache_changed")
        with cache.open("rb") as stream:
            points = {str(item["id"]): item for item in pickle.load(stream).docs}
        source_by_name = {item["filename"]: item for item in side_manifest["sources"]}
        if len(source_by_name) != len(side_manifest["sources"]):
            raise ValueError("delivery_source_filenames_not_unique")
        source_texts = {}

        @lru_cache(maxsize=None)
        def tables_for_text(text: str) -> list[dict[str, Any]]:
            return parse_source_tables(text)

        def read_source(source: str, validator: Any) -> str:
            filename = source.replace("\\", "/").rsplit("/", 1)[-1]
            if source not in source_texts:
                item = source_by_name[filename]
                path = Path(item["path"])
                if file_sha256(path) != item["sha256"]:
                    raise ValueError("delivery_original_source_changed")
                source_texts[source] = path.read_text(encoding="utf-8")
            return source_texts[source]

        records = {(item["task_id"], item["view"]): item for item in _read(run / "records.json")["items"]}
        searches = {item["task_id"]: item for item in _read(search_run / "records.json")["items"]}
        config = RAGConfig()
        config.TABLE_RERANK_REPRESENTATION = "whole_table"
        config.TABLE_REQUIRED_FACTS_ENABLED = False
        config.TABLE_QUERY_ROWS_ENABLED = False
        policies = {
            "baseline": (False, False), "required_facts_only": (True, False),
            "query_rows_only": (False, True), "combined": (True, True),
        } if delivery_variants else {"baseline": (False, False)}
        projector = RAGPipeline.__new__(RAGPipeline)
        projector.config, projector.citation_validator = config, object()
        projections = []
        with patch("pipelines.rag_pipeline.read_unique_source", side_effect=read_source), patch(
            "core.table_evidence.parse_source_tables", side_effect=tables_for_text,
        ), patch(
            "core.table_delivery.parse_source_tables", side_effect=tables_for_text,
        ):
            for case in cases:
                result = _read(search_run / searches[case["task_id"]]["trace_id"] / "result.json")
                pool = result["arms"]["exact"]["candidate_pool"]
                table_ids = [item["table_id"] for item in pool]
                if result["query"] != case["query"] or table_ids != case["views"]["whole_table"]["table_ids"]:
                    raise ValueError("delivery_frozen_candidate_identity_changed")
                hits = [points[item["representative_point_id"]] for item in pool]
                if any(hit["payload"]["content"] != item["content"] for hit, item in zip(hits, pool)):
                    raise ValueError("delivery_frozen_candidate_row_changed")
                rankings = {}
                for view in case["views"]:
                    record = records[(case["task_id"], view)]
                    folder = run / record["folder"]
                    request = _read(folder / "input.json")
                    if (
                        record["status"] != "completed" or request["table_ids"] != table_ids
                        or request["payload"]["input"] != {
                            "query": case["query"], "documents": case["views"][view]["documents"],
                        }
                    ):
                        raise ValueError("delivery_historical_rerank_input_changed")
                    rankings[view] = _read(folder / "raw_rerank.json")["results"]
                    validate_ranking(rankings[view], table_ids)
                restored = projector._restore_candidate_table_evidence(hits)
                for policy, (required_facts, query_rows) in policies.items():
                    policy_config = copy(config)
                    policy_config.TABLE_REQUIRED_FACTS_ENABLED = required_facts
                    policy_config.TABLE_QUERY_ROWS_ENABLED = query_rows
                    projected = project_delivery(case["query"], restored, rankings, policy_config)
                    for candidate, identifier in zip(projected["candidates"], table_ids):
                        candidate["frozen_table_id"] = identifier
                    projections.append({"task_id": case["task_id"], "policy": policy, **projected})

        output.mkdir(parents=True)
        dump_json(output / "projected_materials.json", {"gold_used_by_projection": False, "items": projections})
        if baseline_dir is not None:
            _compare_baseline(projections, baseline_dir)
        verify_files(gold_dir, _read(gold_dir / "manifest.json"))
        gold = {item["qid"]: item for item in _read(gold_dir / "retrieval_development_revised_private.json")["items"]}
        mappings = [
            item for item in _read(gold_dir / "revised_cell_mapping_private.json")["items"]
            if item["split"] == "development"
        ]
        if set(gold) != {item["task_id"] for item in projections} or len(mappings) != 28:
            raise ValueError("delivery_development_denominator_changed")
        for task in gold.values():
            for mapping in task["current_mapping"]:
                tables = tables_for_text(read_source(mapping["source_path"], None))
                table = next(table for table in tables if table["binding"]["table_index"] == mapping["ordinal"] - 1)
                if (
                    file_sha256(Path(mapping["source_path"])) != mapping["source_sha256"]
                    or table["binding"]["table_text_sha256"] != mapping["table_raw_sha256"]
                ):
                    raise ValueError("delivery_scoring_original_table_changed")
                mapping["decoded_source_sha256"] = table["binding"]["source_text_sha256"]
                entries = [
                    item for item in mappings
                    if item["task_id"] == task["qid"] and item["table_id"] == mapping["candidate_current_table_id"]
                ]
                if len(entries) != 1 or len(entries[0]["cells"]) != 1:
                    raise ValueError("delivery_verified_development_cell_required")
                cell = entries[0]["cells"][0]
                grid = table["grid"]
                if (
                    grid.rows[cell["data_row_index"]][cell["column_index"]] != cell["value_text"]
                    or grid.rows[cell["data_row_index"]][0] != cell["row_label"]
                    or grid.headers[cell["column_index"]] != cell["column_header"]
                ):
                    raise ValueError("delivery_scoring_cell_coordinates_changed")
        rows = [
            {"policy": item["policy"], **score_delivery(item, gold[item["task_id"]], [
                entry for entry in mappings if entry["task_id"] == item["task_id"]
            ])} for item in projections
        ]
        summary = {
            "status": "historical_order_conditional_delivery_audited",
            "tasks": len(gold), "registered_alternative_tables": len(mappings),
            "candidate_instances": sum(len(item["candidates"]) for item in projections if item["policy"] == "baseline"),
            "policy_material_instances": sum(len(item["candidates"]) for item in projections),
            "scope": "frozen_unique_table_pool_and_old_rankings_through_current_restoration_selection_citation",
            "views": _summarize_views(
                [item for item in projections if item["policy"] == "baseline"],
                [item for item in rows if item["policy"] == "baseline"],
            ),
            "policies": {
                policy: {
                    "required_facts": settings[0], "query_rows": settings[1],
                    "views": _summarize_views(
                        [item for item in projections if item["policy"] == policy],
                        [item for item in rows if item["policy"] == policy],
                    ),
                    "changes_from_baseline": {
                        view: {
                            label: [
                                row["task_id"] for row in rows if row["policy"] == policy
                                and row["views"][view]["stages"]["after_citation_filter"]["cell_with_header_visible"] is expected
                                and next(
                                    base for base in rows
                                    if base["policy"] == "baseline" and base["task_id"] == row["task_id"]
                                )["views"][view]["stages"]["after_citation_filter"]["cell_with_header_visible"] is not expected
                            ] for label, expected in (("gained", True), ("lost", False))
                        } for view in projections[0]["views"]
                    },
                } for policy, settings in policies.items()
            },
            "previous_baseline_reproduced": baseline_dir is not None,
            "configuration": {name: getattr(config, name) for name in (
                "RERANK_TOP_N", "RERANK_OVERSAMPLE", "GENERATOR_CONTEXT_TOP_N", "RERANK_MAX_PER_FILE",
                "EVIDENCE_SELECTION_ENABLED", "EVIDENCE_MIN_RERANK_SCORE",
                "CITATION_CHECK_ON_QUERY", "CITATION_FILTER_MISSING", "CITATION_FILTER_ZERO_HIT",
                "TABLE_QUERY_ROWS_MAX_ADDED_CHARS", "TABLE_QUERY_ROWS_TOTAL_ADDED_CHARS",
                "TABLE_QUERY_ROWS_MAX_CONTEXT_CHARS",
            )},
            "provider_calls": 0, "network_attempts": len(network),
            "gold_used_by_projection": False, "gold_used_by_offline_scorer": True,
            "live_product_retrieval_or_rerank": False, "parent_aggregation_replayed": False,
            "specialized_recovery_or_adaptive_replayed": False, "answer_generation_executed": False,
            "answer_accuracy": None, "product_hit10": None, "comparable_p95_ms": None,
            "holdout_executed_or_scored": False, "product_defaults_changed": False,
        }
        dump_json(output / "per_task.json", {"items": rows})
        dump_json(output / "summary.json", summary)
        dump_json(output / "manifest.json", {
            "inputs_sha256": {str(path.resolve()): file_sha256(path) for path in [
                prepared / "manifest.json", run / "manifest.json",
                search_run / "manifest.json", sidecar / "manifest.json", gold_dir / "manifest.json",
                *([baseline_dir / "manifest.json"] if baseline_dir is not None else []),
            ]},
            "implementation_sha256": implementation_hashes(),
            "files_sha256": {name: file_sha256(output / name) for name in (
                "projected_materials.json", "per_task.json", "summary.json",
            )},
        })
    return summary


def cmd_retrieval_delivery_audit(args: argparse.Namespace) -> int:
    """统一离线评测入口，输出条件性事实可见性诊断。"""
    result = audit_delivery(
        Path(args.prepared_dir), Path(args.rerank_dir), Path(args.gold_dir), Path(args.out_dir),
        delivery_variants=getattr(args, "delivery_variants", False),
        baseline_dir=Path(args.baseline_dir) if getattr(args, "baseline_dir", "") else None,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
