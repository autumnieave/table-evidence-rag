"""冻结真实产品采集后独立计分；不调用模型、不重放检索、不评价答案。"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from core.evidence_context import build_evidence_context
from core.source_tables import parse_source_tables
from eval.benchmark_assets import dump_json, file_sha256, verify_corpus_sidecar
from eval.optimization.optimization_binding import implementation_hashes
from eval.optimization.optimization_results import verify_files
from eval.retrieval.retrieval_delivery_audit import score_delivery
from eval.retrieval.retrieval_product_preflight import (
    comparison_protocol, final_retrieval_protocol, metric_row_patch_protocol,
)
from eval.retrieval.retrieval_routes import deny_network


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stage(capture: dict[str, Any], name: str) -> dict[str, Any] | None:
    matches = [item for item in capture["stages"] if item["stage"] == name]
    if len(matches) > 1:
        raise ValueError("ambiguous_product_scoring_stage:" + name)
    return matches[0] if matches else None


def rank_metrics(identifiers: list[str | None], expected: list[str], limit: int) -> dict[str, Any]:
    """以前若干实际片段为窗口，保留重复和未绑定片段的排名占位，原表覆盖去重。"""
    if limit <= 0 or not expected:
        raise ValueError("invalid_product_score_window")
    wanted = set(expected)
    window = identifiers[:limit]
    hits = set(window) & wanted
    first = next((index for index, identifier in enumerate(window, 1) if identifier in wanted), None)
    return {
        "hit": bool(hits), "hit_tables": len(hits), "gold_tables": len(wanted),
        "all_registered_tables_hit": hits == wanted,
        "first_gold_candidate_rank": first, "reciprocal_rank": 1 / first if first else 0.0,
        "candidate_count": len(window), "unique_mapped_tables": len(set(window) - {None}),
    }


def percentile(values: list[float], quantile: float) -> float | None:
    """按线性插值计算样本分位数，空样本返回缺失，不填零。"""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


class TableCatalog:
    """同时核验原始点正文和恢复原表绑定，原文件与解码文本哈希各自保留。"""

    def __init__(self, points: list[dict[str, Any]], tables: list[dict[str, Any]],
                 source_text_hashes: dict[str, str], source_paths: dict[str, Path] | None = None) -> None:
        self.points = {str(point["id"]): point for point in points}
        self.bindings = {
            (source_text_hashes[table["filename"]], table["raw_sha256"], table["ordinal"] - 1): (
                table["table_id"], table["filename"],
            )
            for table in tables
        }
        if len(self.points) != len(points) or len(self.bindings) != len(tables):
            raise ValueError("nonunique_product_scoring_catalog")
        self.source_paths = source_paths or {}
        self.parsed_sources: dict[str, list[dict[str, Any]]] = {}

    def evidence(self, payload: dict[str, Any]) -> dict[str, Any]:
        """仅在日志误遮盖列名时从绑定原文恢复评分元数据，原始材料正文保持不变。"""
        evidence = deepcopy(payload.get("table_evidence") or {})
        if evidence.get("projection") not in {"original_row_with_headers", "original_rows_with_headers"}:
            return evidence
        rows = [evidence, *(evidence.get("delivered_rows") or [])]
        if not any(row.get("headers") == "[REDACTED]" for row in rows):
            return evidence
        filename = str(payload.get("source") or "").replace("\\", "/").rsplit("/", 1)[-1]
        binding = payload.get("source_table_binding") or {}
        if not self.resolve({"payload": payload}) or filename not in self.source_paths:
            raise ValueError("product_redacted_table_headers_not_recoverable")
        if filename not in self.parsed_sources:
            self.parsed_sources[filename] = parse_source_tables(
                self.source_paths[filename].read_text(encoding="utf-8"),
            )
        tables = [
            table for table in self.parsed_sources[filename]
            if all(table["binding"].get(key) == binding.get(key) for key in (
                "source_text_sha256", "table_text_sha256", "table_index",
            ))
        ]
        if len(tables) != 1:
            raise ValueError("product_redacted_table_source_not_verified")
        grid = tables[0]["grid"]
        for row in rows:
            if row.get("headers") != "[REDACTED]":
                continue
            row_index = row.get("row_index")
            if (
                type(row_index) is not int or not 0 <= row_index < len(grid.rows)
                or list(grid.rows[row_index]) != row.get("cells")
            ):
                raise ValueError("product_redacted_row_not_verified")
            row["headers"] = list(grid.headers)
            row["headers_restored_from_bound_source_for_scoring_only"] = True
        return evidence

    def resolve(self, hit: dict[str, Any]) -> str | None:
        """有恢复绑定时严格按绑定认证；否则仅接受原始点ID和正文哈希一致。"""
        payload = hit.get("payload") or {}
        binding = payload.get("source_table_binding")
        filename = str(payload.get("source") or payload.get("paper_path") or "").replace("\\", "/").rsplit("/", 1)[-1]
        if binding:
            matched = self.bindings.get((
                binding.get("source_text_sha256"), binding.get("table_text_sha256"),
                binding.get("table_index"),
            ))
            return matched[0] if matched and matched[1] == filename else None
        point = self.points.get(str(hit.get("id")))
        if (
            point and _digest(str(payload.get("content") or "")) == point["payload_content_sha256"]
            and (not point.get("filename") or point["filename"] == filename)
        ):
            return point.get("table_id")
        return None


def _candidate(index: int, hits: list[dict[str, Any]], documents: list[str],
               metadata: dict[str, Any], mapping: dict[str, Any], catalog: TableCatalog) -> dict[str, Any]:
    original_index = mapping.get(str(index), index)
    payload = {**hits[original_index]["payload"], **metadata.get(str(index), {})}
    evidence = catalog.evidence(payload)
    context = build_evidence_context(documents[index], payload)
    return {
        "index": index, "frozen_table_id": catalog.resolve({"id": hits[original_index].get("id"), "payload": payload}),
        "binding": payload.get("source_table_binding"), "evidence": evidence, "context": context,
        "stock_name": payload.get("stock_name") or payload.get("stockName"),
        "complete_parent_in_context": bool(evidence.get("parent_markdown")) and evidence["parent_markdown"] in context,
    }


def score_capture(capture: dict[str, Any], task: dict[str, Any], cells: list[dict[str, Any]],
                  catalog: TableCatalog) -> dict[str, Any]:
    """只读取捕获的真实入参、排序和引用，不再调用产品选择器或生成器。"""
    expected = [item["candidate_current_table_id"] for item in task["current_mapping"]]
    recall = _stage(capture, "HybridRetriever.retrieve")
    raw_ids = [catalog.resolve(hit) for hit in recall["output"]] if recall else []
    result = {
        "raw_recall50": rank_metrics(raw_ids, expected, 50),
        "raw_recall_ids_sha256": _digest(json.dumps(raw_ids)),
        "rerank_top10": rank_metrics([], expected, 10), "rerank_pool": rank_metrics([], expected, 50),
        "final_table_hit": False, "final_cell_visible": False, "actual_generator_cell_visible": None,
        "generator_intercepted": capture["generator_intercepted"],
        "deterministic_contract": ((capture.get("deterministic_result") or {}).get("calculation_contract") or {}).get("version"),
        "before_generation_ms": capture["before_generation_ms"],
        "before_generation_observed_ms": capture["before_generation_observed_ms"],
        "serial_observer_overhead_ms": capture["serial_observer_overhead_ms"],
    }
    selected_stage, ranked_stage = _stage(capture, "_select_evidence"), _stage(capture, "rerank")
    if selected_stage is None:
        result["diagnosis"] = "no_rerank_selection_stage"
        return result
    if ranked_stage is None:
        raise ValueError("product_selected_without_ranking")
    arguments = selected_stage["arguments"]["args"]
    hits, documents, metadata, mapping = arguments[2:6]
    candidates = [_candidate(index, hits, documents, metadata, mapping, catalog) for index in range(len(documents))]
    candidate_ids = [item["frozen_table_id"] for item in candidates]
    ranking = ranked_stage["output"]
    ranked_ids = [candidate_ids[item["index"]] for item in ranking]
    result["rerank_top10"] = rank_metrics(ranked_ids, expected, 10)
    result["rerank_pool"] = rank_metrics(candidate_ids, expected, len(candidate_ids) or 1)
    projection = _stage(capture, "_project_selected_table_rows")
    overrides = {}
    if projection:
        projected_documents, projected_metadata = projection["output"]
        overrides = {
            str(index): _candidate(index, hits, projected_documents, projected_metadata, mapping, catalog)
            for index in range(len(projected_documents))
        }
    selection = [item["index"] for item in selected_stage["output"]]
    filtering = _stage(capture, "_filter_citations")
    actual = capture.get("actual_generator_arguments")
    final_indices, context_chars = [], 0
    if filtering:
        before = filtering["arguments"]["args"][0]
        if len(before) > len(selection):
            raise ValueError("product_reference_selection_mismatch")
        reference_indices = {reference["evidence_id"]: index for reference, index in zip(before, selection)}
        references = filtering["output"]
        if any(reference["evidence_id"] not in reference_indices for reference in references):
            raise ValueError("product_unknown_final_reference")
        final_indices = [reference_indices[reference["evidence_id"]] for reference in references]
        if actual is not None:
            contexts = actual["contexts"]
            if len(contexts) != len(references):
                raise ValueError("product_actual_context_denominator_mismatch")
            for reference, context, index in zip(references, contexts, final_indices):
                candidate = deepcopy(overrides.get(str(index), candidates[index]))
                prefix = f"[{reference['evidence_id']}]\n"
                if not context.startswith(prefix) or not context[len(prefix):].startswith(candidate["context"]):
                    raise ValueError("product_actual_context_not_captured_material")
                candidate["context"] = context[len(prefix):]
                overrides[str(index)] = candidate
    material = {"candidates": candidates, "views": {"product": {
        "historical_top10": [item["index"] for item in ranking[:10]], "after_selection": selection,
        "after_citation_filter": final_indices, "generation_overrides": overrides,
    }}}
    scored = score_delivery(material, task, cells)
    stages = scored["views"]["product"]["stages"]
    final = stages["after_citation_filter"]
    context_chars = sum(len(overrides.get(str(index), candidates[index])["context"]) for index in final_indices)
    result.update({
        "final_table_hit": final["table_hit"], "final_cell_visible": final["cell_with_header_visible"],
        "actual_generator_cell_visible": final["cell_with_header_visible"] if actual is not None else None,
        "selected_context_chars": context_chars, "final_reference_count": len(final_indices),
        "registered_cell_details": scored["tables"], "material_stages": {
            "rerank_top10": stages["historical_top10"], "after_selection": stages["after_selection"],
            "after_citation_filter": final,
        },
        "diagnosis": (
            "registered_cell_visible_requires_separate_unit_actuality_review" if final["cell_with_header_visible"]
            else "registered_table_selected_target_cell_not_visible" if final["table_hit"]
            else "selection_or_citation_loss" if result["rerank_top10"]["hit"]
            else "ranking_loss" if result["rerank_pool"]["hit"]
            else "registered_table_absent_from_rerank_pool"
        ),
    })
    return result


def provider_costs(run: Path, prices: dict[str, Any]) -> dict[str, Any]:
    """逐调用核对请求、响应和usage；最高阶梯目录价估算独立于预留，不充当账单。"""
    rows, costs, missing = [], [], []
    for path in sorted((run / "provider_usage").glob("*.json")):
        usage = _read(path)
        identifier = usage["call_id"]
        request = _read(run / "provider_requests" / (identifier + ".json"))
        response = _read(run / "provider_responses" / (identifier + ".json"))
        if (
            request["call_id"] != identifier or response["call_id"] != identifier
            or request["model"] != usage["model"] or response["case_id"] != usage["case_id"]
            or response["role"] != usage["role"] or response["http_status"] != usage["http_status"]
            or response["response_json"].get("usage") != usage["usage"]
        ):
            raise ValueError("product_provider_artifacts_not_aligned")
        if not request["redacted"] and _digest(json.dumps(
            request["request_json"], ensure_ascii=False, sort_keys=True,
        )) != request["canonical_original_json_sha256"]:
            raise ValueError("product_provider_request_digest_changed")
        reported = usage.get("usage") or {}
        input_tokens = reported.get("input_tokens", reported.get("prompt_tokens"))
        output_tokens = reported.get("output_tokens", reported.get("completion_tokens", 0))
        if usage["model"] != "qwen-flash" and input_tokens is None:
            input_tokens = reported.get("total_tokens")
        if type(input_tokens) is int and type(output_tokens) is int and min(input_tokens, output_tokens) >= 0:
            rates = prices["models"][usage["model"]]["conservative_per_million"]
            costs.append((
                Decimal(input_tokens) * Decimal(str(rates["input"]))
                + Decimal(output_tokens) * Decimal(str(rates["output"]))
            ) / 1_000_000)
        else:
            missing.append(identifier)
        rows.append(usage)
    return {
        "attempts": len(rows), "by_role": dict(Counter(item["role"] for item in rows)),
        "by_http_status": dict(Counter(str(item["http_status"]) for item in rows)),
        "cost_records": len(costs), "usage_missing_call_ids": missing,
        "usage_list_price_estimate_cny": str(sum(costs, Decimal(0))),
        "cost_is_not_invoice": True,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [row["scores"] for row in rows]
    latencies = [value["before_generation_ms"] for value in values if value["before_generation_ms"] is not None]
    return {
        "tasks": len(values), "completed": sum(row["status"] == "completed" for row in rows),
        **{
            stage: {
                "hit_tasks": sum(value[stage]["hit"] for value in values),
                "hit_tables": sum(value[stage]["hit_tables"] for value in values),
                "mrr": sum(value[stage]["reciprocal_rank"] for value in values) / len(values),
                "all_registered_tables_hit_tasks": sum(value[stage]["all_registered_tables_hit"] for value in values),
            } for stage in ("raw_recall50", "rerank_pool", "rerank_top10")
        },
        "final_table_hit_tasks": sum(value["final_table_hit"] for value in values),
        "final_cell_visible_tasks": sum(value["final_cell_visible"] for value in values),
        "actual_generator_calls_intercepted": sum(value["generator_intercepted"] for value in values),
        "actual_generator_cell_visible_tasks": sum(value["actual_generator_cell_visible"] is True for value in values),
        "deterministic_contracts": dict(Counter(value["deterministic_contract"] for value in values if value["deterministic_contract"])),
        "latency_samples": len(latencies), "latency_missing": len(values) - len(latencies),
        "before_generation_p50_ms": percentile(latencies, 0.5), "before_generation_p95_ms": percentile(latencies, 0.95),
        "observed_p95_ms": percentile([
            value["before_generation_observed_ms"] for value in values if value["before_generation_observed_ms"] is not None
        ], 0.95),
        "diagnoses": dict(Counter(value["diagnosis"] for value in values)),
    }


def score_product(directory: Path, gold_dir: Path, output: Path) -> dict[str, Any]:
    """先验冻结原件，再独立读开发金标并计分；历史执行实现与新计分实现分别绑定。"""
    if output.exists():
        raise ValueError("new_product_score_output_required")
    with deny_network() as network:
        run = directory / "approved_product"
        manifest = _read(run / "manifest.json")
        verified = verify_files(run, manifest)
        verify_files(directory, _read(directory / "manifest.json"))
        if (
            manifest["binding_sha256"] != file_sha256(directory / "binding.json")
            or manifest["approval_sha256"] != file_sha256(directory / "approved_budget.json")
        ):
            raise ValueError("product_score_execution_binding_changed")
        terminal = _read(run / "summary.json")
        protocol, binding = _read(directory / "protocol.json"), _read(directory / "binding.json")
        expected_count = len(protocol["schedule"])
        if (
            terminal["status"] != "product_collected" or terminal["completed"] != expected_count
            or terminal["errors"]
            or terminal.get("comparison_mode", "four_arm") != protocol.get("comparison_mode", "four_arm")
        ):
            raise ValueError("complete_product_collection_required")
        records = _read(run / "records.json")["items"]
        mode = protocol.get("comparison_mode", "four_arm")
        protocol_builder = {
            "four_arm": comparison_protocol, "metric_row_patch": metric_row_patch_protocol,
            "final_retrieval": final_retrieval_protocol,
        }
        if mode not in protocol_builder:
            raise ValueError("unknown_product_scoring_mode")
        expected_protocol = protocol_builder[mode](protocol["tasks"])
        schedule = expected_protocol["schedule"]
        if (
            protocol["schedule"] != schedule or expected_count != len(schedule)
            or protocol["arms"] != expected_protocol["arms"]
            or protocol.get("matcher_by_arm") != expected_protocol.get("matcher_by_arm")
            or len(records) != expected_count or any(
            any(record.get(key) != entry[key] for key in entry)
            or record["sequence"] != sequence or record["folder"] != f"case-{sequence:03d}"
            or record["status"] != "completed"
            for sequence, (record, entry) in enumerate(zip(records, schedule))
            )
        ):
            raise ValueError("product_score_schedule_mismatch")
        sidecar = Path(binding["sidecar"])
        sources = verify_corpus_sidecar(sidecar)
        source_hashes = {
            item["filename"]: _digest(Path(item["path"]).read_text(encoding="utf-8"))
            for item in sources["sources"]
        }
        catalog = TableCatalog(*[
            [json.loads(line) for line in (sidecar / name).read_text(encoding="utf-8").splitlines() if line]
            for name in ("points.jsonl", "tables.jsonl")
        ], source_hashes, {item["filename"]: Path(item["path"]) for item in sources["sources"]})
        verify_files(gold_dir, _read(gold_dir / "manifest.json"))
        gold = {item["qid"]: item for item in _read(gold_dir / "retrieval_development_revised_private.json")["items"]}
        cells = [item for item in _read(gold_dir / "revised_cell_mapping_private.json")["items"] if item["split"] == "development"]
        if set(gold) != {item["task_id"] for item in protocol["tasks"]} or len(cells) != 28:
            raise ValueError("product_development_denominator_changed")
        parsed_sources = {}
        for task in gold.values():
            for mapping in task["current_mapping"]:
                path = Path(mapping["source_path"])
                if file_sha256(path) != mapping["source_sha256"]:
                    raise ValueError("product_scoring_gold_source_changed")
                text = path.read_text(encoding="utf-8")
                mapping["decoded_source_sha256"] = _digest(text)
                if str(path) not in parsed_sources:
                    parsed_sources[str(path)] = parse_source_tables(text)
                table = next(item for item in parsed_sources[str(path)] if item["binding"]["table_index"] == mapping["ordinal"] - 1)
                target = [item for item in cells if item["task_id"] == task["qid"] and item["table_id"] == mapping["candidate_current_table_id"]]
                if len(target) != 1 or len(target[0]["cells"]) != 1 or table["binding"]["table_text_sha256"] != mapping["table_raw_sha256"]:
                    raise ValueError("product_scoring_verified_cell_required")
                cell = target[0]["cells"][0]
                grid = table["grid"]
                if (
                    grid.rows[cell["data_row_index"]][cell["column_index"]] != cell["value_text"]
                    or grid.rows[cell["data_row_index"]][0] != cell["row_label"]
                    or grid.headers[cell["column_index"]] != cell["column_header"]
                ):
                    raise ValueError("product_scoring_cell_coordinates_changed")
        rows = []
        for record in records:
            capture = _read(run / record["folder"] / "capture.json")
            task = gold[record["task_id"]]
            if capture["case_id"] != record["case_id"] or capture["query"] != task["question"] or capture["status"] != record["status"]:
                raise ValueError("product_capture_identity_mismatch")
            rows.append({**record, "scores": score_capture(capture, task, [
                item for item in cells if item["task_id"] == record["task_id"]
            ], catalog)})
        arm_names = list(protocol["arms"])
        groups = {arm: _aggregate([row for row in rows if row["arm"] == arm]) for arm in arm_names}
        changes = {}
        for previous, current in zip(arm_names, arm_names[1:]):
            pairs = [
                (next(row for row in rows if row["task_id"] == task and row["arm"] == previous),
                 next(row for row in rows if row["task_id"] == task and row["arm"] == current))
                for task in gold
            ]
            latency_ratio = groups[current]["before_generation_p95_ms"] / groups[previous]["before_generation_p95_ms"]
            changes[f"{current}-{previous}"] = {
                "same_raw_recall_table_order_tasks": sum(left["scores"]["raw_recall_ids_sha256"] == right["scores"]["raw_recall_ids_sha256"] for left, right in pairs),
                "p95_ratio": latency_ratio, "p95_increase_within_20_percent": latency_ratio <= 1.2,
                **{
                    metric: {
                        label: [left["task_id"] for left, right in pairs if bool(access(right["scores"])) is flag and bool(access(left["scores"])) is not flag]
                        for label, flag in (("gained", True), ("lost", False))
                    } for metric, access in (
                        ("rerank_top10", lambda score: score["rerank_top10"]["hit"]),
                        ("final_cell_visible", lambda score: score["final_cell_visible"]),
                    )
                },
            }
        provider = provider_costs(run, _read(directory / "prices.json"))
        if provider["attempts"] != terminal["ledger"]["attempts"] or provider["usage_missing_call_ids"]:
            raise ValueError("product_provider_ledger_or_usage_incomplete")
        result = {
            "status": "product_retrieval_scored", "tasks": 20, "groups": groups, "changes": changes,
            "comparison_mode": mode,
            "registered_alternative_tables": 28, "provider": provider, "collection_ledger": terminal["ledger"],
            "verified_collection_files": verified, "network_attempts": len(network), "new_provider_calls": 0,
            "gold_read_by_inference": False, "answer_generation_executed": False, "answer_accuracy": None,
            "agent_completion": None, "holdout_executed_or_scored": False, "product_defaults_changed": False,
            "ranking_unit": "actual_rerank_candidates_first10_without_removing_duplicate_or_unmapped_positions",
            "cell_metric_boundary": "post_citation_material; deterministic_inputs_not_called_generator",
            "log_headers_redaction_policy": (
                "仅评分副本从唯一绑定原表重建被脱敏列名；逐行核对原单元格，仍检查捕获正文可见性；"
                "不补写实际生成上下文，不改采集原件，不以来源父表替代入模证据"
            ),
            "latency_limit": "扣除主线程显式观测开销，仍有观测干扰；每题每组一次，20题P95仅初筛",
        }
        output.mkdir(parents=True)
        dump_json(output / "per_task.json", {"items": rows})
        dump_json(output / "summary.json", result)
        dump_json(output / "manifest.json", {
            "inputs_sha256": {str(path.resolve()): file_sha256(path) for path in (
                run / "manifest.json", directory / "binding.json", directory / "approved_budget.json",
                gold_dir / "manifest.json", gold_dir / "retrieval_development_revised_private.json",
                gold_dir / "revised_cell_mapping_private.json",
            )},
            "scoring_implementation_sha256": implementation_hashes(),
            "execution_implementation_preserved_in_original_binding": True,
            "files_sha256": {name: file_sha256(output / name) for name in ("per_task.json", "summary.json")},
        })
        return result


def cmd_retrieval_product_scores(args: argparse.Namespace) -> int:
    """统一离线计分入口，禁止自动重跑采集。"""
    result = score_product(Path(args.prepared_dir), Path(args.gold_dir), Path(args.out_dir))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
