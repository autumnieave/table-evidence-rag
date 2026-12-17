"""用已完成的精确搜索候选准备限长三表示，不调用模型或读取评分金标。"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
import requests

from eval.benchmark_assets import dump_json, file_sha256
from eval.benchmark_budget import input_token_upper_estimate
from eval.optimization.optimization_binding import dependency_versions, implementation_hashes
from eval.optimization.optimization_results import verify_files
from eval.retrieval.retrieval_gap_prepare import representation_views
from core.table_rerank import bounded_table_text


LIMITS_URL = "https://help.aliyun.com/zh/model-studio/text-rerank-api"
VIEWS = ("representative", "header_and_hit_row", "whole_table")


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def parse_rerank_limits(html: bytes) -> dict[str, Any]:
    """展开官方表格的跨行单元格，禁止把相邻模型的输入限制当作本模型限制。"""
    soup = BeautifulSoup(html, "html.parser")
    found = []
    for table in soup.find_all("table"):
        carry = {}
        for row in table.find_all("tr"):
            values = {column: text for column, (text, remaining) in carry.items()}
            carry = {
                column: (text, remaining - 1)
                for column, (text, remaining) in carry.items() if remaining > 1
            }
            column = 0
            for cell in row.find_all(["td", "th"], recursive=False):
                while column in values:
                    column += 1
                text = cell.get_text(" ", strip=True)
                for offset in range(int(cell.get("colspan", 1))):
                    position = column + offset
                    if position in values:
                        raise ValueError("official_limits_overlapping_cells")
                    values[position] = text
                    rowspan = int(cell.get("rowspan", 1))
                    if rowspan > 1:
                        carry[position] = (text, rowspan - 1)
                column += int(cell.get("colspan", 1))
            if values.get(0) == "qwen3-rerank":
                numbers = [values.get(position, "").replace(",", "") for position in (1, 2, 3)]
                if not all(re.fullmatch(r"\d+", number) for number in numbers):
                    raise ValueError("official_qwen3_limits_format_changed")
                found.append({
                    "model": "qwen3-rerank", "max_documents": int(numbers[0]),
                    "max_item_tokens": int(numbers[1]), "max_request_tokens": int(numbers[2]),
                    "expanded_source_row": [values[position] for position in sorted(values)],
                })
    text = soup.get_text(" ", strip=True)
    if not found or any(value != found[0] for value in found) or "不会截断输入内容" not in text:
        raise ValueError("official_qwen3_limits_or_rejection_policy_unverified")
    return {**found[0], "over_limit_behavior": "HTTP_400_no_automatic_truncation", "source": LIMITS_URL}


def bounded_case_views(
    query: str, pool: list[dict[str, Any]], tables: dict[str, dict[str, Any]],
    sources: dict[str, str], *, document_byte_limit: int = 3800, request_byte_proxy_limit: int = 110000,
) -> dict[str, Any]:
    """三个表示共享表身份和顺序；按共同字节上限限制原表，不按问题或金标挑选行。"""
    if not query.strip() or not pool or len({item["table_id"] for item in pool}) != len(pool):
        raise ValueError("nonempty_unique_fixed_pool_required")
    originals = [
        representation_views(item["content"], tables[item["table_id"]], sources[tables[item["table_id"]]["filename"]])
        for item in pool
    ]
    maximum_atomic_bytes = max(
        len(value[label].encode("utf-8"))
        for value in originals for label in ("representative", "header_and_hit_row")
    )
    if maximum_atomic_bytes > document_byte_limit or len(query.encode("utf-8")) > document_byte_limit:
        raise ValueError("query_or_atomic_view_exceeds_local_item_budget")
    candidate_limits = list(range(document_byte_limit, maximum_atomic_bytes, -100)) + [maximum_atomic_bytes]
    for effective_limit in dict.fromkeys(candidate_limits):
        limited = [
            bounded_table_text(value["whole_table"], tables[item["table_id"]]["format"], effective_limit)
            for item, value in zip(pool, originals)
        ]
        alternatives = {}
        for label in VIEWS:
            documents = [
                limited[position][0] if label == "whole_table" else value[label]
                for position, value in enumerate(originals)
            ]
            payload = {
                "model": "qwen3-rerank", "input": {"query": query, "documents": documents},
                "parameters": {"top_n": len(pool), "return_documents": False},
            }
            proxy = input_token_upper_estimate(payload, repeat_rerank_query=True)
            alternatives[label] = {
                "table_ids": [item["table_id"] for item in pool], "documents": documents,
                "payload_sha256": _digest(payload), "input_token_proxy_upper": proxy,
                "document_utf8_bytes": [len(document.encode("utf-8")) for document in documents],
                "truncation": [entry[1] for entry in limited] if label == "whole_table" else [],
            }
        if max(value["input_token_proxy_upper"] for value in alternatives.values()) <= request_byte_proxy_limit:
            return {"views": alternatives, "effective_document_byte_limit": effective_limit}
    raise ValueError("fixed_pool_does_not_fit_local_request_budget")


def prepare_exact_representation_inputs(search_binding: Path, output: Path) -> dict[str, Any]:
    """核验既有精确搜索原件，下载免费官方说明并冻结20题60份输入及未批准预算。"""
    if output.exists():
        raise ValueError("new_representation_output_directory_required")
    binding = _read(search_binding / "binding.json")
    run = search_binding / "approved_search"
    manifest = _read(run / "manifest.json")
    verify_files(run, manifest)
    if (
        manifest["binding_sha256"] != file_sha256(search_binding / "binding.json")
        or manifest["approval_sha256"] != file_sha256(search_binding / "approved_budget.json")
    ):
        raise ValueError("search_run_binding_changed")
    for name, digest in binding["inputs_sha256"].items():
        if file_sha256(Path(name)) != digest:
            raise ValueError("original_search_bound_input_changed")
    for name, digest in binding["prepared_files_sha256"].items():
        if file_sha256(search_binding / name) != digest:
            raise ValueError("original_search_prepared_input_changed")
    completed = _read(run / "summary.json")
    if completed["status"] != "paired_search_collected" or completed["completed"] != 20 or completed["errors"]:
        raise ValueError("twenty_completed_search_pairs_required")
    tasks = _read(search_binding / "protocol.json")["tasks"]
    records = _read(run / "records.json")["items"]
    if (
        len(tasks) != 20 or len({task["task_id"] for task in tasks}) != 20
        or [row["task_id"] for row in records] != [task["task_id"] for task in tasks]
        or any(row["status"] != "completed" for row in records)
    ):
        raise ValueError("completed_public_task_schedule_mismatch")
    sidecar = Path(binding["sidecar"])
    side_manifest = _read(sidecar / "manifest.json")
    verify_files(sidecar, side_manifest)
    with (sidecar / "tables.jsonl").open(encoding="utf-8") as stream:
        tables = {item["table_id"]: item for item in (json.loads(line) for line in stream)}
    with (sidecar / "points.jsonl").open(encoding="utf-8") as stream:
        points = {str(item["id"]): item for item in (json.loads(line) for line in stream)}
    sources = {}
    for source in side_manifest["sources"]:
        path = Path(source["path"])
        if file_sha256(path) != source["sha256"]:
            raise ValueError("representation_source_changed")
        sources[source["filename"]] = path.read_text(encoding="utf-8")
    response = requests.get(LIMITS_URL, timeout=30)
    response.raise_for_status()
    limits = {
        **parse_rerank_limits(response.content),
        "checked_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "html_sha256": hashlib.sha256(response.content).hexdigest(),
        "local_document_utf8_byte_limit": 3800, "local_request_byte_proxy_limit": 110000,
        "local_proxy_is_not_provider_tokenizer": True,
        "runtime_policy": "provider_rejection_stops_batch_no_silent_shortening_or_pool_changes",
    }
    if limits["max_documents"] < 50 or limits["max_item_tokens"] < 4000 or limits["max_request_tokens"] < 120000:
        raise ValueError("official_limits_below_prepared_local_policy")
    prices = _read(search_binding / "prices.json")
    rate = Decimal(str(prices["models"]["qwen3-rerank"]["conservative_per_million"]["input"]))
    cases, requests_metadata = [], []
    for task, record in zip(tasks, records):
        result = _read(run / record["trace_id"] / "result.json")
        arm = result["arms"]["exact"]
        pool = arm["candidate_pool"]
        if (
            result["query"] != task["query"] or arm["search_params"] != {"exact": True}
            or not 0 < len(pool) <= 50 or _digest(pool) != arm["input_pool_sha256"]
            or set(arm["candidate_table_ids"]) != {item["table_id"] for item in pool}
        ):
            raise ValueError("exact_pool_or_query_changed")
        for item in pool:
            point = points[str(item["representative_point_id"])]
            if (
                point["table_id"] != item["table_id"]
                or point["payload_content_sha256"] != hashlib.sha256(item["content"].encode("utf-8")).hexdigest()
            ):
                raise ValueError("representative_not_bound_to_source_point")
        bounded = bounded_case_views(task["query"], pool, tables, sources)
        cases.append({
            "task_id": task["task_id"], "query": task["query"],
            "original_input_pool_sha256": arm["input_pool_sha256"],
            "pool_source": "completed_new_vector_exact_search_44", **bounded,
        })
        for label, value in bounded["views"].items():
            requests_metadata.append({
                "task_id": task["task_id"], "view": label,
                "documents": len(pool), "input_token_proxy_upper": value["input_token_proxy_upper"],
                "reserved_cny_proxy": str(Decimal(value["input_token_proxy_upper"]) * rate / 1_000_000),
            })
    estimates = sum((Decimal(item["reserved_cny_proxy"]) for item in requests_metadata), Decimal(0))
    truncations = [audit for case in cases for audit in case["views"]["whole_table"]["truncation"]]
    protocol = {
        "scope": "B6_exact_pool_twenty_three_views_20261215", "tasks": 20, "views": list(VIEWS),
        "pool": "fixed_exact_candidates_from_batch44_in_original_pool_order",
        "view_order": "rotate_views_by_task_sequence", "model": "qwen3-rerank",
        "whole_table_label": "原表原文；超长时仅保留前部完整行，明确记录缺失表尾",
        "limits_policy": limits, "max_cost_cny": 5, "max_provider_attempts": 100,
        "planned_rerank_calls": 60, "maximum_connectivity_calls": 1,
        "embedding_allowed": False, "answer_generation_allowed": False,
        "holdout_allowed": False, "inference_uses_gold_or_target_cells": False,
        "failure_policy": "preserve_partial_outputs_stop_without_automatic_retry_batch_or_resumption",
        "scoring": "20_tasks_28_original_tables_separate_pool50_and_rerank10_no_answer_success_claim",
    }
    summary = {
        "status": "exact_pool_three_views_prepared_not_executed", "tasks": 20,
        "planned_rerank_calls": 60, "maximum_initial_provider_calls_including_connectivity": 61,
        "candidate_tables_across_tasks": len(truncations),
        "whole_table_untruncated": sum(not item["truncated"] for item in truncations),
        "whole_table_truncated": sum(item["truncated"] for item in truncations),
        "maximum_original_table_utf8_bytes": max(item["original_utf8_bytes"] for item in truncations),
        "maximum_effective_table_utf8_bytes": max(item["effective_utf8_bytes"] for item in truncations),
        "input_proxy_reserved_cny_total": str(estimates),
        "cost_is_not_invoice_or_actual_tokens": True,
        "provider_calls": 0, "free_official_document_gets": 1,
        "product_modified": False, "holdout_executed": False, "approved": False,
    }
    output.mkdir(parents=True)
    (output / "official_rerank_limits.html").write_bytes(response.content)
    dump_json(output / "official_rerank_limits.json", limits)
    dump_json(output / "same_pool_inputs.json", {"items": cases})
    dump_json(output / "request_estimates.json", {"items": requests_metadata})
    dump_json(output / "protocol.json", protocol)
    dump_json(output / "prices.json", prices)
    dump_json(output / "summary.json", summary)
    prepared = {
        path.name: file_sha256(path) for path in output.iterdir() if path.is_file()
    }
    dump_json(output / "binding.json", {
        "scope": protocol["scope"], "pool_source_binding": str(search_binding.resolve()),
        "configuration": binding["configuration"], "dependencies": dependency_versions(),
        "implementation_sha256": implementation_hashes(),
        "prepared_files_sha256": prepared,
        "inputs_sha256": {str(path.resolve()): file_sha256(path) for path in (
            search_binding / "binding.json", search_binding / "protocol.json",
            search_binding / "approved_budget.json", search_binding / "prices.json",
            run / "manifest.json", sidecar / "manifest.json",
        )},
    })
    dump_json(output / "budget_proposal.json", {
        "scope": protocol["scope"], "approved": False, "max_cost_cny": 5, "max_provider_attempts": 100,
        "protocol_sha256": file_sha256(output / "protocol.json"),
        "execution_binding_sha256": file_sha256(output / "binding.json"),
        "models_allowed": ["qwen3-rerank"], "planned_rerank_calls": 60,
        "maximum_connectivity_calls": 1, "query_embedding_allowed": False,
        "answer_generation_allowed": False, "holdout_allowed": False,
        "independent_budget_not_previous_batch_remainder": True,
    })
    dump_json(output / "manifest.json", {
        "files_sha256": {path.name: file_sha256(path) for path in output.iterdir() if path.is_file()},
    })
    return summary
