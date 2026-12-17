"""为同池表示对照冻结真实输入及预算估算，不调用模型、不读取评分金标。"""

from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from typing import Any

from eval.benchmark_assets import dump_json, file_sha256
from eval.benchmark_budget import input_token_upper_estimate
from eval.optimization.optimization_results import verify_files


def representation_views(
    representative: str, table: dict[str, Any], source: str,
) -> dict[str, str]:
    """只用原候选、整库表头与原表原文构造三种表示，不使用目标行或参考答案。"""
    raw = source[table["start"]:table["end"]]
    if hashlib.sha256(raw.encode("utf-8")).hexdigest() != table["raw_sha256"]:
        raise ValueError("representation_source_table_changed")
    if not representative.strip() or not raw.strip():
        raise ValueError("empty_rerank_representation")
    headers = " | ".join(str(value) for value in table["semantic_headers"])
    first_row = " | ".join(str(value) for value in table["rows"][0]) if table["rows"] else ""
    return {
        "representative": representative,
        "header_and_hit_row": f"表头：{headers}\n首行：{first_row}\n命中行：{representative}",
        "whole_table": raw,
    }


def prepare_representation_ablation(binding_dir: Path, output: Path) -> dict[str, Any]:
    """冻结全部20题同池三表示及逐请求代理预留，保留旧输出，预算初始未批准。"""
    if output.exists():
        raise ValueError("output_already_exists")
    binding = json.loads((binding_dir / "binding.json").read_text(encoding="utf-8"))
    sidecar = Path(binding["locations"]["sidecar"])
    side_manifest = json.loads((sidecar / "manifest.json").read_text(encoding="utf-8"))
    verify_files(sidecar, side_manifest)
    run = binding_dir / "approved_development"
    run_manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    verify_files(run, run_manifest)
    if run_manifest["binding_sha256"] != file_sha256(binding_dir / "binding.json"):
        raise ValueError("formal_run_binding_changed")
    with (sidecar / "tables.jsonl").open(encoding="utf-8") as stream:
        tables = {item["table_id"]: item for item in (json.loads(line) for line in stream)}
    sources = {}
    for item in side_manifest["sources"]:
        path = Path(item["path"])
        if file_sha256(path) != item["sha256"]:
            raise ValueError("representation_corpus_changed")
        sources[item["filename"]] = path.read_text(encoding="utf-8")
    prices_file = binding_dir / "prices.json"
    prices = json.loads(prices_file.read_text(encoding="utf-8"))
    rate = Decimal(str(prices["models"]["qwen3-rerank"]["conservative_per_million"]["input"]))
    with (run / "retrieval/traces.jsonl").open(encoding="utf-8") as stream:
        records = [row for row in (json.loads(line) for line in stream) if row["arm"] == "R4"]
    cases, requests = [], []
    for record in records:
        result = record["result"]
        pool = result["candidate_pool"]
        if record["status"] != "completed" or not pool or len(pool) > 50:
            raise ValueError("complete_fixed_r4_pool_required")
        views = {
            item["table_id"]: representation_views(
                item["content"], tables[item["table_id"]], sources[tables[item["table_id"]]["filename"]],
            ) for item in pool
        }
        alternatives = {}
        for label in ("representative", "header_and_hit_row", "whole_table"):
            documents = [views[item["table_id"]][label] for item in pool]
            payload = {
                "model": "qwen3-rerank",
                "input": {"query": result["query"], "documents": documents},
                "parameters": {"top_n": len(pool), "return_documents": False},
            }
            upper = input_token_upper_estimate(payload, repeat_rerank_query=True)
            alternatives[label] = {
                "table_ids": [item["table_id"] for item in pool], "documents": documents,
                "payload_sha256": hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest(),
                "document_characters": [len(text) for text in documents],
                "local_truncation_applied": False,
                "provider_internal_truncation_verified": False,
            }
            requests.append({
                "task_id": record["task_id"], "view": label, "input_token_proxy_upper": upper,
                "reserved_cny_proxy": str(Decimal(upper) * rate / 1_000_000),
            })
        cases.append({
            "task_id": record["task_id"], "query": result["query"],
            "original_input_pool_sha256": result["input_pool_sha256"], "views": alternatives,
        })
    if len(cases) != 20 or len({case["task_id"] for case in cases}) != 20:
        raise ValueError("all_twenty_development_pools_required")
    estimated = sum((Decimal(row["reserved_cny_proxy"]) for row in requests), Decimal(0))
    summary = {
        "status": "same_pool_three_view_inputs_prepared_not_executed",
        "tasks": len(cases), "planned_rerank_requests_without_retry": len(requests),
        "planned_query_embedding_requests": 0, "answer_generation_requests": 0,
        "input_proxy_reserved_cny_total": str(estimated),
        "candidate_budget": {
            "approved": False, "max_cost_cny": 5, "max_provider_attempts": 100,
            "scope": "B6_same_frozen_twenty_pools_three_views_only",
            "not_execution_authorization": True,
        },
        "pricing": "bound_local_price_snapshot_not_refetched_not_invoice",
        "inference_uses_gold_or_target_cells": False,
        "provider_calls": 0, "holdout_executed": False, "product_modified": False,
    }
    output.mkdir(parents=True)
    dump_json(output / "same_pool_inputs.json", {"items": cases})
    dump_json(output / "request_estimates.json", {"items": requests})
    dump_json(output / "summary.json", summary)
    dump_json(output / "manifest.json", {
        "inputs_sha256": {
            str(path.resolve()): file_sha256(path) for path in (
                binding_dir / "binding.json", sidecar / "manifest.json", run / "manifest.json",
                run / "retrieval/traces.jsonl", prices_file,
            )
        },
        "implementation_sha256": {str(Path(__file__).resolve()): file_sha256(Path(__file__))},
        "files_sha256": {path.name: file_sha256(path) for path in output.glob("*.json")},
    })
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def cmd_retrieval_representation_prepare(args: argparse.Namespace) -> int:
    """只准备可审核的同池对照材料，不加载云端密钥。"""
    if getattr(args, "pool_source", "original") == "exact":
        from eval.retrieval.retrieval_representation_inputs import prepare_exact_representation_inputs

        result = prepare_exact_representation_inputs(Path(args.binding_dir).resolve(), Path(args.out_dir).resolve())
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        prepare_representation_ablation(Path(args.binding_dir).resolve(), Path(args.out_dir).resolve())
    return 0
