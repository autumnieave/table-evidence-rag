"""复用冻结候选检查产品表示适配，不检索、不精排、不生成或读取金标。"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from core.table_rerank import bounded_table_text
from eval.benchmark_assets import dump_json, file_sha256
from eval.optimization.optimization_binding import implementation_hashes
from eval.optimization.optimization_results import verify_files
from eval.retrieval.retrieval_routes import deny_network
from pipelines.rag_pipeline import RAGPipeline
from utils.observability import RequestTrace, reset_trace, set_trace


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def audit_product_case(
    query: str, hits: list[dict[str, Any]], sources: dict[str, str],
) -> dict[str, Any]:
    """经实际产品的原表恢复和上下文方法验收顺序、限长及生成隔离，不使用模型排名。"""
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = SimpleNamespace(
        TABLE_EVIDENCE_REPAIR_ENABLED=True, TABLE_RERANK_REPRESENTATION="current",
        RERANK_MODEL="qwen3-rerank", RERANK_TOP_N=10, RERANK_OVERSAMPLE=2,
    )
    pipeline.citation_validator = SimpleNamespace()
    with patch("pipelines.rag_pipeline.read_unique_source", side_effect=lambda source, validator: sources.get(source, "")):
        current = pipeline._restore_candidate_table_evidence(hits)
        pipeline.config.TABLE_RERANK_REPRESENTATION = "whole_table"
        candidate = pipeline._restore_candidate_table_evidence(hits)
    documents = [hit["payload"]["content"] for hit in candidate]
    generated = pipeline._build_candidate_contexts(candidate, documents, {}, {})
    previous = pipeline._build_candidate_contexts(current, [hit["payload"]["content"] for hit in current], {}, {})
    if generated != previous or [hit.get("id") for hit in candidate] != [hit.get("id") for hit in hits]:
        raise ValueError("product_representation_changed_generation_or_candidate_order")
    alternatives = {}
    for mode in ("header_and_hit_row", "whole_table"):
        pipeline.config.TABLE_RERANK_REPRESENTATION = mode
        trace = RequestTrace(trace_id="offline-product-representation")
        token = set_trace(trace)
        try:
            contexts = pipeline._build_candidate_contexts(
                candidate, documents, {}, {}, for_rerank=True, question=query,
            )
            audit = trace.extra["table_rerank_representation_runs"][0]
            alternatives[mode] = {"status": "compatible", **audit}
            if len(contexts) != len(hits):
                raise ValueError("product_representation_changed_candidate_count")
        except ValueError as error:
            alternatives[mode] = {"status": "blocked", "reason": str(error)}
        finally:
            reset_trace(token)
    return {
        "candidate_count": len(hits), "generation_unchanged": True,
        "generation_sha256": [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in generated],
        "bound_original_tables": sum(
            bool((hit["payload"].get("table_evidence") or {}).get("rerank_table")) for hit in candidate
        ),
        "views": alternatives,
    }


def replay_product_candidate(prepared: Path, output: Path) -> dict[str, Any]:
    """校验历史原件后离线回放20题699实例；产物不是产品召回、准确率或延迟成绩。"""
    if output.exists():
        raise ValueError("new_product_replay_output_required")
    with deny_network() as network:
        verify_files(prepared, _read(prepared / "manifest.json"))
        binding = _read(prepared / "binding.json")
        for name, digest in binding["inputs_sha256"].items():
            if file_sha256(Path(name)) != digest:
                raise ValueError("product_replay_bound_input_changed")
        search = Path(binding["pool_source_binding"])
        search_binding = _read(search / "binding.json")
        run = search / "approved_search"
        verify_files(run, _read(run / "manifest.json"))
        sidecar = Path(search_binding["sidecar"])
        side_manifest = _read(sidecar / "manifest.json")
        verify_files(sidecar, side_manifest)
        cache = Path(side_manifest["cache_path"])
        if file_sha256(cache) != side_manifest["cache_sha256"]:
            raise ValueError("product_replay_cache_changed")
        with cache.open("rb") as stream:
            index = pickle.load(stream)
        points = {str(item["id"]): item for item in index.docs}
        sources, texts = {}, {}
        for source in side_manifest["sources"]:
            path = Path(source["path"])
            if file_sha256(path) != source["sha256"]:
                raise ValueError("product_replay_source_changed")
            texts[source["filename"]] = path.read_text(encoding="utf-8")
        for point in points.values():
            payload = point.get("payload") or {}
            source = str(payload.get("source") or "")
            filename = source.replace("\\", "/").rsplit("/", 1)[-1]
            if filename in texts:
                sources[source] = texts[filename]
        with (sidecar / "tables.jsonl").open(encoding="utf-8") as stream:
            tables = {item["table_id"]: item for item in (json.loads(line) for line in stream)}
        frozen = _read(prepared / "same_pool_inputs.json")["items"]
        records = {item["task_id"]: item for item in _read(run / "records.json")["items"]}
        cases, prefix_checks = [], 0
        for case in frozen:
            record = records[case["task_id"]]
            result = _read(run / record["trace_id"] / "result.json")
            pool = result["arms"]["exact"]["candidate_pool"]
            if result["query"] != case["query"] or [item["table_id"] for item in pool] != case["views"]["whole_table"]["table_ids"]:
                raise ValueError("product_replay_fixed_pool_changed")
            hits = []
            for position, item in enumerate(pool):
                point = points[item["representative_point_id"]]
                if point["payload"]["content"] != item["content"]:
                    raise ValueError("product_replay_original_row_changed")
                hits.append(point)
                table = tables[item["table_id"]]
                raw = texts[table["filename"]][table["start"]:table["end"]]
                if hashlib.sha256(raw.encode("utf-8")).hexdigest() != table["raw_sha256"]:
                    raise ValueError("product_replay_original_table_changed")
                prefix, _ = bounded_table_text(raw, table["format"], case["effective_document_byte_limit"])
                if prefix != case["views"]["whole_table"]["documents"][position]:
                    raise ValueError("shared_prefix_algorithm_changed")
                prefix_checks += 1
            cases.append({"task_id": case["task_id"], **audit_product_case(case["query"], hits, sources)})
        summary = {
            "status": "offline_product_representation_replayed",
            "tasks": len(cases), "candidate_instances": sum(case["candidate_count"] for case in cases),
            "bound_original_table_instances": sum(case["bound_original_tables"] for case in cases),
            "old_prefix_byte_identical_instances": prefix_checks,
            "views": {
                mode: {
                    "compatible_tasks": sum(case["views"][mode]["status"] == "compatible" for case in cases),
                    "blocked_reasons": dict(Counter(
                        case["views"][mode]["reason"] for case in cases if case["views"][mode]["status"] == "blocked"
                    )),
                    "truncated_instances": sum(
                        bool((item.get("truncation") or {}).get("truncated"))
                        for case in cases for item in case["views"][mode].get("items", [])
                    ),
                } for mode in ("header_and_hit_row", "whole_table")
            },
            "generation_unchanged_tasks": sum(case["generation_unchanged"] for case in cases),
            "scope": "frozen_experiment_pool_through_product_restoration_and_context_methods",
            "live_product_retrieval_replayed": False, "parent_aggregation_replayed": False,
            "postselection_or_adaptive_judging_replayed": False,
            "provider_calls": 0, "network_attempts": len(network), "gold_read": False,
            "answer_accuracy": None, "product_retrieval_hit10": None, "comparable_p95_ms": None,
            "product_defaults_changed": False, "holdout_executed": False,
        }
        output.mkdir(parents=True)
        dump_json(output / "per_task.json", {"items": cases})
        dump_json(output / "summary.json", summary)
        dump_json(output / "manifest.json", {
            "inputs": {
                str(prepared / "manifest.json"): file_sha256(prepared / "manifest.json"),
                str(run / "manifest.json"): file_sha256(run / "manifest.json"),
                str(sidecar / "manifest.json"): file_sha256(sidecar / "manifest.json"),
            },
            "implementation_sha256": implementation_hashes(),
            "files_sha256": {
                name: file_sha256(output / name) for name in ("per_task.json", "summary.json")
            },
        })
    return summary


def cmd_retrieval_product_replay(args: argparse.Namespace) -> int:
    """统一评测CLI入口，仅执行本地历史候选兼容性验收。"""
    result = replay_product_candidate(Path(args.prepared_dir), Path(args.out_dir))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
