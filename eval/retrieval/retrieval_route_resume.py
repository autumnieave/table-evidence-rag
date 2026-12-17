"""S2中止后的文档向量复用；不读取参考、不联网、不重新申请预算。"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from eval.benchmark_budget import validate_s2_budget
from core.structure_probe import question_body
from eval.retrieval.retrieval_routes import file_hash, read_json


def _validate_partial_records(
    previous: Path, protocol: dict[str, Any], failure: dict[str, Any],
    names: set[str], usage: list[dict[str, Any]],
) -> None:
    """核对已完成R0／T记录和请求摘要，禁止续跑时遗失部分结果产生的消费。"""
    if protocol.get("execution_schedule") != "independent" or failure.get("group") != "RQ":
        raise ValueError("reuse_partial_schedule_or_group")
    required = {"partial.json", "query_vectors.npz", "query_vector_texts.json", "R0/completion.json", "T/completion.json"}
    records = failure.get("records", [])
    if not required.issubset(names) or len(records) != 30:
        raise ValueError("reuse_partial_records_incomplete")
    partial = read_json(previous / "partial.json")
    if (
        partial.get("records") != records or partial.get("group_status") != failure.get("group_status")
        or partial.get("failure_sha256") != file_hash(previous / "failure.json")
        or partial.get("protocol_sha256") != file_hash(previous / "protocol.json")
    ):
        raise ValueError("reuse_partial_summary_changed")
    originals, rerank_hashes = [], []
    for group in ("R0", "T"):
        entries = [entry for entry in records if entry["group"] == group]
        status = failure["group_status"][group]
        if (
            {entry["task_id"] for entry in entries} != set(protocol["groups"][group]["tasks"])
            or len(entries) != len(protocol["groups"][group]["tasks"])
            or status["status"] != "completed" or status["completed_records"] != len(entries)
            or read_json(previous / group / "completion.json")["records"] != entries
        ):
            raise ValueError("reuse_partial_group_incomplete")
        for entry in entries:
            if Path(entry["path"]).as_posix() not in names or file_hash(previous / entry["path"]) != entry["sha256"]:
                raise ValueError("reuse_partial_result_changed")
            result = read_json(previous / entry["path"])
            if (
                result["task_id"] != entry["task_id"] or result["group"] != group
                or result["queries"] != [result["question"]]
            ):
                raise ValueError("reuse_partial_result_identity")
            if group == "R0":
                originals.append(question_body(result["question"]))
            documents = [view["text"] for view in result["rerank_inputs"]]
            if documents:
                payload = {
                    "model": "qwen3-rerank", "input": {"query": question_body(result["question"]), "documents": documents},
                    "parameters": {"top_n": min(10, len(documents)), "return_documents": False},
                }
                rerank_hashes.append(hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest())
    originals = list(dict.fromkeys(originals))
    if read_json(previous / "query_vector_texts.json") != originals:
        raise ValueError("reuse_partial_query_binding")
    payload = {
        "model": "text-embedding-v2", "input": {"texts": originals}, "parameters": {"text_type": "query"},
    }
    query_hash = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()
    if (
        Counter(item["payload_sha256"] for item in usage if item.get("purpose") == "query_embedding") != Counter([query_hash])
        or Counter(item["payload_sha256"] for item in usage if item.get("purpose") == "rerank") != Counter(rerank_hashes)
    ):
        raise ValueError("reuse_partial_requests_not_bound")


def reusable_document_vectors(
    previous: Path, binding: dict[str, Any], rows: list[dict[str, Any]], execution: str,
    _ancestors: tuple[Path, ...] = (),
) -> tuple[np.ndarray, dict[str, Any]]:
    """核对中止现场、请求与向量绑定，返回旧向量和必须写入新预算的复用描述。"""
    previous = previous.resolve()
    if previous in _ancestors or len(_ancestors) >= 400:
        raise ValueError("reuse_chain_cycle_or_depth")
    manifest_path = previous / "manifest.json"
    entries = read_json(manifest_path)["files"]
    names = set()
    for entry in entries:
        path = (previous / entry["path"]).resolve()
        name = path.relative_to(previous).as_posix()
        if name in names or file_hash(path) != entry["sha256"]:
            raise ValueError("reuse_manifest_changed_or_duplicate")
        names.add(name)
    usage_paths = sorted((previous / "provider_usage").glob("*.json"))
    required = {
        "protocol.json", "failure.json", "document_vectors.npz", "document_vector_bindings.json",
        *(path.relative_to(previous).as_posix() for path in usage_paths),
    }
    if not required.issubset(names) or not usage_paths or (previous / "run.json").exists():
        raise ValueError("reuse_requires_manifest_bound_failed_run")
    old = read_json(previous / "protocol.json")
    failure = read_json(previous / "failure.json")
    if (
        old["execution"] != execution or failure["execution"] != execution
        or failure["phase"] != "query_decomposition" or failure["completed_records"] not in {0, 30}
        or failure.get("not_a_completed_comparison") is not True
        or any(old["parent"].get(key) != binding[key] for key in (
            "parent_protocol_sha256", "probe_run_sha256", "legacy_index_sha256", "table_index_sha256",
        ))
    ):
        raise ValueError("reuse_execution_or_frozen_inputs_mismatch")
    old_budget = old["budget"]
    validate_s2_budget({**old_budget, "approved": True} if execution == "mock" else old_budget)
    ancestor_vectors, ancestor_reuse = (None, None)
    if old.get("reuse_run") is not None:
        ancestor_vectors, ancestor_reuse = reusable_document_vectors(
            Path(old["reuse_run"]["path"]), binding, rows, execution, (*_ancestors, previous),
        )
        if old["reuse_run"] != ancestor_reuse:
            raise ValueError("reuse_ancestor_binding_changed")
    validate_reuse_budget(old_budget, ancestor_reuse)
    prior_requests = 0 if ancestor_reuse is None else ancestor_reuse["prior_requests"]
    prior_reserved = 0 if ancestor_reuse is None else ancestor_reuse["prior_reserved_cny"]
    usage = [read_json(path) for path in usage_paths]
    if (
        len(usage) + prior_requests != failure["http_attempts"]
        or len({item["call_id"] for item in usage}) != len(usage)
        or any(
            item.get("http_status") != 200 or item.get("usage_status") != "reported"
            or item.get("execution_mode") != execution or item.get("attempt") != 1
            or type(item.get("reserved_cny")) not in (int, float)
            or not math.isfinite(item["reserved_cny"]) or item["reserved_cny"] < 0
            for item in usage
        )
    ):
        raise ValueError("reuse_usage_incomplete_or_unsupported")
    texts = list(dict.fromkeys(row["payload"]["content"] for row in rows))
    expected_hashes = []
    for offset in range(0, len(texts), 25) if ancestor_reuse is None else ():
        payload = {
            "model": "text-embedding-v2", "input": {"texts": texts[offset:offset + 25]},
            "parameters": {"text_type": "document"},
        }
        expected_hashes.append(hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest())
    build = [item for item in usage if item.get("purpose") == "build_embedding"]
    decompositions = [item for item in usage if item.get("purpose") == "decomposition"]
    partial = failure["completed_records"] == 30
    if partial:
        _validate_partial_records(previous, old, failure, names, usage)
    expected_counts = {"build_embedding": len(expected_hashes), "decomposition": len(decompositions)}
    if partial:
        expected_counts.update({
            purpose: sum(item.get("purpose") == purpose for item in usage)
            for purpose in ("query_embedding", "rerank")
        })
    if (
        Counter(item["payload_sha256"] for item in build) != Counter(expected_hashes)
        or any(item["model"] != "text-embedding-v2" for item in build)
        or Counter(item.get("purpose") for item in usage) != Counter(expected_counts)
        or not 1 <= len(decompositions) <= 18
        or any(item["model"] != "qwen-flash" for item in usage if item["purpose"] == "decomposition")
        or any(item["model"] != "text-embedding-v2" for item in usage if item["purpose"] == "query_embedding")
        or any(item["model"] != "qwen3-rerank" for item in usage if item["purpose"] == "rerank")
    ):
        raise ValueError("reuse_embedding_requests_not_bound_to_originals")
    expected_bindings = [
        {"id": row["id"], "content_sha256": hashlib.sha256(row["payload"]["content"].encode("utf-8")).hexdigest()}
        for row in rows
    ]
    if read_json(previous / "document_vector_bindings.json") != expected_bindings:
        raise ValueError("reuse_vector_row_binding_changed")
    with np.load(previous / "document_vectors.npz", allow_pickle=False) as archive:
        if archive.files != ["vectors"]:
            raise ValueError("reuse_vector_archive_shape")
        vectors = archive["vectors"]
    if (
        vectors.shape != (len(rows), 1536) or vectors.dtype != np.float32
        or not np.isfinite(vectors).all() or not np.all(np.linalg.norm(vectors, axis=1) > 0)
    ):
        raise ValueError("reuse_vector_dimensions_or_values")
    if ancestor_vectors is not None and not np.array_equal(vectors, ancestor_vectors):
        raise ValueError("reuse_vectors_changed_between_continuations")
    prior_reserved = math.fsum([prior_reserved, *(item["reserved_cny"] for item in usage)])
    total_requests = prior_requests + len(usage)
    if total_requests > old_budget["max_provider_requests"] or prior_reserved > old_budget["max_cost_cny"]:
        raise ValueError("reuse_prior_budget_exceeded")
    return vectors, {
        "path": str(previous), "manifest_sha256": file_hash(manifest_path),
        "protocol_sha256": file_hash(previous / "protocol.json"),
        "document_vectors_sha256": file_hash(previous / "document_vectors.npz"),
        "prior_requests": total_requests, "prior_reserved_cny": prior_reserved,
        "original_max_cost_cny": old_budget["max_cost_cny"],
        "original_max_provider_requests": old_budget["max_provider_requests"],
        "original_prices_per_million": old_budget["prices_per_million"],
    }


def validate_reuse_budget(budget: dict[str, Any], reuse: dict[str, Any] | None) -> None:
    """拒绝未绑定的复用或重置总预算；新上限仍包含旧轮全部消耗。"""
    if reuse is None:
        if budget.get("reuse_run") is not None:
            raise ValueError("budget_requires_explicit_reuse_run")
        return
    if (
        budget.get("reuse_run") != reuse
        or budget["max_cost_cny"] > reuse["original_max_cost_cny"]
        or budget["max_provider_requests"] > reuse["original_max_provider_requests"]
        or budget["prices_per_million"] != reuse["original_prices_per_million"]
        or budget["max_cost_cny"] < reuse["prior_reserved_cny"]
        or budget["max_provider_requests"] < reuse["prior_requests"]
    ):
        raise ValueError("unbound_reuse_or_reset_total_budget")
