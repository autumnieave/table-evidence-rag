"""R0／RQ／T同题检索运行器；Mock与真实运行分开记录，不生成答案。"""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import psutil

from core.route_retrieval import FrozenHybridRetriever
from core.structure_probe import ScopedLexicalRetriever, fuse_rankings, project_table, question_body, shared_evidence
from eval.benchmark_budget import validate_s2_budget
from eval.retrieval.retrieval_route_prepare import LocalTokenCounter, local_tokenizer_path, request_forecast
from eval.retrieval.retrieval_route_provider import RouteProvider, mock_transport
from eval.retrieval.retrieval_route_resume import reusable_document_vectors, validate_reuse_budget
from eval.retrieval.retrieval_routes import ROOT, deny_network, file_hash, load_runtime, read_json, resource_check, write_json


IMPLEMENTATION_FILES = (
    "eval/retrieval/retrieval_route_run.py", "eval/retrieval/retrieval_route_provider.py", "eval/retrieval/retrieval_route_prepare.py",
    "eval/benchmark_budget.py", "src/core/route_retrieval.py", "src/core/structure_probe.py",
    "src/core/retrievers.py", "src/prompts/retrieval_routes.py", "src/prompts/registry.json",
)


def frozen_route_inputs(
    protocol_path: Path, probe_dir: Path, root: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """只读取公开任务及共同语料，核对索引和表格原文位置，不读取参考。"""
    protocol, tasks, sources = load_runtime(protocol_path, root)
    run = read_json(probe_dir / "run.json")
    if (
        run["parent_protocol_sha256"] != file_hash(protocol_path)
        or run["offline_protocol_sha256"] != file_hash(probe_dir / "offline_protocol.json")
        or read_json(probe_dir / "offline_protocol.json")["parent"]["sha256"] != file_hash(protocol_path)
        or run["legacy_index_sha256"] != file_hash(probe_dir / "legacy_index.jsonl")
        or run["table_index_sha256"] != file_hash(probe_dir / "table_index.json")
    ):
        raise ValueError("unbound_or_changed_probe_inputs")
    rows = [json.loads(line) for line in (probe_dir / "legacy_index.jsonl").read_text(encoding="utf-8").splitlines()]
    tables = read_json(probe_dir / "table_index.json")["tables"]
    by_id = {source["document_id"]: source for source in sources}
    if (
        len(rows) != run["legacy_records"] or len(tables) != run["table_records"]
        or len({row["id"] for row in rows}) != len(rows)
        or any(row["payload"]["document_id"] not in by_id for row in rows)
    ):
        raise ValueError("invalid_shared_index_inventory")
    for table in tables:
        payload = table["payload"]
        source = by_id[payload["document_id"]]["content"]
        raw = source[payload["source_char_start"]:payload["source_char_end"]]
        if hashlib.sha256(raw.encode("utf-8")).hexdigest() != payload["table_text_sha256"]:
            raise ValueError("table_original_binding_changed")
    return protocol, tasks, sources, rows, tables


def execution_binding(protocol_path: Path, probe_dir: Path, root: Path) -> dict[str, Any]:
    """绑定共同输入和实验实现，防止用准备阶段旧授权运行变更后的代码。"""
    files = set(IMPLEMENTATION_FILES)
    for directory in ("src", "eval"):
        files.update(str(path.relative_to(root)).replace("\\", "/") for path in (root / directory).rglob("*.py"))
    files.update(name for name in ("requirements.txt", "requirements.lock.txt") if (root / name).is_file())
    value = {
        "parent_protocol_sha256": file_hash(protocol_path),
        "probe_run_sha256": file_hash(probe_dir / "run.json"),
        "legacy_index_sha256": file_hash(probe_dir / "legacy_index.jsonl"),
        "table_index_sha256": file_hash(probe_dir / "table_index.json"),
        "implementation": {
            name: file_hash(root / name) for name in sorted(files)
        },
    }
    value["fingerprint"] = hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()
    return value


def rerank_views(
    question: str, candidates: list[dict[str, Any]], tables: list[dict[str, Any]], byte_limit: int,
) -> list[dict[str, Any]]:
    """所有候选共用表行投影及UTF-8前缀上限，只影响精排视图，不截断原件。"""
    lookup = {table["id"]: table["payload"] for table in tables}
    views = []
    for candidate in candidates:
        payload = candidate["payload"]
        table_id = payload.get("table_id") or payload.get("bound_table_id")
        content = project_table(lookup[table_id], question)["content"] if table_id in lookup else payload["content"]
        encoded = content.encode("utf-8")
        text = encoded[:byte_limit].decode("utf-8", errors="ignore")
        views.append({
            "candidate_id": candidate["id"], "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "original_view_bytes": len(encoded), "prefix_limited": len(encoded) > byte_limit,
            "table_projection_shared": table_id in lookup,
        })
    return views


def run_route_comparison(
    protocol_path: Path, probe_dir: Path, budget_path: Path, output: Path,
    execution: str = "mock", tokenizer_file: Path | None = None, root: Path = ROOT,
    reuse_run: Path | None = None,
    schedule: str = "independent",
) -> dict[str, Any]:
    """独立采集各组组件记录；RQ失败保留R0和T，真实调用仍校验累计授权。"""
    if execution not in {"mock", "live"}:
        raise ValueError("unknown_execution_mode")
    if schedule not in {"independent", "fail_fast"}:
        raise ValueError("unknown_execution_schedule")
    if output.exists():
        raise FileExistsError("new_output_directory_required")
    if output.resolve().is_relative_to(protocol_path.parent.resolve()) or output.resolve().is_relative_to(probe_dir.resolve()):
        raise ValueError("cannot_write_into_frozen_inputs_or_probe")
    if reuse_run is not None and output.resolve().is_relative_to(reuse_run.resolve()):
        raise ValueError("cannot_write_into_previous_run")
    mock = execution == "mock"
    with deny_network() if mock else nullcontext() as network_attempts:
        parent, tasks, sources, rows, tables = frozen_route_inputs(protocol_path, probe_dir, root)
        group_tasks = parent["groups"]
        forecast = request_forecast(len(rows), len({row["payload"]["content"] for row in rows}), group_tasks)
        identities = {task["task_id"] for task in tasks}
        if (
            len(tasks) != 18 or set(group_tasks["R0"]["tasks"]) != identities
            or set(group_tasks["RQ"]["tasks"]) != identities
            or len(set(group_tasks["T"]["tasks"])) != 12 or not set(group_tasks["T"]["tasks"]).issubset(identities)
        ):
            raise ValueError("task_group_identity_mismatch")
        budget = read_json(budget_path)
        validate_s2_budget({**budget, "approved": True} if mock else budget)
        binding = execution_binding(protocol_path, probe_dir, root)
        if budget["protocol_sha256"] != binding["parent_protocol_sha256"]:
            raise ValueError("budget_parent_protocol_mismatch")
        if not mock and budget.get("execution_fingerprint") != binding["fingerprint"]:
            raise ValueError("unapproved_execution_implementation")
        if not mock and budget.get("execution_schedule") != schedule:
            raise ValueError("unapproved_execution_schedule")
        reused_vectors, reuse = (None, None) if reuse_run is None else reusable_document_vectors(
            reuse_run, binding, rows, execution,
        )
        validate_reuse_budget(budget, reuse)
        counter = None if mock else LocalTokenCounter(local_tokenizer_path(tokenizer_file))
        count = (lambda text: len(text.encode("utf-8"))) if mock else counter.count
        originals = {task["task_id"]: task["turns"][0]["question"] for task in tasks}
        if any(not question_body(question) or len(question.encode("utf-8")) > 512 for question in originals.values()):
            raise ValueError("original_query_length_or_content")
        texts = list(dict.fromkeys(row["payload"]["content"] for row in rows))
        byte_limit = max(len(text.encode("utf-8")) for text in texts)
        if byte_limit > 4096:
            raise ValueError("frozen_document_exceeds_supported_view_limit")
        api_key = ""
        if not mock:
            from dotenv import dotenv_values

            api_key = os.environ.get("DASHSCOPE_API_KEY") or dotenv_values(root / ".env").get("DASHSCOPE_API_KEY", "")
            if not api_key:
                raise ValueError("DASHSCOPE_API_KEY_not_configured")
        output.mkdir(parents=True)
        draft = {**budget, "approved": False, "execution_fingerprint": binding["fingerprint"]}
        write_json(output / "live_budget_draft.json", draft)
        protocol = {
            "protocol_id": "retrieval_routes_S2_hybrid_candidate_20261205_v4",
            "execution": execution, "parent": binding, "groups": {key: group_tasks[key] for key in ("R0", "RQ", "T")},
            "execution_schedule": schedule,
            "scope": "小共同子库检索组件；非产品Agent、非全库Qdrant性能、非生成效果",
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "mock_counter": "UTF8_bytes_fixture_not_cl100k" if mock else None,
            "live_counter": None if mock else {"name": "cl100k_base_proxy", "sha256": file_hash(local_tokenizer_path(tokenizer_file))},
            "policy": {
                "dense": "exact_cosine_in_memory_not_Qdrant_ANN", "rrf_k": 60,
                "vector_floor_ratio": 0.95, "dense_and_bm25_topk": 200,
                "candidate_k": 50, "rerank_top_n": 10, "final_items_max": 10,
                "final_context_tokens": 6000, "source_quota": 2,
                "original_scope_inherited_by_all_subqueries": True,
                "rerank_common_table_projection_and_prefix_bytes": byte_limit,
                "embedding_input_length": "不截断；字节上界不足以验证供应商Token；400停止且不重试",
                "query_embedding_batch_size": 25, "embedding_exact_text_reuse": True,
                "answer_cache": False, "reference_access": False, "answer_generation": False,
                "new_protocol_does_not_overwrite_S1_or_v2": True,
                "query_seconds_scope": "fusion_rerank_evidence_only_excludes_shared_precomputation",
                "group_order": ["R0", "T", "RQ"] if schedule == "independent" else ["R0", "RQ", "T"],
                "RQ_contract_failure": "stop_RQ_preserve_completed_groups_no_fallback",
            },
            "forecast": forecast, "budget": {**budget, "approved": False} if mock else budget,
            "reuse_run": reuse,
        }
        write_json(output / "protocol.json", protocol)
        quotas = {
            "build_embedding": 0 if reuse is not None else math.ceil(len(texts) / 25), "query_embedding": 3,
            "rerank": 48, "decomposition": 18,
        }
        provider = RouteProvider(
            budget, output / "provider_usage", api_key, byte_limit, quotas,
            mock=mock, transport=mock_transport() if mock else None,
            prior_requests=0 if reuse is None else reuse["prior_requests"],
            prior_reserved_cny=0 if reuse is None else reuse["prior_reserved_cny"],
        )
        started, phase, records, current_task = time.perf_counter(), "index_embedding", [], None
        current_group = None
        group_status = {
            group: {"status": "not_started", "expected_records": len(group_tasks[group]["tasks"]), "completed_records": 0}
            for group in ("R0", "RQ", "T")
        }
        sampled_rss = psutil.Process().memory_info().rss
        try:
            if reused_vectors is None:
                embeddings = []
                for offset in range(0, len(texts), 25):
                    embeddings.extend(provider.embed(texts[offset:offset + 25], "build_embedding"))
                    resource_check(started, output)
                mapping = dict(zip(texts, embeddings))
                document_vectors = np.array([mapping[row["payload"]["content"]] for row in rows], dtype=np.float32)
            else:
                document_vectors = reused_vectors
            np.savez_compressed(output / "document_vectors.npz", vectors=document_vectors)
            write_json(output / "document_vector_bindings.json", [
                {"id": row["id"], "content_sha256": hashlib.sha256(row["payload"]["content"].encode("utf-8")).hexdigest()}
                for row in rows
            ])
            queries = {task_id: [question] for task_id, question in originals.items()}
            if schedule == "fail_fast":
                phase, current_group = "query_decomposition", "RQ"
                group_status["RQ"]["status"] = "preparing"
                for task_id, question in originals.items():
                    current_task = task_id
                    queries[task_id] = provider.decompose(question)
                current_task, current_group = None, None
                write_json(output / "queries.json", queries)
            unique_queries = list(dict.fromkeys(question_body(query) for task_queries in queries.values() for query in task_queries))
            if len(unique_queries) > 54 or any(not query or len(query.encode("utf-8")) > 512 for query in unique_queries):
                raise ValueError("decomposed_query_budget_exceeded")
            phase = "query_embedding"
            vectors = []
            for offset in range(0, len(unique_queries), 25):
                vectors.extend(provider.embed(unique_queries[offset:offset + 25], "query_embedding"))
            query_vectors = dict(zip(unique_queries, vectors))
            np.savez_compressed(output / "query_vectors.npz", vectors=np.array(vectors, dtype=np.float32))
            write_json(output / "query_vector_texts.json", unique_queries)
            index_seconds = time.perf_counter() - started
            retriever = FrozenHybridRetriever(rows, sources, document_vectors, query_vectors)
            table_retriever = ScopedLexicalRetriever(tables, sources)
            phase = "component_queries"
            group_order = ("R0", "T", "RQ") if schedule == "independent" else ("R0", "RQ", "T")
            for group in group_order:
                current_group, current_task = group, None
                group_status[group]["status"] = "preparing"
                if group == "RQ" and schedule == "independent":
                    phase = "query_decomposition"
                    for task_id, question in originals.items():
                        current_task = task_id
                        queries[task_id] = provider.decompose(question)
                    current_task = None
                    write_json(output / "queries.json", queries)
                    all_queries = list(dict.fromkeys(
                        question_body(query) for task_queries in queries.values() for query in task_queries
                    ))
                    if len(all_queries) > 54 or any(
                        not query or len(query.encode("utf-8")) > 512 for query in all_queries
                    ):
                        raise ValueError("decomposed_query_budget_exceeded")
                    additional_queries = [query for query in all_queries if query not in query_vectors]
                    phase = "query_embedding"
                    additional_vectors = []
                    for offset in range(0, len(additional_queries), 25):
                        additional_vectors.extend(provider.embed(additional_queries[offset:offset + 25], "query_embedding"))
                    query_vectors.update(zip(additional_queries, additional_vectors))
                    np.savez_compressed(
                        output / "rq_additional_query_vectors.npz",
                        vectors=np.array(additional_vectors, dtype=np.float32),
                    )
                    write_json(output / "rq_additional_query_texts.json", additional_queries)
                    retriever = FrozenHybridRetriever(rows, sources, document_vectors, query_vectors)
                phase = "component_queries"
                group_status[group]["status"] = "running"
                directory = output / group
                directory.mkdir()
                for task in tasks:
                    task_id = task["task_id"]
                    if task_id not in group_tasks[group]["tasks"]:
                        continue
                    current_task = task_id
                    query_started = time.perf_counter()
                    question = originals[task_id]
                    selected_queries = queries[task_id] if group == "RQ" else [question]
                    rankings = [
                        retriever.retrieve(query, {"original_question": question}, top_k=50)
                        for query in selected_queries
                    ]
                    candidates = rankings[0] if len(rankings) == 1 else fuse_rankings(rankings, limit=50)
                    if group == "T":
                        candidates = fuse_rankings([candidates, table_retriever.retrieve(question, top_k=50)], limit=50)
                    views = rerank_views(question, candidates, tables, byte_limit)
                    scores = provider.rerank(question_body(question), [view["text"] for view in views]) if views else []
                    reranked = [
                        {**candidates[row["index"]], "rerank_score": row["relevance_score"]}
                        for row in scores
                    ]
                    evidence = shared_evidence(
                        question, reranked, sources, tables, token_counter=count, token_budget=6000,
                    )
                    if evidence["token_count"] > 6000:
                        raise RuntimeError("final_context_budget_exceeded")
                    result = {
                        "task_id": task_id, "group": group, "question": question,
                        "queries": selected_queries, "candidates": candidates, "rerank_inputs": views,
                        "reranked_candidates": reranked, "evidence": evidence,
                        "counter_is_mock_fixture": mock,
                        "query_seconds": time.perf_counter() - query_started,
                    }
                    path = directory / f"{task_id}.json"
                    write_json(path, result)
                    records.append({"task_id": task_id, "group": group, "path": path.relative_to(output).as_posix(), "sha256": file_hash(path)})
                    group_status[group]["completed_records"] += 1
                    sampled_rss = max(sampled_rss, psutil.Process().memory_info().rss)
                    resource_check(started, output)
                group_status[group]["status"] = "completed"
                write_json(directory / "completion.json", {
                    **group_status[group], "group": group,
                    "records": [record for record in records if record["group"] == group],
                    "not_an_effectiveness_score": True,
                })
            current_task, current_group = None, None
            summary = {
                "status": "mock_completed_not_effectiveness_result" if mock else "retrieval_completed_pending_independent_audit",
                "execution": execution, "records": records, "query_count": len(records),
                "index_and_queries_preparation_seconds": index_seconds,
                "total_seconds": time.perf_counter() - started, "sampled_rss_max_bytes": sampled_rss,
                "provider_attempts": 0 if mock else provider.meter.requests,
                "mock_http_attempts": provider.meter.requests if mock else 0,
                "reserved_cny": None if mock else provider.meter.reserved_cny,
                "simulated_reserved_cny": provider.meter.reserved_cny if mock else None,
                "invoice_cost_cny": 0 if mock else None,
                "logical_calls": provider.logical_calls, "network_attempts": len(network_attempts) if mock else None,
                "current_run_http_attempts": provider.meter.requests - (0 if reuse is None else reuse["prior_requests"]),
                "current_run_reserved_cny": provider.meter.reserved_cny - (0 if reuse is None else reuse["prior_reserved_cny"]),
                "prior_consumption": reuse,
                "group_status": group_status, "execution_schedule": schedule,
                "protocol_sha256": file_hash(output / "protocol.json"),
                "answer_generated": False, "reference_read": False, "route_admitted_to_S3": False,
            }
            write_json(output / "run.json", summary)
            return summary
        except Exception as error:
            if current_group is not None:
                group_status[current_group]["status"] = "failed"
            write_json(output / "failure.json", {
                "phase": phase, "error_type": type(error).__name__, "completed_records": len(records),
                "http_attempts": provider.meter.requests, "execution": execution,
                "not_a_completed_comparison": True,
                "task_id": current_task, "validation_reason": getattr(error, "reason", None),
                "decomposition_call_id": provider.last_decomposition_call,
                "current_run_http_attempts": provider.meter.requests - (0 if reuse is None else reuse["prior_requests"]),
                "cumulative_reserved_cny": provider.meter.reserved_cny,
                "prior_consumption": reuse,
                "group": current_group, "group_status": group_status, "records": records,
            })
            if records:
                write_json(output / "partial.json", {
                    "status": "partial_comparison_not_completed",
                    "execution": execution, "execution_schedule": schedule,
                    "records": records, "query_count": len(records), "group_status": group_status,
                    "http_attempts": provider.meter.requests,
                    "current_run_http_attempts": provider.meter.requests - (0 if reuse is None else reuse["prior_requests"]),
                    "cumulative_reserved_cny": provider.meter.reserved_cny,
                    "total_seconds": time.perf_counter() - started,
                    "sampled_rss_max_bytes": sampled_rss, "logical_calls": provider.logical_calls,
                    "protocol_sha256": file_hash(output / "protocol.json"),
                    "failure_sha256": file_hash(output / "failure.json"),
                    "answer_generated": False, "reference_read": False, "route_admitted_to_S3": False,
                })
            raise
        finally:
            provider.close()
