"""获批的20题搜索参数配对：新向量、固定BM25及双分支精排，评分与执行分离。"""

from __future__ import annotations

import argparse
from datetime import datetime
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import time
from typing import Any, Callable
from unittest.mock import patch
from zoneinfo import ZoneInfo

from eval.benchmark_assets import dump_json, file_sha256, verify_corpus_sidecar
from eval.benchmark_budget import ProviderBudgetExceeded
from eval.index_health import run_health
from eval.optimization.optimization_binding import ROOT, dependency_versions, implementation_hashes
from eval.optimization.optimization_budget import BATCH_ID, OptimizationProviderMeter, validate_optimization_budget
from eval.optimization.optimization_preflight import index_alignment
from eval.optimization.optimization_prepare import table_ranking_metrics
from eval.optimization.optimization_results import verify_files
from eval.optimization.optimization_retrieval import (
    _rrf, _table_pool, bm25_search_provider, eligible_points, qdrant_search_provider, query_scope,
)
from eval.optimization.optimization_runtime import rerank_search_provider
from utils.observability import RequestTrace, reset_trace, set_trace


SCOPE = "retrieval_default_exact_twenty_20261215"
ARMS = ("default", "exact")
CONFIG_KEYS = (
    "QDRANT_HOST", "QDRANT_PORT", "QDRANT_COLLECTION_NAME", "VECTOR_DIMENSION",
    "EMBEDDING_MODEL", "RERANK_MODEL", "EMBEDDING_BATCH_SIZE", "EMBEDDING_MAX_CHARS",
    "REQUEST_TIMEOUT", "MAX_RETRIES", "CITATION_CORPUS_ROOT", "MARKDOWN_DIR",
    "INDUSTRY_MARKDOWN_DIR", "BM25_INDEX_PATH",
)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _configuration(config: Any) -> dict[str, Any]:
    return {key: getattr(config, key) for key in CONFIG_KEYS}


class SearchParameterMeter(OptimizationProviderMeter):
    """共用原HTTP计量与持久化账本，但禁止Chat、B6及其他批次借用授权。"""

    def reserve(self, payload: dict[str, Any]) -> dict[str, Any]:
        """仅允许本批Embedding及精排，越界请求在计费出口前拒绝。"""
        if (
            self.budget.get("scope") != SCOPE
            or payload.get("model") not in {"text-embedding-v2", "qwen3-rerank"}
        ):
            raise ProviderBudgetExceeded("search_comparison_model_or_scope_forbidden")
        return super().reserve(payload)


def prepare_search_comparison(
    previous: Path, output: Path, config: Any, *, approval_text: str, approval_date: str,
) -> dict[str, Any]:
    """按本次明确授权新建独立绑定和账本范围，不复制旧授权或读取参考答案。"""
    if output.exists() or not output.resolve().is_relative_to(ROOT):
        raise ValueError("new_workspace_search_binding_required")
    if approval_text != "批准" or approval_date != "2026-12-15":
        raise ValueError("explicit_current_search_approval_required")
    if (
        config.QDRANT_HOST not in {"127.0.0.1", "localhost"} or config.QDRANT_PORT != 6333
        or config.EMBEDDING_MODEL != "text-embedding-v2" or config.RERANK_MODEL != "qwen3-rerank"
        or config.VECTOR_DIMENSION != 1536
    ):
        raise ValueError("approved_search_configuration_changed")
    old = _read(previous / "binding.json")
    sidecar = Path(old["locations"]["sidecar"])
    mapping = verify_corpus_sidecar(sidecar)
    cache = Path(old["locations"]["cache"])
    if file_sha256(cache) != mapping["cache_sha256"] or mapping["collection"] != config.QDRANT_COLLECTION_NAME:
        raise ValueError("bound_search_index_changed")
    task_file = previous.parent / "14_评分协议最终验收/retrieval_development_public.json"
    tasks = _read(task_file)["items"]
    old_protocol = _read(previous / "protocol.json")
    old_tasks = {
        item["task_id"]: item["turns"][0] for item in old_protocol["retrieval_development_schedule"]
    }
    if (
        len(tasks) != 20 or len({task["task_id"] for task in tasks}) != 20
        or {task["task_id"]: task["query"] for task in tasks} != old_tasks
    ):
        raise ValueError("all_twenty_public_queries_must_match_formal_development")
    prices = _read(previous / "prices.json")
    age = datetime.now(ZoneInfo("Asia/Shanghai")) - datetime.fromisoformat(prices["checked_at"])
    if not 0 <= age.total_seconds() <= 7 * 86400:
        raise ValueError("bound_search_price_snapshot_expired")
    protocol = {
        "scope": SCOPE, "tasks": tasks, "arms": list(ARMS),
        "depth": 200, "table_limit": 50, "final_limit": 10, "rrf_constant": 60,
        "embedding": "one_new_query_vector_per_task_shared_explicitly_not_query_cache",
        "sparse": "one_fresh_scoped_bm25_result_per_task_shared_explicitly",
        "representation": "first_ranked_row_per_table",
        "branch_order": "default_first_on_even_sequence_exact_first_on_odd_sequence",
        "failure_policy": "preserve_partial_task_stop_later_tasks_no_automatic_resume",
        "answer_generation_allowed": False, "B6_allowed": False, "holdout_allowed": False,
        "initial_requests_at_most": 62, "max_cost_cny": 5, "max_provider_attempts": 100,
        "timing": "shared_work_separate_no_independent_end_to_end_P95",
    }
    output.mkdir(parents=True)
    dump_json(output / "protocol.json", protocol)
    dump_json(output / "prices.json", prices)
    binding = {
        "scope": SCOPE, "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "previous_binding": str(previous), "sidecar": str(sidecar), "cache": str(cache),
        "configuration": _configuration(config), "dependencies": dependency_versions(),
        "implementation_sha256": implementation_hashes(),
        "inputs_sha256": {
            str(path.resolve()): file_sha256(path) for path in (
                previous / "binding.json", previous / "protocol.json", previous / "prices.json",
                task_file, sidecar / "manifest.json", cache,
            )
        },
        "prepared_files_sha256": {
            name: file_sha256(output / name) for name in ("protocol.json", "prices.json")
        },
        "gold_read_by_inference": False,
    }
    dump_json(output / "binding.json", binding)
    proposal = {
        "authorization": BATCH_ID, "batch_id": BATCH_ID, "phase": "development", "scope": SCOPE,
        "approved": False, "max_cost_cny": 5, "max_provider_attempts": 100,
        "protocol_sha256": file_sha256(output / "protocol.json"),
        "execution_binding_sha256": file_sha256(output / "binding.json"),
        "provider_host": "dashscope.aliyuncs.com", "region": "cn-beijing",
        "shared_ledger": str((output / "approved_search/budget.sqlite3").resolve()),
        "capture_provider_body": True, "price_source": prices["source"], "checked_at": prices["checked_at"],
        "prices_per_million": {
            model: row["conservative_per_million"] for model, row in prices["models"].items()
        },
        "qdrant_collection": mapping["collection"],
        "answer_generation_allowed": False, "B6_allowed": False, "holdout_allowed": False,
    }
    dump_json(output / "budget_proposal.json", proposal)
    approval = {
        **proposal, "approved": True, "approval_text": approval_text, "approval_date": approval_date,
    }
    validate_optimization_budget(approval, "live")
    dump_json(output / "approved_budget.json", approval)
    return {"status": "approved_search_binding_prepared", "tasks": 20, "max_cost_cny": 5, "max_provider_attempts": 100}


def verify_search_binding(directory: Path, config: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """真实调用前后核对代码、公开输入、配置与独立授权，不接受B6或旧账本。"""
    binding, approval, proposal = (_read(directory / name) for name in (
        "binding.json", "approved_budget.json", "budget_proposal.json",
    ))
    validate_optimization_budget(approval, "live")
    excluded = {"approved", "approval_text", "approval_date"}
    if (
        binding["scope"] != SCOPE or approval.get("scope") != SCOPE
        or approval.get("approval_text") != "批准" or approval.get("approval_date") != "2026-12-15"
        or {key: value for key, value in approval.items() if key not in excluded}
        != {key: value for key, value in proposal.items() if key not in excluded}
        or approval["max_cost_cny"] != 5 or approval["max_provider_attempts"] != 100
        or approval["execution_binding_sha256"] != file_sha256(directory / "binding.json")
        or approval["protocol_sha256"] != file_sha256(directory / "protocol.json")
        or Path(approval["shared_ledger"]).resolve() != (directory / "approved_search/budget.sqlite3").resolve()
        or binding["configuration"] != _configuration(config)
        or binding["implementation_sha256"] != implementation_hashes()
        or binding["dependencies"] != dependency_versions()
    ):
        raise ValueError("search_binding_or_authorization_changed")
    for name, expected in {
        **binding["inputs_sha256"],
        **{str(directory / name): digest for name, digest in binding["prepared_files_sha256"].items()},
    }.items():
        if file_sha256(Path(name)) != expected:
            raise ValueError("search_bound_input_changed")
    verify_corpus_sidecar(Path(binding["sidecar"]))
    return binding, approval


def execute_search_pair(
    query: str, metadata: dict[str, dict[str, Any]], embed: Callable[[str], list[float]],
    dense_factory: Callable[[list[float], bool], Callable[..., Any]],
    sparse: Callable[..., Any], rerank: Callable[..., Any], *, exact_first: bool,
    capture: Callable[[str, dict[str, Any]], None],
) -> dict[str, Any]:
    """不接题号或金标；一次新向量、一次BM25共享到两个独立精排分支。"""
    started = time.perf_counter()
    vector = embed(query)
    if not vector or any(type(value) not in (float, int) or not math.isfinite(value) for value in vector):
        raise ValueError("invalid_fresh_query_vector")
    embedding_seconds = time.perf_counter() - started
    vector_hash = _digest(vector)
    capture("query_vector", {"query": query, "vector": vector, "sha256": vector_hash, "new_embedding": True})
    scope = query_scope(query, metadata)
    allowed = eligible_points(scope, metadata)
    if not allowed:
        raise ValueError("paired_search_requires_nonempty_query_derived_scope")
    started = time.perf_counter()
    sparse_hits = sparse(query, allowed, 200)
    sparse_seconds = time.perf_counter() - started
    capture("shared_sparse", {
        "scope": scope, "eligible_points": len(allowed), "eligible_ids_sha256": _digest(sorted(allowed)),
        "point_ids": [str(hit["id"]) for hit in sparse_hits], "point_scores": [hit["score"] for hit in sparse_hits],
    })
    arms = {}
    for label in reversed(ARMS) if exact_first else ARMS:
        exact = label == "exact"
        started = time.perf_counter()
        hits = dense_factory(vector, exact)(query, allowed, 200)
        dense_seconds = time.perf_counter() - started
        fused = _rrf(hits, sparse_hits)
        pool = _table_pool(fused, metadata, 50)
        collected = {
            "query_vector_sha256": vector_hash,
            "search_params": {"exact": True} if exact else None,
            "dense_point_ids": [str(hit["id"]) for hit in hits], "dense_scores": [hit["score"] for hit in hits],
            "fused_point_ids": [str(hit["id"]) for hit in fused],
            "candidate_pool": pool, "input_pool_sha256": _digest(pool),
            "dense_seconds": dense_seconds,
        }
        capture(label + "_candidates", collected)
        started = time.perf_counter()
        ordered = rerank(query, pool)
        if len(ordered) != len(pool) or len(set(ordered)) != len(pool) or set(ordered) != {row["table_id"] for row in pool}:
            raise ValueError("paired_rerank_did_not_return_same_full_pool")
        collected.update(
            candidate_table_ids=ordered, final_table_ids=ordered[:10],
            rerank_seconds=time.perf_counter() - started,
        )
        capture(label + "_ranked", collected)
        arms[label] = collected
    return {
        "query": query, "scope": scope, "query_vector_sha256": vector_hash,
        "eligible_ids_sha256": _digest(sorted(allowed)), "eligible_points": len(allowed),
        "embedding_seconds": embedding_seconds, "shared_bm25_seconds": sparse_seconds,
        "arms": arms, "shared_embedding_calls": 1, "query_cache_used": False,
        "independent_end_to_end_latency_comparable": False,
    }


def _index_preflight(config: Any, binding: dict[str, Any], output: Path) -> dict[str, Any]:
    health = run_health(config, output)
    result = index_alignment(health, _read(Path(binding["sidecar"]) / "manifest.json"), config)
    if not result["verified"]:
        raise ValueError("paired_search_online_snapshot_not_aligned")
    return result


def run_search_comparison(directory: Path, config: Any) -> dict[str, Any]:
    """严格运行已获批20题，失败后保留阶段原件并停止，不恢复或扩大范围。"""
    from chains.rerank import RerankClient
    from embeddings.client import EmbeddingClient
    from qdrant_client import QdrantClient

    binding, approval = verify_search_binding(directory, config)
    protocol = _read(directory / "protocol.json")
    output = directory / "approved_search"
    if output.exists():
        raise ValueError("search_run_already_exists_no_automatic_resume")
    output.mkdir()
    errors, records = [], []
    client = None
    meter = SearchParameterMeter(approval, output / "provider_usage", execution="live")
    try:
        initial = _index_preflight(config, binding, output / "index_preflight")
        dump_json(output / "index_preflight_result.json", initial)
        sidecar = Path(binding["sidecar"])
        with (sidecar / "points.jsonl").open(encoding="utf-8") as stream:
            metadata = {str(row["id"]): row for row in (json.loads(line) for line in stream)}
        with Path(binding["cache"]).open("rb") as stream:
            bm25 = pickle.load(stream)
        sparse = bm25_search_provider(bm25)
        client = QdrantClient(url="http://127.0.0.1:6333", timeout=30)
        embedding = EmbeddingClient(config)
        ranker = RerankClient(config)
        raw_rank = ranker.rerank
        raw_results: list[dict[str, Any]] = []

        def observed_rank(**kwargs: Any) -> list[dict[str, Any]]:
            result = raw_rank(**kwargs)
            raw_results[:] = result
            return result

        from types import SimpleNamespace

        rank = rerank_search_provider(SimpleNamespace(rerank=observed_rank))
        with meter.capture_http():
            fresh = embedding.generate_embeddings(["连通测试"], text_type="query")
            if len(fresh) != 1 or len(fresh[0]) != config.VECTOR_DIMENSION:
                raise ValueError("paired_embedding_connectivity_failed")
            connectivity = raw_rank("连通测试", ["连通测试", "其他材料"], top_n=2, return_documents=False)
            if len(connectivity) != 2 or {item["index"] for item in connectivity} != {0, 1}:
                raise ValueError("paired_rerank_connectivity_failed")
            dump_json(output / "connectivity.json", {"embedding_dimension": len(fresh[0]), "rerank": connectivity})
            for sequence, task in enumerate(protocol["tasks"]):
                trace_id = "searchpair-" + task["task_id"].replace("|", "-")
                token = set_trace(RequestTrace(trace_id=trace_id, mode=SCOPE))
                record = {"task_id": task["task_id"], "sequence": sequence, "trace_id": trace_id, "status": "failed"}
                folder = output / trace_id
                folder.mkdir()

                def capture(label: str, value: dict[str, Any]) -> None:
                    if label.endswith("_ranked"):
                        value = {**value, "raw_rerank_results": list(raw_results)}
                    dump_json(folder / (label + ".json"), value)

                def embed(query: str) -> list[float]:
                    vectors = embedding.generate_embeddings([query], text_type="query")
                    if len(vectors) != 1 or len(vectors[0]) != config.VECTOR_DIMENSION:
                        raise ValueError("paired_new_embedding_dimension_mismatch")
                    return vectors[0]

                def dense_factory(vector: list[float], exact: bool) -> Callable[..., Any]:
                    return qdrant_search_provider(
                        client, config.QDRANT_COLLECTION_NAME, lambda query: vector, metadata, exact=exact,
                    )

                try:
                    meter.check_task_headroom("0.1", 3)
                    result = execute_search_pair(
                        task["query"], metadata, embed, dense_factory, sparse, rank,
                        exact_first=bool(sequence % 2), capture=capture,
                    )
                    dump_json(folder / "result.json", result)
                    record["status"] = "completed"
                except Exception as exc:
                    record["error_type"] = type(exc).__name__
                    errors.append("task_" + record["error_type"])
                finally:
                    reset_trace(token)
                    records.append(record)
                    dump_json(folder / "record.json", record)
                    print(json.dumps(record, ensure_ascii=False), flush=True)
                if record["status"] != "completed":
                    break
    except Exception as exc:
        errors.append(type(exc).__name__)
    finally:
        if client is not None:
            client.close()
    try:
        verify_search_binding(directory, config)
        final = _index_preflight(config, binding, output / "index_postflight")
        dump_json(output / "index_postflight_result.json", final)
    except Exception as exc:
        errors.append("postflight_" + type(exc).__name__)
    dump_json(output / "records.json", {"items": records})
    summary = {
        "status": "paired_search_collected" if not errors and len(records) == 20 else "paired_search_stopped",
        "errors": sorted(set(errors)), "tasks": 20,
        "completed": sum(row["status"] == "completed" for row in records),
        "failed": sum(row["status"] == "failed" for row in records),
        "not_started": 20 - len(records), "ledger": meter.shared.snapshot(),
        "query_cache_used": False, "gold_read_by_inference": False, "B6_executed": False,
        "answer_generation_executed": False, "holdout_executed": False, "product_modified": False,
    }
    dump_json(output / "summary.json", summary)
    dump_json(output / "manifest.json", {
        "binding_sha256": file_sha256(directory / "binding.json"),
        "approval_sha256": file_sha256(directory / "approved_budget.json"),
        "files_sha256": {
            str(path.relative_to(output)): file_sha256(path)
            for path in output.rglob("*") if path.is_file()
        },
    })
    return summary


def score_search_comparison(directory: Path, output: Path) -> dict[str, Any]:
    """采集结束后才读取原开发金标，保留所有分母；不回写正式旧成绩。"""
    if output.exists():
        raise ValueError("new_search_scoring_directory_required")
    run = directory / "approved_search"
    manifest = _read(run / "manifest.json")
    verify_files(run, manifest)
    if (
        manifest["binding_sha256"] != file_sha256(directory / "binding.json")
        or manifest["approval_sha256"] != file_sha256(directory / "approved_budget.json")
    ):
        raise ValueError("search_scoring_binding_changed")
    protocol = _read(directory / "protocol.json")
    gold_file = directory.parent / "14_评分协议最终验收/retrieval_development_revised_private.json"
    gold = {
        row["qid"]: [item["candidate_current_table_id"] for item in row["current_mapping"]]
        for row in _read(gold_file)["items"]
    }
    records = {row["task_id"]: row for row in _read(run / "records.json")["items"]}
    rows = []
    for task in protocol["tasks"]:
        record = records.get(task["task_id"])
        result = _read(run / record["trace_id"] / "result.json") if record and record["status"] == "completed" else None
        scored = {}
        for arm in ARMS:
            value = result["arms"][arm] if result else None
            candidates = [item["table_id"] for item in value["candidate_pool"]] if value else []
            ranking = value["candidate_table_ids"] if value else []
            scored[arm] = {
                "recall_stage50": table_ranking_metrics(candidates, gold[task["task_id"]], 50),
                "rerank_stage10": table_ranking_metrics(ranking, gold[task["task_id"]], 10),
            }
        rows.append({"task_id": task["task_id"], "status": record["status"] if record else "not_started", "arms": scored})
    summary = {}
    for arm in ARMS:
        summary[arm] = {}
        for stage in ("recall_stage50", "rerank_stage10"):
            values = [row["arms"][arm][stage] for row in rows]
            summary[arm][stage] = {
                "tasks": len(values), "gold_tables": sum(value["gold_tables"] for value in values),
                "hit_tasks": sum(value["hit"] for value in values),
                "hit_tables": sum(value["hit_tables"] for value in values),
                "all_tables_hit_tasks": sum(value["all_tables_hit"] for value in values),
                "mrr": sum(value["reciprocal_rank"] for value in values) / len(values),
            }
    usage = [_read(path) for path in (run / "provider_usage").glob("*.json")]
    approval = _read(directory / "approved_budget.json")
    costs = []
    for item in usage:
        if item["usage_status"] != "reported":
            continue
        measured = item["usage"]
        tokens = measured.get("input_tokens", measured.get("prompt_tokens", measured.get("total_tokens")))
        if tokens is not None:
            costs.append(Decimal(tokens) * Decimal(str(approval["prices_per_million"][item["model"]]["input"])) / 1_000_000)
    result = {
        "status": "paired_search_scored", "arms": summary, "provider_attempts": len(usage),
        "usage_list_price_estimate_cny": str(sum(costs, Decimal(0))),
        "usage_cost_records": len(costs), "cost_is_not_invoice": True,
        "run_summary": _read(run / "summary.json"), "holdout_executed": False,
        "new_formal_development_component_comparison_not_product_or_answer_success": True,
    }
    output.mkdir(parents=True)
    dump_json(output / "per_task.json", {"items": rows})
    dump_json(output / "summary.json", result)
    dump_json(output / "manifest.json", {
        "inputs_sha256": {str(path.resolve()): file_sha256(path) for path in (
            run / "manifest.json", directory / "binding.json", directory / "protocol.json", gold_file,
        )},
        "implementation_sha256": {str(Path(__file__).resolve()): file_sha256(Path(__file__))},
        "files_sha256": {path.name: file_sha256(path) for path in output.glob("*.json")},
    })
    return result


def cmd_retrieval_search_comparison(args: argparse.Namespace) -> int:
    """统一入口分别绑定、执行和计分，真实执行不读取参考答案。"""
    from config.local_profile import build_local_launch
    from config.rag_config import RAGConfig

    if args.action == "score":
        result = score_search_comparison(Path(args.binding_dir).resolve(), Path(args.out_dir).resolve())
    else:
        launch = build_local_launch(ROOT, "reliable")
        with patch.dict(os.environ, launch.environment):
            config = RAGConfig()
            if args.action == "prepare":
                result = prepare_search_comparison(
                    Path(args.binding_dir).resolve(), Path(args.out_dir).resolve(), config,
                    approval_text=args.approval_text, approval_date=args.approval_date,
                )
            else:
                result = run_search_comparison(Path(args.binding_dir).resolve(), config)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(result.get("errors") or result.get("run_summary", {}).get("errors")))
