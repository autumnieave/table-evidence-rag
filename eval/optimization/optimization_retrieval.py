"""五组检索的可注入对照内核；不接供应商、不读评分金标、不更改产品检索器。"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import re
import time
from typing import Any, Callable

from filters.entity_gate import query_entities


SearchProvider = Callable[[str, frozenset[str] | None, int], list[dict[str, Any]]]
RerankProvider = Callable[[str, list[dict[str, Any]]], list[str]]


def query_scope(query: str, metadata: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """仅从真实问题与全语料闭词表取公司、代码、年份；不推断实际预测和季度性质。"""
    names = {
        entity for record in metadata.values() for entity in record.get("entities", [])
        if not entity.isdigit()
    }
    companies, codes = query_entities(query, names)
    period_query = re.sub(r"《[^》]*》", "", query)
    years = sorted(set(re.findall(r"(?<!\d)20\d{2}(?!\d)", period_query)))
    return {
        "entities": sorted(set(companies + codes)), "years": years,
        "year_basis": "query_outside_report_titles_not_publication_year",
        "unknown_metadata_policy": "keep_and_audit",
    }


def eligible_points(scope: dict[str, Any], metadata: dict[str, dict[str, Any]]) -> frozenset[str] | None:
    """已知冲突才排除；未知实体或期间保留，不把发布时间当财务期间。"""
    if not scope["entities"] and not scope["years"]:
        return None
    entities, years = set(scope["entities"]), set(scope["years"])
    eligible = []
    for identifier, record in metadata.items():
        known_entities = set(record.get("entities", []))
        known_years = {period[:4] for period in record.get("fiscal_periods", [])}
        if entities and known_entities and not entities & known_entities:
            continue
        if years and known_years and not years & known_years:
            continue
        eligible.append(identifier)
    return frozenset(eligible)


def bm25_search_provider(index: Any) -> SearchProvider:
    """把白名单转换为BM25评分前的下标，不过滤已经截断的TopK；不改缓存。"""
    id_to_index = {str(document["id"]): offset for offset, document in enumerate(index.docs)}
    if len(id_to_index) != len(index.docs):
        raise ValueError("duplicate_bm25_point_ids")

    def search(query: str, allowed: frozenset[str] | None, depth: int) -> list[dict[str, Any]]:
        if allowed is not None and not allowed <= id_to_index.keys():
            raise ValueError("bm25_filter_contains_unknown_points")
        indices = None if allowed is None else sorted(id_to_index[identifier] for identifier in allowed)
        return index.retrieve(query, top_k=depth, candidate_indices=indices)

    return search


def qdrant_search_provider(
    client: Any, collection: str, embed_query: Callable[[str], list[float]],
    metadata: dict[str, dict[str, Any]], *, exact: bool = False,
) -> SearchProvider:
    """白名单下推；exact仅供显式诊断候选，默认沿用历史搜索行为且不修改集合。"""
    from qdrant_client import models

    if type(exact) is not bool or not collection.strip() or any(
        str(record.get("id")) != identifier for identifier, record in metadata.items()
    ):
        raise ValueError("invalid_dense_snapshot_identity")

    def search(query: str, allowed: frozenset[str] | None, depth: int) -> list[dict[str, Any]]:
        if not query.strip() or type(depth) is not int or depth <= 0:
            raise ValueError("invalid_dense_request")
        if allowed is not None and not allowed <= metadata.keys():
            raise ValueError("dense_filter_contains_unknown_points")
        if allowed is not None and not allowed:
            return []
        query_filter = None
        if allowed is not None:
            query_filter = models.Filter(must=[
                models.HasIdCondition(has_id=[metadata[identifier]["id"] for identifier in sorted(allowed)]),
            ])
        vector = embed_query(query)
        if not vector or any(
            type(value) not in (float, int) or not math.isfinite(value) for value in vector
        ):
            raise ValueError("invalid_query_embedding")
        search_options = {"search_params": models.SearchParams(exact=True)} if exact else {}
        response = client.query_points(
            collection_name=collection, query=vector, limit=depth,
            with_payload=True, query_filter=query_filter, **search_options,
        )
        hits = [{"id": point.id, "score": point.score, "payload": point.payload} for point in response.points]
        _validate_hits(hits, metadata, allowed, depth)
        return hits

    return search


def _validate_hits(
    hits: list[dict[str, Any]], metadata: dict[str, dict[str, Any]],
    allowed: frozenset[str] | None, depth: int,
) -> None:
    identifiers = [str(hit["id"]) for hit in hits]
    if len(identifiers) > depth or len(set(identifiers)) != len(identifiers):
        raise ValueError("invalid_or_duplicate_retrieval_hits")
    if any(identifier not in metadata for identifier in identifiers):
        raise ValueError("retrieval_point_not_in_bound_snapshot")
    if allowed is not None and not set(identifiers) <= allowed:
        raise ValueError("provider_did_not_apply_prefilter")
    if any(not math.isfinite(float(hit["score"])) for hit in hits):
        raise ValueError("nonfinite_retrieval_score")
    for hit in hits:
        expected = metadata[str(hit["id"])].get("payload_content_sha256")
        if expected and hashlib.sha256(hit["payload"]["content"].encode("utf-8")).hexdigest() != expected:
            raise ValueError("retrieval_payload_changed_from_snapshot")


def _rrf(dense: list[dict[str, Any]], sparse: list[dict[str, Any]]) -> list[dict[str, Any]]:
    points = {}
    scores: dict[str, float] = {}
    for hits in (dense, sparse):
        for rank, hit in enumerate(hits, 1):
            identifier = str(hit["id"])
            points.setdefault(identifier, hit)
            scores[identifier] = scores.get(identifier, 0.0) + 1.0 / (60 + rank)
    return [
        {**deepcopy(points[identifier]), "score": scores[identifier]}
        for identifier in sorted(scores, key=lambda identifier: (-scores[identifier], identifier))
    ]


def _table_pool(
    hits: list[dict[str, Any]], metadata: dict[str, dict[str, Any]], limit: int,
) -> list[dict[str, Any]]:
    pool, seen = [], set()
    for rank, hit in enumerate(hits, 1):
        identifier = str(hit["id"])
        table_id = metadata[identifier].get("table_id")
        if not table_id or table_id in seen:
            continue
        seen.add(table_id)
        pool.append({
            "table_id": table_id, "representative_point_id": identifier,
            "original_point_rank": rank, "score": hit["score"],
            "content": hit["payload"]["content"],
        })
        if len(pool) == limit:
            break
    return pool


def execute_retrieval_arm(
    arm: str, query: str, metadata: dict[str, dict[str, Any]],
    dense: SearchProvider, sparse: SearchProvider, rerank: RerankProvider, *,
    depth: int = 200, table_limit: int = 50, final_limit: int = 10,
) -> dict[str, Any]:
    """独立执行单组所需调用并计时；不复用其他组的召回、向量或精排返回。"""
    if (
        arm not in {"R0", "R1", "R2", "R3", "R4"} or not query.strip()
        or any(type(value) is not int for value in (depth, table_limit, final_limit))
        or not 0 < final_limit <= table_limit <= depth
    ):
        raise ValueError("invalid_independent_retrieval_request")
    started = time.perf_counter()
    scope = query_scope(query, metadata) if arm in {"R3", "R4"} else None
    allowed = eligible_points(scope, metadata) if scope is not None else None
    calls = []
    routes = []
    for name, provider in (("dense", dense), ("bm25", sparse)):
        if arm == "R0" and name == "bm25" or arm == "R1" and name == "dense":
            continue
        route_started = time.perf_counter()
        hits = provider(query, allowed, depth)
        _validate_hits(hits, metadata, allowed, depth)
        routes.append(hits)
        calls.append({
            "route": name, "prefilter_requested": allowed is not None,
            "eligible_points": len(allowed) if allowed is not None else len(metadata),
            "point_ids": [str(hit["id"]) for hit in hits],
            "unmapped_point_ids": [
                str(hit["id"]) for hit in hits if not metadata[str(hit["id"])].get("table_id")
            ],
            "elapsed_seconds": time.perf_counter() - route_started,
        })
    fused = _rrf(*routes) if len(routes) == 2 else routes[0]
    pool = _table_pool(fused, metadata, table_limit)
    fingerprint = hashlib.sha256(json.dumps(
        pool, sort_keys=True, ensure_ascii=False,
    ).encode("utf-8")).hexdigest()
    order = [item["table_id"] for item in pool]
    rerank_seconds = None
    if arm == "R4":
        rerank_started = time.perf_counter()
        order = rerank(query, deepcopy(pool)) if pool else []
        if len(order) != len(pool) or len(set(order)) != len(order) or set(order) != {
            item["table_id"] for item in pool
        }:
            raise ValueError("reranker_changed_same_candidate_pool")
        rerank_seconds = time.perf_counter() - rerank_started
    return {
        "arm": arm, "query": query, "status": "completed", "scope": scope,
        "calls": calls, "point_stage_ranking": [str(hit["id"]) for hit in fused],
        "candidate_pool": pool, "input_pool_sha256": fingerprint,
        "candidate_table_ids": order, "final_table_ids": order[:final_limit],
        "rerank_elapsed_seconds": rerank_seconds,
        "elapsed_seconds": time.perf_counter() - started,
        "timing_kind": "independent_retrieval_request",
        "limits": {"route_depth": depth, "candidate_tables": table_limit, "final_tables": final_limit},
        "shared_results_used": False, "final_context_assembly_observed": False,
        "business_success": None,
    }


def compare_retrieval_arms(
    query: str, metadata: dict[str, dict[str, Any]], dense: SearchProvider, sparse: SearchProvider,
    rerank: RerankProvider, *, depth: int = 200, table_limit: int = 50, final_limit: int = 10,
) -> dict[str, Any]:
    """执行R0至R4组件对照并记录阶段排名；输入没有题号、答案、金标表或人工条件。"""
    if not query.strip() or depth <= 0 or not 0 < final_limit <= table_limit <= depth:
        raise ValueError("invalid_retrieval_comparison_limits")
    scope = query_scope(query, metadata)
    allowed = eligible_points(scope, metadata)
    calls = []

    def collect(provider: SearchProvider, name: str, selection: frozenset[str] | None) -> list[dict[str, Any]]:
        started = time.perf_counter()
        hits = provider(query, selection, depth)
        _validate_hits(hits, metadata, selection, depth)
        calls.append({
            "route": name, "prefilter_requested": selection is not None,
            "eligible_points": len(selection) if selection is not None else len(metadata),
            "point_ids": [str(hit["id"]) for hit in hits],
            "unmapped_point_ids": [
                str(hit["id"]) for hit in hits if not metadata[str(hit["id"])].get("table_id")
            ],
            "elapsed_seconds": time.perf_counter() - started,
        })
        return hits

    raw_dense, raw_sparse = collect(dense, "dense_raw", None), collect(sparse, "bm25_raw", None)
    scoped_dense = collect(dense, "dense_scoped", allowed)
    scoped_sparse = collect(sparse, "bm25_scoped", allowed)
    raw_fused = _rrf(raw_dense, raw_sparse)
    scoped_fused = _rrf(scoped_dense, scoped_sparse)
    rankings = {
        "R0": _table_pool(raw_dense, metadata, table_limit),
        "R1": _table_pool(raw_sparse, metadata, table_limit),
        "R2": _table_pool(raw_fused, metadata, table_limit),
        "R3": _table_pool(scoped_fused, metadata, table_limit),
    }
    pool_before = deepcopy(rankings["R3"])
    started = time.perf_counter()
    reranked = rerank(query, deepcopy(pool_before)) if pool_before else []
    if (
        len(reranked) != len(pool_before) or len(set(reranked)) != len(reranked)
        or set(reranked) != {item["table_id"] for item in pool_before}
    ):
        raise ValueError("reranker_changed_same_candidate_pool")
    rerank_seconds = time.perf_counter() - started
    by_id = {item["table_id"]: item for item in pool_before}
    rankings["R4"] = [by_id[identifier] for identifier in reranked]
    fingerprint = hashlib.sha256(json.dumps(
        pool_before, sort_keys=True, ensure_ascii=False,
    ).encode("utf-8")).hexdigest()
    return {
        "query": query, "scope": scope, "calls": calls,
        "rankings": {arm: {
            "candidate_table_ids": [item["table_id"] for item in pool],
            "final_table_ids": [item["table_id"] for item in pool[:final_limit]],
            "representatives": pool,
        } for arm, pool in rankings.items()},
        "point_stage_rankings": {
            "raw_dense": [str(hit["id"]) for hit in raw_dense],
            "raw_bm25": [str(hit["id"]) for hit in raw_sparse],
            "prefiltered_dense": [str(hit["id"]) for hit in scoped_dense],
            "prefiltered_bm25": [str(hit["id"]) for hit in scoped_sparse],
            "raw_fused": [str(hit["id"]) for hit in raw_fused],
            "prefiltered_fused": [str(hit["id"]) for hit in scoped_fused],
        },
        "rerank_input_pool_sha256": fingerprint, "rerank_elapsed_seconds": rerank_seconds,
        "final_context_assembly_observed": False,
        "r_current_status": "requires_product_trace_adapter_not_equivalent_to_R4",
        "metric_scores_in_inference": False,
        "limits": {
            "route_depth": depth, "candidate_tables": table_limit, "final_tables": final_limit,
            "rrf_constant": 60, "rerank_view": "first_ranked_row_representative_per_table",
            "timing": "component_wall_times_only_shared_calls_not_independent_arm_P95",
        },
    }
