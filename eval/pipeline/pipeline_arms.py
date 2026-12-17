"""开发集有限消融：隔离产品增强，保留共同语料、预算和安全核验。"""

from __future__ import annotations

from copy import deepcopy
import time
from typing import Any
from unittest.mock import patch
import uuid

from core.interfaces import IRetriever
from core.retrievers import HandwrittenRetriever, HybridRetriever
from filters.query_filters import QueryFilters


DEVELOPMENT_ARMS = ("A0", "A1", "A2")


def arm_config(config: Any, arm: str) -> Any:
    """复制配置，仅A0关闭待测候选过滤；调用方的产品配置不变。"""
    if arm not in DEVELOPMENT_ARMS:
        raise ValueError("unsupported_development_arm")
    configured = deepcopy(config)
    configured.QUERY_CACHE_ENABLED = False
    configured.SEMANTIC_CACHE_ENABLED = False
    configured.HYBRID_ENABLED = True
    if arm == "A0":
        configured.ENTITY_GATE_ENABLED = False
        configured.ROW_GATE_ENABLED = False
        configured.BOILERPLATE_STRIP_ENABLED = False
    return configured


def arm_definition(config: Any, arm: str) -> dict[str, Any]:
    """返回真实开关及执行位置；不声称财政期前置过滤或单模块普遍增益。"""
    return {
        "arm": arm,
        "retrieval": "dense_sparse_rrf_with_shared_vector_floor",
        "vector_floor_ratio": config.HYBRID_VECTOR_FLOOR_RATIO,
        "query_parser": "shared_empty_QueryFilters_no_llm_parse_or_soft_metadata_bonus",
        "candidate_filters": {
            "position": "after_retrieval_before_parent_expansion",
            "entity": config.ENTITY_GATE_ENABLED,
            "row": config.ROW_GATE_ENABLED,
            "boilerplate": config.BOILERPLATE_STRIP_ENABLED,
            "keep_unknown_entity": config.ENTITY_GATE_KEEP_UNKNOWN,
            "min_keep": config.ENTITY_GATE_MIN_KEEP,
            "financial_period_hard_filter": False,
        },
        "reranker": config.RERANK_MODEL if arm == "A2" else None,
        "generation": "shared_product_generator_and_prompt_when_valid_context_exists",
        "disabled_product_enhancements": [
            "explicit_report_index_constraint", "exact_metric_row_recall",
            "report_scope_special_retrieval",
        ],
        "shared_steps": [
            "parent_document", "vector_floor", "file_diversity", "context_budget",
            "evidence_preparation", "citation_validation", "claim_annotation",
            "same_source_revenue_growth_recovery", "same_source_weekly_table_recovery",
            "verified_percentage_calculation", "deterministic_table_point_answer",
            "deterministic_weekly_answer",
        ],
        "scope": "same_structured_corpus_not_raw_parser_or_dense_only_baseline",
    }


class PlainHybridRetriever(IRetriever):
    """只执行两路召回及RRF，共享向量保底，不调用产品的第三路补召回。"""

    def __init__(self, vector: Any, bm25: Any, config: Any) -> None:
        self.vector = vector
        self.bm25 = bm25
        self.config = config
        self.last_vector: list[dict[str, Any]] = []
        self.last_sparse: list[dict[str, Any]] = []
        self.last_results: list[dict[str, Any]] = []

    def retrieve(
        self, query: str, query_filter: Any = None, top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """召回两路并保存不可变快照，外部访问权限过滤仍向两路透传。"""
        limit = top_k if top_k is not None else self.config.RETRIEVAL_K
        self.last_vector = deepcopy(self.vector.retrieve(
            query, query_filter=query_filter,
            top_k=max(limit, self.config.HYBRID_TOPK_VECTOR),
        ))
        sparse_options = {"top_k": max(limit, self.config.HYBRID_TOPK_BM25)}
        if query_filter is not None:
            sparse_options["query_filter"] = query_filter
        self.last_sparse = deepcopy(self.bm25.retrieve(query, **sparse_options))
        merged: dict[Any, dict[str, Any]] = {}
        for results in (self.last_vector, self.last_sparse):
            for rank, item in enumerate(results, 1):
                key = HybridRetriever._doc_key(item)
                entry = merged.setdefault(key, {
                    "id": item.get("id"), "score": 0.0,
                    "payload": deepcopy(item.get("payload", {})),
                })
                entry["score"] += 1.0 / (self.config.HYBRID_RRF_K + rank)
        results = sorted(merged.values(), key=lambda item: item["score"], reverse=True)
        floor = min(limit, round(limit * self.config.HYBRID_VECTOR_FLOOR_RATIO))
        if floor > 0:
            vector_keys = {HybridRetriever._doc_key(item) for item in self.last_vector}
            vector_docs = [item for item in results if HybridRetriever._doc_key(item) in vector_keys]
            if len(vector_docs) >= floor:
                selected = vector_docs[:floor]
                selected_keys = {HybridRetriever._doc_key(item) for item in selected}
                selected.extend(item for item in results if HybridRetriever._doc_key(item) not in selected_keys)
                results = selected
        self.last_results = deepcopy(results[:limit])
        return deepcopy(self.last_results)


def run_development_arm(
    pipeline: Any, task: dict[str, Any], arm: str,
    qualification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """在专用顺序评测进程运行真实query，返回原始输出并在异常时恢复全部替换。"""
    from eval.pipeline.pipeline_benchmark import CapturingGenerator, CapturingReranker, PreflightError
    from utils.observability import RequestTrace, reset_trace, set_trace

    qualified_holdout = (
        task["split"] == "holdout" and qualification is not None
        and qualification.get("verified") is True
        and task["task_id"] in qualification.get("task_ids_by_arm", {}).get(arm, [])
    )
    if (
        arm not in DEVELOPMENT_ARMS or task["mode"] != "rag"
        or task["category"] not in {"single_table", "cross_period_or_table"}
        or (task["split"] != "development" and not qualified_holdout) or len(task["turns"]) != 1
    ):
        raise PreflightError("development_arm_requires_single_turn_development_rag")
    if pipeline.use_langchain_chain or pipeline.use_langchain_retriever:
        raise PreflightError("development_arm_requires_product_query_orchestration")
    configured = arm_config(pipeline.config, arm)
    bm25 = pipeline.build_bm25_index()
    retriever = PlainHybridRetriever(
        HandwrittenRetriever(pipeline.embedding_client, pipeline.qdrant_client, configured.RETRIEVAL_K),
        bm25, configured,
    )
    ranker = CapturingReranker(pipeline.reranker if arm == "A2" else None)
    generator = CapturingGenerator(pipeline.generator, generate=True)
    original_gate = pipeline._gate_query_entities
    original_recovery = pipeline._restore_revenue_growth_rows
    observed: dict[str, Any] = {}

    def capture_gate(question: str, hits: list[dict[str, Any]], filters: Any) -> Any:
        """委托原闸门，记录筛选前后的完整候选用于识别误排除。"""
        observed["entity_gate_input"] = deepcopy(hits)
        kept, metadata = original_gate(question, hits, filters)
        observed["entity_gate_output"] = deepcopy(kept)
        observed["entity_gate_metadata"] = deepcopy(metadata)
        return kept, metadata

    def capture_candidates(question: str, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """记录共同修复前候选，并委托同源恢复，不增加额外召回路径。"""
        observed["post_filter_candidates_before_parent"] = deepcopy(hits)
        restored = original_recovery(question, hits)
        observed["post_shared_revenue_recovery"] = deepcopy(restored)
        return restored

    replacements = {
        "config": configured, "reranker": ranker, "generator": generator,
        "_get_retriever": lambda: retriever,
        "_parse_filters_with_llm": lambda question: QueryFilters(),
        "_restore_revenue_growth_rows": capture_candidates,
        "_gate_query_entities": capture_gate,
    }
    previous = {
        name: (name in pipeline.__dict__, pipeline.__dict__.get(name))
        for name in replacements
    }
    trace = RequestTrace(trace_id=uuid.uuid4().hex, path="eval/pipeline-benchmark", mode="rag")
    token = set_trace(trace)
    started = time.perf_counter()
    error_type = None
    response = None
    try:
        for name, value in replacements.items():
            setattr(pipeline, name, value)
        with patch("pipelines.rag_pipeline.report_scope_spec", return_value=None):
            try:
                response = pipeline.query(task["turns"][0], verbose=False)
            except Exception as exc:
                error_type = type(exc).__name__
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        return {
            "task_id": task["task_id"], "arm": arm, "category": task["category"],
            "request": {"question": task["turns"][0], "mode": "rag"},
            "definition": arm_definition(configured, arm),
            "response": response, "error_type": error_type,
            "vector_candidates": retriever.last_vector, "sparse_candidates": retriever.last_sparse,
            "retrieval_candidates_before_filter": retriever.last_results, **observed,
            "parent_expanded_rerank_inputs": ranker.inputs, "rerank_outputs": ranker.outputs,
            "generation_contexts": generator.contexts,
            "generation_called": bool(generator.contexts),
            "business_success": None, "human_review_required": True,
            "elapsed_ms": elapsed_ms, "slow_over_40s": elapsed_ms > 40000,
            "trace": trace.finalize(status="error" if error_type else "ok").as_dict(),
            "trace_usage_scope": "existing_single_record_not_total_model_usage",
            "total_model_tokens": None,
        }
    finally:
        reset_trace(token)
        for name, (existed, value) in previous.items():
            if existed:
                setattr(pipeline, name, value)
            else:
                delattr(pipeline, name)
