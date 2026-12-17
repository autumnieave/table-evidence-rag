"""评测实例上的真实精排及产品链路观测；不更改产品配置，不读取金标。"""

from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
from functools import wraps
import hashlib
import math
from threading import Lock
import time
from typing import Any, Callable
from unittest.mock import patch

from eval.optimization.optimization_retrieval import RerankProvider
from eval.provider_capture import sanitize_request
from utils.observability import get_trace


def rerank_search_provider(reranker: Any) -> RerankProvider:
    """将既有RerankClient接入同池完整重排，拒绝部分结果及非法分数，不静默退回召回序。"""
    def rerank(query: str, pool: list[dict[str, Any]]) -> list[str]:
        if not pool:
            return []
        if (
            not query.strip() or len(pool) > 50 or len({item["table_id"] for item in pool}) != len(pool)
            or any(not isinstance(item["content"], str) or not item["content"].strip() for item in pool)
        ):
            raise ValueError("invalid_same_pool_rerank_input")
        results = reranker.rerank(
            query=query, documents=[item["content"] for item in pool],
            top_n=len(pool), return_documents=False,
        )
        if (
            len(results) != len(pool)
            or any(
                type(item.get("index")) is not int or not 0 <= item["index"] < len(pool)
                or type(item.get("relevance_score")) not in (float, int)
                or not math.isfinite(item["relevance_score"]) for item in results
            )
            or len({item["index"] for item in results}) != len(pool)
        ):
            raise ValueError("incomplete_or_invalid_same_pool_rerank")
        ordered = sorted(results, key=lambda item: (-item["relevance_score"], item["index"]))
        return [pool[item["index"]]["table_id"] for item in ordered]

    return rerank


def _plain(value: Any) -> Any:
    if value is None or type(value) in (str, int, float, bool):
        return value
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return {"python_type": type(value).__name__}


class PipelineCapture:
    """仅在独立评测实例短暂挂接观测；召回、父表、选择、生成和工具调用均记录真实参数。"""

    def __init__(self, pipeline: Any, metadata: dict[str, dict[str, Any]], *, arm: str = "R_current") -> None:
        if arm not in {"R_current", "A0", "A1", "A2", "A3", "A4"}:
            raise ValueError("invalid_capture_arm")
        self.pipeline = pipeline
        self.metadata = metadata
        self.arm = arm
        self.events: list[dict[str, Any]] = []
        self._lock = Lock()
        self._stack: ExitStack | None = None
        self._planners: set[int] = set()
        self._retrievers: set[int] = set()
        self._retriever_classes: set[str] = set()

    def _hits(self, hits: Any) -> dict[str, Any]:
        records = []
        for hit in hits:
            identifier = str(hit.get("id")) if hit.get("id") is not None else None
            metadata = self.metadata.get(identifier, {})
            content = str(hit.get("payload", {}).get("content", ""))
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            bound = metadata.get("payload_content_sha256")
            records.append({
                "point_id": identifier, "score": hit.get("score"),
                "content_sha256": digest,
                "snapshot_content_match": digest == bound if bound else None,
                "table_id": metadata.get("table_id") if bound and digest == bound else None,
                "source_table_binding": hit.get("payload", {}).get("source_table_binding"),
            })
        return {
            "points": records,
            "verified_table_ids": list(dict.fromkeys(item["table_id"] for item in records if item["table_id"])),
            "unbound_point_ids": [item["point_id"] for item in records if not item["table_id"]],
        }

    def _wrap(
        self, method: Callable[..., Any], stage: str,
        output: Callable[[Any], Any] = _plain,
    ) -> Callable[..., Any]:
        @wraps(method)
        def observed(*args: Any, **kwargs: Any) -> Any:
            trace = get_trace()
            event = {
                "stage": stage, "trace_id": trace.trace_id if trace else None,
                "started_perf": time.perf_counter(), "input": _plain({"args": args, "kwargs": kwargs}),
                "status": "running",
            }
            with self._lock:
                event["sequence"] = len(self.events) + 1
                self.events.append(event)
            try:
                result = method(*args, **kwargs)
                event["output"] = output(result)
                event["status"] = "completed"
                return result
            except Exception as exc:
                event.update(status="failed", error_type=type(exc).__name__)
                raise
            finally:
                event["finished_perf"] = time.perf_counter()
                event["elapsed_seconds"] = event["finished_perf"] - event["started_perf"]

        return observed

    def __enter__(self) -> PipelineCapture:
        if self._stack is not None:
            raise RuntimeError("pipeline_capture_already_active")
        self._stack = ExitStack()
        stack = self._stack
        try:
            for name in ("query", "agent_query"):
                if hasattr(self.pipeline, name):
                    stack.enter_context(patch.object(
                        self.pipeline, name, self._wrap(getattr(self.pipeline, name), name),
                    ))
            original_factory = self.pipeline._get_retriever
            capture = self

            class ObservedRetriever:
                def __init__(self, actual: Any) -> None:
                    self.actual = actual
                    self.retrieve = capture._wrap(actual.retrieve, "retriever.retrieve", capture._hits)

                def __getattr__(self, name: str) -> Any:
                    return getattr(self.actual, name)

            def factory(*args: Any, **kwargs: Any) -> Any:
                actual = original_factory(*args, **kwargs)
                with self._lock:
                    self._retriever_classes.add(type(actual).__name__)
                    for name in ("vector_retriever", "bm25_retriever"):
                        component = getattr(actual, name, None)
                        if component is not None and id(component) not in self._retrievers:
                            self._retrievers.add(id(component))
                            stack.enter_context(patch.object(
                                component, "retrieve", self._wrap(component.retrieve, name + ".retrieve", self._hits),
                            ))
                return ObservedRetriever(actual)

            stack.enter_context(patch.object(self.pipeline, "_get_retriever", factory))
            for name in (
                "_gate_query_entities", "_restore_revenue_growth_rows", "_restore_weekly_table_rows",
                "_restore_candidate_table_evidence", "_aggregate_parent_table",
                "_build_candidate_contexts", "_select_evidence", "_filter_citations",
            ):
                if hasattr(self.pipeline, name):
                    stack.enter_context(patch.object(
                        self.pipeline, name, self._wrap(getattr(self.pipeline, name), name),
                    ))
            for attribute, method in (("reranker", "rerank"), ("generator", "generate")):
                component = getattr(self.pipeline, attribute, None)
                if component is not None:
                    stack.enter_context(patch.object(
                        component, method, self._wrap(getattr(component, method), attribute + "." + method),
                    ))
            if hasattr(self.pipeline, "_get_agent_planner"):
                original_planner_factory = self.pipeline._get_agent_planner

                def planner_factory(*args: Any, **kwargs: Any) -> Any:
                    planner = original_planner_factory(*args, **kwargs)
                    if id(planner) not in self._planners:
                        self._planners.add(id(planner))
                        for name in (
                            "execute", "_run_financial", "_run_research", "_call_financial_chatflow",
                            "_run_tool", "_call_llm", "_call_model",
                        ):
                            if hasattr(planner, name):
                                stack.enter_context(patch.object(
                                    planner, name, self._wrap(getattr(planner, name), "planner." + name),
                                ))
                    return planner

                observed_factory = self._wrap(
                    planner_factory, "planner.selected",
                    lambda planner: {"actual_planner_class": type(planner).__name__},
                )
                stack.enter_context(patch.object(self.pipeline, "_get_agent_planner", observed_factory))
            return self
        except BaseException:
            stack.close()
            self._stack = None
            raise

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self._stack is not None:
            self._stack.close()
            self._stack = None

    def snapshot(self) -> dict[str, Any]:
        """导出独立旁路记录；没有生成器调用时上下文为null，不拿来源详情冒充入模材料。"""
        with self._lock:
            events = deepcopy(self.events)
        generations = [event for event in events if event["stage"] == "generator.generate"]
        queries = [event for event in events if event["stage"] == "query"]
        config = getattr(self.pipeline, "config", None)
        fields = (
            "LLM_MODEL", "SUPERVISOR_MODEL", "AGGREGATOR_MODEL", "RERANK_MODEL",
            "AGENT_PLANNER_BACKEND", "AGENT_LANGGRAPH_MULTI_AGENT", "AGENT_PARALLEL_TOOLS",
            "AGENT_RELIABILITY_ENABLED", "QUERY_CACHE_ENABLED", "SEMANTIC_CACHE_ENABLED",
            "HYBRID_ENABLED", "HYBRID_TOPK_VECTOR", "HYBRID_TOPK_BM25", "HYBRID_RRF_K",
            "HYBRID_VECTOR_FLOOR_RATIO", "RETRIEVAL_K", "RERANK_TOP_N",
            "TABLE_EVIDENCE_REPAIR_ENABLED", "EVIDENCE_SELECTION_ENABLED", "ADAPTIVE_EVIDENCE_ENABLED",
            "AGENT_TOOL_PAYLOAD_COMPACT", "AGENT_TOOL_PAYLOAD_MAX_CHARS", "AGENT_TOOL_CONTEXT_MAX_CHARS",
        )
        return sanitize_request({
            "version": "optimization_product_pipeline_capture_v1",
            "capture_point": "actual_component_arguments_not_final_http_body",
            "events": events, "generator_called": bool(generations),
            "generator_inputs": [event["input"] for event in generations] if generations else None,
            "query_answer_paths": [{
                "trace_id": event["trace_id"],
                "status": event["status"],
                "calculation_contract": (event.get("output") or {}).get("calculation_contract"),
                "generation_observed_for_trace": any(
                    generation["trace_id"] == event["trace_id"]
                    and event["started_perf"] <= generation["started_perf"] <= event["finished_perf"]
                    for generation in generations
                ),
                "references": (event.get("output") or {}).get("references"),
            } for event in queries],
            "arm": self.arm, "current_product_not_equivalent_to_R4": self.arm == "R_current",
            "configuration": {name: getattr(config, name, None) for name in fields},
            "caches_explicitly_off": all(
                getattr(config, name, None) is False for name in ("QUERY_CACHE_ENABLED", "SEMANTIC_CACHE_ENABLED")
            ),
            "actual_retriever_classes": sorted(self._retriever_classes),
            "business_success_rate": None,
        })
