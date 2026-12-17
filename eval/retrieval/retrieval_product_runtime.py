"""产品检索专用采集与HTTP计量；只截获答案生成，不替换检索、过滤或精排。"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import wraps
import json
import math
from pathlib import Path
import socket
from threading import Event, Lock, Thread, get_ident, local
import time
from typing import Any, Callable, Iterator
from unittest.mock import patch

from eval.benchmark_assets import dump_json
from eval.benchmark_budget import ProviderBudgetExceeded
from eval.optimization.optimization_budget import OptimizationProviderMeter
from eval.optimization.optimization_runtime import _plain
from eval.provider_capture import sanitize_request
from utils.observability import RequestTrace, reset_trace, set_trace


SCOPE = "product_retrieval_development_twenty_20261216"
ROLE_MODELS = {
    "embedding": "text-embedding-v2", "rerank": "qwen3-rerank",
    "filter": "qwen-flash", "image_title": "qwen-flash",
}
PLACEHOLDER = "本批只采集生成前材料，未调用答案模型。"


def sanitize_product_material(value: Any) -> Any:
    """保留已知财务行结构的列名列表，HTTP头和凭据继续脱敏。"""
    sanitized = sanitize_request(value)

    def restore_columns(original: Any, cleaned: Any) -> None:
        if isinstance(original, dict) and isinstance(cleaned, dict):
            headers = original.get("headers")
            if (
                isinstance(headers, list) and all(isinstance(header, str) for header in headers)
                and isinstance(original.get("cells"), list)
                and ("projection" in original or "row_index" in original)
            ):
                cleaned["headers"] = sanitize_request(headers)
            for key in original:
                if key != "headers" and key in cleaned:
                    restore_columns(original[key], cleaned[key])
        elif isinstance(original, list) and isinstance(cleaned, list):
            for before, after in zip(original, cleaned):
                restore_columns(before, after)

    restore_columns(value, sanitized)
    return sanitized


class ProductProviderMeter(OptimizationProviderMeter):
    """覆盖过滤后台线程与引用线程的真实HTTP尝试，未登记用途不得调用供应商。"""

    def __init__(self, budget: dict[str, Any], directory: Path, *, execution: str) -> None:
        if budget.get("scope") != SCOPE or budget.get("models_allowed") != sorted(set(ROLE_MODELS.values())):
            raise ValueError("product_budget_scope_required")
        super().__init__(budget, directory, execution=execution)
        self.identity = local()
        self.faults: list[dict[str, str]] = []
        self.fault_lock = Lock()

    def fault(self, reason: str) -> None:
        """记录不能被产品内部异常兜底掩盖的失败，主调度据此停止。"""
        with self.fault_lock:
            self.faults.append({
                "case_id": getattr(self.identity, "case_id", "unscoped"), "reason": reason,
            })

    @contextmanager
    def role(self, case_id: str, role: str) -> Iterator[None]:
        """在线程内绑定用途与独立样本身份，不依赖跨线程ContextVar自动继承。"""
        if role not in ROLE_MODELS or getattr(self.identity, "role", None):
            raise ValueError("invalid_or_nested_product_provider_role")
        self.identity.case_id, self.identity.role = case_id, role
        try:
            yield
        finally:
            self.identity.case_id, self.identity.role = None, None

    def reserve(self, payload: dict[str, Any]) -> dict[str, Any]:
        """发送前检查用途、模型、输出上限和请求大小，重试逐次占用同一持久账本。"""
        role = getattr(self.identity, "role", None)
        try:
            if role not in ROLE_MODELS or payload.get("model") != ROLE_MODELS[role]:
                raise ProviderBudgetExceeded("product_unscoped_or_answer_model_forbidden")
            if role in {"filter", "image_title"}:
                expected = 256 if role == "filter" else 128
                if payload.get("max_tokens") != expected or payload.get("tools") or payload.get("stream"):
                    raise ProviderBudgetExceeded("product_chat_role_contract_changed")
            from eval.benchmark_budget import input_token_upper_estimate

            upper = input_token_upper_estimate(payload, repeat_rerank_query=True)
            if upper > self.budget["max_input_proxy_per_attempt"]:
                raise ProviderBudgetExceeded("product_request_input_proxy_exceeded")
            record = super().reserve(payload)
            self.identity.call_id = record["call_id"]
            return record
        except Exception as exc:
            self.fault(type(exc).__name__)
            raise

    def finish(
        self, record: dict[str, Any], *, usage: Any = None, status: Any = None,
        error: str | None = None,
    ) -> None:
        """保留所有失败及响应usage；即使产品吞掉异常也不能把该样本记为正常完成。"""
        record.update({
            "case_id": getattr(self.identity, "case_id", None),
            "role": getattr(self.identity, "role", None),
            "trace_id": getattr(self.identity, "case_id", None),
        })
        super().finish(record, usage=usage, status=status, error=error)
        if error or status is not None and status != 200:
            self.fault(error or f"http_{status}")

    @contextmanager
    def capture_http(self) -> Iterator[dict[str, Any]]:
        """保存对应调用的原响应，线程身份隔离；不记录HTTP请求头和密钥。"""
        import httpx
        import requests

        with super().capture_http() as audit:
            original_httpx, original_requests = httpx.Client.send, requests.Session.send
            connect, connect_ex = socket.socket.connect, socket.socket.connect_ex

            def observe(send: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
                self.identity.call_id = None
                self.identity.in_http = True
                try:
                    response = send(*args, **kwargs)
                finally:
                    self.identity.in_http = False
                call_id = self.identity.call_id
                if call_id:
                    try:
                        value = response.json()
                    except ValueError:
                        value = {"non_json_body": response.text}
                    dump_json(self.directory.parent / "provider_responses" / f"{call_id}.json", {
                        "call_id": call_id, "case_id": getattr(self.identity, "case_id", None),
                        "role": getattr(self.identity, "role", None), "http_status": response.status_code,
                        "response_json": sanitize_request(value), "headers_recorded": False,
                    })
                return response

            def socket_connect(method: Callable[..., Any], client: Any, address: Any) -> Any:
                if (
                    not getattr(self.identity, "in_http", False) or not isinstance(address, tuple)
                    or len(address) < 2 or address[1] not in {443, 6333}
                ):
                    self.fault("raw_socket_or_sql_forbidden")
                    raise ProviderBudgetExceeded("product_raw_socket_or_sql_forbidden")
                return method(client, address)

            with (
                patch.object(httpx.Client, "send", lambda *args, **kwargs: observe(original_httpx, *args, **kwargs)),
                patch.object(requests.Session, "send", lambda *args, **kwargs: observe(original_requests, *args, **kwargs)),
                patch.object(socket.socket, "connect", lambda *args: socket_connect(connect, *args)),
                patch.object(socket.socket, "connect_ex", lambda *args: socket_connect(connect_ex, *args)),
            ):
                yield audit


def validate_product_ranking(ranking: Any, documents: list[str], top_n: int) -> None:
    """拒绝少返、重复索引、越界或非法分数，不用召回序补足精排结果。"""
    if (
        not isinstance(ranking, list) or len(ranking) != min(top_n, len(documents))
        or any(
            not isinstance(item, dict) or type(item.get("index")) is not int
            or not 0 <= item["index"] < len(documents)
            or type(item.get("relevance_score")) not in (float, int)
            or not math.isfinite(item["relevance_score"])
            or not 0 <= item["relevance_score"] <= 1 for item in ranking
        )
        or len({item["index"] for item in ranking}) != len(ranking)
        or any(left["relevance_score"] < right["relevance_score"] for left, right in zip(ranking, ranking[1:]))
    ):
        raise ValueError("product_invalid_or_incomplete_ranking")


class ProductQueryCapture:
    """采集真实方法的输入输出与生成前边界；实例只服务一个任务组，不共享模型或状态。"""

    def __init__(self, pipeline: Any, meter: ProductProviderMeter, case_id: str) -> None:
        self.pipeline, self.meter, self.case_id = pipeline, meter, case_id
        self.stages: list[dict[str, Any]] = []
        self.generated: list[dict[str, Any]] = []
        self.references: list[dict[str, Any]] | None = None
        self.boundary: float | None = None
        self.started = 0.0
        self.main_thread = get_ident()
        self.observation_seconds = 0.0
        self.boundary_observation_seconds: float | None = None
        self.lock = Lock()
        self.workers: list[Event] = []
        self.threads: list[Thread] = []

    def _record(self, name: str, arguments: Any, output: Any, elapsed: float) -> None:
        started = time.perf_counter()
        with self.lock:
            self.stages.append({
                "stage": name, "elapsed_ms": elapsed * 1000,
                "arguments": sanitize_product_material(_plain(arguments)),
                "output": sanitize_product_material(_plain(output)),
            })
        if get_ident() == self.main_thread:
            self.observation_seconds += time.perf_counter() - started

    def _method(self, method: Callable[..., Any], name: str) -> Callable[..., Any]:
        @wraps(method)
        def observed(*args: Any, **kwargs: Any) -> Any:
            copied = time.perf_counter()
            arguments = deepcopy({"args": args, "kwargs": kwargs})
            if get_ident() == self.main_thread:
                self.observation_seconds += time.perf_counter() - copied
            started = time.perf_counter()
            output = method(*args, **kwargs)
            if name == "_filter_citations":
                self.boundary = time.perf_counter()
                self.boundary_observation_seconds = self.observation_seconds
                self.references = deepcopy(output)
            self._record(name, arguments, output, time.perf_counter() - started)
            return output
        return observed

    def _provider(self, method: Callable[..., Any], role: str) -> Callable[..., Any]:
        @wraps(method)
        def observed(*args: Any, **kwargs: Any) -> Any:
            finished = Event()
            with self.lock:
                self.workers.append(finished)
            started = time.perf_counter()
            try:
                with self.meter.role(self.case_id, role):
                    result = method(*args, **kwargs)
                if role == "rerank":
                    documents = kwargs["documents"] if "documents" in kwargs else args[1]
                    top_n = kwargs.get("top_n", args[2] if len(args) > 2 else len(documents))
                    validate_product_ranking(result, documents, top_n)
                    self._record(role, {"args": args, "kwargs": kwargs}, result, time.perf_counter() - started)
                else:
                    self._record(role, {"input_recorded_in_provider_requests": True},
                                 {"completed": True, "parsed_filters": vars(result) if role == "filter" else None},
                                 time.perf_counter() - started)
                return result
            finally:
                finished.set()
        return observed

    def _generate(self, **kwargs: Any) -> str:
        self.generated.append(deepcopy(kwargs))
        return PLACEHOLDER

    def wait_workers(self) -> None:
        """等后台过滤退出后才撤销HTTP计量，避免8秒join超时后的请求逃离账本。"""
        with self.lock:
            workers = list(self.workers)
            threads = list(self.threads)
        for thread in threads:
            last_update = time.monotonic()
            while thread.is_alive():
                thread.join(1)
                if time.monotonic() - last_update >= 15:
                    print(json.dumps({"case_id": self.case_id, "status": "joining_metered_child_thread"}), flush=True)
                    last_update = time.monotonic()
        for event in workers:
            last_update = time.monotonic()
            while not event.wait(1):
                if time.monotonic() - last_update >= 15:
                    print(json.dumps({"case_id": self.case_id, "status": "waiting_metered_filter_thread"}), flush=True)
                    last_update = time.monotonic()

    @contextmanager
    def install(self) -> Iterator[None]:
        """只短暂包装独立实例；答案替身明确标记，其余方法执行原实现。"""
        with ExitStack() as stack:
            original_start = Thread.start

            def start_thread(thread: Thread) -> None:
                original_start(thread)
                with self.lock:
                    self.threads.append(thread)

            stack.enter_context(patch.object(Thread, "start", start_thread))
            for owner, name, role in (
                (self.pipeline, "_parse_filters_with_llm", "filter"),
                (self.pipeline, "_extract_image_title_with_llm", "image_title"),
                (self.pipeline.embedding_client, "generate_embeddings", "embedding"),
                (self.pipeline.reranker, "rerank", "rerank"),
            ):
                stack.enter_context(patch.object(owner, name, self._provider(getattr(owner, name), role)))
            for name in (
                "_gate_query_entities", "_restore_revenue_growth_rows", "_restore_weekly_table_rows",
                "_restore_candidate_table_evidence", "_aggregate_parent_table", "_select_evidence",
                "_project_selected_table_rows", "_filter_citations",
            ):
                stack.enter_context(patch.object(self.pipeline, name, self._method(getattr(self.pipeline, name), name)))
            retriever = self.pipeline._get_retriever()
            for owner, name in (
                (retriever, "retrieve"), (retriever.vector_retriever, "retrieve"),
                (retriever.bm25_retriever, "retrieve"),
            ):
                label = type(owner).__name__ + "." + name
                stack.enter_context(patch.object(owner, name, self._method(getattr(owner, name), label)))
            stack.enter_context(patch.object(self.pipeline.generator, "generate", self._generate))
            try:
                yield
            finally:
                self.wait_workers()

    def run(self, query: str, *, request_scope: dict[str, Any] | None = None) -> dict[str, Any]:
        """运行单题并返回原始检索、交付与真实生成入参，确定性作答另列。"""
        trace = RequestTrace(trace_id=self.case_id, mode=SCOPE, extra=request_scope or {})
        token = set_trace(trace)
        result, error = None, None
        try:
            with self.install():
                self.started = time.perf_counter()
                result = self.pipeline.query(query, verbose=False)
        except Exception as exc:
            error = type(exc).__name__
        finally:
            reset_trace(token)
        if len(self.generated) > 1:
            error = "multiple_generation_entries"
        contexts = self.generated[0].get("contexts") if self.generated else None
        if contexts is not None:
            identities = [ref["evidence_id"] for ref in self.references or []]
            if len(contexts) != len(identities) or any(
                not text.startswith(f"[{identity}]\n") for text, identity in zip(contexts, identities)
            ):
                error = "product_generation_reference_mismatch"
        faults = [item for item in self.meter.faults if item["case_id"] == self.case_id]
        return {
            "case_id": self.case_id, "query": query, "status": "failed" if error or faults else "completed",
            "error_type": error, "provider_faults": faults, "stages": self.stages,
            "actual_generator_arguments": self.generated[0] if self.generated else None,
            "generator_intercepted": bool(self.generated),
            "deterministic_result": result if result is not None and not self.generated else None,
            "post_citation_references": self.references,
            "before_generation_ms": (
                self.boundary - self.started - self.boundary_observation_seconds
            ) * 1000 if self.boundary is not None else None,
            "before_generation_observed_ms": (
                self.boundary - self.started
            ) * 1000 if self.boundary is not None else None,
            "serial_observer_overhead_ms": (
                self.boundary_observation_seconds * 1000
            ) if self.boundary_observation_seconds is not None else None,
            "latency_limit": "扣除主线程显式复制序列化开销，仍为有观测干扰的实测；后台并行耗时不可直接累加扣除",
            "latency_boundary": "_filter_citations_return",
            "trace_stage_ms": trace.stages_ms, "trace_extra": trace.extra,
            "answer_generation_executed": False, "answer_accuracy": None, "agent_completion": None,
        }
