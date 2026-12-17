"""求职专项独立预算适配，复用既有HTTP采集及跨进程账本，不继承历史授权。"""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
import math
from pathlib import Path
import re
from threading import Lock
from typing import Any, Iterator
from unittest.mock import patch
from urllib.parse import urlparse

from eval.benchmark_budget import MODELS, ProviderBudgetExceeded, ProviderMeter, SharedReservationLedger
from eval.optimization.optimization_prepare import check_next_task_budget
from eval.retrieval.retrieval_routes import deny_network
from utils.observability import get_trace


BATCH_ID = "optimization_20261215"
_HTTP_CAPTURE_LOCK = Lock()


def validate_optimization_budget(budget: dict[str, Any], execution: str) -> None:
    """验证本批金额、尝试、模型单价与实现绑定；离线资格不能用于真实HTTP。"""
    if (
        execution not in {"offline_mock", "live"}
        or budget.get("authorization") != BATCH_ID or budget.get("batch_id") != BATCH_ID
        or budget.get("phase") not in {"development", "holdout"}
        or type(budget.get("max_cost_cny")) not in (int, float)
        or not math.isfinite(budget["max_cost_cny"]) or budget["max_cost_cny"] <= 0
        or type(budget.get("max_provider_attempts")) is not int or budget["max_provider_attempts"] <= 0
        or budget.get("provider_host") != "dashscope.aliyuncs.com"
        or budget.get("region") != "cn-beijing" or budget.get("capture_provider_body") is not True
        or not Path(budget.get("shared_ledger", "")).is_absolute()
        or set(budget.get("prices_per_million", {})) != MODELS
        or "max_provider_requests" in budget
        or type(budget.get("require_request_scope", False)) is not bool
    ):
        raise ValueError("invalid_optimization_budget")
    if budget["phase"] == "holdout" and (
        budget.get("scope") != "joint_holdout_j0_j2_a1_a2_20261216"
        or budget.get("stage") != "joint_sealed_holdout"
        or budget.get("require_request_scope") is not True
        or budget["max_cost_cny"] > 80 or budget["max_provider_attempts"] > 1100
        or budget.get("authorized_total_cny") != 90
        or budget.get("planned_runs") != {"retrieval": 36, "agent": 80, "agent_turns": 88}
    ):
        raise ValueError("explicit_joint_holdout_scope_required")
    for name in ("protocol_sha256", "execution_binding_sha256"):
        if not isinstance(budget.get(name), str) or not re.fullmatch(r"[0-9a-f]{64}", budget[name]):
            raise ValueError("optimization_budget_binding_required")
    for model, rates in budget["prices_per_million"].items():
        if (
            not isinstance(rates, dict) or set(rates) != {"input", "output"}
            or any(type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0 for rate in rates.values())
            or rates["input"] <= 0 or model in {"text-embedding-v2", "qwen3-rerank"} and rates["output"] != 0
        ):
            raise ValueError("invalid_optimization_model_price")
    if execution == "offline_mock":
        if budget.get("approved") is not False or budget.get("price_source") != "offline_fixture":
            raise ValueError("mock_budget_must_not_claim_live_approval")
    elif (
        budget.get("approved") is not True or not budget.get("approval_text")
        or not budget.get("approval_date") or not budget.get("checked_at")
        or not isinstance(budget.get("price_source"), str)
        or not budget["price_source"].startswith("https://help.aliyun.com/")
    ):
        raise ValueError("new_optimization_live_approval_required")


class OptimizationProviderMeter(ProviderMeter):
    """本批专用、可恢复账本；费用预留与供应商usage分开，失败和重试不退额度。"""

    def __init__(self, budget: dict[str, Any], directory: Path, *, execution: str) -> None:
        validate_optimization_budget(budget, execution)
        self.execution = execution
        self.budget = {**budget, "max_provider_requests": budget["max_provider_attempts"]}
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()
        self.shared = SharedReservationLedger({**self.budget, "execution": execution})
        snapshot = self.shared.snapshot()
        self.requests, self.reserved_cny = snapshot["attempts"], snapshot["reserved_cny"]

    def reserve(self, payload: dict[str, Any]) -> dict[str, Any]:
        """沿用HTTP出口逐次预留；本轮非流式比较拒绝流式旁路。"""
        if payload.get("stream"):
            raise ProviderBudgetExceeded("optimization_nonstreaming_only")
        if self.budget.get("require_request_scope"):
            trace = get_trace()
            scope = trace.extra if trace is not None else {}
            phase = scope.get("phase")
            shared = phase == "shared" and not any(key in scope for key in ("task_id", "arm", "turn"))
            task = (
                phase in {"setup_cleanup", "turn"}
                and all(isinstance(scope.get(key), str) and scope[key].strip() for key in ("task_id", "arm"))
                and (
                    type(scope.get("turn")) is int and scope["turn"] > 0 if phase == "turn"
                    else "turn" not in scope
                )
            )
            if trace is None or not trace.trace_id or not (shared or task):
                raise ProviderBudgetExceeded("optimization_request_scope_required")
        return super().reserve(payload)

    def check_task_headroom(self, reserve_cny: str, reserved_attempts: int) -> None:
        """检查整题启动余量；硬上限仍由每次HTTP事务执行，不声称锁定整个任务。"""
        snapshot = self.shared.snapshot()
        if snapshot["stopped"]:
            raise ProviderBudgetExceeded("optimization_batch_already_stopped")
        check_next_task_budget(
            {**self.budget, "approved": True} if self.execution == "offline_mock" else self.budget,
            str(snapshot["reserved_cny"]), snapshot["attempts"], reserve_cny, reserved_attempts,
        )

    def install(self) -> None:
        """禁止永久改全局HTTP方法，调用方必须使用可恢复的capture_http上下文。"""
        raise RuntimeError("use_optimization_capture_http_context")

    @contextmanager
    def capture_http(self) -> Iterator[dict[str, Any]]:
        """专用评测进程中计量同步HTTP，异常退出也恢复；Mock模式阻断所有真实套接字。"""
        import httpx
        import requests

        def check_destination(url: str, method: str) -> None:
            parsed = urlparse(url)
            if parsed.hostname == self.budget["provider_host"]:
                if parsed.scheme != "https" or parsed.port not in (None, 443):
                    raise ProviderBudgetExceeded("optimization_provider_endpoint_not_allowed")
            elif parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
                raise ProviderBudgetExceeded("optimization_unmetered_external_host")
            elif self.execution == "live":
                collection = self.budget.get("qdrant_collection")
                prefix = f"/collections/{collection}"
                allowed = (
                    parsed.scheme == "http" and parsed.port == 6333 and not parsed.query
                    and (
                        method == "GET" and (parsed.path or "/") in {"/", "/collections", prefix}
                        or method == "POST" and parsed.path in {
                            prefix + "/points/query", prefix + "/points/search",
                            prefix + "/points/scroll", prefix + "/points/count",
                        }
                    )
                )
                if not collection or not allowed:
                    raise ProviderBudgetExceeded("optimization_local_http_mutation_or_endpoint_blocked")

        async def reject_async(*args: Any, **kwargs: Any) -> Any:
            raise ProviderBudgetExceeded("optimization_async_transport_not_instrumented")

        with ExitStack() as stack:
            if not _HTTP_CAPTURE_LOCK.acquire(blocking=False):
                raise RuntimeError("optimization_http_capture_already_active")
            stack.callback(_HTTP_CAPTURE_LOCK.release)
            stack.enter_context(patch.object(httpx.Client, "send", httpx.Client.send))
            stack.enter_context(patch.object(requests.Session, "send", requests.Session.send))
            stack.enter_context(patch.object(httpx.AsyncClient, "send", reject_async))
            attempts = stack.enter_context(deny_network()) if self.execution == "offline_mock" else []
            ProviderMeter.install(self)
            metered_httpx, metered_requests = httpx.Client.send, requests.Session.send

            def send_httpx(client: Any, request: Any, **kwargs: Any) -> Any:
                check_destination(str(request.url), request.method)
                return metered_httpx(client, request, **kwargs)

            def send_requests(session: Any, request: Any, **kwargs: Any) -> Any:
                check_destination(request.url, request.method)
                return metered_requests(session, request, **kwargs)

            stack.enter_context(patch.object(httpx.Client, "send", send_httpx))
            stack.enter_context(patch.object(requests.Session, "send", send_requests))
            yield {"execution": self.execution, "blocked_socket_attempts": attempts}
