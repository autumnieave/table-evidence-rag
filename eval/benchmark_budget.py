"""评测进程专用的供应商调用预算及usage原件，不改变业务返回内容。"""

from __future__ import annotations

from functools import wraps
from contextvars import ContextVar
from datetime import datetime
import json
import math
import hashlib
from pathlib import Path
import sqlite3
from threading import Lock
from typing import Any, Iterator
from urllib.parse import urlparse
import uuid
from zoneinfo import ZoneInfo


MODELS = {"qwen3.5-plus", "qwen-flash", "text-embedding-v2", "qwen3-rerank"}
S2_AUTHORIZATION = "S2_retrieval_routes_only"
S2_MODELS = MODELS - {"qwen3.5-plus"}
FOUNDATION_SCOPES = {
    "A2_two_reports_20261207": (2, 14, {"qwen-long", "qwen3.5-flash"}),
    "C0_C1_shared_20261207": (50, 1500, MODELS),
    "E0_E1_evidence_20261207": (5, 200, MODELS),
    "A0_A1_adaptive_evidence_20261207": (5, 200, MODELS),
    "E0_E1_evidence_20261208": (5, 200, MODELS),
    "A0_A1_adaptive_evidence_20261208": (5, 200, MODELS),
    "F0_F1_final_20261208": (30, 1000, MODELS),
    "local_delivery_sse_20261208": (3, 100, MODELS),
    "local_clarification_sse_20261208": (1, 30, MODELS),
    "local_candidate_a1_j2_20261216": (8, 60, MODELS),
    "local_candidate_source_recheck_20261216": (2, 30, MODELS),
}
PROVIDER_DISPATCH_ALLOWED: ContextVar[bool] = ContextVar("provider_dispatch_allowed", default=True)


def validate_foundation_budget(budget: dict[str, Any]) -> None:
    """校验本次新批准的两个独立范围，不复用历史付费资格。"""
    maximum, attempts, models = FOUNDATION_SCOPES[budget["authorization"]]
    today = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    if (
        budget.get("approved") is not True
        or budget.get("approval_text") != "批准"
        or budget.get("approval_date") != today
        or budget.get("provider_host") != "dashscope.aliyuncs.com"
        or budget.get("region") != "cn-beijing"
        or type(budget.get("max_cost_cny")) not in (int, float)
        or not math.isfinite(budget["max_cost_cny"])
        or not 0 < budget["max_cost_cny"] <= maximum
        or type(budget.get("max_provider_requests")) is not int
        or not 0 < budget["max_provider_requests"] <= attempts
        or set(budget.get("prices_per_million", {})) != models
        or not Path(budget.get("shared_ledger", "")).is_absolute()
        or budget.get("capture_provider_body") is not True
        or not budget.get("price_source") or budget.get("checked_at") != today
    ):
        raise ValueError("invalid_foundation_budget")
    for name in ("proposal_sha256", "execution_binding_sha256"):
        digest = budget.get(name, "")
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("invalid_foundation_approval_binding")
    for rates in budget["prices_per_million"].values():
        if set(rates) != {"input", "output"} or any(
            type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0
            for rate in rates.values()
        ) or rates["input"] <= 0:
            raise ValueError("invalid_foundation_price")


class SharedReservationLedger:
    """SQLite事务在进程间共享尝试及费用，重启不重置，失败不退额度。"""

    def __init__(self, budget: dict[str, Any]) -> None:
        self.path = Path(budget["shared_ledger"])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.budget = budget
        self.digest = hashlib.sha256(json.dumps(
            budget, ensure_ascii=False, sort_keys=True,
        ).encode("utf-8")).hexdigest()
        with sqlite3.connect(self.path, timeout=30) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS scope "
                "(id INTEGER PRIMARY KEY CHECK(id=1), fingerprint TEXT, attempts INTEGER, reserved REAL)"
            )
            connection.execute("CREATE TABLE IF NOT EXISTS stop (id INTEGER PRIMARY KEY CHECK(id=1), reason TEXT)")
            connection.execute(
                "INSERT OR IGNORE INTO scope VALUES (1, ?, 0, 0)", (self.digest,),
            )
            if connection.execute("SELECT fingerprint FROM scope WHERE id=1").fetchone()[0] != self.digest:
                raise ValueError("shared_budget_fingerprint_mismatch")

    def reserve(self, amount: float) -> tuple[int, float]:
        """在同一写事务中检查上限并持久化，越界请求不得到达网络。"""
        with sqlite3.connect(self.path, timeout=30) as connection:
            connection.execute("BEGIN IMMEDIATE")
            digest, attempts, reserved = connection.execute("SELECT fingerprint, attempts, reserved FROM scope WHERE id=1").fetchone()
            if digest != self.digest:
                raise ValueError("shared_budget_fingerprint_mismatch")
            blocked = bool(connection.execute("SELECT reason FROM stop WHERE id=1").fetchone())
            if blocked or attempts >= self.budget["max_provider_requests"] or reserved + amount > self.budget["max_cost_cny"]:
                connection.execute("INSERT OR IGNORE INTO stop VALUES (1, 'shared_provider_budget_exhausted')")
                blocked = True
            else:
                attempts, reserved = attempts + 1, reserved + amount
                connection.execute("UPDATE scope SET attempts=?, reserved=? WHERE id=1", (attempts, reserved))
        if blocked:
            raise ProviderBudgetExceeded("shared_provider_budget_exhausted")
        return attempts, reserved

    def snapshot(self) -> dict[str, Any]:
        """读取跨进程累计数，不连接供应商或业务数据库。"""
        with sqlite3.connect(self.path, timeout=30) as connection:
            attempts, reserved = connection.execute("SELECT attempts, reserved FROM scope WHERE id=1").fetchone()
            stopped = connection.execute("SELECT reason FROM stop WHERE id=1").fetchone()
        return {"attempts": attempts, "reserved_cny": reserved, "budget_sha256": self.digest,
                "stopped": stopped[0] if stopped else None}


def validate_s2_budget(budget: dict[str, Any]) -> None:
    """单独校验检索实验资格，拒绝草案和旧阶段授权。"""
    if (
        budget.get("authorization") != S2_AUTHORIZATION
        or budget.get("approved") is not True
        or budget.get("answer_generation_allowed") is not False
        or budget.get("region") != "cn-beijing"
        or budget.get("provider_host") != "dashscope.aliyuncs.com"
        or budget.get("groups") != {"R0": 18, "RQ": 18, "T": 12}
        or not isinstance(budget.get("protocol_sha256"), str)
        or len(budget["protocol_sha256"]) != 64
        or any(char not in "0123456789abcdef" for char in budget["protocol_sha256"])
        or type(budget.get("max_cost_cny")) not in (int, float)
        or not math.isfinite(budget["max_cost_cny"])
        or not 0 < budget["max_cost_cny"] <= 20
        or type(budget.get("max_provider_requests")) is not int
        or not 0 < budget["max_provider_requests"] <= 400
        or budget.get("price_source") != "https://help.aliyun.com/zh/model-studio/model-pricing"
        or not budget.get("checked_at")
        or set(budget.get("prices_per_million", {})) != S2_MODELS
    ):
        raise ValueError("invalid_S2_retrieval_budget")
    for rates in budget["prices_per_million"].values():
        if set(rates) != {"input", "output"} or any(
            type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0
            for rate in rates.values()
        ) or rates["input"] <= 0:
            raise ValueError("invalid_S2_price")
    if any(budget["prices_per_million"][model]["output"] != 0 for model in S2_MODELS - {"qwen-flash"}):
        raise ValueError("invalid_S2_nonchat_output_price")


def input_token_upper_estimate(payload: dict[str, Any], repeat_rerank_query: bool = False) -> int:
    """按序列化字节预留代理上界；精排额外预留逐文档query开销。"""
    bound = len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) + 4096
    if repeat_rerank_query and payload.get("model") == "qwen3-rerank":
        documents, query = payload.get("input", {}).get("documents"), payload.get("input", {}).get("query")
        if not isinstance(documents, list) or not documents or not isinstance(query, str):
            raise ProviderBudgetExceeded("invalid_S2_rerank_payload")
        bound += (len(documents) - 1) * len(query.encode("utf-8"))
    return bound


def validate_budget(budget: dict[str, Any], authorization: str = "P1_B0_only") -> None:
    """校验一次B0预算；缺失单价和非有限上限不能作为执行资格。"""
    if authorization in FOUNDATION_SCOPES:
        validate_foundation_budget(budget)
        return
    if authorization == S2_AUTHORIZATION:
        validate_s2_budget(budget)
        return
    if (
        authorization not in {"P1_B0_only", "P3_fixed12_only"}
        or budget.get("authorization") != authorization
        or budget.get("paid_model_calls_in_P0") != 0
        or not isinstance(budget.get("max_cost_cny"), (int, float))
        or not math.isfinite(budget["max_cost_cny"])
        or not 0 < budget["max_cost_cny"] <= 50
        or type(budget.get("max_provider_requests")) is not int
        or not 0 < budget["max_provider_requests"] <= 1500
        or not budget.get("price_source")
        or not budget.get("checked_at")
        or set(budget.get("prices_per_million", {})) != MODELS
    ):
        raise ValueError("invalid_P1_budget")
    if authorization == "P3_fixed12_only" and (
        budget["max_cost_cny"] > 10 or budget["max_provider_requests"] > 300
        or budget.get("task_count") != 12 or budget.get("turn_count") != 17
        or budget.get("additional_correction_model_calls") != 0
    ):
        raise ValueError("invalid_P3_pilot_budget")
    for rates in budget["prices_per_million"].values():
        if set(rates) != {"input", "output"} or any(
            not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate < 0
            for rate in rates.values()
        ) or rates["input"] <= 0:
            raise ValueError("invalid_P1_price")


class ProviderBudgetExceeded(RuntimeError):
    """预算耗尽后拒绝发出新供应商请求，已有请求允许完成。"""


class ProviderMeter:
    """按真实HTTP尝试预留保守费用，单独保存供应商usage，不记录密钥和请求正文。"""

    def __init__(self, budget: dict[str, Any], directory: Path) -> None:
        validate_budget(budget, budget.get("authorization", ""))
        self.budget = budget
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()
        self.reserved_cny = 0.0
        self.requests = 0
        self.shared = SharedReservationLedger(budget) if budget["authorization"] in FOUNDATION_SCOPES else None

    def reserve(self, payload: dict[str, Any]) -> dict[str, Any]:
        """UTF-8字节数加协议余量估计输入上界；重试也单独占用预算。"""
        if not PROVIDER_DISPATCH_ALLOWED.get():
            raise ProviderBudgetExceeded("provider_dispatch_forbidden_for_this_turn")
        from utils.observability import get_trace

        model = payload.get("model")
        is_s2 = self.budget["authorization"] == S2_AUTHORIZATION
        allowed = set(self.budget["prices_per_million"])
        if model not in allowed:
            raise ProviderBudgetExceeded("unpriced_provider_model")
        if is_s2 and payload.get("stream"):
            raise ProviderBudgetExceeded("S2_streaming_generation_forbidden")
        input_bound = input_token_upper_estimate(payload, repeat_rerank_query=is_s2 or self.shared is not None)
        output_bound = 0
        if model in {"qwen3.5-plus", "qwen-flash", "qwen-long", "qwen3.5-flash"}:
            output_bound = payload.get("max_tokens")
            if type(output_bound) is not int or output_bound <= 0:
                raise ProviderBudgetExceeded("explicit_max_tokens_required")
            if is_s2 and (output_bound > 512 or input_bound > 8192 + 4096):
                raise ProviderBudgetExceeded("S2_decomposition_payload_limit")
        rates = self.budget["prices_per_million"][model]
        reserved = (input_bound * rates["input"] + output_bound * rates["output"]) / 1_000_000
        with self.lock:
            if self.shared is not None:
                self.requests, self.reserved_cny = self.shared.reserve(reserved)
            elif (
                self.requests >= self.budget["max_provider_requests"]
                or self.reserved_cny + reserved > self.budget["max_cost_cny"]
            ):
                stage = "S2" if is_s2 else "P1"
                raise ProviderBudgetExceeded(f"{stage}_provider_budget_exhausted")
            else:
                self.requests += 1
                self.reserved_cny += reserved
            trace = get_trace()
            record = {
                "call_id": uuid.uuid4().hex, "model": model,
                "trace_id": trace.trace_id if trace else None,
                "request_scope": {
                    key: trace.extra[key] for key in ("task_id", "arm", "turn", "phase")
                    if key in trace.extra
                } if trace else None,
                "input_token_upper_estimate": input_bound,
                "output_token_limit": output_bound, "reserved_cny": reserved,
                "cumulative_reserved_cny": self.reserved_cny,
                "usage": None, "usage_status": "pending",
                "pricing_scope": "conservative_highest_tier_list_price_not_invoice",
            }
            self.finish(record)
            if self.budget.get("capture_provider_body") is True:
                from eval.provider_capture import write_provider_request

                write_provider_request(self.directory.parent / "provider_requests", payload, record)
            return record

    def finish(
        self, record: dict[str, Any], *, usage: Any = None, status: Any = None,
        error: str | None = None,
    ) -> None:
        """更新同一调用原件；缺失usage不填零，失败保留已预留费用。"""
        value = {**record, "usage": usage, "http_status": status, "error_type": error}
        value["usage_status"] = "reported" if usage is not None else "unavailable"
        path = self.directory / (record["call_id"] + ".json")
        with path.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)

    def install(self) -> None:
        """仅在独立评测进程包装同步HTTP出口；其他主机请求直接透传。"""
        if self.budget["authorization"] == S2_AUTHORIZATION:
            raise RuntimeError("S2_formal_transport_adapter_not_ready")
        import httpx
        import requests

        meter = self
        original_httpx = httpx.Client.send
        original_requests = requests.Session.send

        def payload_for(url: str, body: Any) -> dict[str, Any] | None:
            if urlparse(url).hostname != "dashscope.aliyuncs.com":
                return None
            if not isinstance(body, (str, bytes)):
                raise ProviderBudgetExceeded("provider_payload_not_observable")
            return json.loads(body)

        class ObservedStream(httpx.SyncByteStream):
            def __init__(self, stream: httpx.SyncByteStream, record: dict[str, Any], status: int) -> None:
                self.stream, self.record, self.status = stream, record, status

            def __iter__(self) -> Iterator[bytes]:
                chunks = []
                try:
                    for chunk in self.stream:
                        chunks.append(chunk)
                        yield chunk
                finally:
                    usage = None
                    for line in b"".join(chunks).splitlines():
                        if line.startswith(b"data:"):
                            try:
                                value = json.loads(line[5:])
                                usage = value.get("usage") or usage
                            except (ValueError, AttributeError):
                                continue
                    meter.finish(self.record, usage=usage, status=self.status)

            def close(self) -> None:
                self.stream.close()

        @wraps(original_httpx)
        def send_httpx(client: Any, request: Any, **kwargs: Any) -> Any:
            payload = payload_for(str(request.url), request.content)
            if payload is None:
                return original_httpx(client, request, **kwargs)
            record = meter.reserve(payload)
            try:
                response = original_httpx(client, request, **kwargs)
            except Exception as exc:
                meter.finish(record, error=type(exc).__name__)
                raise
            if payload.get("stream"):
                response.stream = ObservedStream(response.stream, record, response.status_code)
            else:
                try:
                    usage = response.json().get("usage")
                except ValueError:
                    usage = None
                meter.finish(record, usage=usage, status=response.status_code)
            return response

        @wraps(original_requests)
        def send_requests(session: Any, request: Any, **kwargs: Any) -> Any:
            payload = payload_for(request.url, request.body)
            if payload is None:
                return original_requests(session, request, **kwargs)
            record = meter.reserve(payload)
            try:
                response = original_requests(session, request, **kwargs)
                try:
                    usage = response.json().get("usage")
                except ValueError:
                    usage = None
            except Exception as exc:
                meter.finish(record, error=type(exc).__name__)
                raise
            meter.finish(record, usage=usage, status=response.status_code)
            return response

        httpx.Client.send = send_httpx
        requests.Session.send = send_requests
