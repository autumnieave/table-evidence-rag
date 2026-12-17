"""本批预算不能复用历史授权，Mock不能联网，失败与重启不能清零账本。"""

import asyncio
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import requests

from eval.benchmark_budget import ProviderBudgetExceeded
from eval.optimization.optimization_budget import OptimizationProviderMeter, validate_optimization_budget
from eval.optimization.optimization_runtime_replay import mock_budget
from utils.observability import RequestTrace, reset_trace, set_trace


@pytest.mark.parametrize("scope", [
    None, {}, {"task_id": "SYNTH", "arm": "A1"}, {"phase": "turn", "task_id": "SYNTH", "arm": "A1"},
    {"phase": "turn", "task_id": "SYNTH", "arm": "A1", "turn": True},
    {"phase": "shared", "task_id": "SYNTH"},
])
def test_required_scope_blocks_unattributed_attempt_before_reservation(tmp_path: Path, scope: dict | None) -> None:
    meter = OptimizationProviderMeter(
        {**mock_budget(tmp_path), "require_request_scope": True}, tmp_path / "usage", execution="offline_mock",
    )
    token = set_trace(None if scope is None else RequestTrace("fixture", extra=scope))
    try:
        with pytest.raises(ProviderBudgetExceeded, match="request_scope_required"):
            meter.reserve({"model": "qwen-flash", "max_tokens": 8})
    finally:
        reset_trace(token)
    assert meter.shared.snapshot()["attempts"] == 0
    assert not list((tmp_path / "usage").glob("*.json"))


@pytest.mark.parametrize("scope", [
    {"phase": "shared"},
    {"phase": "setup_cleanup", "task_id": "SYNTH", "arm": "A1"},
    {"phase": "turn", "task_id": "SYNTH", "arm": "A2", "turn": 1},
])
def test_required_scope_records_explicit_shared_or_task_overhead(tmp_path: Path, scope: dict) -> None:
    meter = OptimizationProviderMeter(
        {**mock_budget(tmp_path), "require_request_scope": True}, tmp_path / "usage", execution="offline_mock",
    )
    token = set_trace(RequestTrace("fixture", extra=scope))
    try:
        record = meter.reserve({"model": "qwen-flash", "max_tokens": 8})
    finally:
        reset_trace(token)
    assert record["request_scope"] == scope
    assert meter.shared.snapshot()["attempts"] == 1


def test_historical_or_unapproved_budget_cannot_create_live_ledger(tmp_path: Path) -> None:
    budget = mock_budget(tmp_path)
    with pytest.raises(ValueError, match="new_optimization_live_approval"):
        OptimizationProviderMeter(budget, tmp_path / "usage", execution="live")
    assert not (tmp_path / "usage").exists()
    for authorization in ("F0_F1_final_20261208", "S2_retrieval_routes_only"):
        with pytest.raises(ValueError, match="invalid_optimization_budget"):
            validate_optimization_budget({**budget, "authorization": authorization}, "offline_mock")
    with pytest.raises(ValueError, match="must_not_claim"):
        validate_optimization_budget({**budget, "approved": True}, "offline_mock")


@pytest.mark.parametrize("field,value", [
    ("max_cost_cny", float("nan")), ("max_cost_cny", True), ("max_provider_attempts", True),
    ("max_provider_attempts", 0), ("execution_binding_sha256", "missing"),
])
def test_invalid_limits_or_missing_binding_rejected(tmp_path: Path, field: str, value: Any) -> None:
    with pytest.raises(ValueError):
        validate_optimization_budget({**mock_budget(tmp_path), field: value}, "offline_mock")


def test_failed_attempt_keeps_reservation_across_restart_and_blocks_retry_before_http(tmp_path: Path) -> None:
    budget = {**mock_budget(tmp_path), "max_provider_attempts": 1}
    payload = {"model": "qwen-flash", "max_tokens": 10}
    dispatched = []

    def timeout(request: httpx.Request) -> httpx.Response:
        dispatched.append(request)
        raise httpx.ReadTimeout("offline timeout")

    meter = OptimizationProviderMeter(budget, tmp_path / "usage", execution="offline_mock")
    with meter.capture_http(), httpx.Client(transport=httpx.MockTransport(timeout)) as client:
        with pytest.raises(httpx.ReadTimeout):
            client.post("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", json=payload)
    saved = json.loads(next((tmp_path / "usage").glob("*.json")).read_text())
    assert saved["error_type"] == "ReadTimeout" and saved["usage"] is None
    assert saved["reserved_cny"] > 0
    restored = OptimizationProviderMeter(budget, tmp_path / "usage", execution="offline_mock")
    assert restored.requests == 1
    assert restored.reserved_cny == meter.reserved_cny
    with restored.capture_http(), httpx.Client(transport=httpx.MockTransport(timeout)) as client:
        with pytest.raises(ProviderBudgetExceeded):
            client.post("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", json=payload)
    assert len(dispatched) == 1


def test_changed_approval_or_pricing_cannot_reuse_same_ledger(tmp_path: Path) -> None:
    budget = mock_budget(tmp_path)
    OptimizationProviderMeter(budget, tmp_path / "usage", execution="offline_mock")
    revised = deepcopy(budget)
    revised["prices_per_million"]["qwen-flash"]["input"] = 2
    with pytest.raises(ValueError, match="fingerprint_mismatch"):
        OptimizationProviderMeter(revised, tmp_path / "usage", execution="offline_mock")


def test_capture_restores_http_methods_on_exception_and_does_not_record_headers(tmp_path: Path) -> None:
    originals = httpx.Client.send, requests.Session.send, httpx.AsyncClient.send
    meter = OptimizationProviderMeter(mock_budget(tmp_path), tmp_path / "usage", execution="offline_mock")
    with pytest.raises(RuntimeError, match="test_exit"):
        with meter.capture_http(), httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"usage": {"total_tokens": 7}}),
        )) as client:
            client.post(
                "https://dashscope.aliyuncs.com/api/v1/fixture",
                headers={"Authorization": "PRIVATE_HEADER_VALUE"},
                json={"model": "text-embedding-v2", "input": {"texts": ["synthetic"]}},
            )
            raise RuntimeError("test_exit")
    assert originals == (httpx.Client.send, requests.Session.send, httpx.AsyncClient.send)
    assert "PRIVATE_HEADER_VALUE" not in "".join(path.read_text() for path in tmp_path.rglob("*.json"))
    saved = json.loads(next((tmp_path / "usage").glob("*.json")).read_text())
    assert saved["usage"] == {"total_tokens": 7}
    assert len(list((tmp_path / "provider_requests").glob("*.json"))) == 1


def test_mock_real_sockets_async_unmetered_host_and_streaming_are_blocked(tmp_path: Path) -> None:
    meter = OptimizationProviderMeter(mock_budget(tmp_path), tmp_path / "usage", execution="offline_mock")
    with asyncio.Runner() as runner, meter.capture_http():
        with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200))) as client:
            with pytest.raises(ProviderBudgetExceeded, match="unmetered_external"):
                client.get("https://other-provider.invalid")
        with httpx.Client() as client:
            with pytest.raises(RuntimeError, match="forbids_network"):
                client.get("http://127.0.0.1:1")

        async def async_call() -> None:
            async with httpx.AsyncClient() as client:
                with pytest.raises(ProviderBudgetExceeded, match="async_transport"):
                    await client.get("https://dashscope.aliyuncs.com")

        runner.run(async_call())
        with pytest.raises(RuntimeError, match="already_active"):
            with meter.capture_http():
                pass
    with pytest.raises(ProviderBudgetExceeded, match="nonstreaming"):
        meter.reserve({"model": "qwen-flash", "max_tokens": 1, "stream": True})
    assert meter.shared.snapshot()["attempts"] == 0


def test_task_headroom_checks_both_limits_without_spending_requests(tmp_path: Path) -> None:
    meter = OptimizationProviderMeter(mock_budget(tmp_path), tmp_path / "usage", execution="offline_mock")
    meter.check_task_headroom("0.5", 2)
    assert meter.shared.snapshot()["attempts"] == 0
    with pytest.raises(ValueError, match="insufficient_budget"):
        meter.check_task_headroom("1.1", 1)
    with pytest.raises(ValueError, match="insufficient_budget"):
        meter.check_task_headroom("0.1", 11)


def test_chat_without_output_limit_still_blocks_before_dispatch(tmp_path: Path) -> None:
    dispatched = []
    meter = OptimizationProviderMeter(mock_budget(tmp_path), tmp_path / "usage", execution="offline_mock")

    def respond(request: httpx.Request) -> httpx.Response:
        dispatched.append(request)
        return httpx.Response(200, json={})

    with meter.capture_http(), httpx.Client(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(ProviderBudgetExceeded, match="explicit_max_tokens_required"):
            client.post(
                "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                json={"model": "qwen3.5-plus", "messages": [{"role": "user", "content": "合成测试"}]},
            )
    assert dispatched == []
    assert meter.shared.snapshot()["attempts"] == 0
    assert meter.reserved_cny == 0


def test_live_transport_blocks_qdrant_mutations_before_dispatch(tmp_path: Path) -> None:
    budget = {
        **mock_budget(tmp_path), "approved": True, "approval_text": "synthetic-test-only",
        "approval_date": "2026-12-15", "checked_at": "2026-12-15",
        "price_source": "https://help.aliyun.com/zh/model-studio/model-pricing",
        "qdrant_collection": "bound",
    }
    meter = OptimizationProviderMeter(budget, tmp_path / "usage", execution="live")
    dispatched = []

    def respond(request: httpx.Request) -> httpx.Response:
        dispatched.append(request)
        return httpx.Response(200, json={})

    with meter.capture_http(), httpx.Client(transport=httpx.MockTransport(respond)) as client:
        assert client.get("http://127.0.0.1:6333/collections/bound").status_code == 200
        assert client.post("http://127.0.0.1:6333/collections/bound/points/query", json={}).status_code == 200
        for method, url in (
            ("PUT", "http://127.0.0.1:6333/collections/bound"),
            ("DELETE", "http://127.0.0.1:6333/collections/bound"),
            ("POST", "http://127.0.0.1:6333/collections/other/points/query"),
            ("GET", "http://127.0.0.1:8000/chat"),
        ):
            with pytest.raises(ProviderBudgetExceeded, match="local_http_mutation"):
                client.request(method, url)
    assert len(dispatched) == 2 and meter.shared.snapshot()["attempts"] == 0
