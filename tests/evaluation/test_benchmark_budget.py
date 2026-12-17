"""供应商采集及预算离线测试，不访问真实模型。"""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import requests

from eval.benchmark_budget import MODELS, ProviderBudgetExceeded, ProviderMeter


def budget() -> dict[str, Any]:
    """返回虚构单价与严格限定的测试预算。"""
    return {
        "authorization": "P1_B0_only", "paid_model_calls_in_P0": 0,
        "max_cost_cny": 10, "max_provider_requests": 10,
        "price_source": "offline_fixture", "checked_at": "2026-12-04",
        "prices_per_million": {model: {"input": 1, "output": 2} for model in MODELS},
    }


def test_budget_counts_retries_and_blocks_before_transport(tmp_path: Path) -> None:
    limits = budget()
    limits["max_provider_requests"] = 1
    meter = ProviderMeter(limits, tmp_path)
    record = meter.reserve({"model": "qwen-flash", "max_tokens": 10})
    meter.finish(record, error="TimeoutError")
    with pytest.raises(ProviderBudgetExceeded, match="exhausted"):
        meter.reserve({"model": "qwen-flash", "max_tokens": 10})
    saved = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert saved["usage"] is None and saved["reserved_cny"] > 0
    assert saved["error_type"] == "TimeoutError"


@pytest.mark.parametrize("payload", [
    {"model": "unpriced"}, {"model": "qwen-flash"}, {"model": "qwen-flash", "max_tokens": None},
])
def test_unknown_model_or_unbounded_output_cannot_bypass_budget(tmp_path: Path, payload: dict) -> None:
    with pytest.raises(ProviderBudgetExceeded):
        ProviderMeter(budget(), tmp_path).reserve(payload)
    assert not list(tmp_path.iterdir())


def test_parallel_budget_reservations_are_atomic(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    limits = budget()
    limits["max_provider_requests"] = 2
    meter = ProviderMeter(limits, tmp_path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(lambda _: meter.reserve({"model": "text-embedding-v2"}), range(2)))
    assert meter.requests == 2
    assert meter.reserved_cny == pytest.approx(sum(row["reserved_cny"] for row in records))


@pytest.mark.parametrize("stream", [False, True])
def test_httpx_usage_capture_preserves_response_and_keeps_secrets_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream: bool,
) -> None:
    monkeypatch.setattr(httpx.Client, "send", httpx.Client.send)
    monkeypatch.setattr(requests.Session, "send", requests.Session.send)
    usage = {"prompt_tokens": 5, "completion_tokens": 3}
    content = b'data: {"choices":[]}\n\ndata: ' + json.dumps({"usage": usage}).encode() + b"\n\ndata: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        if stream:
            return httpx.Response(200, stream=httpx.ByteStream(content))
        return httpx.Response(200, json={"usage": usage, "answer": "untouched"})

    ProviderMeter(budget(), tmp_path).install()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with client.stream(
            "POST", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
            headers={"Authorization": "PRIVATE_SECRET"},
            json={"model": "qwen-flash", "max_tokens": 10, "stream": stream, "messages": ["PRIVATE_BODY"]},
        ) as response:
            raw = response.read()
        if stream:
            assert raw == content
        else:
            assert json.loads(raw)["answer"] == "untouched"
        client.get("https://offline.local/health")
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1
    saved = files[0].read_text(encoding="utf-8")
    assert "PRIVATE" not in saved
    assert json.loads(saved)["usage"] == usage


def test_requests_embedding_and_rerank_usage_captured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(httpx.Client, "send", httpx.Client.send)

    def send(session: Any, request: Any, **kwargs: Any) -> requests.Response:
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"usage":{"total_tokens":19},"output":{"results":[]}}'
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    ProviderMeter(budget(), tmp_path).install()
    response = requests.post("https://dashscope.aliyuncs.com/api/v1/test", json={"model": "qwen3-rerank"})
    assert response.json()["output"] == {"results": []}
    saved = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert saved["usage"] == {"total_tokens": 19}
