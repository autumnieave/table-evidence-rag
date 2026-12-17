"""实际HTTP出口采集的离线验证，不访问供应商。"""

import json
from pathlib import Path

import httpx
import pytest

from eval.benchmark_budget import MODELS, ProviderBudgetExceeded, ProviderMeter
from eval.provider_capture import write_provider_request


def test_capture_keeps_messages_but_redacts_secrets(tmp_path: Path) -> None:
    payload = {
        "model": "qwen-flash", "messages": [{"role": "user", "content": "证据12.54%，sk-fake123456789"}],
        "api_key": "fake-private", "extra_body": {"authorization": "fake-private"},
    }
    write_provider_request(tmp_path, payload, {"call_id": "call-a", "trace_id": "trace-a"})
    text = (tmp_path / "call-a.json").read_text(encoding="utf-8")
    saved = json.loads(text)
    assert "fake-private" not in text and "sk-fake123456789" not in text
    assert "12.54%" in saved["request_json"]["messages"][0]["content"]
    assert saved["redacted"] is True and saved["trace_id"] == "trace-a"
    assert saved["headers_recorded"] is False
    assert payload["api_key"] == "fake-private"
    with pytest.raises(FileExistsError):
        write_provider_request(tmp_path, payload, {"call_id": "call-a"})


def test_transport_capture_matches_dispatched_json_and_budget_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    limits = {
        "authorization": "P1_B0_only", "paid_model_calls_in_P0": 0,
        "max_cost_cny": 10, "max_provider_requests": 1,
        "price_source": "offline_fixture", "checked_at": "2026-12-07",
        "prices_per_million": {model: {"input": 1, "output": 2} for model in MODELS},
        "capture_provider_body": True,
    }
    sent = []

    def dispatch(client: httpx.Client, request: httpx.Request, **kwargs: object) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"usage": {"prompt_tokens": 3}}, request=request)

    monkeypatch.setattr(httpx.Client, "send", dispatch)
    import requests

    monkeypatch.setattr(requests.Session, "send", requests.Session.send)
    meter = ProviderMeter(limits, tmp_path / "provider_usage")
    meter.install()
    payload = {"model": "qwen-flash", "max_tokens": 8, "messages": [{"role": "user", "content": "最终证据"}]}
    with httpx.Client() as client:
        client.post("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", json=payload)
        with pytest.raises(ProviderBudgetExceeded):
            client.post("https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions", json=payload)
    captures = list((tmp_path / "provider_requests").glob("*.json"))
    assert len(captures) == len(sent) == 1
    capture = json.loads(captures[0].read_text(encoding="utf-8"))
    usage = json.loads(next((tmp_path / "provider_usage").glob("*.json")).read_text(encoding="utf-8"))
    assert capture["request_json"] == sent[0] == payload
    assert capture["call_id"] == usage["call_id"]
    assert capture["redacted"] is False and usage["http_status"] == 200
