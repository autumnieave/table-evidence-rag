"""四模型原客户端的最终HTTP计量与连通失败回归；响应为本地替身。"""

import json
from contextlib import nullcontext
from pathlib import Path
import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import dashscope
import httpx
from openai import OpenAI
import pytest
import requests

from chains.rerank import RerankClient
from agents.langgraph_planner import LangGraphPlanner
from agents.planner import AgentPlanner
from config.rag_config import RAGConfig
from embeddings.client import EmbeddingClient
from eval.optimization.optimization_budget import OptimizationProviderMeter
from eval.optimization.optimization_pilot import run_approved_pilot, run_model_connectivity
from eval.optimization.optimization_runtime_replay import mock_budget


@pytest.mark.parametrize("planner_class", [AgentPlanner, LangGraphPlanner])
@pytest.mark.parametrize("use_tool", [False, True])
def test_original_planners_bound_each_sdk_request_and_preserve_tool_round(
    tmp_path: Path, planner_class: type, use_tool: bool,
) -> None:
    requests_sent = []
    tool_result = {"content": "合成证据", "image": [], "references": []}
    final_result = {"content": "离线终稿", "image": [], "references": []}
    query = Mock(return_value=tool_result)

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests_sent.append(payload)
        message = {"role": "assistant", "content": json.dumps(final_result, ensure_ascii=False)}
        finish_reason = "stop"
        if use_tool and len(requests_sent) == 1:
            message = {
                "role": "assistant", "content": None,
                "tool_calls": [{
                    "id": "offline-report-call", "type": "function",
                    "function": {
                        "name": "search_reports",
                        "arguments": json.dumps({"query": "合成报告"}, ensure_ascii=False),
                    },
                }],
            }
            finish_reason = "tool_calls"
        return httpx.Response(200, json={
            "id": f"offline-{len(requests_sent)}",
            "model": payload["model"], "object": "chat.completion",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        })

    config = RAGConfig(
        DASHSCOPE_API_KEY="offline-only", LLM_MODEL="qwen3.5-plus", MAX_TOKENS=137,
        AGENT_ENABLE_THINKING=False, AGENT_LANGGRAPH_CHECKPOINT=False,
    )
    client = OpenAI(
        api_key="offline", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    planner = planner_class(client, config, SimpleNamespace(query=query))
    meter = OptimizationProviderMeter(
        mock_budget(tmp_path), tmp_path / "provider_usage", execution="offline_mock",
    )
    try:
        with meter.capture_http() as network:
            result = planner.execute("请查询合成报告", history=[], verbose=False)
    finally:
        if isinstance(planner, LangGraphPlanner):
            planner.close()
        client.close()

    expected_attempts = 2 if use_tool else 1
    assert result == final_result
    assert len(requests_sent) == expected_attempts
    assert all(payload["max_tokens"] == 137 for payload in requests_sent)
    assert all(payload["enable_thinking"] is False for payload in requests_sent)
    assert all(payload["tools"] and payload["tool_choice"] == "auto" for payload in requests_sent)
    if use_tool:
        query.assert_called_once_with("合成报告", verbose=False)
        tool_message = requests_sent[1]["messages"][-1]
        assert tool_message["role"] == "tool"
        assert tool_message["tool_call_id"] == "offline-report-call"
        assert json.loads(tool_message["content"]) == tool_result
        assert requests_sent[1]["messages"][-2]["tool_calls"][0]["id"] == "offline-report-call"
    else:
        query.assert_not_called()
    assert meter.shared.snapshot()["attempts"] == expected_attempts
    assert network["blocked_socket_attempts"] == []
    assert len(list((tmp_path / "provider_requests").glob("*.json"))) == expected_attempts
    usage = list((tmp_path / "provider_usage").glob("*.json"))
    assert len(usage) == expected_attempts
    assert all(json.loads(path.read_text())["usage_status"] == "reported" for path in usage)


def test_four_original_sdk_and_http_serializers_are_metered_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = []

    def chat(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        recorded.append(payload["model"])
        return httpx.Response(200, json={
            "id": "offline", "model": payload["model"], "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        })

    def sdk(session: object, request: object, **kwargs: object) -> requests.Response:
        payload = json.loads(request.body)
        recorded.append(payload["model"])
        response = requests.Response()
        response.status_code = 200
        response.headers["Content-Type"] = "application/json"
        response._content = json.dumps({
            "request_id": "offline",
            "output": (
                {"embeddings": [{"embedding": [0.1] * 1536}]}
                if payload["model"] == "text-embedding-v2" else
                {"results": [{"index": 0, "relevance_score": 0.9}, {"index": 1, "relevance_score": 0.1}]}
            ),
            "usage": {"total_tokens": 4},
        }).encode()
        return response

    config = SimpleNamespace(
        DASHSCOPE_API_KEY="offline-only", VECTOR_DIMENSION=1536,
        EMBEDDING_MODEL="text-embedding-v2", RERANK_MODEL="qwen3-rerank",
        EMBEDDING_BATCH_SIZE=1, EMBEDDING_MAX_CHARS=2048,
        REQUEST_TIMEOUT=5, MAX_RETRIES=1, RERANK_TOP_N=2,
    )
    client = OpenAI(api_key="offline", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                    http_client=httpx.Client(transport=httpx.MockTransport(chat)))
    pipeline = SimpleNamespace(
        config=config, llm_generator=SimpleNamespace(client=client),
        embedding_client=EmbeddingClient(config), rerank_client=RerankClient(config),
    )
    monkeypatch.setattr(requests.Session, "send", sdk)
    meter = OptimizationProviderMeter(mock_budget(tmp_path), tmp_path / "provider_usage", execution="offline_mock")
    try:
        with meter.capture_http() as network:
            summary = run_model_connectivity(pipeline, tmp_path / "connectivity")
    finally:
        client.close()
    assert summary["verified"] is True
    assert set(recorded) == {"qwen3.5-plus", "qwen-flash", "text-embedding-v2", "qwen3-rerank"}
    assert meter.shared.snapshot()["attempts"] == 4 and network["blocked_socket_attempts"] == []
    assert len(list((tmp_path / "provider_requests").glob("*.json"))) == 4
    assert all(json.loads(path.read_text())["usage_status"] == "reported" for path in (tmp_path / "provider_usage").glob("*.json"))


def test_connectivity_failure_stops_before_next_model_and_keeps_first_error(tmp_path: Path) -> None:
    chat = Mock(side_effect=TimeoutError("secret-do-not-print"))
    embed = Mock()
    pipeline = SimpleNamespace(
        config=SimpleNamespace(VECTOR_DIMENSION=1536),
        llm_generator=SimpleNamespace(client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=chat)))),
        embedding_client=SimpleNamespace(generate_embeddings=embed), rerank_client=Mock(),
    )
    summary = run_model_connectivity(pipeline, tmp_path / "connectivity")
    assert summary == {"records": [{"model": "qwen3.5-plus", "status": "failed", "error_type": "TimeoutError"}], "verified": False}
    chat.assert_called_once()
    embed.assert_not_called()
    assert "secret-do-not-print" not in (tmp_path / "connectivity/summary.json").read_text()


@pytest.mark.parametrize("connectivity_ok", [False, True])
def test_pilot_runs_only_bound_schedules_and_always_postchecks_without_expansion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, connectivity_ok: bool,
) -> None:
    binding = tmp_path / "binding"
    binding.mkdir()
    (binding / "binding.json").write_text("{}", encoding="utf-8")
    approval = binding / "approval.json"
    approval.write_text("{}", encoding="utf-8")
    sidecar = tmp_path / "sidecar"
    sidecar.mkdir()
    (sidecar / "points.jsonl").write_text("", encoding="utf-8")
    cache = tmp_path / "cache.pkl"
    with cache.open("wb") as stream:
        pickle.dump({"offline_fixture": True}, stream)
    (binding / "protocol.json").write_text(json.dumps({
        "pilot_start_headroom": {"cny": "0.5", "attempts": 20},
        "pilot_retrieval_schedule": [{"marker": "retrieval-bound"}],
        "pilot_agent_schedule": [{"marker": "agent-bound"}],
    }), encoding="utf-8")
    monkeypatch.setattr("eval.optimization.optimization_pilot.validate_pilot_approval", lambda *args: {
        "locations": {"sidecar": str(sidecar), "sql_snapshot": "unused-synthetic", "cache": str(cache)},
    })
    monkeypatch.setattr("eval.optimization.optimization_pilot.verify_execution_binding", Mock(return_value={}))
    preflight = Mock(return_value={"errors": []})
    monkeypatch.setattr("eval.optimization.optimization_pilot.run_optimization_preflight", preflight)
    monkeypatch.setattr("eval.optimization.optimization_pilot.bm25_search_provider", lambda cache: Mock())
    monkeypatch.setattr("eval.optimization.optimization_pilot.qdrant_search_provider", lambda *args: Mock())
    monkeypatch.setattr("eval.optimization.optimization_pilot.rerank_search_provider", lambda *args: Mock())
    monkeypatch.setattr("eval.optimization.optimization_pilot.run_model_connectivity", lambda *args: {"verified": connectivity_ok})
    monkeypatch.setattr("eval.optimization.optimization_pilot.close_pipeline_resources", Mock(return_value=[]))
    meter = SimpleNamespace(
        capture_http=lambda: nullcontext(), shared=SimpleNamespace(snapshot=lambda: {"attempts": 4}),
        check_task_headroom=Mock(),
    )
    monkeypatch.setattr("eval.optimization.optimization_pilot.OptimizationProviderMeter", lambda *args, **kwargs: meter)
    schedules = Mock(return_value={"errors": [], "failed": 0, "budget_not_started": 0})
    monkeypatch.setattr("eval.optimization.optimization_pilot.run_independent_schedule", schedules)
    config = SimpleNamespace(QDRANT_COLLECTION_NAME="bound")
    pipeline = SimpleNamespace(qdrant_client=SimpleNamespace(client=Mock()), rerank_client=Mock())
    summary = run_approved_pilot(
        binding, approval, config, factory=lambda config: pipeline,
    )
    assert preflight.call_count == 2
    assert schedules.call_count == (2 if connectivity_ok else 0)
    if connectivity_ok:
        assert schedules.call_args_list[0].args[0] == [{"marker": "retrieval-bound"}]
        assert schedules.call_args_list[1].args[0] == [{"marker": "agent-bound"}]
    assert summary["automatic_expansion"] is False and summary["holdout_opened"] is False
    assert summary["full_development_authorized"] is False and summary["business_success_rate"] is None
