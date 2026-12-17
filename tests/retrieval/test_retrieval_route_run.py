"""正式组件流程的离线机械验收；Mock输出不能作为召回或任务成功率。"""

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from core.interfaces import IRetriever
from core.route_retrieval import FrozenHybridRetriever, normalized_vectors
from core.structure_probe import build_probe_records, question_body, shared_evidence
from eval.benchmark_budget import ProviderBudgetExceeded, S2_AUTHORIZATION, S2_MODELS
from eval.retrieval.retrieval_route_provider import (
    DecompositionValidationError, ENDPOINTS, RouteProvider, RouteProviderError, mock_transport,
    validate_decomposition,
)
from eval.retrieval.retrieval_route_resume import reusable_document_vectors, validate_reuse_budget
from eval.retrieval.retrieval_route_run import (
    IMPLEMENTATION_FILES, ROOT, execution_binding, frozen_route_inputs, rerank_views, run_route_comparison,
)
from eval.retrieval.retrieval_routes import file_hash, read_json, write_json
from eval.runner import build_parser


def budget() -> dict[str, Any]:
    """返回虚构单价的测试草案，不代表用户授权。"""
    return {
        "authorization": S2_AUTHORIZATION, "approved": False, "answer_generation_allowed": False,
        "protocol_sha256": "a" * 64, "region": "cn-beijing", "provider_host": "dashscope.aliyuncs.com",
        "groups": {"R0": 18, "RQ": 18, "T": 12}, "max_cost_cny": 20, "max_provider_requests": 400,
        "price_source": "https://help.aliyun.com/zh/model-studio/model-pricing", "checked_at": "2026-12-05",
        "prices_per_million": {model: {"input": 1, "output": 1 if model == "qwen-flash" else 0} for model in S2_MODELS},
    }


def provider(tmp_path: Path, transport: httpx.MockTransport | None = None, **overrides: Any) -> RouteProvider:
    """测试仅允许MockTransport，全部经过预算预留及响应验收。"""
    return RouteProvider(
        {**budget(), **overrides}, tmp_path, "", 4096,
        {"build_embedding": 116, "query_embedding": 3, "rerank": 48, "decomposition": 18},
        mock=True, transport=transport if transport is not None else mock_transport(),
    )


def test_mock_cannot_open_real_transport_or_claim_live_authorization(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mock_requires"):
        RouteProvider(budget(), tmp_path, "", 100, {}, mock=True)
    with pytest.raises(ValueError):
        RouteProvider(budget(), tmp_path, "unused-key", 100, {}, mock=False)


@pytest.mark.parametrize(("url", "payload", "purpose"), [
    ("https://unapproved.invalid/", {"model": "text-embedding-v2"}, "build_embedding"),
    (ENDPOINTS["qwen-flash"], {"model": "qwen-flash"}, "answer"),
    (ENDPOINTS["text-embedding-v2"], {"model": "qwen3.5-plus"}, "build_embedding"),
    (ENDPOINTS["text-embedding-v2"], {"model": "text-embedding-v2", "input": {"texts": ["x"]}, "parameters": {"text_type": "query"}}, "build_embedding"),
])
def test_endpoint_purpose_and_payload_fail_before_any_http(
    tmp_path: Path, url: str, payload: dict, purpose: str,
) -> None:
    client = provider(tmp_path)
    try:
        with pytest.raises(ValueError):
            client.request(url, payload, purpose)
        assert client.meter.requests == 0
    finally:
        client.close()


def test_transient_retry_is_metered_and_400_is_never_retried(tmp_path: Path) -> None:
    attempts = []
    normal = mock_transport()

    def flaky(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(503, json={}) if len(attempts) == 1 else normal.handle_request(request)

    client = provider(tmp_path / "retry", httpx.MockTransport(flaky))
    try:
        assert len(client.embed(["利润"], "build_embedding")) == 1
        assert client.meter.requests == 2
        records = [read_json(path) for path in (tmp_path / "retry").glob("*.json")]
        assert sorted(row["http_status"] for row in records) == [200, 503]
        assert all(row["execution_mode"] == "mock" for row in records)
        assert next(row for row in records if row["http_status"] == 503)["usage"] is None
    finally:
        client.close()
    attempts.clear()

    def invalid(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(400, json={"message": "too long"})

    client = provider(tmp_path / "invalid", httpx.MockTransport(invalid))
    try:
        with pytest.raises(RouteProviderError, match="http_400"):
            client.embed(["原文保持完整"], "build_embedding")
        assert len(attempts) == 1
        assert json.loads(attempts[0].content)["input"]["texts"] == ["原文保持完整"]
    finally:
        client.close()


def test_redirect_is_not_followed_and_budget_exhaustion_precedes_retry(tmp_path: Path) -> None:
    calls = []

    def redirect(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(302, headers={"location": "https://unapproved.invalid/"})

    client = provider(tmp_path / "redirect", httpx.MockTransport(redirect))
    try:
        with pytest.raises(RouteProviderError, match="http_302"):
            client.embed(["原文"], "build_embedding")
        assert calls == [ENDPOINTS["text-embedding-v2"]]
    finally:
        client.close()
    client = provider(tmp_path / "limit", httpx.MockTransport(lambda request: httpx.Response(503)), max_provider_requests=1)
    try:
        with pytest.raises(ProviderBudgetExceeded):
            client.embed(["原文"], "build_embedding")
        assert client.meter.requests == 1
    finally:
        client.close()


def test_no_global_http_monkeypatch_or_secret_in_usage(tmp_path: Path) -> None:
    original = httpx.Client.send
    client = provider(tmp_path)
    try:
        client.embed(["私有正文"], "build_embedding")
        assert httpx.Client.send is original
        text = next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
        assert "私有正文" not in text and "MOCK_ONLY" not in text
        assert read_json(next(tmp_path.glob("*.json")))["usage"]["simulation"] is True
    finally:
        client.close()
    assert httpx.Client.send is original


@pytest.mark.parametrize("body", [
    {"output": {"embeddings": []}},
    {"output": {"embeddings": [{"text_index": 0, "embedding": [1, 2]}]}},
    {"output": {"embeddings": [{"text_index": 0, "embedding": [0] * 1536}]}},
    {"output": {"embeddings": [{"text_index": 1, "embedding": [1] * 1536}]}},
])
def test_embedding_bad_response_stops_without_fallback(tmp_path: Path, body: dict) -> None:
    client = provider(tmp_path, httpx.MockTransport(lambda request: httpx.Response(200, json=body)))
    try:
        with pytest.raises(RouteProviderError):
            client.embed(["原文"], "build_embedding")
        assert client.meter.requests == 1
    finally:
        client.close()


@pytest.mark.parametrize("queries", [
    ["《别的报告》收入"], ["2026年利润"], ["x", "y", "z"], [123],
])
def test_decomposition_cannot_invent_report_or_number_or_extra_queries(tmp_path: Path, queries: list) -> None:
    body = {"choices": [{"message": {"content": json.dumps({"queries": queries})}}]}
    client = provider(tmp_path, httpx.MockTransport(lambda request: httpx.Response(200, json=body)))
    try:
        with pytest.raises(RouteProviderError, match="invalid_decomposition"):
            client.decompose("《原报告》2025年利润")
        assert client.meter.requests == 1
    finally:
        client.close()


@pytest.mark.parametrize("rows", [
    [{"index": 2, "relevance_score": 0.8}],
    [{"index": 0, "relevance_score": -0.1}],
    [{"index": 0, "relevance_score": 0.8}, {"index": 0, "relevance_score": 0.5}],
])
def test_rerank_invalid_indices_scores_or_duplicates_fail(tmp_path: Path, rows: list) -> None:
    body = {"output": {"results": rows}}
    client = provider(tmp_path, httpx.MockTransport(lambda request: httpx.Response(200, json=body)))
    try:
        with pytest.raises(RouteProviderError):
            client.rerank("利润", ["甲", "乙"] if len(rows) == 2 else ["甲"])
    finally:
        client.close()


def test_exact_hybrid_uses_original_scope_for_all_subqueries() -> None:
    sources = [
        {"document_id": "A", "title": "甲报告：年度"},
        {"document_id": "B", "title": "乙报告"},
    ]
    records = [
        {"id": "A1", "payload": {"content": "利润", "document_id": "A"}},
        {"id": "B1", "payload": {"content": "利润", "document_id": "B"}},
    ]
    index = FrozenHybridRetriever(records, sources, [[1, 0], [0, 1]], {"利润": [0, 1]})
    assert isinstance(index, IRetriever)
    results = index.retrieve("利润", {"original_question": "《甲报告》利润"})
    assert [row["id"] for row in results] == ["A1"]
    assert index.retrieve("利润", {"original_question": "《未知报告》利润"}) == []
    with pytest.raises(ValueError):
        index.retrieve("其他")


@pytest.mark.parametrize("values", [[[0, 0]], [[float("nan"), 1]], [[1], [2, 3]]])
def test_invalid_vectors_cannot_create_plausible_rankings(values: list) -> None:
    with pytest.raises(ValueError):
        normalized_vectors(values)


def test_real_counter_budget_includes_labels_not_only_body() -> None:
    source = {"document_id": "A", "title": "甲报告", "source": "甲.md", "content": "利润 " + "数" * 2500}
    candidate = {"id": "item1", "payload": {**source, "content": source["content"]}}
    result = shared_evidence(
        "利润", [candidate], [source], [], token_counter=len, token_budget=2600,
    )
    assert len(result["items"]) == 1
    assert result["utf8_bytes_upper_bound"] > 6000
    assert result["token_count"] == len(result["context"]) <= 2600
    tiny = shared_evidence("利润", [candidate], [source], [], token_counter=len, token_budget=2510)
    assert tiny["items"] == [] and tiny["token_count"] == 0


def test_oversized_evidence_does_not_spend_source_quota_before_smaller_item() -> None:
    source = {"document_id": "A", "title": "甲", "source": "甲.md", "content": "无父表"}
    candidates = [
        {"id": "large", "payload": {**source, "content": "利润" * 3000}},
        {"id": "small", "payload": {**source, "content": "利润2元"}},
    ]
    result = shared_evidence("利润", candidates, [source], [], token_counter=len, token_budget=200)
    assert [row["candidate_id"] for row in result["items"]] == ["small"]


def test_table_and_row_share_rerank_projection_and_utf8_prefix() -> None:
    source = {"document_id": "A", "title": "甲", "source": "甲.md", "content": "| 公司 | 利润 |\n| --- | --- |\n| 甲 | 2 |"}
    rows, tables = build_probe_records([source])
    row = next(item for item in rows if item["payload"].get("bound_table_id"))
    views = rerank_views("甲利润", [row, tables[0]], tables, 20)
    assert views[0]["text"] == views[1]["text"]
    assert views[0]["prefix_limited"] and len(views[0]["text"].encode("utf-8")) <= 20


@pytest.fixture
def inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """生成18个公开任务及带干扰来源的最小索引，不造金标。"""
    frozen, probe = tmp_path / "frozen", tmp_path / "probe"
    corpus = frozen / "runtime" / "corpus"
    corpus.mkdir(parents=True)
    probe.mkdir()
    sources, documents = [], []
    for document_id, title in (("A", "甲报告"), ("B", "乙报告")):
        path = corpus / f"{title}.md"
        text = f"# {title}\n\n公司2025年收入与利润\n\n| 公司 | 收入 |\n| --- | --- |\n| {document_id} | 2 |"
        path.write_text(text, encoding="utf-8")
        sources.append({"document_id": document_id, "title": title, "source": str(path), "content": text})
        documents.append({"document_id": document_id, "title": title, "text": {"path": str(path), "sha256": file_hash(path)}})
    tasks = [
        {"task_id": f"TASK{index:02}", "turns": [{"question": f"《甲报告》公司2025年收入是多少，问题{index}？", "mode": "agent"}]}
        for index in range(18)
    ]
    write_json(frozen / "runtime" / "tasks.json", {"tasks": tasks})
    write_json(frozen / "runtime" / "corpus_manifest.json", {"n_documents": 2, "documents": documents})
    protocol = frozen / "protocol.json"
    task_ids = [task["task_id"] for task in tasks]
    write_json(protocol, {
        "tasks": {"path": str(frozen / "runtime" / "tasks.json"), "sha256": file_hash(frozen / "runtime" / "tasks.json")},
        "corpus": {"path": str(frozen / "runtime" / "corpus_manifest.json"), "sha256": file_hash(frozen / "runtime" / "corpus_manifest.json")},
        "task_count": 18, "groups": {
            "R0": {"tasks": task_ids}, "RQ": {"tasks": task_ids}, "T": {"tasks": task_ids[:12]},
        },
    })
    rows, tables = build_probe_records(sources)
    with (probe / "legacy_index.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(probe / "table_index.json", {"tables": tables})
    write_json(probe / "offline_protocol.json", {"parent": {"sha256": file_hash(protocol)}})
    write_json(probe / "run.json", {
        "parent_protocol_sha256": file_hash(protocol),
        "offline_protocol_sha256": file_hash(probe / "offline_protocol.json"),
        "legacy_index_sha256": file_hash(probe / "legacy_index.jsonl"),
        "table_index_sha256": file_hash(probe / "table_index.json"),
        "legacy_records": len(rows), "table_records": len(tables),
    })
    budget_path = tmp_path / "draft.json"
    write_json(budget_path, {**budget(), "protocol_sha256": file_hash(protocol)})
    return protocol, probe, budget_path


def test_all_48_mock_records_are_offline_isolated_and_not_effectiveness(
    inputs: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = Path.read_text

    def guarded_read(path: Path, *args: Any, **kwargs: Any) -> str:
        assert "review_only" not in path.parts
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read)
    protocol, probe, budget_path = inputs
    output = tmp_path / "mock"
    result = run_route_comparison(protocol, probe, budget_path, output, root=ROOT)
    assert result["query_count"] == 48 and result["network_attempts"] == result["provider_attempts"] == 0
    assert result["status"] == "mock_completed_not_effectiveness_result"
    assert result["reserved_cny"] is None and result["simulated_reserved_cny"] > 0
    assert read_json(output / "live_budget_draft.json")["approved"] is False
    assert read_json(budget_path)["approved"] is False
    assert result["reference_read"] is result["answer_generated"] is result["route_admitted_to_S3"] is False
    for entry in result["records"]:
        response = read_json(output / entry["path"])
        assert response["counter_is_mock_fixture"] is True
        assert response["evidence"]["token_count"] <= 6000
        assert {row["payload"]["document_id"] for row in response["candidates"]} == {"A"}
    with pytest.raises(FileExistsError):
        run_route_comparison(protocol, probe, budget_path, output, root=ROOT)


def test_live_rejects_draft_before_network_or_output(
    inputs: tuple[Path, Path, Path], tmp_path: Path,
) -> None:
    protocol, probe, budget_path = inputs
    with pytest.raises(ValueError, match="invalid_S2"):
        run_route_comparison(protocol, probe, budget_path, tmp_path / "live", execution="live")
    assert not (tmp_path / "live").exists()


def test_approved_budget_with_stale_implementation_is_rejected(
    inputs: tuple[Path, Path, Path], tmp_path: Path,
) -> None:
    protocol, probe, budget_path = inputs
    approved = tmp_path / "approved_fixture.json"
    write_json(approved, {**read_json(budget_path), "approved": True, "execution_fingerprint": "stale"})
    with pytest.raises(ValueError, match="unapproved_execution_implementation"):
        run_route_comparison(protocol, probe, approved, tmp_path / "live", execution="live")
    assert not (tmp_path / "live").exists()


def test_failure_records_partial_status_and_never_emits_success(
    inputs: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol, probe, budget_path = inputs
    monkeypatch.setattr(
        "eval.retrieval.retrieval_route_run.mock_transport",
        lambda: httpx.MockTransport(lambda request: httpx.Response(400, json={})),
    )
    output = tmp_path / "failed"
    with pytest.raises(RouteProviderError):
        run_route_comparison(protocol, probe, budget_path, output)
    assert read_json(output / "failure.json")["not_a_completed_comparison"] is True
    assert not (output / "run.json").exists()


def test_compare_cli_defaults_to_mock_and_never_accepts_reference() -> None:
    args = build_parser().parse_args([
        "retrieval-routes", "compare", "--protocol", "p", "--probe-dir", "index",
        "--budget-file", "draft", "--out-dir", "out",
    ])
    assert args.execution == "mock" and not hasattr(args, "reference")


def test_shared_dependency_changes_invalidate_execution_authorization(
    inputs: tuple[Path, Path, Path], tmp_path: Path,
) -> None:
    protocol, probe, _ = inputs
    source_root = tmp_path / "source"
    for name in (*IMPLEMENTATION_FILES, "src/core/source_tables.py"):
        path = source_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")
    before = execution_binding(protocol, probe, source_root)
    (source_root / "src/core/source_tables.py").write_text("changed", encoding="utf-8")
    after = execution_binding(protocol, probe, source_root)
    assert before["fingerprint"] != after["fingerprint"]


@pytest.mark.parametrize(("body", "reason"), [
    ({}, "response_shape"),
    ({"choices": []}, "response_shape"),
    ({"choices": [{"message": {"content": None}}]}, "content_not_text"),
    ({"choices": [{"message": {"content": "```json\n{}\n```"}}]}, "invalid_json"),
    ({"choices": [{"message": {"content": "[]"}}]}, "json_object_keys"),
    ({"choices": [{"message": {"content": '{"queries": "x"}'}}]}, "queries_not_list"),
    ({"choices": [{"message": {"content": '{"queries": ["x", "y", "z"]}'}}]}, "too_many_queries"),
    ({"choices": [{"message": {"content": '{"queries": [1]}'}}]}, "query_not_text"),
    ({"choices": [{"message": {"content": '{"queries": [" "]} '}}]}, "empty_query"),
    ({"choices": [{"message": {"content": json.dumps({"queries": ["字" * 171]})}}]}, "query_utf8_limit"),
    ({"choices": [{"message": {"content": json.dumps({"queries": ["《别的报告》利润"]})}}]}, "new_report_title"),
    ({"choices": [{"message": {"content": '{"queries": ["2026年利润"]}'}}]}, "new_numeric_literal"),
    ({"choices": [{"message": {"content": '{"queries": []}'}, "finish_reason": "length"}]}, "incomplete_completion"),
])
def test_decomposition_reasons_are_specific_and_do_not_weaken_rules(body: dict, reason: str) -> None:
    with pytest.raises(DecompositionValidationError) as captured:
        validate_decomposition("《原报告》2025年利润", body)
    assert captured.value.reason == reason
    assert str(captured.value) == f"invalid_decomposition_response:{reason}"


@pytest.mark.parametrize("queries", [[], ["2025年利润"], ["2025年利润", "2025年利润"]])
def test_valid_decomposition_preserves_original_and_deduplicates(queries: list[str]) -> None:
    question = "《原报告》2025年利润"
    body = {"choices": [{"message": {"content": json.dumps({"queries": queries})}, "finish_reason": "stop"}]}
    assert validate_decomposition(question, body) == list(dict.fromkeys([question, *queries]))


def test_decomposition_response_and_reason_are_archived_without_credentials(tmp_path: Path) -> None:
    secret = "sk-abcdefghijk"
    body = {
        "choices": [{"message": {"content": '{"queries": ["2026年利润"]}'}, "finish_reason": "stop"}],
        "debug": f"Bearer {secret}",
    }
    client = provider(tmp_path, httpx.MockTransport(lambda request: httpx.Response(200, json=body)))
    client.client.headers["Authorization"] = f"Bearer {secret}"
    try:
        with pytest.raises(DecompositionValidationError, match="new_numeric_literal"):
            client.decompose("2025年利润")
        assert client.meter.requests == 1
        archived = read_json(tmp_path / "decomposition_responses" / f"{client.last_decomposition_call}.json")
        validation = read_json(tmp_path / "decomposition_responses" / f"{client.last_decomposition_call}.validation.json")
        assert secret not in json.dumps(archived) and archived["redacted"] is True
        assert "2026" in archived["sanitized_response"]
        assert validation["reason"] == "new_numeric_literal"
        assert len(list(tmp_path.glob("*.json"))) == 1
    finally:
        client.close()


def test_incomplete_decomposition_stops_once_and_retains_output(tmp_path: Path) -> None:
    body = {"choices": [{"message": {"content": '{"queries": []}'}, "finish_reason": "length"}]}
    client = provider(tmp_path, httpx.MockTransport(lambda request: httpx.Response(200, json=body)))
    try:
        with pytest.raises(DecompositionValidationError, match="incomplete_completion"):
            client.decompose("利润")
        assert client.meter.requests == 1
        archived = read_json(tmp_path / "decomposition_responses" / f"{client.last_decomposition_call}.json")
        assert json.loads(archived["sanitized_response"]) == body
    finally:
        client.close()


def test_previous_consumption_counts_against_retry_and_money_caps(tmp_path: Path) -> None:
    client = RouteProvider(
        {**budget(), "max_provider_requests": 2}, tmp_path / "attempts", "", 100,
        {"build_embedding": 1, "query_embedding": 0, "rerank": 0, "decomposition": 0},
        mock=True, transport=httpx.MockTransport(lambda request: httpx.Response(503)),
        prior_requests=1, prior_reserved_cny=1,
    )
    try:
        with pytest.raises(ProviderBudgetExceeded):
            client.embed(["利润"], "build_embedding")
        assert client.meter.requests == 2 and client.meter.reserved_cny > 1
        assert len(list((tmp_path / "attempts").glob("*.json"))) == 1
    finally:
        client.close()
    client = RouteProvider(
        budget(), tmp_path / "money", "", 100,
        {"build_embedding": 1, "query_embedding": 0, "rerank": 0, "decomposition": 0},
        mock=True, transport=mock_transport(), prior_requests=117, prior_reserved_cny=20,
    )
    try:
        with pytest.raises(ProviderBudgetExceeded):
            client.embed(["利润"], "build_embedding")
        assert client.meter.requests == 117 and not list((tmp_path / "money").glob("*.json"))
    finally:
        client.close()


@pytest.fixture
def failed_route(
    inputs: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, Path, Path]:
    """模拟建库成功、首题拆解非法的现场，全部走离线HTTP夹具。"""
    protocol, probe, budget_path = inputs
    normal = mock_transport()

    def invalid_decomposition(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["model"] == "qwen-flash":
            return httpx.Response(200, json={
                "choices": [{"message": {"content": '{"queries": ["2030年利润"]}'}}],
                "usage": {"simulation": True},
            })
        return normal.handle_request(request)

    monkeypatch.setattr(
        "eval.retrieval.retrieval_route_run.mock_transport", lambda: httpx.MockTransport(invalid_decomposition),
    )
    previous = tmp_path / "previous"
    with pytest.raises(DecompositionValidationError):
        run_route_comparison(protocol, probe, budget_path, previous, schedule="fail_fast")
    write_json(previous / "manifest.json", {"files": [
        {"path": path.relative_to(previous).as_posix(), "sha256": file_hash(path)}
        for path in sorted(previous.rglob("*")) if path.is_file()
    ]})
    monkeypatch.setattr("eval.retrieval.retrieval_route_run.mock_transport", mock_transport)
    return protocol, probe, budget_path, previous


def test_resume_reuses_vectors_with_zero_rebuild_and_cumulative_accounting(
    failed_route: tuple[Path, Path, Path, Path], tmp_path: Path,
) -> None:
    protocol, probe, budget_path, previous = failed_route
    failure = read_json(previous / "failure.json")
    assert failure["task_id"] == "TASK00" and failure["validation_reason"] == "new_numeric_literal"
    binding = execution_binding(protocol, probe, ROOT)
    rows = frozen_route_inputs(protocol, probe, ROOT)[3]
    vectors, reuse = reusable_document_vectors(previous, binding, rows, "mock")
    resume_budget = tmp_path / "resume_budget.json"
    write_json(resume_budget, {**read_json(budget_path), "reuse_run": reuse})
    result = run_route_comparison(protocol, probe, resume_budget, tmp_path / "resumed", reuse_run=previous)
    assert result["query_count"] == 48 and result["provider_attempts"] == 0
    assert result["logical_calls"]["build_embedding"] == 0
    assert result["current_run_http_attempts"] == 69
    assert result["mock_http_attempts"] == 69 + failure["http_attempts"]
    assert result["simulated_reserved_cny"] > reuse["prior_reserved_cny"]
    assert np.array_equal(np.load(tmp_path / "resumed" / "document_vectors.npz")["vectors"], vectors)
    for entry in read_json(previous / "manifest.json")["files"]:
        assert file_hash(previous / entry["path"]) == entry["sha256"]


@pytest.mark.parametrize("change", ["vectors", "bindings", "usage", "manifest_path"])
def test_resume_tampering_is_rejected_before_network_or_output(
    failed_route: tuple[Path, Path, Path, Path], tmp_path: Path, change: str,
) -> None:
    protocol, probe, budget_path, previous = failed_route
    if change == "vectors":
        with (previous / "document_vectors.npz").open("ab") as stream:
            stream.write(b"changed")
    elif change == "bindings":
        (previous / "document_vector_bindings.json").write_text("[]", encoding="utf-8")
    elif change == "usage":
        next((previous / "provider_usage").glob("*.json")).write_text("{}", encoding="utf-8")
    else:
        manifest = read_json(previous / "manifest.json")
        manifest["files"][0]["path"] = "../outside.json"
        (previous / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        run_route_comparison(protocol, probe, budget_path, tmp_path / "tampered", reuse_run=previous)
    assert not (tmp_path / "tampered").exists()


def test_resume_rejects_cross_mode_unbound_and_reset_budget(
    failed_route: tuple[Path, Path, Path, Path], tmp_path: Path,
) -> None:
    protocol, probe, budget_path, previous = failed_route
    binding = execution_binding(protocol, probe, ROOT)
    rows = frozen_route_inputs(protocol, probe, ROOT)[3]
    with pytest.raises(ValueError, match="execution_or_frozen_inputs"):
        reusable_document_vectors(previous, binding, rows, "live")
    _, reuse = reusable_document_vectors(previous, binding, rows, "mock")
    with pytest.raises(ValueError, match="unbound_reuse"):
        validate_reuse_budget(read_json(budget_path), reuse)
    with pytest.raises(ValueError, match="explicit_reuse"):
        validate_reuse_budget({**read_json(budget_path), "reuse_run": reuse}, None)
    with pytest.raises(ValueError, match="unbound_reuse"):
        validate_reuse_budget({**read_json(budget_path), "reuse_run": reuse, "max_provider_requests": 401}, reuse)
    with pytest.raises(ValueError, match="unbound_reuse"):
        validate_reuse_budget({**read_json(budget_path), "reuse_run": reuse, "max_cost_cny": 21}, reuse)
    with pytest.raises(ValueError, match="cannot_write_into_previous"):
        run_route_comparison(protocol, probe, budget_path, previous / "nested", reuse_run=previous)


def test_compare_cli_accepts_explicit_reuse_without_enabling_live() -> None:
    args = build_parser().parse_args([
        "retrieval-routes", "compare", "--protocol", "p", "--probe-dir", "index",
        "--budget-file", "draft", "--out-dir", "out", "--reuse-run", "previous",
    ])
    assert args.execution == "mock" and args.reuse_run == "previous"


def test_multiple_failed_continuations_never_drop_previous_consumption(
    failed_route: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol, probe, budget_path, previous = failed_route
    binding = execution_binding(protocol, probe, ROOT)
    rows = frozen_route_inputs(protocol, probe, ROOT)[3]
    _, reuse = reusable_document_vectors(previous, binding, rows, "mock")
    second_budget = tmp_path / "second_budget.json"
    write_json(second_budget, {**read_json(budget_path), "reuse_run": reuse})
    body = {
        "choices": [{"message": {"content": '{"queries":["a","b","c","d"]}'}}],
        "usage": {"simulation": True},
    }
    monkeypatch.setattr(
        "eval.retrieval.retrieval_route_run.mock_transport",
        lambda: httpx.MockTransport(lambda request: httpx.Response(200, json=body)),
    )
    second = tmp_path / "second_failure"
    with pytest.raises(DecompositionValidationError, match="too_many_queries"):
        run_route_comparison(protocol, probe, second_budget, second, reuse_run=previous, schedule="fail_fast")
    write_json(second / "manifest.json", {"files": [
        {"path": path.relative_to(second).as_posix(), "sha256": file_hash(path)}
        for path in sorted(second.rglob("*")) if path.is_file()
    ]})
    _, accumulated = reusable_document_vectors(second, binding, rows, "mock")
    assert accumulated["prior_requests"] == reuse["prior_requests"] + 1
    assert accumulated["prior_reserved_cny"] > reuse["prior_reserved_cny"]
    third_budget = tmp_path / "third_budget.json"
    write_json(third_budget, {**read_json(budget_path), "reuse_run": accumulated})
    monkeypatch.setattr("eval.retrieval.retrieval_route_run.mock_transport", mock_transport)
    result = run_route_comparison(protocol, probe, third_budget, tmp_path / "third", reuse_run=second)
    assert result["logical_calls"]["build_embedding"] == 0
    assert result["current_run_http_attempts"] == 69
    assert result["mock_http_attempts"] == 69 + accumulated["prior_requests"]


@pytest.mark.parametrize("invalid", ["zero", "nan", "dimension"])
def test_even_manifest_bound_invalid_vectors_are_rejected(
    failed_route: tuple[Path, Path, Path, Path], invalid: str,
) -> None:
    protocol, probe, _, previous = failed_route
    path = previous / "document_vectors.npz"
    vectors = np.load(path)["vectors"].copy()
    if invalid == "dimension":
        vectors = vectors[:, :-1]
    elif invalid == "zero":
        vectors[0] = 0
    else:
        vectors[0, 0] = np.nan
    np.savez_compressed(path, vectors=vectors)
    manifest = read_json(previous / "manifest.json")
    next(entry for entry in manifest["files"] if entry["path"] == "document_vectors.npz")["sha256"] = file_hash(path)
    (previous / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    rows = frozen_route_inputs(protocol, probe, ROOT)[3]
    with pytest.raises(ValueError, match="dimensions_or_values"):
        reusable_document_vectors(previous, execution_binding(protocol, probe, ROOT), rows, "mock")


@pytest.mark.parametrize("invalid_body", [
    {"choices": [{"message": {"content": '{"queries":["a","b","c"]}'}}]},
    {"choices": [{"message": {"content": '{"queries":["2030年利润"]}'}}]},
    {"choices": [{"message": {"content": '{"queries":[]}'}, "finish_reason": "length"}]},
])
def test_independent_schedule_preserves_30_records_when_rq_contract_fails(
    inputs: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid_body: dict,
) -> None:
    protocol, probe, budget_path = inputs
    normal, calls = mock_transport(), []

    def transport(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        calls.append(payload["model"])
        if payload["model"] == "qwen-flash" and calls.count("qwen-flash") == 5:
            return httpx.Response(200, json={**invalid_body, "usage": {"simulation": True}})
        return normal.handle_request(request)

    monkeypatch.setattr("eval.retrieval.retrieval_route_run.mock_transport", lambda: httpx.MockTransport(transport))
    output = tmp_path / "independent"
    with pytest.raises(DecompositionValidationError):
        run_route_comparison(protocol, probe, budget_path, output)
    failure, partial = read_json(output / "failure.json"), read_json(output / "partial.json")
    assert failure["completed_records"] == partial["query_count"] == 30
    assert failure["task_id"] == "TASK04" and failure["group"] == "RQ"
    assert partial["group_status"]["R0"]["status"] == partial["group_status"]["T"]["status"] == "completed"
    assert partial["group_status"]["RQ"] == {"status": "failed", "expected_records": 18, "completed_records": 0}
    assert calls[-5:] == ["qwen-flash"] * 5 and calls.count("qwen3-rerank") == 30
    assert not (output / "run.json").exists() and not (output / "RQ").exists()
    for entry in partial["records"]:
        assert file_hash(output / entry["path"]) == entry["sha256"]
    assert partial["answer_generated"] is partial["reference_read"] is partial["route_admitted_to_S3"] is False


def test_completed_groups_precede_rq_and_queries_are_embedded_once(
    inputs: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    normal, payloads = mock_transport(), []

    def transport(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return normal.handle_request(request)

    monkeypatch.setattr("eval.retrieval.retrieval_route_run.mock_transport", lambda: httpx.MockTransport(transport))
    result = run_route_comparison(*inputs, tmp_path / "complete")
    assert result["query_count"] == 48
    assert [entry["group"] for entry in result["records"]] == ["R0"] * 18 + ["T"] * 12 + ["RQ"] * 18
    first_rq = next(index for index, payload in enumerate(payloads) if payload["model"] == "qwen-flash")
    assert sum(payload["model"] == "qwen3-rerank" for payload in payloads[:first_rq]) == 30
    queries = [
        text for payload in payloads if payload["model"] == "text-embedding-v2"
        and payload["parameters"]["text_type"] == "query" for text in payload["input"]["texts"]
    ]
    assert len(queries) == len(set(queries)) <= 54
    assert result["logical_calls"]["query_embedding"] <= 3
    assert all(status["status"] == "completed" for status in result["group_status"].values())


def test_r0_provider_error_stops_without_rq_or_false_completed_status(
    inputs: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    normal, calls = mock_transport(), []

    def transport(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        calls.append(model)
        return httpx.Response(400, json={}) if model == "qwen3-rerank" else normal.handle_request(request)

    monkeypatch.setattr("eval.retrieval.retrieval_route_run.mock_transport", lambda: httpx.MockTransport(transport))
    output = tmp_path / "r0_failed"
    with pytest.raises(RouteProviderError):
        run_route_comparison(*inputs, output)
    failure = read_json(output / "failure.json")
    assert failure["group"] == "R0" and failure["group_status"]["T"]["status"] == "not_started"
    assert "qwen-flash" not in calls
    assert not (output / "run.json").exists() and not (output / "partial.json").exists()


def test_live_schedule_requires_binding_before_output_or_calls(
    inputs: tuple[Path, Path, Path], tmp_path: Path,
) -> None:
    protocol, probe, budget_path = inputs
    approved = tmp_path / "approved.json"
    write_json(approved, {
        **read_json(budget_path), "approved": True,
        "execution_fingerprint": execution_binding(protocol, probe, ROOT)["fingerprint"],
        "execution_schedule": "fail_fast",
    })
    with pytest.raises(ValueError, match="unapproved_execution_schedule"):
        run_route_comparison(protocol, probe, approved, tmp_path / "rejected", execution="live")
    assert not (tmp_path / "rejected").exists()


def test_partial_consumption_includes_completed_groups_on_resume(
    failed_route: tuple[Path, Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol, probe, budget_path, previous = failed_route
    binding = execution_binding(protocol, probe, ROOT)
    rows = frozen_route_inputs(protocol, probe, ROOT)[3]
    _, reuse = reusable_document_vectors(previous, binding, rows, "mock")
    partial_budget = tmp_path / "partial_budget.json"
    write_json(partial_budget, {**read_json(budget_path), "reuse_run": reuse})
    normal = mock_transport()

    def transport(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["model"] == "qwen-flash":
            return httpx.Response(200, json={
                "choices": [{"message": {"content": '{"queries":["a","b","c"]}'}}],
                "usage": {"simulation": True},
            })
        return normal.handle_request(request)

    monkeypatch.setattr("eval.retrieval.retrieval_route_run.mock_transport", lambda: httpx.MockTransport(transport))
    partial_run = tmp_path / "partial"
    with pytest.raises(DecompositionValidationError):
        run_route_comparison(protocol, probe, partial_budget, partial_run, reuse_run=previous)
    write_json(partial_run / "manifest.json", {"files": [
        {"path": path.relative_to(partial_run).as_posix(), "sha256": file_hash(path)}
        for path in sorted(partial_run.rglob("*")) if path.is_file()
    ]})
    _, accumulated = reusable_document_vectors(partial_run, binding, rows, "mock")
    assert accumulated["prior_requests"] == reuse["prior_requests"] + 32
    assert accumulated["prior_reserved_cny"] > reuse["prior_reserved_cny"]
    next_budget = tmp_path / "next_budget.json"
    write_json(next_budget, {**read_json(budget_path), "reuse_run": accumulated})
    monkeypatch.setattr("eval.retrieval.retrieval_route_run.mock_transport", mock_transport)
    result = run_route_comparison(protocol, probe, next_budget, tmp_path / "next", reuse_run=partial_run)
    assert result["query_count"] == 48 and result["logical_calls"]["build_embedding"] == 0
    assert result["mock_http_attempts"] == accumulated["prior_requests"] + result["current_run_http_attempts"]


def test_independent_cli_is_default_and_rejects_unknown_schedule() -> None:
    arguments = [
        "retrieval-routes", "compare", "--protocol", "p", "--probe-dir", "index",
        "--budget-file", "draft", "--out-dir", "out",
    ]
    assert build_parser().parse_args(arguments).schedule == "independent"
    with pytest.raises(SystemExit):
        build_parser().parse_args([*arguments, "--schedule", "unbounded"])
