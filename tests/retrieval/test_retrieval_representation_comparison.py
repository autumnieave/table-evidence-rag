"""三表示比较的输入、供应商出口、失败留存和评分分母均离线验证。"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
import requests

from chains.rerank import RerankClient
from eval.benchmark_assets import dump_json
from eval.benchmark_budget import ProviderBudgetExceeded
from eval.optimization.optimization_runtime_replay import mock_budget
from eval.retrieval.retrieval_representation_comparison import (
    CONNECTIVITY, SCOPE, RepresentationMeter, collect_schedule, rerank_payload,
    prepare_comparison, run_comparison, score_records, sdk_payload, validate_cases, validate_ranking,
    verified_approval, verify_execution_binding, verify_prepared_source,
)
from eval.retrieval.retrieval_representation_inputs import VIEWS, bounded_case_views


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _cases() -> list[dict]:
    raw = "<table><tr><td>指标</td><td>2024A</td></tr><tr><td>利润</td><td>10</td></tr></table>"
    table = {
        "start": 0, "end": len(raw), "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "semantic_headers": ["指标", "2024A"], "rows": [["指标", "2024A"]],
        "format": "html", "filename": "source.md",
    }
    pool = [{"table_id": f"s#t{index}", "content": f"市盈率：{index}"} for index in range(12)]
    views = bounded_case_views(
        "2024年利润", pool, {row["table_id"]: table for row in pool}, {"source.md": raw},
    )
    return [
        {"task_id": f"T{index:02d}", "query": "2024年利润", **deepcopy(views)} for index in range(20)
    ]


def _meter(tmp_path: Path, cases: list[dict], **overrides: object) -> RepresentationMeter:
    budget = {**mock_budget(tmp_path), "scope": SCOPE, "max_provider_attempts": 100, **overrides}
    return RepresentationMeter(
        budget, tmp_path / "provider_usage", execution="offline_mock",
        allowed_payloads={_digest(sdk_payload(CONNECTIVITY))} | {
            _digest(sdk_payload(rerank_payload(case, view))) for case in cases for view in VIEWS
        },
    )


def _raw(indices: list[int] | None = None) -> list[dict]:
    return [
        {"index": index, "relevance_score": 1 - position / 20}
        for position, index in enumerate(indices if indices is not None else list(range(12)))
    ]


def test_rotating_schedule_keeps_sixty_fixed_inputs_without_mutation() -> None:
    cases = _cases()
    original = deepcopy(cases)
    schedule = validate_cases(cases)
    assert len(schedule) == 60
    assert [row["view"] for row in schedule[:9]] == list(VIEWS + VIEWS[1:] + VIEWS[:1] + VIEWS[2:] + VIEWS[:2])
    assert cases == original
    assert cases[0]["views"]["representative"]["documents"][0] == "市盈率：0"
    assert "利润" in cases[0]["views"]["whole_table"]["documents"][0]


@pytest.mark.parametrize("tamper", ["text", "order", "proxy", "bytes", "truncation", "query", "duplicate"])
def test_tampered_content_pool_order_and_limits_fail_before_dispatch(tamper: str) -> None:
    cases = _cases()
    value = cases[0]["views"]["whole_table"]
    if tamper == "text":
        value["documents"][0] += "伪造"
    elif tamper == "order":
        value["table_ids"].reverse()
    elif tamper == "proxy":
        value["input_token_proxy_upper"] = 1
    elif tamper == "bytes":
        cases[0]["effective_document_byte_limit"] = 1
    elif tamper == "truncation":
        value["truncation"][0]["omitted_units"] = 99
    elif tamper == "query":
        cases[0]["query"] += "其他期间"
    else:
        cases[1]["task_id"] = cases[0]["task_id"]
    with pytest.raises(ValueError):
        validate_cases(cases)


def test_source_manifest_rejects_file_tampering(tmp_path: Path) -> None:
    dump_json(tmp_path / "same_pool_inputs.json", {"items": _cases()})
    dump_json(tmp_path / "manifest.json", {"files_sha256": {"same_pool_inputs.json": "0" * 64}})
    with pytest.raises(ValueError, match="manifest_changed"):
        verify_prepared_source(tmp_path)


@pytest.mark.parametrize("failure", ["duplicate", "missing", "out_of_range", "nan", "ascending", "bool_index", "infinite"])
def test_invalid_provider_indices_or_scores_are_not_repaired(failure: str) -> None:
    raw = _raw()
    if failure == "duplicate":
        raw[1]["index"] = 0
    elif failure == "missing":
        raw.pop()
    elif failure == "out_of_range":
        raw[-1]["index"] = 12
    elif failure == "nan":
        raw[0]["relevance_score"] = float("nan")
    elif failure == "infinite":
        raw[0]["relevance_score"] = float("inf")
    elif failure == "bool_index":
        raw[0]["index"] = False
    else:
        raw.reverse()
    with pytest.raises(ValueError, match="invalid_full_pool"):
        validate_ranking(raw, [f"s#t{index}" for index in range(12)])


@pytest.mark.parametrize("forbidden", ["embedding", "chat", "wrong_scope", "changed_input"])
def test_meter_refuses_other_models_scopes_and_unbound_text_without_spending(tmp_path: Path, forbidden: str) -> None:
    cases = _cases()
    meter = _meter(tmp_path, cases, scope="other" if forbidden == "wrong_scope" else SCOPE)
    payload = sdk_payload(rerank_payload(cases[0], "representative"))
    if forbidden == "embedding":
        payload["model"] = "text-embedding-v2"
    elif forbidden == "chat":
        payload["model"] = "qwen-flash"
    elif forbidden == "changed_input":
        payload["input"]["query"] += "现场改问"
    with pytest.raises(ProviderBudgetExceeded, match="model_scope_or_payload"):
        meter.reserve(payload)
    assert meter.shared.snapshot()["attempts"] == 0


@pytest.mark.parametrize("attempt_cap", [1, 2])
def test_actual_http_hard_attempt_cap_and_complete_response_capture(tmp_path: Path, attempt_cap: int) -> None:
    cases = _cases()
    meter = _meter(tmp_path, cases, max_provider_attempts=attempt_cap)
    sent = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"request_id": "fixture", "output": {"results": _raw()}, "usage": {"total_tokens": 80}})

    original = httpx.Client.send
    payload = sdk_payload(rerank_payload(cases[0], "representative"))
    with meter.capture_http(), httpx.Client(transport=httpx.MockTransport(respond)) as client:
        for _ in range(attempt_cap):
            client.post("https://dashscope.aliyuncs.com/api/v1/fixture", json=payload)
        with pytest.raises(ProviderBudgetExceeded):
            client.post("https://dashscope.aliyuncs.com/api/v1/fixture", json=payload)
    assert len(sent) == attempt_cap
    assert len(list((tmp_path / "provider_responses").glob("*.json"))) == attempt_cap
    assert httpx.Client.send is original
    captured = json.loads(next((tmp_path / "provider_responses").glob("*.json")).read_text(encoding="utf8"))
    assert captured["response_json"]["output"]["results"] == _raw()
    assert captured["headers_recorded"] is False


def test_cost_cap_refuses_actual_transport_before_sending(tmp_path: Path) -> None:
    cases = _cases()
    meter = _meter(tmp_path, cases, max_cost_cny=0.000001)
    dispatch = Mock(return_value=httpx.Response(200))
    with meter.capture_http(), httpx.Client(transport=httpx.MockTransport(dispatch)) as client:
        with pytest.raises(ProviderBudgetExceeded):
            client.post("https://dashscope.aliyuncs.com/api/v1/fixture", json=sdk_payload(rerank_payload(cases[0], "whole_table")))
    dispatch.assert_not_called()


def test_unapproved_run_creates_no_client_or_run_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("eval.retrieval.retrieval_representation_comparison.verify_execution_binding", lambda directory: _cases())
    factory = Mock()
    monkeypatch.setattr("chains.rerank.RerankClient", factory)
    with pytest.raises(FileNotFoundError):
        run_comparison(tmp_path, SimpleNamespace(RERANK_MODEL="qwen3-rerank", MAX_RETRIES=1))
    factory.assert_not_called()
    assert not (tmp_path / "approved_representation").exists()


@pytest.mark.parametrize("http_status", [200, 400])
def test_real_sdk_payload_matches_frozen_input_and_has_no_error_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, http_status: int,
) -> None:
    cases = _cases()
    meter = _meter(tmp_path, cases)
    sent = []

    def send(session: requests.Session, request: requests.PreparedRequest, **kwargs: object) -> requests.Response:
        sent.append(json.loads(request.body))
        response = requests.Response()
        response.status_code = http_status
        response._content = json.dumps({
            "request_id": "fixture", "output": {"results": _raw()}, "usage": {"total_tokens": 80},
            "code": "InvalidParameter" if http_status == 400 else "", "message": "fixture",
        }).encode()
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    monkeypatch.setattr("dashscope.api_key", "offline-test-key")
    ranker = RerankClient(SimpleNamespace(DASHSCOPE_API_KEY="offline-test-key", MAX_RETRIES=1, RERANK_MODEL="qwen3-rerank"))
    with meter.capture_http():
        if http_status == 200:
            result = ranker.rerank(
                cases[0]["query"], cases[0]["views"]["representative"]["documents"], top_n=12, return_documents=False,
            )
            assert validate_ranking(result, cases[0]["views"]["representative"]["table_ids"])[0] == "s#t0"
        else:
            with pytest.raises(RuntimeError):
                ranker.rerank(
                    cases[0]["query"], cases[0]["views"]["representative"]["documents"], top_n=12, return_documents=False,
                )
    assert sent == [sdk_payload(rerank_payload(cases[0], "representative"))]
    assert meter.shared.snapshot()["attempts"] == 1


def test_failed_third_request_keeps_first_two_and_stops_other_fifty_seven(tmp_path: Path) -> None:
    cases = _cases()
    ranker = Mock(side_effect=[_raw(), _raw(), RuntimeError("fixture")])
    records = collect_schedule(cases, tmp_path, ranker, _meter(tmp_path, cases))
    assert [row["status"] for row in records] == ["completed", "completed", "failed"]
    assert ranker.call_count == 3
    assert (tmp_path / "request-001/result.json").exists()
    assert not (tmp_path / "request-003").exists()
    assert (tmp_path / "request-002/input.json").exists()
    gold = {case["task_id"]: ["s#t0", "s#t11"] for case in cases}
    result = score_records(cases, records, tmp_path, gold)
    assert result["tasks"] == 20 and result["gold_tables"] == 40
    assert result["views"]["representative"]["hit_tasks"] == 1
    assert result["views"]["representative"]["hit_at10"] == 1 / 20
    assert result["views"]["whole_table"]["hit_tasks"] == 0
    assert result["views"]["representative"]["all_tables_hit_tasks"] == 0
    assert result["pool50_hit_tables"] == 40
    assert result["all_original_tables_is_not_OR_group_or_answer_success"] is True


def test_scoring_rejects_ranking_substitution_even_if_record_claims_completed(tmp_path: Path) -> None:
    cases = _cases()
    ranker = Mock(side_effect=[_raw(), RuntimeError("fixture")])
    records = collect_schedule(cases, tmp_path, ranker, _meter(tmp_path, cases))
    result_file = tmp_path / "request-000/result.json"
    result_file.write_text('{"candidate_table_ids": ["forged"]}', encoding="utf8")
    with pytest.raises(ValueError, match="ranking_mismatch"):
        score_records(cases, records, tmp_path, {case["task_id"]: ["s#t0"] for case in cases})


@pytest.mark.parametrize("failed_at", [None, 3])
def test_sdk_full_schedule_or_failure_is_metered_and_scores_all_twenty_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed_at: int | None,
) -> None:
    cases = _cases()
    meter = _meter(tmp_path, cases)
    sent = []

    def send(session: requests.Session, request: requests.PreparedRequest, **kwargs: object) -> requests.Response:
        payload = json.loads(request.body)
        sent.append(payload)
        response = requests.Response()
        response.status_code = 400 if len(sent) == failed_at else 200
        indices = list(reversed(range(12))) if payload["input"]["documents"][0].startswith("表头") else list(range(12))
        response._content = json.dumps({
            "request_id": f"fixture-{len(sent)}", "output": {"results": _raw(indices)},
            "usage": {"total_tokens": 80}, "code": "InvalidParameter", "message": "fixture",
        }).encode()
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    monkeypatch.setattr("dashscope.api_key", "offline-test-key")
    ranker = RerankClient(SimpleNamespace(DASHSCOPE_API_KEY="offline-test-key", MAX_RETRIES=1, RERANK_MODEL="qwen3-rerank"))
    with meter.capture_http():
        records = collect_schedule(cases, tmp_path, ranker.rerank, meter)
    expected_count = failed_at or 60
    assert len(sent) == len(records) == meter.shared.snapshot()["attempts"] == expected_count
    assert len(list((tmp_path / "provider_responses").glob("*.json"))) == expected_count
    result = score_records(cases, records, tmp_path, {case["task_id"]: ["s#t11"] for case in cases})
    assert result["tasks"] == 20
    assert result["views"]["representative"]["hit_tasks"] == 0
    assert result["views"]["header_and_hit_row"]["hit_tasks"] == (1 if failed_at else 20)
    assert result["views"]["whole_table"]["hit_tasks"] == 0
    if failed_at:
        assert records[-1]["status"] == "failed"
        assert not (tmp_path / "request-003").exists()
    else:
        assert result["changes_from_representative"]["header_and_hit_row"]["new_hits"] == [case["task_id"] for case in cases]


def test_new_execution_binding_references_originals_and_invalidates_on_code_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, output = tmp_path / "source", tmp_path / "execution"
    source.mkdir()
    cases = _cases()
    for filename, data in (
        ("same_pool_inputs.json", {"items": cases}),
        ("binding.json", {"scope": SCOPE, "configuration": {}, "prepared_files_sha256": {}, "inputs_sha256": {}}),
        ("protocol.json", {"scope": SCOPE}),
        ("prices.json", {
            "source": "https://help.aliyun.com/zh/model-studio/model-pricing", "checked_at": "2026-12-15T10:00:00+08:00",
            "models": {model: {"conservative_per_million": rates} for model, rates in mock_budget(tmp_path)["prices_per_million"].items()},
        }),
    ):
        dump_json(source / filename, data)
    dump_json(source / "manifest.json", {"files_sha256": {}})
    monkeypatch.setattr("eval.retrieval.retrieval_representation_comparison.ROOT", tmp_path)
    implementation = {"fixture.py": "0" * 64}
    monkeypatch.setattr("eval.retrieval.retrieval_representation_comparison.implementation_hashes", lambda: dict(implementation))
    result = prepare_comparison(source, output)
    assert result["model_calls"] == 0 and result["approved"] is False
    assert result["maximum_initial_requests"] == 61
    assert not (output / "approved_budget.json").exists()
    assert verify_execution_binding(output) == cases
    with pytest.raises(FileNotFoundError):
        verified_approval(output)
    implementation["fixture.py"] = "1" * 64
    with pytest.raises(ValueError, match="execution_binding_changed"):
        verify_execution_binding(output)
