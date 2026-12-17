"""检索预算与词表的离线验证，不读取项目金标或调用真实供应商。"""

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from eval.benchmark_budget import (
    ProviderBudgetExceeded, ProviderMeter, S2_AUTHORIZATION, S2_MODELS,
    input_token_upper_estimate, validate_budget,
)
from eval.retrieval.retrieval_route_prepare import (
    LocalTokenCounter, cost_forecast, local_tokenizer_path, prepare_retrieval_routes, request_forecast,
)
from eval.retrieval.retrieval_routes import deny_network, file_hash, read_json, write_json
from eval.runner import build_parser


def s2_budget() -> dict[str, Any]:
    """提供虚构单价的已批准测试夹具，不代表真实实验授权。"""
    return {
        "authorization": S2_AUTHORIZATION, "approved": True, "answer_generation_allowed": False,
        "protocol_sha256": "a" * 64, "region": "cn-beijing", "provider_host": "dashscope.aliyuncs.com",
        "groups": {"R0": 18, "RQ": 18, "T": 12}, "max_cost_cny": 20, "max_provider_requests": 400,
        "price_source": "https://help.aliyun.com/zh/model-studio/model-pricing",
        "checked_at": "2026-12-05", "prices_per_million": {
            model: {"input": 1, "output": 2 if model == "qwen-flash" else 0} for model in S2_MODELS
        },
    }


def groups() -> dict[str, Any]:
    """复现冻结的组别规模与共享任务身份。"""
    tasks = [f"TASK{index:02}" for index in range(18)]
    return {"R0": {"tasks": tasks}, "RQ": {"tasks": tasks}, "T": {"tasks": tasks[:12]}}


@pytest.mark.parametrize(("key", "value"), [
    ("authorization", "P3_fixed12_only"), ("approved", False), ("answer_generation_allowed", True),
    ("region", "ap-southeast-1"), ("max_cost_cny", 21), ("max_cost_cny", True),
    ("max_provider_requests", 401), ("max_provider_requests", True),
    ("protocol_sha256", "not-a-hash"), ("provider_host", "unapproved.invalid"),
])
def test_s2_cannot_inherit_old_authorization_or_expand_limits(key: str, value: Any) -> None:
    budget = {**s2_budget(), key: value}
    with pytest.raises(ValueError):
        validate_budget(budget, S2_AUTHORIZATION)
    with pytest.raises(ValueError):
        validate_budget(s2_budget())


def test_missing_prices_or_answer_model_do_not_make_executable_budget() -> None:
    for rates in ({}, {**s2_budget()["prices_per_million"], "qwen3.5-plus": {"input": 1, "output": 1}}):
        with pytest.raises(ValueError):
            validate_budget({**s2_budget(), "prices_per_million": rates}, S2_AUTHORIZATION)


@pytest.mark.parametrize("payload", [
    {"model": "qwen3.5-plus", "max_tokens": 10}, {"model": "qwen-flash", "max_tokens": 513},
    {"model": "qwen-flash", "max_tokens": 10, "stream": True},
    {"model": "qwen-flash", "max_tokens": 10, "messages": ["a" * 9000]},
])
def test_s2_never_reserves_answer_generation_or_unbounded_decomposition(tmp_path: Path, payload: dict) -> None:
    meter = ProviderMeter(s2_budget(), tmp_path)
    with pytest.raises(ProviderBudgetExceeded):
        meter.reserve(payload)
    assert meter.requests == 0


@pytest.mark.parametrize("limit_kind", ["requests", "cost"])
def test_s2_retry_and_failure_keep_reservation_and_usage_unknown(tmp_path: Path, limit_kind: str) -> None:
    budget = s2_budget()
    budget["max_provider_requests"] = 1 if limit_kind == "requests" else 400
    payload = {"model": "text-embedding-v2", "input": {"texts": ["私有正文"]}}
    if limit_kind == "cost":
        budget["max_cost_cny"] = input_token_upper_estimate(payload) / 1_000_000 * 1.5
    meter = ProviderMeter(budget, tmp_path)
    record = meter.reserve(payload)
    meter.finish(record, error="TimeoutError")
    with pytest.raises(ProviderBudgetExceeded, match="S2_provider_budget_exhausted"):
        meter.reserve(payload)
    saved = read_json(next(tmp_path.glob("*.json")))
    assert saved["usage"] is None and saved["usage_status"] == "unavailable"
    assert saved["reserved_cny"] > 0 and meter.requests == 1
    assert "私有正文" not in json.dumps(saved, ensure_ascii=False)


def test_rerank_reservation_includes_query_for_every_document(tmp_path: Path) -> None:
    payload = {"model": "qwen3-rerank", "input": {"query": "甲公司利润", "documents": ["a", "b", "c"]}}
    record = ProviderMeter(s2_budget(), tmp_path).reserve(payload)
    expected = input_token_upper_estimate(payload) + 2 * len("甲公司利润".encode("utf-8"))
    assert record["input_token_upper_estimate"] == expected


def test_s2_old_transport_cannot_be_enabled_just_by_editing_approval(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="formal_transport_adapter_not_ready"):
        ProviderMeter(s2_budget(), tmp_path).install()


def test_batching_forecast_includes_index_query_rerank_decomposition_and_retry() -> None:
    result = request_forecast(3070, 2886, groups())
    assert result["first_attempts_by_component"] == {
        "corpus_embedding": 116, "query_embedding": 3, "rerank": 48, "query_decomposition": 18,
    }
    assert result["first_attempts_total"] == 185
    assert result["including_one_retry"] == 370
    assert result["answer_or_retrieval_cache_reuse"] is False
    with pytest.raises(ValueError):
        request_forecast(3070, 2886, groups(), batch_size=26)


def test_cost_forecast_counts_repeated_query_and_preserves_texts() -> None:
    texts = ["甲公司利润", "甲公司利润", "乙公司\\利润"]
    forecast = request_forecast(3, 2, groups())
    costs = cost_forecast(texts, forecast, s2_budget()["prices_per_million"])
    assert costs["including_one_retry_reserved_cny"] == 2 * costs["first_attempt_reserved_cny"]
    assert all(value > 0 for value in costs["first_attempt_reserved_cny_by_component"].values())
    assert texts[1] == "甲公司利润" and len(texts) == 3


def test_missing_or_corrupt_vocabulary_does_not_trigger_download(tmp_path: Path) -> None:
    with deny_network() as attempts:
        with pytest.raises(FileNotFoundError, match="no_download"):
            LocalTokenCounter(tmp_path / "missing.tiktoken")
        invalid = tmp_path / "corrupt.tiktoken"
        invalid.write_bytes(b"corrupt")
        with pytest.raises(ValueError, match="hash_mismatch"):
            LocalTokenCounter(invalid)
        assert attempts == []


def test_local_token_counter_handles_chinese_and_literal_special_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = b"".join(base64.b64encode(bytes([index])) + b" " + str(index).encode() + b"\n" for index in range(256))
    vocabulary = tmp_path / "fixture.tiktoken"
    vocabulary.write_bytes(content)
    monkeypatch.setattr("eval.retrieval.retrieval_route_prepare.CL100K_SHA256", hashlib.sha256(content).hexdigest())
    with deny_network() as attempts:
        counter = LocalTokenCounter(vocabulary)
        assert counter.count("甲") == 3
        assert counter.count("<|endoftext|>") == len("<|endoftext|>")
        assert counter.count("") == 0 and attempts == []


def test_local_vocabulary_path_respects_explicit_file_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    assert local_tokenizer_path().parent == tmp_path
    explicit = tmp_path / "cl100k_base.tiktoken"
    assert local_tokenizer_path(explicit) == explicit.resolve()


@pytest.fixture
def prepare_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """生成最小公开资产和绑定索引，参考文件不能进入准备进程。"""
    frozen, probe = tmp_path / "frozen", tmp_path / "probe"
    (frozen / "runtime" / "corpus").mkdir(parents=True)
    probe.mkdir()
    source = frozen / "runtime" / "corpus" / "报告.md"
    source.write_text("甲公司利润为2元", encoding="utf-8")
    task_path = frozen / "runtime" / "tasks.json"
    write_json(task_path, {"tasks": [
        {"task_id": task_id, "turns": [{"question": "甲公司利润是多少", "mode": "agent"}]}
        for task_id in groups()["R0"]["tasks"]
    ]})
    manifest = frozen / "runtime" / "corpus_manifest.json"
    write_json(manifest, {"n_documents": 1, "documents": [{
        "document_id": "DOC_A", "title": "报告",
        "text": {"path": str(source.relative_to(tmp_path)), "sha256": file_hash(source)},
    }]})
    protocol = frozen / "protocol.json"
    write_json(protocol, {
        "tasks": {"path": str(task_path.relative_to(tmp_path)), "sha256": file_hash(task_path)},
        "corpus": {"path": str(manifest.relative_to(tmp_path)), "sha256": file_hash(manifest)},
        "task_count": 18, "groups": groups(),
    })
    write_json(probe / "offline_protocol.json", {"parent": {"sha256": file_hash(protocol)}})
    (probe / "legacy_index.jsonl").write_text(json.dumps({
        "id": "chunk1", "payload": {"content": "甲公司利润为2元", "document_id": "DOC_A"},
    }), encoding="utf-8")
    write_json(probe / "table_index.json", {"tables": []})
    write_json(probe / "run.json", {
        "parent_protocol_sha256": file_hash(protocol),
        "offline_protocol_sha256": file_hash(probe / "offline_protocol.json"),
        "legacy_index_sha256": file_hash(probe / "legacy_index.jsonl"),
        "table_index_sha256": file_hash(probe / "table_index.json"),
        "legacy_records": 1, "table_records": 0,
    })
    price_path = tmp_path / "pricing.json"
    budget = s2_budget()
    write_json(price_path, {key: budget[key] for key in (
        "region", "provider_host", "price_source", "checked_at", "prices_per_million",
    )})
    return protocol, probe, price_path


def test_prepare_is_offline_keeps_missing_tokens_null_and_draft_unapproved(
    prepare_inputs: tuple[Path, Path, Path], tmp_path: Path,
) -> None:
    protocol, probe, pricing = prepare_inputs
    output = tmp_path / "prepared"
    result = prepare_retrieval_routes(protocol, probe, pricing, output, tmp_path / "missing", tmp_path)
    assert result["ready_to_execute"] is False
    assert result["paid_calls"] == result["model_downloads"] == result["network_attempts"] == 0
    assert result["tokenizer"]["evidence_tokens"] is None
    assert result["review_reference_read"] is False
    with pytest.raises(ValueError):
        validate_budget(read_json(output / "budget_draft.json"), S2_AUTHORIZATION)
    with pytest.raises(FileExistsError):
        prepare_retrieval_routes(protocol, probe, pricing, output, root=tmp_path)


def test_prepare_rejects_tampered_frozen_index(
    prepare_inputs: tuple[Path, Path, Path], tmp_path: Path,
) -> None:
    protocol, probe, pricing = prepare_inputs
    (probe / "legacy_index.jsonl").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="changed_probe"):
        prepare_retrieval_routes(protocol, probe, pricing, tmp_path / "result", root=tmp_path)
    assert not (tmp_path / "result").exists()


def test_prepare_cli_has_no_paid_execution_switch_or_review_reference() -> None:
    args = build_parser().parse_args([
        "retrieval-routes", "prepare", "--protocol", "p", "--probe-dir", "probe",
        "--pricing-file", "prices", "--out-dir", "new",
    ])
    assert args.action == "prepare"
    assert not hasattr(args, "reference") and not hasattr(args, "execute")
