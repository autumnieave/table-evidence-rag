"""产品采集器的离线边界：真实query、后台计量、失败停止与新绑定，不使用外部服务。"""

from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import pickle
import socket
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

import httpx
import pytest

from config.rag_config import RAGConfig
from eval.benchmark_assets import dump_json, file_sha256
from eval.benchmark_budget import ProviderBudgetExceeded
from eval.optimization.optimization_runtime_replay import mock_budget, mock_pipeline
from eval.retrieval.retrieval_product_comparison import (
    LIMITS, MODELS_ALLOWED, approve_comparison, collect_schedule, prepare_comparison, runtime_config,
    replay_final_retrieval, validate_configuration, verified_approval, verify_binding,
)
from eval.retrieval.retrieval_product_runtime import (
    PLACEHOLDER, ProductProviderMeter, ProductQueryCapture, SCOPE, validate_product_ranking,
)
from filters import QueryFilters


def _budget(root: Path, **changes: object) -> dict:
    return {
        **mock_budget(root), "scope": SCOPE, "models_allowed": MODELS_ALLOWED,
        "max_input_proxy_per_attempt": 200000, **changes,
    }


def _respond(request: httpx.Request) -> httpx.Response:
    payload = json.loads(request.content)
    return httpx.Response(200, json={"usage": {"total_tokens": 3}, "payload_model": payload["model"]})


def _pipeline(client: httpx.Client, *, fail_rerank: bool = False) -> object:
    pipeline, _ = mock_pipeline(SimpleNamespace(rerank=lambda **kwargs: [
        {"index": 0, "relevance_score": 0.9}, {"index": 1, "relevance_score": 0.8},
    ]))
    hits = [
        {"id": index, "score": 0.9, "payload": {"source": f"合成{index}.md", "content": "业务说明。"}}
        for index in range(2)
    ]

    def request(model: str, **kwargs: object) -> dict:
        return client.post("https://dashscope.aliyuncs.com/test", json={"model": model, **kwargs}).json()

    def embeddings(*args: object, **kwargs: object) -> list:
        request("text-embedding-v2", input={"texts": ["合成问题"]})
        return [[1.0]]

    def retrieve(*args: object, **kwargs: object) -> list:
        pipeline.embedding_client.generate_embeddings(["合成问题"])
        return deepcopy(hits)

    vector = SimpleNamespace(retrieve=retrieve)
    bm25 = SimpleNamespace(retrieve=lambda *args, **kwargs: [])
    retriever = SimpleNamespace(
        vector_retriever=vector, bm25_retriever=bm25,
        retrieve=lambda *args, **kwargs: vector.retrieve(*args, **kwargs) + bm25.retrieve(*args, **kwargs),
    )

    def filters(question: str) -> QueryFilters:
        request("qwen-flash", messages=[{"role": "user", "content": question}], max_tokens=256)
        return QueryFilters()

    def title(text: str) -> str:
        request("qwen-flash", messages=[{"role": "user", "content": text}], max_tokens=128)
        return "合成标题"

    def rerank(**kwargs: object) -> list:
        if fail_rerank:
            raise ValueError("synthetic_rank_failure")
        request("qwen3-rerank", input={"query": kwargs["query"], "documents": kwargs["documents"]})
        return [{"index": index, "relevance_score": 0.9 - index / 10} for index in range(2)]

    def reference(index: int, *args: object) -> dict:
        pipeline._extract_image_title_with_llm("图片材料")
        return {"paper_path": hits[index]["payload"]["source"], "text": "业务说明"}

    pipeline.embedding_client = SimpleNamespace(generate_embeddings=embeddings)
    pipeline._get_retriever = lambda: retriever
    pipeline._parse_filters_with_llm = filters
    pipeline._extract_image_title_with_llm = title
    pipeline.reranker.rerank = rerank
    pipeline._build_reference_for_doc = reference
    return pipeline


def test_real_query_captures_all_roles_and_before_generation_boundary(tmp_path: Path) -> None:
    meter = ProductProviderMeter(_budget(tmp_path), tmp_path / "usage", execution="offline_mock")
    with meter.capture_http(), httpx.Client(transport=httpx.MockTransport(_respond)) as client:
        pipeline = _pipeline(client)
        original = pipeline.generator.generate
        result = ProductQueryCapture(pipeline, meter, "case-0").run("合成业务说明是什么？")
        assert pipeline.generator.generate == original
    assert result["status"] == "completed", result
    assert result["actual_generator_arguments"]["contexts"]
    assert result["before_generation_ms"] > 0
    assert result["deterministic_result"] is None
    assert result["answer_accuracy"] is result["agent_completion"] is None
    usages = [json.loads(path.read_text()) for path in (tmp_path / "usage").glob("*.json")]
    assert sorted(row["role"] for row in usages) == ["embedding", "filter", "image_title", "image_title", "rerank"]
    assert {row["case_id"] for row in usages} == {"case-0"}
    assert meter.shared.snapshot()["attempts"] == 5
    assert len(list((tmp_path / "provider_responses").glob("*.json"))) == 5
    assert {"rerank", "_select_evidence", "_filter_citations"} <= {row["stage"] for row in result["stages"]}
    dump_json(tmp_path / "capture.json", result)


def test_deterministic_answer_has_no_fabricated_generator_arguments(tmp_path: Path) -> None:
    meter = ProductProviderMeter(_budget(tmp_path), tmp_path / "usage", execution="offline_mock")
    with meter.capture_http(), httpx.Client(transport=httpx.MockTransport(_respond)) as client:
        pipeline = _pipeline(client)
        deterministic = {"content": "规则答案", "references": [], "calculation_contract": {"version": "synthetic"}}
        with patch("pipelines.rag_pipeline.build_period_result", return_value=deterministic):
            result = ProductQueryCapture(pipeline, meter, "deterministic").run("合成业务说明是什么？")
    assert result["status"] == "completed"
    assert result["actual_generator_arguments"] is None
    assert result["deterministic_result"]["content"] == "规则答案"
    assert result["before_generation_ms"] > 0


def test_empty_recall_has_no_fake_latency_or_material(tmp_path: Path) -> None:
    meter = ProductProviderMeter(_budget(tmp_path), tmp_path / "usage", execution="offline_mock")
    with meter.capture_http(), httpx.Client(transport=httpx.MockTransport(_respond)) as client:
        pipeline = _pipeline(client)
        pipeline._get_retriever().retrieve = lambda *args, **kwargs: []
        result = ProductQueryCapture(pipeline, meter, "empty").run("合成问题")
    assert result["status"] == "completed"
    assert result["before_generation_ms"] is None
    assert result["actual_generator_arguments"] is None
    assert result["post_citation_references"] is None
    assert meter.shared.snapshot()["attempts"] == 1


@pytest.mark.parametrize("role,payload", [
    (None, {"model": "qwen-flash", "max_tokens": 128}),
    ("filter", {"model": "qwen3.5-plus", "max_tokens": 256}),
    ("image_title", {"model": "qwen-flash", "max_tokens": 256}),
    ("filter", {"model": "qwen-flash", "max_tokens": 256, "tools": [{"type": "function"}]}),
])
def test_scope_blocks_accidental_answer_or_wrong_role_before_dispatch(
    tmp_path: Path, role: str | None, payload: dict,
) -> None:
    meter = ProductProviderMeter(_budget(tmp_path), tmp_path / "usage", execution="offline_mock")
    with meter.capture_http(), httpx.Client(transport=httpx.MockTransport(_respond)) as client:
        def invoke() -> None:
            client.post("https://dashscope.aliyuncs.com/test", json=payload)

        with pytest.raises(ProviderBudgetExceeded):
            if role:
                with meter.role("blocked", role):
                    invoke()
            else:
                invoke()
    assert meter.shared.snapshot()["attempts"] == 0
    assert meter.faults


def test_budget_rejection_is_not_hidden_by_filter_or_image_fallback(tmp_path: Path) -> None:
    meter = ProductProviderMeter(_budget(tmp_path, max_provider_attempts=1), tmp_path / "usage", execution="offline_mock")
    with meter.capture_http(), httpx.Client(transport=httpx.MockTransport(_respond)) as client:
        pipeline = _pipeline(client)

        def swallowed_filter(question: str) -> QueryFilters:
            try:
                for index in range(2):
                    client.post("https://dashscope.aliyuncs.com/test",
                                json={"model": "qwen-flash", "max_tokens": 256})
            except ProviderBudgetExceeded:
                pass
            return QueryFilters()

        pipeline._parse_filters_with_llm = swallowed_filter
        pipeline._get_retriever().retrieve = lambda *args, **kwargs: []
        result = ProductQueryCapture(pipeline, meter, "swallowed").run("问题")
    assert result["status"] == "failed"
    assert result["provider_faults"]
    assert meter.shared.snapshot()["attempts"] == 1


def test_workers_finish_before_meter_and_method_wrappers_are_restored(tmp_path: Path) -> None:
    meter = ProductProviderMeter(_budget(tmp_path), tmp_path / "usage", execution="offline_mock")
    finished, release = Event(), Event()
    with meter.capture_http(), httpx.Client(transport=httpx.MockTransport(_respond)) as client:
        pipeline = _pipeline(client)
        capture = ProductQueryCapture(pipeline, meter, "late-filter")

        def filters(question: str) -> QueryFilters:
            release.wait(3)
            client.post("https://dashscope.aliyuncs.com/test", json={"model": "qwen-flash", "max_tokens": 256})
            finished.set()
            return QueryFilters()

        pipeline._parse_filters_with_llm = filters
        with capture.install():
            worker = Thread(target=pipeline._parse_filters_with_llm, args=("问题",))
            worker.start()
            release.set()
        worker.join(3)
        assert finished.is_set()
        assert pipeline._parse_filters_with_llm is filters
    usage = json.loads(next((tmp_path / "usage").glob("*.json")).read_text())
    assert usage["case_id"] == "late-filter" and usage["role"] == "filter"


@pytest.mark.parametrize("ranking", [
    [{"index": 0, "relevance_score": 0.8}],
    [{"index": 0, "relevance_score": 0.8}, {"index": 0, "relevance_score": 0.7}],
    [{"index": 0, "relevance_score": float("nan")}, {"index": 1, "relevance_score": 0.7}],
    [{"index": 0, "relevance_score": 0.6}, {"index": 1, "relevance_score": 0.7}],
])
def test_invalid_ranking_never_falls_back(ranking: list) -> None:
    with pytest.raises(ValueError, match="invalid_or_incomplete"):
        validate_product_ranking(ranking, ["甲", "乙"], 20)


def test_schedule_creates_independent_instances_and_preserves_failed_case(tmp_path: Path) -> None:
    base = RAGConfig()
    base.ADAPTIVE_EVIDENCE_ENABLED = False
    before = deepcopy(base.__dict__)
    meter = ProductProviderMeter(_budget(tmp_path), tmp_path / "usage", execution="offline_mock")
    configurations = []
    with meter.capture_http(), httpx.Client(transport=httpx.MockTransport(_respond)) as client:
        def factory(config: object) -> object:
            configurations.append(config)
            return _pipeline(client, fail_rerank=len(configurations) == 2)

        protocol = {
            "tasks": [{"task_id": "DEV", "query": "合成业务说明是什么？"}],
            "schedule": [{"task_id": "DEV", "arm": arm} for arm in ("P0", "P1", "P2")],
        }
        records = collect_schedule(protocol, tmp_path / "cases", base, meter,
                                   factory, instance_verifier=lambda *args: None)
    assert [row["status"] for row in records] == ["completed", "failed"]
    assert len(configurations) == 2
    assert configurations[0].MEMORY_DB_PATH != configurations[1].MEMORY_DB_PATH
    assert all(config.QUERY_CACHE_ENABLED is config.SEMANTIC_CACHE_ENABLED is False for config in configurations)
    assert base.__dict__ == before
    assert (tmp_path / "cases/case-001/record.json").exists()
    assert not (tmp_path / "cases/case-002").exists()
    assert PLACEHOLDER not in (tmp_path / "cases/records.json").read_text()


def test_no_approval_file_cannot_run_or_borrow_historical_approval(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        verified_approval(tmp_path)
    bad = {**_budget(tmp_path), "approved": True, "approval_text": "批准", "approval_date": "2026-12-15",
           "checked_at": "2026-12-15", "price_source": "https://help.aliyun.com/fixture",
           "scope": "B6_exact_pool_twenty_three_views_20261215"}
    dump_json(tmp_path / "approved_budget.json", bad)
    dump_json(tmp_path / "budget_proposal.json", bad)
    dump_json(tmp_path / "protocol.json", {"comparison_mode": "four_arm"})
    with pytest.raises(ValueError, match="product_authorization_changed"):
        verified_approval(tmp_path)


def test_configuration_isolation_and_rejection_of_other_scope(tmp_path: Path) -> None:
    base = RAGConfig()
    base.ADAPTIVE_EVIDENCE_ENABLED = False
    base.MEMORY_BACKEND = "sqlite"
    candidate = runtime_config(base, "P3", tmp_path)
    assert candidate.TABLE_QUERY_ROWS_ENABLED and candidate.VECTOR_SEARCH_EXACT
    assert candidate.TABLE_RERANK_REPRESENTATION == "whole_table"
    validate_configuration(candidate)
    candidate.MEMORY_BACKEND = "redis"
    with pytest.raises(ValueError, match="unsupported"):
        validate_configuration(candidate)


def test_code_or_configuration_tamper_invalidates_binding_before_client_creation(tmp_path: Path) -> None:
    config = RAGConfig()
    config.ADAPTIVE_EVIDENCE_ENABLED = False
    config.MEMORY_BACKEND = "sqlite"
    dump_json(tmp_path / "binding.json", {
        "scope": SCOPE, "implementation_sha256": {}, "dependencies": {}, "configuration_by_arm": {},
    })
    dump_json(tmp_path / "manifest.json", {"files_sha256": {}})
    dump_json(tmp_path / "protocol.json", {
        "tasks": [{"task_id": f"DEV{index:02}", "query": f"公开问题{index}"} for index in range(20)],
    })
    with pytest.raises(ValueError, match="product_execution_binding_changed"):
        verify_binding(tmp_path, config)
    with patch("eval.retrieval.retrieval_product_comparison.verify_binding"):
        with pytest.raises(ValueError, match="explicit_current"):
            approve_comparison(tmp_path, config, "批准", "2026-01-01")


@pytest.fixture
def bound_comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    import eval.retrieval.retrieval_product_comparison as module
    from eval.optimization.optimization_binding import public_config
    from eval.retrieval.retrieval_product_preflight import ARMS, comparison_protocol

    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "implementation_hashes", lambda: {"source.py": "a" * 64})
    monkeypatch.setattr(module, "dependency_versions", lambda: {"python": "synthetic"})
    config = RAGConfig()
    config.ADAPTIVE_EVIDENCE_ENABLED, config.MEMORY_BACKEND = False, "sqlite"
    sidecar, cache = tmp_path / "sidecar", tmp_path / "cache.pkl"
    cache.write_bytes(b"synthetic-cache-never-unpickled")
    mapping = {"collection": config.QDRANT_COLLECTION_NAME, "cache_path": str(cache),
               "cache_sha256": file_sha256(cache)}
    monkeypatch.setattr(module, "verify_corpus_sidecar", lambda directory: mapping)
    preflight, prices, prepared = tmp_path / "preflight", tmp_path / "prices", tmp_path / "prepared"
    search = tmp_path / "search/binding.json"
    dump_json(search, {"sidecar": str(sidecar)})
    dump_json(preflight / "binding.json", {
        "configuration": public_config(config), "inputs_sha256": {str(search): file_sha256(search)},
    })
    dump_json(preflight / "summary.json", {
        "status": "offline_full_query_wiring_ready", "completed_by_arm": {arm: 20 for arm in ARMS},
    })
    dump_json(preflight / "protocol_draft.json", comparison_protocol([
        {"task_id": f"DEV{index:02}", "query": f"公开问题{index}"} for index in range(20)
    ]))
    dump_json(preflight / "manifest.json", {
        "files_sha256": {path.name: file_sha256(path) for path in preflight.iterdir()},
    })
    dump_json(prices / "prices.json", {
        "source": "https://help.aliyun.com/zh/model-studio/model-pricing",
        "checked_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "models": {
            model: {"conservative_per_million": value}
            for model, value in _budget(tmp_path)["prices_per_million"].items()
        },
    })
    dump_json(prices / "manifest.json", {"files_sha256": {"prices.json": file_sha256(prices / "prices.json")}})
    result = prepare_comparison(preflight, prices, prepared, config)
    assert result["status"] == "product_executor_bound_not_approved"
    return prepared, config, search, cache


def test_prepare_verify_and_new_approval_are_offline_and_bound(bound_comparison: tuple) -> None:
    prepared, config, _, _ = bound_comparison
    verify_binding(prepared, config)
    proposal = json.loads((prepared / "budget_proposal.json").read_text())
    assert proposal["approved"] is False
    assert proposal["models_allowed"] == MODELS_ALLOWED
    assert all(proposal[key] == value for key, value in LIMITS.items())
    assert not (prepared / "approved_product").exists()
    date = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    approve_comparison(prepared, config, "独立合成测试授权", date)
    assert verified_approval(prepared)["scope"] == SCOPE
    assert not (prepared / "approved_product").exists()


@pytest.mark.parametrize("change", ["input", "cache", "config"])
def test_input_cache_and_runtime_config_changes_cannot_reuse_binding(bound_comparison: tuple, change: str) -> None:
    prepared, config, search, cache = bound_comparison
    if change == "input":
        search.write_text("changed", encoding="utf-8")
    elif change == "cache":
        cache.write_bytes(b"changed")
    else:
        config.HYBRID_RRF_K += 1
    with pytest.raises(ValueError, match="product_(execution_input_changed|bm25_cache_changed|execution_binding_changed)"):
        verify_binding(prepared, config)


def test_changed_ledger_cannot_reuse_fresh_approval(bound_comparison: tuple) -> None:
    prepared, config, _, _ = bound_comparison
    date = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    approve_comparison(prepared, config, "独立合成测试授权", date)
    path = prepared / "approved_budget.json"
    approval = json.loads(path.read_text())
    approval["shared_ledger"] = str(prepared / "other-ledger.sqlite3")
    path.write_text(json.dumps(approval), encoding="utf-8")
    with pytest.raises(ValueError, match="product_authorization_changed"):
        verified_approval(prepared)


def test_metric_patch_binding_has_two_equal_configurations_and_ten_yuan_limit(bound_comparison: tuple) -> None:
    from eval.retrieval.retrieval_product_comparison import METRIC_PATCH_LIMITS

    prepared, config, _, _ = bound_comparison
    paired = prepared.parent / "paired"
    result = prepare_comparison(
        prepared.parent / "preflight", prepared.parent / "prices", paired, config, "metric_row_patch",
    )
    assert result["planned_queries"] == 40
    assert result["max_cost_cny"] == 10
    assert result["max_provider_attempts"] == 800
    protocol = json.loads((paired / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["comparison_mode"] == "metric_row_patch"
    assert protocol["limits"] == METRIC_PATCH_LIMITS
    assert list(protocol["arms"]) == ["M0", "M1"]
    assert protocol["arms"]["M0"] == protocol["arms"]["M1"]
    assert protocol["matcher_by_arm"]["M0"] != protocol["matcher_by_arm"]["M1"]
    binding = verify_binding(paired, config)
    assert binding["configuration_by_arm"]["M0"] == binding["configuration_by_arm"]["M1"]
    date = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    approve_comparison(paired, config, "独立合成测试授权", date)
    approval = verified_approval(paired)
    assert approval["max_cost_cny"] == 10
    assert approval["max_provider_attempts"] == 800
    assert not (paired / "approved_product").exists()


@pytest.mark.parametrize("legacy_arm,current_arm", [("M0", "M1"), ("J0", "J1")])
@pytest.mark.parametrize("fail_legacy", [False, True])
def test_legacy_matcher_is_scoped_to_one_query_and_restored_after_failure(
    tmp_path: Path, fail_legacy: bool, legacy_arm: str, current_arm: str,
) -> None:
    from core import retrievers
    from eval.retrieval.retrieval_product_comparison import legacy_exact_metric_row_indices

    original = retrievers.exact_metric_row_indices
    documents = [{"payload": {
        "stockName": "合成甲", "is_table_row": True, "content": "指标: P/B; 2025A: 2.34",
    }}]
    meter = ProductProviderMeter(_budget(tmp_path), tmp_path / "usage", execution="offline_mock")
    observed = []

    def capture_query(capture: object, query: str) -> dict:
        observed.append(retrievers.exact_metric_row_indices(query, documents))
        if fail_legacy:
            raise ValueError("synthetic_failure")
        return {"status": "completed", "error_type": None, "before_generation_ms": 1.0}

    protocol = {
        "tasks": [{"task_id": "DEV", "query": "合成甲2025年市净率是多少"}],
        "schedule": [{"task_id": "DEV", "arm": arm} for arm in (legacy_arm, current_arm)],
    }
    with httpx.Client(transport=httpx.MockTransport(_respond)) as client:
        with patch.object(ProductQueryCapture, "run", capture_query):
            records = collect_schedule(
                protocol, tmp_path / "cases", RAGConfig(), meter,
                lambda config: _pipeline(client), instance_verifier=lambda *args: None,
            )
    assert legacy_exact_metric_row_indices(protocol["tasks"][0]["query"], documents) == []
    assert observed == ([[]] if fail_legacy else [[], [0]])
    assert records[-1]["status"] == ("failed" if fail_legacy else "completed")
    assert retrievers.exact_metric_row_indices is original
    assert meter.shared.snapshot()["attempts"] == 0


def test_final_binding_has_sixty_queries_and_six_yuan_hard_limit(bound_comparison: tuple) -> None:
    prepared, config, _, _ = bound_comparison
    output = prepared.parent / "final"
    result = prepare_comparison(
        prepared.parent / "preflight", prepared.parent / "prices", output, config, "final_retrieval",
    )
    assert result["planned_queries"] == 60
    assert result["max_cost_cny"] == 6 and result["max_provider_attempts"] == 1000
    binding = verify_binding(output, config)
    arms = binding["configuration_by_arm"]
    assert arms["J0"] == arms["J1"]
    assert runtime_config(config, "J2", output / "state").TABLE_QUERY_ROWS_ENABLED
    date = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    approve_comparison(output, config, "30元剩余总预算内授权", date)
    assert verified_approval(output)["max_cost_cny"] == 6


def test_final_replay_is_offline_and_delivery_switches_share_rerank_inputs(tmp_path: Path) -> None:
    from core.retrievers import BM25Retriever

    prepared, output = tmp_path / "prepared", tmp_path / "replay"
    tasks = [{"task_id": f"DEV{index:02}", "query": "合成公司2025年市净率是多少"} for index in range(20)]
    documents = [{"id": "1", "payload": {
        "stockName": "合成公司", "is_table_row": True, "content": "指标: P/B; 2025A: 2.34",
    }}]
    cache = tmp_path / "cache.pkl"
    cache.write_bytes(pickle.dumps(BM25Retriever(documents)))
    dump_json(prepared / "manifest.json", {})
    dump_json(prepared / "binding.json", {"sidecar": str(tmp_path / "sidecar")})
    dump_json(tmp_path / "sidecar/manifest.json", {})
    dump_json(prepared / "protocol.json", {"tasks": tasks})
    run = prepared / "approved_product"
    dump_json(run / "manifest.json", {})
    dump_json(run / "records.json", {"items": [
        {"task_id": task["task_id"], "arm": "M1", "status": "completed", "folder": "case"}
        for task in tasks
    ]})
    dump_json(run / "case/capture.json", {"query": tasks[0]["query"], "stages": [
        {"stage": "HandwrittenRetriever.retrieve", "output": documents},
        {"stage": "HybridRetriever.retrieve", "arguments": {"kwargs": {"query_filter": None}}},
    ]})
    wiring = {"status": "completed", "rerank_documents": ["共同材料"]}
    module = "eval.retrieval.retrieval_product_comparison."
    with patch(module + "ROOT", tmp_path), patch(module + "verify_files"), patch(
        module + "verify_corpus_sidecar",
        return_value={"cache_path": str(cache), "cache_sha256": file_sha256(cache)},
    ), patch(module + "audit_query_wiring", return_value=wiring):
        result = replay_final_retrieval(prepared, output, RAGConfig())
    assert result["status"] == "offline_final_retrieval_ready"
    assert result["provider_calls"] == result["network_attempts"] == 0
    assert result["gold_read"] is result["actual_rerank_scores_used"] is False
    assert result["completed_by_arm"] == {"P0": 20, "P1": 20}
    assert json.loads((output / "case-000.json").read_text(encoding="utf-8"))["corrected_matcher_point_ids"] == ["1"]


def test_transport_blocks_raw_mysql_and_non_200_response_is_sticky(tmp_path: Path) -> None:
    meter = ProductProviderMeter(_budget(tmp_path), tmp_path / "usage", execution="offline_mock")
    with meter.capture_http(), httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(429, json={"error": "synthetic"}),
    )) as client:
        with socket.socket() as connection:
            with pytest.raises(ProviderBudgetExceeded, match="raw_socket_or_sql"):
                connection.connect(("127.0.0.1", 3306))
        with meter.role("filter-429", "filter"):
            client.post("https://dashscope.aliyuncs.com/test", json={"model": "qwen-flash", "max_tokens": 256})
    assert meter.shared.snapshot()["attempts"] == 1
    assert {"http_429", "raw_socket_or_sql_forbidden"} <= {row["reason"] for row in meter.faults}


def test_input_proxy_limit_blocks_before_provider_attempt(tmp_path: Path) -> None:
    meter = ProductProviderMeter(_budget(tmp_path, max_input_proxy_per_attempt=1), tmp_path / "usage",
                                 execution="offline_mock")
    with meter.capture_http(), meter.role("large", "rerank"):
        with pytest.raises(ProviderBudgetExceeded, match="input_proxy_exceeded"):
            meter.reserve({"model": "qwen3-rerank", "input": {"query": "问题", "documents": ["材料"]}})
    assert meter.shared.snapshot()["attempts"] == 0
