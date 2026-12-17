"""评测适配离线回归：防泄漏、双路前过滤、失败与会话隔离。"""

from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from eval.pipeline.pipeline_benchmark import (
    BenchmarkRetriever,
    CapturingGenerator,
    CapturingReranker,
    FilterPlan,
    PreflightError,
    RetrievalComplete,
    build_filter_plan,
    eligible_indices,
    preflight,
    public_tasks,
    run_ablation,
    run_current,
)


def make_task(task_id: str = "DEV01", turns: list[str] | None = None) -> dict:
    """构造含私有金标的任务，检验推理输入被剥离。"""
    return {
        "task_id": task_id, "split": "development", "category": "single_table",
        "endpoint": "/chat", "mode": "rag", "turns": turns or ["华润三九2024年利润"],
        "facts": [{"value": "PRIVATE_GOLD", "table_id": "GOLD_TABLE"}],
        "source_scope": {"file": "PRIVATE_SOURCE"},
    }


def make_docs() -> list[dict]:
    """构造实体、期间明确的微型索引。"""
    return [
        {"id": 1, "payload": {"stockName": "华润三九", "report_period": "2023A"}},
        {"id": 2, "payload": {"stockName": "华润三九", "report_period": "2024A"}},
        {"id": 3, "payload": {"stockName": "云南白药", "report_period": "2024A"}},
        {"id": 4, "payload": {"stockName": "片仔癀", "report_period": "2024A"}},
    ]


def test_public_input_never_contains_gold() -> None:
    """请求严格白名单，预期值和来源不进入推理。"""
    tasks = public_tasks({"items": [make_task()]})
    assert "facts" not in tasks[0]
    assert "source_scope" not in tasks[0]
    assert "PRIVATE" not in str(tasks)
    with pytest.raises(PreflightError, match="unknown_task"):
        public_tasks({"items": [make_task()]}, ["BAD"])


def test_query_parser_preserves_multiple_entities_periods_and_title_boundary() -> None:
    """维度内并集，报告标题的年份不能充当财务期间。"""
    plan = build_filter_plan(
        "按《2025年度行业展望》比较华润三九与云南白药2023年和2024年利润", ["华润三九", "云南白药"],
    )
    assert set(plan.entities) == {"华润三九", "云南白药"}
    assert plan.periods == ("2023", "2024")
    assert eligible_indices(make_docs(), plan) == [0, 1, 2]
    assert build_filter_plan("按《2025行业展望》列举机会", []).periods == ()


def test_period_unknown_never_uses_publication_date() -> None:
    """未知财务期间不可从发布时间猜测，也不能默认为匹配。"""
    docs = [{"id": 1, "payload": {"stockName": "华润三九", "publishDate": "2024-01-01"}}]
    with pytest.raises(PreflightError, match="financial_period_payload_missing"):
        eligible_indices(docs, FilterPlan(periods=("2024",)))
    assert "unsupported_period_expression" in build_filter_plan("近三年利润", []).unresolved


def test_single_quarter_requires_basis_not_only_same_year() -> None:
    """同年同季度仍须区分单季与累计，不把两者视为等价。"""
    plan = build_filter_plan("华润三九2024年第三季度利润", ["华润三九"])
    assert plan.periods == ("2024Q3",)
    with pytest.raises(PreflightError, match="quarter_basis"):
        eligible_indices([{"id": 1, "payload": {"stockName": "华润三九", "period": "2024Q3"}}], plan)


def test_both_legs_filtered_before_scoring() -> None:
    """向量HasId和BM25候选下标选择同一集合，并复用原RRF。"""
    docs = make_docs()
    vector = Mock()
    vector.retrieve.return_value = [dict(docs[1], score=0.9)]
    bm25 = Mock(docs=docs)
    bm25.retrieve.return_value = [dict(docs[1], score=2)]
    config = SimpleNamespace(
        RETRIEVAL_K=50, HYBRID_RRF_K=60, HYBRID_TOPK_VECTOR=200,
        HYBRID_TOPK_BM25=200, HYBRID_VECTOR_FLOOR_RATIO=0.95,
    )
    adapter = BenchmarkRetriever(vector, bm25, FilterPlan(("华润三九",), ("2024",)), True, config)
    assert adapter.retrieve("利润")[0]["id"] == 2
    assert bm25.retrieve.call_args.kwargs["candidate_indices"] == [1]
    assert vector.retrieve.call_args.kwargs["query_filter"].must[0].has_id == [2]
    assert vector.retrieve.call_args.kwargs["top_k"] == 200


def test_empty_pool_does_not_relax_or_call_models() -> None:
    """过滤为空立即返回，不调用向量、关键词或嵌入。"""
    vector = Mock()
    bm25 = Mock(docs=make_docs())
    adapter = BenchmarkRetriever(vector, bm25, FilterPlan(periods=("2030",)), True, Mock())
    assert adapter.retrieve("利润") == []
    vector.retrieve.assert_not_called()
    bm25.retrieve.assert_not_called()


def test_r0_no_rerank_and_r1_no_generation() -> None:
    """关闭组不偷偷调用另一模型，R1连底层生成器都不调用。"""
    ranker = CapturingReranker()
    assert [item["index"] for item in ranker.rerank("query", ["a", "b"], top_n=2)] == [0, 1]
    backend = Mock()
    generator = CapturingGenerator(backend, generate=False)
    with pytest.raises(RetrievalComplete):
        generator.generate("query", ["evidence"])
    backend.generate.assert_not_called()
    assert generator.contexts == ["evidence"]


def test_real_http_contract_no_gold_and_session_isolation() -> None:
    """多轮共用用户，跨任务与跨运行隔离，HTTP200仍留给人工判分。"""
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        """录下真实httpx序列化后的请求以检查泄漏。"""
        import json

        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"content": "未找到数据"}, headers={"X-Cache-Status": "miss"})

    with httpx.Client(base_url="http://local", transport=httpx.MockTransport(handle)) as client:
        task = public_tasks({"items": [make_task(turns=["第一轮", "第二轮"])]})[0]
        result = run_current(task, client, "run1")
        run_current(dict(task, task_id="DEV02"), client, "run1")
        run_current(task, client, "run2")
    assert result["business_success"] is None
    assert result["remaining_turns_not_attempted"] == 0
    assert requests[0]["user_id"] == requests[1]["user_id"]
    assert requests[0]["user_id"] != requests[2]["user_id"]
    assert requests[0]["user_id"] != requests[4]["user_id"]
    assert set(requests[0]) == {"question", "mode", "user_id"}


@pytest.mark.parametrize("status", [429, 500])
def test_http_failure_no_automatic_retry(status: int) -> None:
    """限流与服务错误只保留一次，不继续后续多轮冒充完整运行。"""
    with httpx.Client(
        base_url="http://local",
        transport=httpx.MockTransport(lambda request: httpx.Response(status, json={"detail": "error"})),
    ) as client:
        result = run_current(make_task(turns=["one", "two"]), client, "run1")
    assert len(result["turns"]) == 1
    assert result["turns"][0]["error_type"] == f"HTTP{status}"
    assert result["remaining_turns_not_attempted"] == 1


def test_timeout_is_censored_not_success() -> None:
    """超时记录为删失，不转换成已完成的900秒响应。"""
    client = Mock()
    client.post.side_effect = httpx.ReadTimeout("timeout")
    result = run_current(make_task(), client, "run1")
    assert result["turns"][0]["timeout_censored"] is True
    assert result["turns"][0]["business_success"] is None
    client.post.assert_called_once()


def test_preflight_blocks_missing_period_and_cache_enabled() -> None:
    """不能靠设置实验组名绕过缺元数据或缓存未关闭。"""
    audit = {"collection": "research_reports_v3_full", "reported_points": 57178}
    assert preflight(Mock(), audit, "R2", None)["blockers"] == ["financial_period_payload_missing"]
    client = Mock()
    client.get.return_value.raise_for_status.return_value.json.return_value = {"exact": {"enabled": True}}
    result = preflight(client, audit, "current", None)
    assert "cache_not_disabled" in result["blockers"]
    assert "process_cache_off_provenance_missing" in result["blockers"]


def test_cli_default_is_preview_only() -> None:
    """命令不带run/preflight时不会访问网络。"""
    from eval.runner import build_parser

    parser = build_parser()
    args = parser.parse_args(["pipeline-benchmark", "--dataset", "unused"])
    assert args.run is False
    assert args.preflight is False


def test_slow_request_is_retained(monkeypatch: pytest.MonkeyPatch) -> None:
    """超过40秒仍完整保留，不按耗时阈值删除或判为超时。"""
    clock = iter([0.0, 45.0])
    monkeypatch.setattr("eval.pipeline.pipeline_benchmark.time.perf_counter", lambda: next(clock))
    client = Mock()
    client.post.return_value = httpx.Response(200, json={"content": "回答"})
    result = run_current(make_task(), client, "run1")
    assert result["turns"][0]["elapsed_ms"] == 45000
    assert result["turns"][0]["slow_over_40s"] is True
    assert result["turns"][0]["timeout_censored"] is False


def test_mixed_actual_forecast_requires_bound_mapping() -> None:
    """不能把2024实际和2025预测扩成任意年与任意状态的组合。"""
    with pytest.raises(PreflightError, match="mixed_actual_forecast"):
        eligible_indices(make_docs(), FilterPlan(period_types=("actual", "forecast")))


def test_corpus_metadata_preserves_period_status_binding() -> None:
    """2025预测不得因同一表另有2024实际而匹配2025实际。"""
    docs = [{"id": 1, "payload": {"stockName": "旧公司", "benchmark_metadata": {
        "entities": ["公司甲"], "fiscal_periods": ["2024", "2025"],
        "period_records": [
            {"period": "2024", "period_type": "actual"},
            {"period": "2025", "period_type": "forecast"},
        ],
    }}}]
    assert eligible_indices(docs, FilterPlan(("公司甲",), ("2025",), ("actual",))) == []
    assert eligible_indices(docs, FilterPlan(("公司甲",), ("2025",), ("forecast",))) == [0]
    assert eligible_indices(docs, FilterPlan(("旧公司",))) == []


def test_partial_corpus_mapping_cannot_bypass_preflight() -> None:
    """部分恢复期间不是严格过滤已就绪，不能跳过未知元数据。"""
    audit = {"collection": "research_reports_v3_full", "reported_points": 57178}
    sidecar = {
        "collection": "research_reports_v3_full", "reported_points_after": 57178,
        "strict_filter_ready": False, "counts": {"explicit_period_points": 15240},
    }
    result = preflight(Mock(), audit, "R2", None, sidecar)
    assert result["blockers"] == ["corpus_metadata_incomplete"]
    with pytest.raises(PreflightError, match="unsupported_period_expression"):
        eligible_indices(make_docs(), build_filter_plan("近三年利润", []))


def test_preflight_includes_sql_and_holdout_execution_barriers() -> None:
    """预检不能只报HTTP健康而掩盖SQL数据资格与留出执行尚未开放。"""
    audit = {"collection": "research_reports_v3_full", "reported_points": 57178}
    task = {**make_task(), "mode": "agent", "split": "holdout"}
    result = preflight(Mock(), audit, "R0", None, tasks=[task])
    assert result["blockers"] == [
        "sql_readonly_account_and_snapshot_not_verified",
        "holdout_execution_not_enabled_in_development_adapter",
    ]
    assert result["runtime_ready"] is False


@pytest.mark.parametrize("arm", ["R0", "R1", "R2"])
def test_ablation_reuses_real_query_and_restores_instance(arm: str) -> None:
    """用真实query编排验证三组调用边界，恢复实例后不污染下一组。"""
    from types import MethodType

    from core.retrievers import BM25Retriever
    from pipelines.rag_pipeline import RAGPipeline

    docs = [{
        "id": 1, "score": 0.9,
        "payload": {"stockName": "华润三九", "report_period": "2024A", "content": "华润三九利润为100"},
    }]
    bm25 = BM25Retriever(docs)
    config = SimpleNamespace(
        RETRIEVAL_K=50, HYBRID_RRF_K=60, HYBRID_TOPK_VECTOR=200,
        HYBRID_TOPK_BM25=200, HYBRID_VECTOR_FLOOR_RATIO=0.95,
        ROW_GATE_ENABLED=False, ENTITY_GATE_ENABLED=False, BOILERPLATE_STRIP_ENABLED=False,
        RERANK_TOP_N=10, RERANK_OVERSAMPLE=2, RERANK_MAX_PER_FILE=2, GENERATOR_CONTEXT_TOP_N=10,
    )
    reranker = Mock()
    reranker.rerank.return_value = [{"index": 0, "relevance_score": 0.9}]
    generator = Mock()
    generator.generate.return_value = "华润三九利润为100"
    reference_builder = Mock(return_value={"paper_path": "source.md"})
    pipeline = SimpleNamespace(
        config=config, reranker=reranker, generator=generator,
        embedding_client=Mock(), qdrant_client=Mock(),
        build_bm25_index=lambda: bm25,
        use_langchain_chain=False, use_hybrid_retriever=True, use_langchain_retriever=False,
        _should_aggregate_table=lambda question: True,
        _aggregate_parent_table=lambda results, contents: (contents, results, {}, {}),
        _build_reference_for_doc=reference_builder,
        _filter_citations=lambda references, **kwargs: references,
        _annotate_reference_claims=Mock(),
        _gate_query_entities=lambda question, results, filters: (
            results, {"applied": False, "reason": "测试关闭"},
        ),
    )
    pipeline.embedding_client.generate_embeddings.return_value = [[0.1]]
    pipeline.qdrant_client.search_similar.return_value = docs
    pipeline._restore_revenue_growth_rows = MethodType(RAGPipeline._restore_revenue_growth_rows, pipeline)
    pipeline._restore_weekly_table_rows = MethodType(RAGPipeline._restore_weekly_table_rows, pipeline)
    pipeline._restore_candidate_table_evidence = MethodType(RAGPipeline._restore_candidate_table_evidence, pipeline)
    pipeline._build_candidate_contexts = MethodType(RAGPipeline._build_candidate_contexts, pipeline)
    pipeline._select_evidence = MethodType(RAGPipeline._select_evidence, pipeline)
    pipeline.query = MethodType(RAGPipeline.query, pipeline)
    pipeline._validate_retrieval_candidate = MethodType(RAGPipeline._validate_retrieval_candidate, pipeline)
    result = run_ablation(pipeline, make_task(), arm, FilterPlan(("华润三九",), ("2024",)))
    assert result["retrieval_candidates_before_parent"][0]["id"] == 1
    assert bool(reranker.rerank.call_count) == (arm == "R2")
    assert bool(generator.generate.call_count) == (arm != "R1")
    assert bool(reference_builder.call_count) == (arm != "R1")
    assert pipeline.reranker is reranker
    assert pipeline.generator is generator
    assert pipeline._build_reference_for_doc is reference_builder
    assert "_get_retriever" not in pipeline.__dict__
    assert "_parse_filters_with_llm" not in pipeline.__dict__
