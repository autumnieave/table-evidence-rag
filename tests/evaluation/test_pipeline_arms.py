"""新开发消融组的离线回归：验证真实query的模块隔离及恢复。"""

from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest

from eval.pipeline.pipeline_arms import PlainHybridRetriever, arm_config, run_development_arm
from eval.pipeline.pipeline_benchmark import PreflightError, preflight, public_tasks


def make_config() -> SimpleNamespace:
    """构造三组共享预算，只有A0候选过滤和A2精排有差别。"""
    return SimpleNamespace(
        RETRIEVAL_K=50, HYBRID_RRF_K=60, HYBRID_TOPK_VECTOR=200,
        HYBRID_TOPK_BM25=200, HYBRID_VECTOR_FLOOR_RATIO=0.95,
        HYBRID_ENABLED=True, QUERY_CACHE_ENABLED=True, SEMANTIC_CACHE_ENABLED=True,
        ENTITY_GATE_ENABLED=True, ENTITY_GATE_KEEP_UNKNOWN=True,
        ENTITY_GATE_MIN_KEEP=0, ENTITY_GATE_VOCAB_ENABLED=True,
        ROW_GATE_ENABLED=False, BOILERPLATE_STRIP_ENABLED=False,
        RERANK_MODEL="qwen3-rerank", RERANK_TOP_N=10, RERANK_OVERSAMPLE=2,
        RERANK_MAX_PER_FILE=2, GENERATOR_CONTEXT_TOP_N=10,
    )


def make_pipeline() -> SimpleNamespace:
    """用产品真实query与实体闸门，外部网络、生成器和父表存储用Mock。"""
    from core.retrievers import BM25Retriever
    from pipelines.rag_pipeline import RAGPipeline

    docs = [
        {"id": 1, "score": 0.9, "payload": {
            "stockName": "华润三九", "source": "target.md", "content": "华润三九2024年利润100万元",
        }},
        {"id": 2, "score": 0.8, "payload": {
            "stockName": "云南白药", "source": "other.md", "content": "云南白药2024年利润200万元",
        }},
        {"id": 3, "score": 0.7, "payload": {
            "source": "industry.md", "content": "行业研究中医药利润持续增长",
        }},
    ]
    ranker = Mock()
    ranker.rerank.side_effect = lambda query, documents, top_n: [
        {"index": index, "relevance_score": 0.9} for index in reversed(range(len(documents)))
    ]
    generator = Mock()
    generator.generate.return_value = "LLM生成回答"
    pipeline = SimpleNamespace(
        config=make_config(), reranker=ranker, generator=generator,
        embedding_client=Mock(), qdrant_client=Mock(),
        build_bm25_index=lambda: BM25Retriever(docs),
        use_langchain_chain=False, use_langchain_retriever=False, use_hybrid_retriever=True,
        _get_stock_vocabulary=lambda: {"华润三九", "云南白药"},
        _should_aggregate_table=lambda question: True,
        _aggregate_parent_table=Mock(side_effect=lambda results, contents: (contents, results, {}, {})),
        _build_reference_for_doc=lambda index, *args: {"paper_path": str(index)},
        _filter_citations=lambda references, **kwargs: references,
        _annotate_reference_claims=Mock(),
        _restore_revenue_growth_rows=Mock(side_effect=lambda question, hits: hits),
        _restore_weekly_table_rows=Mock(side_effect=lambda question, hits: hits),
        _parse_filters_with_llm=Mock(side_effect=AssertionError("额外查询理解不应执行")),
    )
    pipeline.query = MethodType(RAGPipeline.query, pipeline)
    pipeline._validate_retrieval_candidate = MethodType(RAGPipeline._validate_retrieval_candidate, pipeline)
    pipeline._gate_query_entities = MethodType(RAGPipeline._gate_query_entities, pipeline)
    pipeline._restore_candidate_table_evidence = MethodType(RAGPipeline._restore_candidate_table_evidence, pipeline)
    pipeline._build_candidate_contexts = MethodType(RAGPipeline._build_candidate_contexts, pipeline)
    pipeline._select_evidence = MethodType(RAGPipeline._select_evidence, pipeline)
    pipeline.embedding_client.generate_embeddings.return_value = [[0.1]]
    pipeline.qdrant_client.search_similar.return_value = docs
    return pipeline


def make_task() -> dict:
    """金标事实只经白名单剥离后送给推理。"""
    return public_tasks({"items": [{
        "task_id": "DEV01", "split": "development", "category": "single_table",
        "endpoint": "/chat", "mode": "rag", "turns": ["华润三九2024年利润"],
        "facts": ["PRIVATE_GOLD"], "source_scope": "PRIVATE_SCOPE",
    }]})[0]


def test_plain_hybrid_uses_only_two_legs_and_correct_rrf(monkeypatch: pytest.MonkeyPatch) -> None:
    """融合分符合两路RRF公式，无标题约束及第三路指标补召回。"""
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("产品增强泄漏至基线")

    monkeypatch.setattr("core.retrievers.exact_metric_row_indices", forbidden)
    monkeypatch.setattr("core.retrievers.explicit_report_indices", forbidden)
    config = make_config()
    config.HYBRID_VECTOR_FLOOR_RATIO = 0
    vector = Mock()
    sparse = Mock()
    vector.retrieve.return_value = [
        {"id": 1, "payload": {"content": "a"}}, {"id": 2, "payload": {"content": "b"}},
    ]
    sparse.retrieve.return_value = [
        {"id": 2, "payload": {"content": "b"}}, {"id": 3, "payload": {"content": "c"}},
    ]
    adapter = PlainHybridRetriever(vector, sparse, config)
    results = adapter.retrieve("《报告》华润三九2024利润")
    assert [item["id"] for item in results] == [2, 1, 3]
    assert results[0]["score"] == pytest.approx(1 / 61 + 1 / 62)
    sparse.retrieve.assert_called_once_with("《报告》华润三九2024利润", top_k=200)
    results[0]["payload"]["content"] = "已被业务修改"
    assert adapter.last_results[0]["payload"]["content"] == "b"


@pytest.mark.parametrize("arm", ["A0", "A1", "A2"])
def test_development_arms_reuse_query_filter_generate_and_restore(arm: str) -> None:
    """三组都生成；A1真实过滤移除异公司且保留未知实体；A2才调精排。"""
    pipeline = make_pipeline()
    original = dict(pipeline.__dict__)
    result = run_development_arm(pipeline, make_task(), arm)
    assert result["error_type"] is None
    assert result["response"]["content"] == "LLM生成回答"
    assert [item["id"] for item in result["retrieval_candidates_before_filter"]] == [1, 2, 3]
    assert [item["id"] for item in result["entity_gate_output"]] == (
        [1, 2, 3] if arm == "A0" else [1, 3]
    )
    assert result["generation_called"] is True
    assert "PRIVATE_" not in str(pipeline.generator.generate.call_args)
    assert pipeline.reranker.rerank.call_count == (1 if arm == "A2" else 0)
    pipeline._aggregate_parent_table.assert_called_once()
    pipeline._parse_filters_with_llm.assert_not_called()
    pipeline._restore_revenue_growth_rows.assert_called_once()
    pipeline._restore_weekly_table_rows.assert_called_once()
    assert pipeline.__dict__ == original
    assert pipeline.config.ENTITY_GATE_ENABLED is True
    assert result["business_success"] is None


def test_generator_failure_preserves_candidates_and_restores_module_patch() -> None:
    """异常保留证据而非只留错误名，并恢复模块/实例以免污染后组。"""
    import pipelines.rag_pipeline as module

    pipeline = make_pipeline()
    original = dict(pipeline.__dict__)
    original_point_builder = module.build_table_point_result
    pipeline.generator.generate.side_effect = TimeoutError("不记录凭据或原始错误")
    result = run_development_arm(pipeline, make_task(), "A2")
    assert result["error_type"] == "TimeoutError"
    assert result["response"] is None
    assert result["generation_contexts"]
    assert result["retrieval_candidates_before_filter"]
    assert module.build_table_point_result is original_point_builder
    assert pipeline.__dict__ == original


@pytest.mark.parametrize("arm", ["A0", "A1", "A2"])
def test_common_source_repair_reaches_parent_and_generation(arm: str) -> None:
    """同源补证向三组一致开放，修复后的真实内容进入父表和生成上下文。"""
    pipeline = make_pipeline()

    def recover(question: str, hits: list[dict]) -> list[dict]:
        return [
            {**item, "payload": {**item["payload"], "content": "共同恢复的原表100万元"}}
            for item in hits
        ]

    pipeline._restore_weekly_table_rows.side_effect = recover
    result = run_development_arm(pipeline, make_task(), arm)
    assert result["error_type"] is None
    parent_input = pipeline._aggregate_parent_table.call_args.args[0]
    assert all(item["payload"]["content"] == "共同恢复的原表100万元" for item in parent_input)
    assert "共同恢复的原表100万元" in str(result["generation_contexts"])


@pytest.mark.parametrize("arm", ["A0", "A1", "A2"])
def test_verified_point_builder_is_shared(monkeypatch: pytest.MonkeyPatch, arm: str) -> None:
    """三组都执行同一数值证据输出器，不人为禁用共同正确性修复。"""
    builder = Mock(return_value=None)
    monkeypatch.setattr("pipelines.rag_pipeline.build_table_point_result", builder)
    result = run_development_arm(make_pipeline(), make_task(), arm)
    assert result["error_type"] is None
    builder.assert_called_once()


def test_no_citations_remains_refusal_without_bypassing_safety() -> None:
    """引用未通过时拒答，不为凑三组生成次数而关闭共同安全核验。"""
    pipeline = make_pipeline()
    pipeline._filter_citations = lambda references, **kwargs: []
    result = run_development_arm(pipeline, make_task(), "A0")
    assert "未通过引用核验" in result["response"]["content"]
    assert result["generation_called"] is False
    pipeline.generator.generate.assert_not_called()


def test_arm_config_changes_only_declared_controls() -> None:
    """A1/A2配置相同；A0仅多关闭三项过滤，不减小预算或换弱模型。"""
    config = make_config()
    first, filtered, reranked = [arm_config(config, arm) for arm in ("A0", "A1", "A2")]
    assert vars(filtered) == vars(reranked)
    differences = {key for key, value in vars(first).items() if value != vars(filtered)[key]}
    assert differences == {"ENTITY_GATE_ENABLED"}
    assert config.QUERY_CACHE_ENABLED is True


def test_new_arms_do_not_inherit_legacy_strict_metadata_or_open_holdout() -> None:
    """真实召回后过滤不冒充旧严格前置过滤，也不解除留出运行屏障。"""
    audit = {"collection": "research_reports_v3_full", "reported_points": 57178}
    assert preflight(Mock(), audit, "A2", None, tasks=[make_task()])["runtime_ready"]
    with pytest.raises(PreflightError, match="single_turn_development"):
        run_development_arm(make_pipeline(), {**make_task(), "split": "holdout"}, "A0")


def test_cli_accepts_explicit_new_names_without_redefining_legacy() -> None:
    """新组名可用，旧R1不生成等定义保持原样。"""
    from eval.runner import build_parser

    for arm in ("A0", "A1", "A2", "R0", "R1", "R2"):
        args = build_parser().parse_args([
            "pipeline-benchmark", "--dataset", "unused", "--arm", arm,
        ])
        assert args.run is False


def test_holdout_arm_requires_verified_qualification_for_exact_task() -> None:
    """默认留出屏障保留，只有已核验任务能复用同一消融实现。"""
    task = {**make_task(), "task_id": "HOLD01", "split": "holdout"}
    proof = {"verified": True, "task_ids_by_arm": {"A0": ["HOLD01"]}}
    assert run_development_arm(make_pipeline(), task, "A0", qualification=proof)["error_type"] is None
    with pytest.raises(PreflightError, match="single_turn_development"):
        run_development_arm(
            make_pipeline(), {**task, "task_id": "HOLD02"}, "A0", qualification=proof,
        )
