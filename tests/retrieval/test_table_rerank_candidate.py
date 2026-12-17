"""产品精确搜索及表格精排候选接入的离线边界。"""

from copy import deepcopy
import hashlib
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from config.rag_config import RAGConfig
from core.adaptive_evidence import AdaptiveEvidenceRetriever, EvidenceBudget
from core.table_evidence import restore_table_evidence
from core.table_rerank import build_table_rerank_contexts
from eval.optimization.optimization_runtime_replay import mock_pipeline
from eval.retrieval.retrieval_product_replay import audit_product_case
from pipelines.rag_pipeline import RAGPipeline
from utils.observability import RequestTrace, reset_trace, set_trace
from vectorstore.qdrant_wrapper import QdrantClientWrapper


def _document(rows: int = 2) -> str:
    return "图表1：估值\n<table><tbody><tr><td>指标</td><td>2024A</td><td>2025E</td></tr>" + "".join(
        f"<tr><td>{'市盈率' if index == 0 else '市净率' + str(index)}</td><td>{index + 10}.123456</td><td>9.5</td></tr>"
        for index in range(rows)
    ) + "</tbody></table>"


def _hits(document: str, *, include: bool = True) -> list[dict]:
    return restore_table_evidence([{
        "id": 1, "score": 0.9, "payload": {
            "source": "合成估值.md", "parent_id": "合成估值.md_tables",
            "is_table_row": True, "content": "指标: 市盈率; 2024A: 10.123456; 2025E: 9.5",
        },
    }], lambda source: document, include_rerank_table=include)


def _contexts(hits: list[dict], **options: object) -> tuple[list[str], dict]:
    return build_table_rerank_contexts(
        "2024年市净率是多少？", [hit["payload"]["content"] for hit in hits],
        [hit["payload"] for hit in hits], **options,
    )


def test_configuration_defaults_and_explicit_environment(monkeypatch) -> None:
    monkeypatch.setenv("VECTOR_SEARCH_EXACT", "false")
    monkeypatch.setenv("TABLE_RERANK_REPRESENTATION", "current")
    config = RAGConfig()
    assert not config.VECTOR_SEARCH_EXACT and config.TABLE_RERANK_REPRESENTATION == "current"
    monkeypatch.setenv("VECTOR_SEARCH_EXACT", "true")
    monkeypatch.setenv("TABLE_RERANK_REPRESENTATION", "whole_table")
    candidate = RAGConfig()
    assert candidate.VECTOR_SEARCH_EXACT and candidate.TABLE_RERANK_REPRESENTATION == "whole_table"


@pytest.mark.parametrize("exact", [False, True])
def test_qdrant_exact_only_changes_search_params_and_keeps_filter_and_depth(exact: bool) -> None:
    wrapper = QdrantClientWrapper.__new__(QdrantClientWrapper)
    wrapper.config = SimpleNamespace(QDRANT_COLLECTION_NAME="offline", VECTOR_SEARCH_EXACT=exact)
    wrapper.client = Mock()
    wrapper.client.query_points.return_value = SimpleNamespace(points=[
        SimpleNamespace(id="point1", score=0.8, payload={"content": "原文"}),
    ])
    query_filter = object()
    result = wrapper.search_similar([0.1, 0.2], limit=200, query_filter=query_filter)
    sent = wrapper.client.query_points.call_args.kwargs
    assert sent["limit"] == 200 and sent["query_filter"] is query_filter
    assert sent["query"] == [0.1, 0.2] and sent["collection_name"] == "offline"
    assert (sent["search_params"].exact is True) if exact else ("search_params" not in sent)
    assert result == [{"id": "point1", "score": 0.8, "payload": {"content": "原文"}}]


@pytest.mark.parametrize("mode", ["header_and_hit_row", "whole_table"])
def test_only_ranking_material_changes_and_candidate_positions_are_preserved(mode: str) -> None:
    hits = _hits(_document()) + [{"payload": {"content": "普通正文", "source": "正文.md"}}]
    original = deepcopy(hits)
    contexts, audit = _contexts(hits, mode=mode)
    assert len(contexts) == len(hits) == 2 and hits == original
    assert "报告：合成估值.md" in contexts[0]
    assert "2024A" in contexts[0] and "10.123456" in contexts[0]
    assert "市净率1" not in hits[0]["payload"]["content"]
    assert ("市净率1" in contexts[0]) is (mode == "whole_table")
    assert audit["bound_table_count"] == 1
    assert audit["items"][1]["representation"] == "current"
    assert contexts[1].endswith("普通正文")
    assert audit["generation_material_changed"] is False


def test_raw_original_table_is_bound_and_tampering_rejected() -> None:
    hits = _hits(_document())
    payload = hits[0]["payload"]
    raw = payload["table_evidence"]["rerank_table"]["raw_html"]
    assert hashlib.sha256(raw.encode()).hexdigest() == payload["source_table_binding"]["table_text_sha256"]
    payload["table_evidence"]["rerank_table"]["raw_html"] = raw.replace("10.123456", "999")
    with pytest.raises(ValueError, match="binding_changed"):
        _contexts(hits, mode="whole_table")


def test_disabled_and_ambiguous_recovery_do_not_expose_arbitrary_original_table() -> None:
    hits = _hits(_document(), include=False)
    assert "rerank_table" not in hits[0]["payload"]["table_evidence"]
    ambiguous = _hits(_document() * 2)
    contexts, audit = _contexts(ambiguous, mode="whole_table")
    assert audit["bound_table_count"] == 0
    assert "市净率1" not in contexts[0] and "<table>" not in contexts[0]


def test_whole_table_trimming_counts_metadata_and_never_slices_numbers() -> None:
    hits = _hits(_document(70))
    contexts, audit = _contexts(hits, mode="whole_table", document_byte_limit=600)
    assert len(contexts[0].encode()) <= 600
    assert "10.123456</td>" in contexts[0] and "</tbody></table>" in contexts[0]
    assert "[限长" in contexts[0] and audit["items"][0]["truncation"]["truncated"]
    assert "市净率69" in hits[0]["payload"]["table_evidence"]["parent_markdown"]


def test_request_limit_reduces_only_whole_row_prefixes_never_drops_candidates() -> None:
    hits = _hits(_document(70)) * 8
    contexts, audit = _contexts(hits, mode="whole_table", request_byte_limit=14000)
    assert len(contexts) == 8
    assert audit["effective_document_byte_limit"] < 3800
    assert audit["request_byte_proxy"] <= 14000
    assert all(item["truncation"]["truncated"] for item in audit["items"])


@pytest.mark.parametrize("mode", ["whole_table", "header_and_hit_row"])
def test_budget_failure_does_not_character_slice_or_silently_remove_text(mode: str) -> None:
    with pytest.raises(ValueError, match="atomic_rerank"):
        _contexts([{"payload": {"content": "正文" * 1000}}], mode=mode, document_byte_limit=500)
    with pytest.raises(ValueError, match="fixed_candidates"):
        _contexts(_hits(_document(70)), mode=mode, request_byte_limit=100)


@pytest.mark.parametrize("mode", ["current", "header_and_hit_row", "whole_table"])
def test_real_query_uses_candidate_only_in_rerank_and_preserves_generator_and_trace(mode: str) -> None:
    ranker = Mock()
    ranker.rerank.return_value = [{"index": 0, "relevance_score": 0.9}]
    pipeline, _ = mock_pipeline(ranker)
    pipeline.config.TABLE_EVIDENCE_REPAIR_ENABLED = True
    pipeline.config.TABLE_RERANK_REPRESENTATION = mode
    pipeline.config.RERANK_MODEL = "qwen3-rerank"
    hits = _hits(_document(), include=False)
    hits[0]["payload"] = {
        key: value for key, value in hits[0]["payload"].items()
        if key not in {"table_evidence", "source_table_binding"}
    }
    hits[0]["payload"]["content"] = "指标: 市盈率; 2024A: 10.123456; 2025E: 9.5"
    pipeline._get_retriever = lambda: SimpleNamespace(retrieve=Mock(return_value=hits))
    pipeline.generator = Mock()
    pipeline.generator.generate.return_value = "合成答案"
    trace = RequestTrace(trace_id="offline-table-rerank", mode="rag")
    token = set_trace(trace)
    try:
        with patch("pipelines.rag_pipeline.read_unique_source", return_value=_document()):
            result = pipeline.query("2024年市净率是多少", verbose=False)
    finally:
        reset_trace(token)
    ranked = ranker.rerank.call_args.kwargs["documents"][0]
    generated = pipeline.generator.generate.call_args.kwargs["contexts"][0]
    assert ("市净率1" in ranked) is (mode == "whole_table")
    assert "市净率1" not in generated
    assert "10.123456" in generated and result["content"] == "合成答案"
    assert ("table_rerank_representation_runs" in trace.extra) is (mode != "current")
    assert "table_evidence" not in hits[0]["payload"]


def test_final_reference_never_exports_private_rerank_raw_html() -> None:
    pipeline, _ = mock_pipeline(Mock())
    hits = _hits(_document())
    reference = RAGPipeline._build_reference_for_doc(
        pipeline, 0, hits, [hits[0]["payload"]["content"]], {}, {},
    )
    assert "rerank_table" not in reference["table_excerpt"]
    assert "市净率1" in reference["parent_markdown"]


@pytest.mark.parametrize("options", [
    {"TABLE_RERANK_REPRESENTATION": "unknown"},
    {"TABLE_RERANK_REPRESENTATION": "whole_table", "RERANK_MODEL": "other"},
    {"TABLE_RERANK_REPRESENTATION": "whole_table", "TABLE_RERANK_DOCUMENT_BYTES": 5000},
])
def test_invalid_candidate_configuration_is_rejected_before_query_calls(options: dict) -> None:
    pipeline, _ = mock_pipeline(Mock())
    for name, value in options.items():
        setattr(pipeline.config, name, value)
    pipeline._parse_filters_with_llm = Mock()
    with pytest.raises(ValueError):
        pipeline.query("问题", verbose=False)
    pipeline._parse_filters_with_llm.assert_not_called()


@pytest.mark.parametrize("lcel", [False, True])
def test_exact_candidate_cannot_silently_use_uncovered_langchain_paths(lcel: bool) -> None:
    pipeline, _ = mock_pipeline(Mock())
    pipeline.config.VECTOR_SEARCH_EXACT = True
    pipeline.use_langchain_chain = lcel
    pipeline.use_langchain_retriever = True
    pipeline.use_hybrid_retriever = False
    with pytest.raises(ValueError):
        pipeline.query("问题", verbose=False)


def test_adaptive_initial_and_supplement_reranks_use_injected_contexts_but_judge_reads_original() -> None:
    first = {"payload": {"source": "合成.md", "content": "收入10亿元"}, "score": 0.9}
    second = {"payload": {"source": "合成.md", "content": "利润2亿元"}, "score": 0.8}
    retriever = Mock()
    retriever.retrieve.side_effect = [[first], [second]]
    ranker = Mock()
    ranker.rerank.return_value = [{"index": 0, "relevance_score": 0.9}]
    judge = Mock(side_effect=[
        {"selected": [], "missing": ["利润"], "sufficient": False},
        {"selected": [], "missing": [], "sufficient": True},
    ])
    callback = Mock(side_effect=lambda query, hits: ["仅排序原表" for hit in hits])
    adaptive = AdaptiveEvidenceRetriever(
        retriever, ranker, judge, EvidenceBudget(), rerank_contexts=callback,
    )
    adaptive.retrieve("收入与利润")
    assert callback.call_count == ranker.rerank.call_count == 2
    assert "仅补查" in callback.call_args.args[0]
    assert all(call.args[1] == ["仅排序原表"] for call in ranker.rerank.call_args_list)
    assert all("仅排序原表" not in str(call.args[0]) for call in judge.call_args_list)
    assert adaptive.report["supplement_retrievals"] == 1


def test_frozen_case_replay_separates_compatibility_from_business_outcomes() -> None:
    hit = {
        "id": 1, "score": 0.9, "payload": {
            "source": "合成估值.md", "parent_id": "合成估值.md_tables",
            "is_table_row": True, "content": "指标: 市盈率; 2024A: 10.123456; 2025E: 9.5",
        },
    }
    result = audit_product_case("2024年市净率是多少", [hit], {"合成估值.md": _document()})
    assert result["generation_unchanged"] and result["candidate_count"] == 1
    assert result["bound_original_tables"] == 1
    assert all(view["status"] == "compatible" for view in result["views"].values())
    assert "table_evidence" not in hit["payload"]
