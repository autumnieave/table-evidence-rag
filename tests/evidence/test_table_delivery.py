"""按问题保留已绑定原表行及选中表补行的离线边界。"""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from config.rag_config import RAGConfig
from core.rerankers import select_query_evidence
from core.table_delivery import bound_row_requirements, project_selected_rows
from core.table_evidence import restore_table_evidence
from eval.optimization.optimization_runtime_replay import mock_pipeline
from memory import ConversationState
from filters import QueryFilters
from pipelines.rag_pipeline import RAGPipeline
from utils.observability import RequestTrace, reset_trace, set_trace


def _document(extra: str = "") -> str:
    return (
        "图表1：合成公司估值\n<table><tr><td>指标</td><td>2024A</td><td>2025E</td></tr>"
        "<tr><td>市盈率(倍)</td><td>12.34</td><td>11.11</td></tr>"
        "<tr><td>市净率(倍)</td><td>2.34</td><td>2.11</td></tr>"
        "<tr><td>净利率(%)</td><td>27.8</td><td>28.9</td></tr>"
        "<tr><td>归属母公司净利润(百万元)</td><td>151</td><td>166</td></tr>"
        f"{extra}</table>"
    )


def _hits(document: str, anchor: str = "指标: 市盈率(倍); 2024A: 12.34; 2025E: 11.11") -> list[dict]:
    return restore_table_evidence([{
        "id": 1, "score": 0.9, "payload": {
            "source": "合成公司.md", "file_path": "合成公司.md", "stockName": "合成公司",
            "parent_id": "合成公司.md_tables", "is_table_row": True, "content": anchor,
        },
    }], lambda source: document)


def _project(hits: list[dict], question: str = "合成公司2024年市净率是多少", **options: int) -> tuple:
    limits = {"max_added_chars": 2000, "total_added_chars": 6000, "max_context_chars": 20000}
    return project_selected_rows(
        question, [hit["payload"]["content"] for hit in hits],
        [hit["payload"] for hit in hits], list(range(len(hits))),
        lambda source: _document(), **{**limits, **options},
    )


def _ranked(indices: list[int]) -> list[dict]:
    return [{"index": index, "relevance_score": 0.9 - position * 0.01} for position, index in enumerate(indices)]


def test_same_table_projection_keeps_original_provenance_and_delivers_only_requested_complete_row() -> None:
    hits = _hits(_document())
    original = deepcopy(hits)
    documents, overrides, audit = _project(hits)
    assert "市盈率" not in documents[0]
    assert "| 市净率(倍) | 2.34 | 2.11 |" in documents[0]
    assert "| 指标 | 2024A | 2025E |" in documents[0]
    assert "净利率" not in documents[0] and "166" not in documents[0]
    assert overrides[0]["table_evidence"]["projection"] == "original_rows_with_headers"
    assert [row["row_index"] for row in overrides[0]["table_evidence"]["delivered_rows"]] == [1]
    assert "市盈率" in overrides[0]["table_evidence"]["original_row"]
    assert audit["items"][0]["added_row_indices"] == [1]
    assert audit["context_delta_chars"] == len(documents[0]) - len(hits[0]["payload"]["content"]) < 0
    assert audit["added_chars"] == 0 and audit["removed_chars"] > 0
    assert hits == original


def test_multi_metric_actual_forecast_projection_preserves_each_original_cell() -> None:
    hits = _hits(_document())
    documents, _, audit = _project(hits, "合成公司2024A与2025E的市净率和归母净利润是多少")
    assert "| 市净率(倍) | 2.34 | 2.11 |" in documents[0]
    assert "| 归属母公司净利润(百万元) | 151 | 166 |" in documents[0]
    assert audit["items"][0]["added_row_indices"] == [1, 3]
    assert "net_profit" not in str(audit)
    assert "attributed_profit:2025E" in str(audit)


@pytest.mark.parametrize("question", [
    "另一公司2024年市净率", "2024年市净率", "合成公司2026年市净率",
    "合成公司2024年市净率同比增长率", "合成公司2024年环比净利润",
    "合成公司2024年扣非归母净利润", "合成公司2024年扣除非经常性损益后归母净利润", "合成公司2024年净利润",
    "合成公司2024年毛利率", "合成公司2024年第三季度市净率",
    "合成公司2024Q3市净率", "合成公司2024年上半年市净率",
    "合成公司2024年预测市净率", "合成公司2024A与2024E市净率",
    "合成公司预计2024年和2025年市净率", "排除合成公司2024年市净率",
    "《合成公司2024年市净率》所述估值如何",
])
def test_unsupported_or_mismatched_query_does_not_guess_rows(question: str) -> None:
    hits = _hits(_document())
    documents, overrides, audit = _project(hits, question)
    assert documents == [hits[0]["payload"]["content"]] and not overrides
    assert audit["added_chars"] == 0


@pytest.mark.parametrize("changed", [
    "<tr><td>市净率(元)</td><td>2.34</td><td>2.11</td></tr>",
    "<tr><td>市净率同比增长(倍)</td><td>2.34</td><td>2.11</td></tr>",
])
def test_wrong_dimension_and_derived_row_are_not_direct_metric_evidence(changed: str) -> None:
    document = _document().replace("<tr><td>市净率(倍)</td><td>2.34</td><td>2.11</td></tr>", changed)
    hits = _hits(document)
    with patch(f"{__name__}._document", return_value=document):
        documents, overrides, _ = _project(hits)
    assert documents == [hits[0]["payload"]["content"]] and not overrides


@pytest.mark.parametrize("tamper", ["source", "table", "cells", "headers", "binding", "parent"])
def test_binding_tampering_and_already_complete_parent_do_not_append(tamper: str) -> None:
    hits = _hits(_document())
    payload = hits[0]["payload"]
    if tamper == "source":
        payload["source_table_binding"]["source_text_sha256"] = "wrong"
    elif tamper == "table":
        payload["source_table_binding"]["table_text_sha256"] = "wrong"
    elif tamper == "cells":
        payload["table_evidence"]["cells"][1] = "999"
    elif tamper == "headers":
        payload["table_evidence"]["headers"][1] = "2023A"
    elif tamper == "binding":
        payload["source_table_binding"]["method"] = "ambiguous"
    else:
        payload["table_evidence"]["projection"] = "whole_parent_preserved"
    documents, overrides, _ = _project(hits)
    assert documents == [payload["content"]] and not overrides


def test_duplicate_requested_row_labels_and_data_rowspan_are_not_guessed() -> None:
    duplicate = "<tr><td>市净率(倍)</td><td>99</td><td>88</td></tr>"
    for document in (_document(duplicate), _document().replace(
        "<td>市净率(倍)</td>", '<td rowspan="2">市净率(倍)</td>',
    )):
        hits = _hits(document)
        with patch(f"{__name__}._document", return_value=document):
            documents, overrides, _ = _project(hits)
        assert documents == [hits[0]["payload"]["content"]] and not overrides


@pytest.mark.parametrize("limit", [
    {"max_added_chars": 1}, {"total_added_chars": 1}, {"max_context_chars": 1},
])
def test_budget_limits_preserve_original_document_without_character_slicing(limit: dict) -> None:
    document = _document("<tr><td>每股收益(元)</td><td>" + "9" * 400 + "</td><td>" + "8" * 400 + "</td></tr>")
    hits = _hits(document)
    with patch(f"{__name__}._document", return_value=document):
        documents, overrides, audit = _project(hits, "合成公司2024年每股收益", **limit)
    assert documents == [hits[0]["payload"]["content"]] and not overrides
    assert audit["items"][0]["reason"] == "generation_context_budget_exceeded"


def test_global_added_budget_and_selected_indices_are_enforced() -> None:
    document = _document("<tr><td>每股收益(元)</td><td>" + "9" * 400 + "</td><td>" + "8" * 400 + "</td></tr>")
    hits = _hits(document) * 2
    with patch(f"{__name__}._document", return_value=document):
        _, _, single = _project(hits[:1], "合成公司2024年每股收益")
        documents, overrides, audit = _project(hits, "合成公司2024年每股收益", total_added_chars=single["added_chars"])
    assert set(overrides) == {0} and documents[1] == hits[1]["payload"]["content"]
    assert audit["added_chars"] == single["added_chars"]
    documents, overrides, _ = project_selected_rows(
        "合成公司2024年市净率", [hit["payload"]["content"] for hit in hits],
        [hit["payload"] for hit in hits], [1], lambda source: document,
        max_added_chars=2000, total_added_chars=6000, max_context_chars=20000,
    )
    assert set(overrides) == {1} and documents[0] == hits[0]["payload"]["content"]


@pytest.mark.parametrize("selected", [[-1], [1], [0, 0], [True]])
def test_invalid_selected_indices_are_rejected(selected: list) -> None:
    hits = _hits(_document())
    with pytest.raises(ValueError, match="budget_or_alignment"):
        project_selected_rows(
            "合成公司2024年市净率", [hits[0]["payload"]["content"]], [hits[0]["payload"]],
            selected, lambda source: _document(), max_added_chars=2000,
            total_added_chars=6000, max_context_chars=20000,
        )


@pytest.mark.parametrize("anchor,question,key", [
    ("指标: 净利率(%); 2024A: 27.8; 2025E: 28.9", "合成公司2024年净利率", "net_margin:2024A"),
    ("指标: 归属母公司净利润(百万元); 2024A: 151; 2025E: 166", "合成公司预计2025年归母净利润", "attributed_profit:2025E"),
])
def test_bound_direct_row_survives_existing_same_source_quota(anchor: str, question: str, key: str) -> None:
    bound = _hits(_document(), anchor)[0]
    other = [{"payload": {**bound["payload"], "table_evidence": {}, "content": f"不完整近似行{index}"}} for index in range(2)]
    hits = other + [bound]
    baseline = select_query_evidence(question, _ranked([0, 1, 2]), hits, 2, 2, refine=True)
    selected = select_query_evidence(question, _ranked([0, 1, 2]), hits, 2, 2, refine=True, required_facts=True)
    assert [item["index"] for item in baseline] == [0, 1]
    assert [item["index"] for item in selected] == [2, 0]
    assert key in str(selected[0]["covered_requirements"])
    assert selected[0]["relevance_score"] == _ranked([0, 1, 2])[2]["relevance_score"]
    assert len(selected) == 2


def test_priority_cannot_resurrect_unranked_low_score_or_excluded_report() -> None:
    hits = _hits(_document(), "指标: 净利率(%); 2024A: 27.8; 2025E: 28.9")
    assert bound_row_requirements("合成公司2024年净利率", hits[0]["payload"])
    assert not select_query_evidence("合成公司2024年净利率", [], hits, 2, 2, required_facts=True)
    assert not select_query_evidence(
        "合成公司2024年净利率", [{"index": 0, "relevance_score": 0.1}], hits,
        2, 2, refine=True, required_facts=True, min_score=0.5,
    )
    assert not select_query_evidence(
        "《另一报告》合成公司2024年净利率", _ranked([0]), hits,
        2, 2, refine=True, required_facts=True,
    )
    profit = _hits(_document(), "指标: 归属母公司净利润(百万元); 2024A: 151; 2025E: 166")
    assert not bound_row_requirements("合成公司2024年净利润率", profit[0]["payload"])


def _pipeline() -> tuple:
    ranker = Mock()
    ranker.rerank.return_value = _ranked([0])
    pipeline, _ = mock_pipeline(ranker)
    pipeline.config.TABLE_EVIDENCE_REPAIR_ENABLED = True
    pipeline.config.TABLE_REQUIRED_FACTS_ENABLED = True
    pipeline.config.TABLE_QUERY_ROWS_ENABLED = True
    hits = _hits(_document())
    pipeline._get_retriever = lambda: SimpleNamespace(retrieve=Mock(return_value=hits))
    pipeline.generator = Mock()
    pipeline.generator.generate.return_value = "合成回答"
    pipeline._build_reference_for_doc = RAGPipeline._build_reference_for_doc.__get__(pipeline)
    return pipeline, ranker


def test_actual_query_keeps_rerank_input_but_updates_generation_reference_and_trace() -> None:
    pipeline, ranker = _pipeline()
    trace = RequestTrace("offline-table-delivery", mode="rag")
    token = set_trace(trace)
    try:
        with patch("pipelines.rag_pipeline.read_unique_source", return_value=_document()):
            result = pipeline.query("合成公司2024年市净率是多少", verbose=False)
    finally:
        reset_trace(token)
    assert "市净率" not in ranker.rerank.call_args.kwargs["documents"][0]
    generated = pipeline.generator.generate.call_args.kwargs["contexts"][0]
    reference = result["references"][0]
    assert "| 市净率(倍) | 2.34 | 2.11 |" in generated
    assert reference["paper_path"] == "合成公司.md"
    assert reference["table_excerpt"]["projection"] == "original_rows_with_headers"
    assert reference["text"] in generated and "市净率(倍)" in reference["text"]
    assert trace.extra["table_delivery_runs"][0]["removed_chars"] > 0
    assert trace.extra["evidence_selection_runs"][0]["required_facts_enabled"]


def test_disabled_projection_never_reads_source_or_mutates_inputs() -> None:
    pipeline, _ = _pipeline()
    pipeline.config.TABLE_QUERY_ROWS_ENABLED = False
    documents, metadata = ["原材料"], {}
    with patch("pipelines.rag_pipeline.read_unique_source") as reader:
        result = pipeline._project_selected_table_rows("问题", [], documents, metadata, {}, [])
    assert result[0] is documents and result[1] is metadata
    reader.assert_not_called()


def test_conversational_query_delivers_same_requested_row() -> None:
    pipeline, ranker = _pipeline()
    pipeline.config.CONVERSATION_TIMEOUT_SECONDS = 300
    pipeline.config.STREAM = False
    pipeline.memory_store = None
    state = ConversationState(user_id="offline")
    pipeline._load_conversation = Mock(return_value=state)
    pipeline._save_conversation = Mock()
    pipeline._parse_filters_with_llm = Mock(return_value=QueryFilters(stock_name="合成公司"))
    with patch("pipelines.rag_pipeline.read_unique_source", return_value=_document()):
        answer, completed = pipeline.conversational_query("合成公司2024年市净率是多少", "offline", verbose=False)
    assert completed and answer == "合成回答"
    assert "| 市净率(倍) | 2.34 | 2.11 |" in pipeline.generator.generate.call_args.kwargs["contexts"][0]
    assert "市净率" not in ranker.rerank.call_args.kwargs["documents"][0]
    pipeline._save_conversation.assert_called_once()


@pytest.mark.parametrize("option,value", [
    ("ADAPTIVE_EVIDENCE_ENABLED", True), ("TABLE_EVIDENCE_REPAIR_ENABLED", False),
    ("TABLE_QUERY_ROWS_MAX_ADDED_CHARS", 0), ("TABLE_QUERY_ROWS_TOTAL_ADDED_CHARS", -1),
    ("TABLE_QUERY_ROWS_MAX_CONTEXT_CHARS", 0),
])
def test_invalid_candidate_configuration_fails_before_external_calls(option: str, value: object) -> None:
    pipeline, _ = _pipeline()
    setattr(pipeline.config, option, value)
    pipeline._parse_filters_with_llm = Mock()
    with pytest.raises(ValueError):
        pipeline.query("合成公司2024年市净率", verbose=False)
    pipeline._parse_filters_with_llm.assert_not_called()


def test_new_options_default_off_and_lcel_cannot_silently_ignore_enabled_candidate(monkeypatch) -> None:
    monkeypatch.delenv("TABLE_REQUIRED_FACTS_ENABLED", raising=False)
    monkeypatch.delenv("TABLE_QUERY_ROWS_ENABLED", raising=False)
    config = RAGConfig()
    assert not config.TABLE_REQUIRED_FACTS_ENABLED and not config.TABLE_QUERY_ROWS_ENABLED
    pipeline, _ = _pipeline()
    pipeline.use_langchain_chain = True
    with pytest.raises(ValueError, match="handwritten_pipeline"):
        pipeline.query("合成公司2024年市净率", verbose=False)


def test_existing_over_budget_context_allows_only_non_growing_verified_projection() -> None:
    hits = _hits(_document())
    documents, overrides, audit = _project(hits, max_context_chars=1)
    assert overrides and len(documents[0]) < len(hits[0]["payload"]["content"])
    assert audit["baseline_context_chars"] > 1 and audit["final_context_chars"] <= audit["baseline_context_chars"]
    assert audit["added_chars"] == 0 and audit["context_delta_chars"] < 0
    assert overrides[0]["table_evidence"]["parent_markdown"] == hits[0]["payload"]["table_evidence"]["parent_markdown"]


def test_original_row_is_still_delivered_when_question_requests_both_metrics() -> None:
    hits = _hits(_document())
    documents, overrides, _ = _project(hits, "合成公司2024年市盈率与市净率")
    assert "| 市盈率(倍) | 12.34 | 11.11 |" in documents[0]
    assert "| 市净率(倍) | 2.34 | 2.11 |" in documents[0]
    assert [row["row_index"] for row in overrides[0]["table_evidence"]["delivered_rows"]] == [0, 1]
