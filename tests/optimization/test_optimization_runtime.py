"""同池精排、产品真实query轨迹及观察挂接退出的离线回归。"""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from eval.optimization.optimization_runtime import PipelineCapture, rerank_search_provider
from eval.optimization.optimization_runtime_replay import mock_pipeline, run_runtime_adapter_replay


def test_real_ranker_interface_requests_full_same_pool_and_stable_score_order() -> None:
    ranker = Mock()
    ranker.rerank.return_value = [
        {"index": 2, "relevance_score": 0.2}, {"index": 1, "relevance_score": 0.9},
        {"index": 0, "relevance_score": 0.9},
    ]
    pool = [{"table_id": str(index), "content": f"原行{index}"} for index in range(3)]
    original = deepcopy(pool)
    assert rerank_search_provider(ranker)("问题", pool) == ["0", "1", "2"]
    assert pool == original
    assert ranker.rerank.call_args.kwargs == {
        "query": "问题", "documents": ["原行0", "原行1", "原行2"], "top_n": 3, "return_documents": False,
    }


@pytest.mark.parametrize("results", [
    [{"index": 0, "relevance_score": 0.9}],
    [{"index": 0, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.8}],
    [{"index": 0, "relevance_score": 0.9}, {"index": 2, "relevance_score": 0.8}],
    [{"index": 0, "relevance_score": 0.9}, {"index": 1, "relevance_score": float("nan")}],
])
def test_partial_invalid_or_duplicate_rerank_fails_without_silent_fallback(results: list) -> None:
    ranker = Mock()
    ranker.rerank.return_value = results
    with pytest.raises(ValueError, match="incomplete_or_invalid"):
        rerank_search_provider(ranker)("问题", [{"table_id": "a", "content": "甲"}, {"table_id": "b", "content": "乙"}])


def test_product_query_records_actual_generator_arguments_and_restores_instance() -> None:
    ranker = SimpleNamespace(rerank=lambda **kwargs: [
        {"index": index, "relevance_score": 0.9} for index in range(len(kwargs["documents"]))
    ])
    pipeline, metadata = mock_pipeline(ranker)
    original_attributes = dict(pipeline.__dict__)
    original_generate = pipeline.generator.generate
    with PipelineCapture(pipeline, metadata) as capture:
        result = pipeline.query("合成材料介绍了什么？", verbose=False)
    report = capture.snapshot()
    assert pipeline.__dict__ == original_attributes
    assert pipeline.generator.generate is original_generate
    assert result["content"] == "合成答案，不作为业务评测。"
    assert report["generator_called"] is True
    assert report["arm"] == "R_current" and report["caches_explicitly_off"] is True
    assert len(report["generator_inputs"][0]["kwargs"]["contexts"]) == 2
    stages = {event["stage"] for event in report["events"]}
    assert {"query", "retriever.retrieve", "reranker.rerank", "generator.generate", "_filter_citations"} <= stages
    retrieval = next(event for event in report["events"] if event["stage"] == "retriever.retrieve")
    assert len(retrieval["output"]["verified_table_ids"]) == 2
    assert report["query_answer_paths"][0]["generation_observed_for_trace"] is True
    assert report["business_success_rate"] is None


def test_no_generator_call_never_reconstructs_input_from_references() -> None:
    pipeline, metadata = mock_pipeline(SimpleNamespace(rerank=lambda **kwargs: []))
    pipeline.query = lambda *args, **kwargs: {
        "content": "规则结果", "references": [{"text": "这是来源详情"}],
        "calculation_contract": {"version": "synthetic_controlled_contract"},
    }
    with PipelineCapture(pipeline, metadata) as capture:
        pipeline.query("问题")
    report = capture.snapshot()
    assert report["generator_inputs"] is None
    assert report["generator_called"] is False
    assert report["query_answer_paths"][0]["references"] == [{"text": "这是来源详情"}]
    assert report["query_answer_paths"][0]["calculation_contract"]["version"] == "synthetic_controlled_contract"


def test_capture_exception_preserves_original_exception_and_restores_methods() -> None:
    pipeline, metadata = mock_pipeline(SimpleNamespace(rerank=Mock(side_effect=TimeoutError("fixture"))))
    original = dict(pipeline.__dict__)
    with pytest.raises(TimeoutError):
        with PipelineCapture(pipeline, metadata) as capture:
            pipeline.query("合成材料介绍了什么？", verbose=False)
    assert pipeline.__dict__ == original
    assert any(event["status"] == "failed" for event in capture.snapshot()["events"])


def test_changed_or_unbound_row_gets_no_table_credit() -> None:
    pipeline, metadata = mock_pipeline(SimpleNamespace(rerank=lambda **kwargs: []))
    metadata["0"]["payload_content_sha256"] = "mismatch"
    with PipelineCapture(pipeline, metadata) as capture:
        pipeline._get_retriever().retrieve("问题")
    event = capture.snapshot()["events"][0]
    assert event["output"]["points"][0]["snapshot_content_match"] is False
    assert event["output"]["points"][0]["table_id"] is None
    assert event["output"]["unbound_point_ids"] == ["0"]


def test_offline_replay_covers_real_query_all_planners_and_never_claims_business_score(tmp_path: Path) -> None:
    output = tmp_path / "replay"
    result = run_runtime_adapter_replay(output)
    assert result["errors"] == []
    assert result["mock_http_attempts"] == 2
    assert result["actual_rag_query_executed"] is True
    assert result["agent_cases"] == 5
    assert result["real_provider_attempts"] == result["network_attempts"] == 0
    assert result["business_success_rate"] is None and result["ready_for_paid_run"] is False
    with pytest.raises(ValueError, match="output_already_exists"):
        run_runtime_adapter_replay(output)
