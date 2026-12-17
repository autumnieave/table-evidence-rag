"""搜索配对只共享显式输入，保持预算隔离、候选完整与阶段原件。"""

from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import httpx
import pytest

from eval.benchmark_budget import ProviderBudgetExceeded
from eval.optimization.optimization_runtime_replay import mock_budget
from eval.retrieval.retrieval_search_comparison import SCOPE, SearchParameterMeter, execute_search_pair


def _fixture() -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    metadata = {
        str(index): {
            "id": index, "table_id": f"source#t{index}", "entities": ["甲公司"],
            "fiscal_periods": ["2024A"],
        } for index in (1, 2)
    }
    hits = [{"id": index, "score": 0.8, "payload": {"content": f"原始行{index}"}} for index in (1, 2)]
    return metadata, hits


@pytest.mark.parametrize("exact_first", [False, True])
def test_pair_generates_one_new_vector_and_one_sparse_result_and_captures_both_pools(exact_first: bool) -> None:
    metadata, hits = _fixture()
    vector = [0.1, 0.2]
    embed = Mock(return_value=vector)
    sparse = Mock(return_value=[hits[0]])
    factory_calls = []
    events = {}

    def factory(current: list[float], exact: bool) -> Any:
        factory_calls.append((current, exact))
        return Mock(return_value=[hits[1]] if exact else [hits[0]])

    rerank = Mock(side_effect=lambda question, pool: [item["table_id"] for item in reversed(pool)])
    before = deepcopy(metadata)
    result = execute_search_pair(
        "甲公司2024年的利润", metadata, embed, factory, sparse, rerank,
        exact_first=exact_first, capture=lambda label, data: events.update({label: deepcopy(data)}),
    )
    embed.assert_called_once_with("甲公司2024年的利润")
    sparse.assert_called_once_with("甲公司2024年的利润", frozenset({"1", "2"}), 200)
    assert all(current is vector for current, _ in factory_calls)
    assert [exact for _, exact in factory_calls] == ([True, False] if exact_first else [False, True])
    assert rerank.call_count == 2
    assert metadata == before
    assert result["arms"]["default"]["query_vector_sha256"] == result["arms"]["exact"]["query_vector_sha256"]
    assert "source#t2" not in result["arms"]["default"]["candidate_table_ids"]
    assert "source#t2" in result["arms"]["exact"]["candidate_table_ids"]
    assert set(events) == {
        "query_vector", "shared_sparse", "default_candidates", "default_ranked", "exact_candidates", "exact_ranked",
    }
    assert result["query_cache_used"] is False
    assert result["independent_end_to_end_latency_comparable"] is False


def test_second_branch_failure_keeps_first_branch_and_pre_rerank_candidates() -> None:
    metadata, hits = _fixture()
    events = {}
    rank = Mock(side_effect=[["source#t1"], RuntimeError("fixture_rank_failure")])
    with pytest.raises(RuntimeError, match="fixture_rank_failure"):
        execute_search_pair(
            "甲公司2024年", metadata, lambda query: [0.1],
            lambda vector, exact: lambda *args: [hits[0]], lambda *args: [hits[0]], rank,
            exact_first=False, capture=lambda label, data: events.update({label: deepcopy(data)}),
        )
    assert "default_ranked" in events and "exact_candidates" in events
    assert "exact_ranked" not in events


def test_ranker_cannot_add_drop_or_duplicate_fixed_pool() -> None:
    metadata, hits = _fixture()
    with pytest.raises(ValueError, match="same_full_pool"):
        execute_search_pair(
            "甲公司2024年", metadata, lambda query: [0.1],
            lambda vector, exact: lambda *args: hits, lambda *args: hits,
            lambda query, pool: ["invented"],
            exact_first=False, capture=lambda *args: None,
        )


def test_pair_rejects_invalid_vector_before_any_search() -> None:
    metadata, _ = _fixture()
    factory, sparse = Mock(), Mock()
    with pytest.raises(ValueError, match="invalid_fresh"):
        execute_search_pair(
            "甲公司2024年", metadata, lambda query: [float("nan")],
            factory, sparse, Mock(), exact_first=False, capture=Mock(),
        )
    factory.assert_not_called()
    sparse.assert_not_called()


def test_search_budget_blocks_chat_and_other_scope_without_spending(tmp_path: Path) -> None:
    budget = {**mock_budget(tmp_path), "scope": SCOPE}
    meter = SearchParameterMeter(budget, tmp_path / "usage", execution="offline_mock")
    with pytest.raises(ProviderBudgetExceeded, match="model_or_scope"):
        meter.reserve({"model": "qwen-flash", "max_tokens": 10})
    assert meter.shared.snapshot()["attempts"] == 0
    wrong = {**mock_budget(tmp_path / "other"), "scope": "B6"}
    wrong_meter = SearchParameterMeter(wrong, tmp_path / "other/usage", execution="offline_mock")
    with pytest.raises(ProviderBudgetExceeded, match="model_or_scope"):
        wrong_meter.reserve({"model": "qwen3-rerank"})


@pytest.mark.parametrize(("limit", "price"), [(1, 1.0), (100, 1_000_000.0)])
def test_actual_transport_obeys_attempt_and_money_caps(tmp_path: Path, limit: int, price: float) -> None:
    budget = {**mock_budget(tmp_path), "scope": SCOPE, "max_provider_attempts": limit}
    budget["prices_per_million"]["text-embedding-v2"]["input"] = price
    meter = SearchParameterMeter(budget, tmp_path / "usage", execution="offline_mock")
    dispatched = []

    def transport(request: httpx.Request) -> httpx.Response:
        dispatched.append(request)
        return httpx.Response(200, json={"usage": {"total_tokens": 4}})

    with meter.capture_http(), httpx.Client(transport=httpx.MockTransport(transport)) as client:
        payload = {"model": "text-embedding-v2", "input": {"texts": ["甲公司2024年"]}}
        if price < 10:
            client.post("https://dashscope.aliyuncs.com/api/v1/fixture", json=payload)
        with pytest.raises(ProviderBudgetExceeded):
            client.post("https://dashscope.aliyuncs.com/api/v1/fixture", json=payload)
    assert len(dispatched) == (1 if price < 10 else 0)
