"""对照接线必须保证双路前置过滤、同池精排以及评分数据隔离。"""

from copy import deepcopy
import hashlib
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from core.retrievers import BM25Retriever
from eval.optimization.optimization_retrieval import (
    bm25_search_provider, compare_retrieval_arms, eligible_points, qdrant_search_provider, query_scope,
)


def fixture() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """构造错公司、错年、正确和未知元数据，不夹带金标。"""
    entities = [("乙公司", "2024"), ("甲公司", "2023"), ("甲公司", "2024"), ("", "")]
    docs = [{
        "id": str(index), "score": 4 - index, "payload": {"content": f"合成材料{index}"}
    } for index in range(4)]
    metadata = {
        str(index): {
            "table_id": f"source#t{index + 1}", "entities": [entity] if entity else [],
            "fiscal_periods": [period] if period else [],
        } for index, (entity, period) in enumerate(entities)
    }
    return docs, metadata


def test_both_routes_apply_same_scope_before_topk_and_rerank_same_pool() -> None:
    docs, metadata = fixture()
    seen = []

    def search(query: str, allowed: frozenset[str] | None, depth: int) -> list[dict[str, Any]]:
        seen.append(allowed)
        return [item for item in docs if allowed is None or item["id"] in allowed][:depth]

    before = deepcopy(metadata)
    result = compare_retrieval_arms(
        "甲公司2024年的利润", metadata, search, search,
        lambda query, pool: [item["table_id"] for item in reversed(pool)],
        depth=4, table_limit=2, final_limit=1,
    )
    assert seen == [None, None, frozenset({"2", "3"}), frozenset({"2", "3"})]
    assert result["rankings"]["R0"]["final_table_ids"] == ["source#t1"]
    assert result["rankings"]["R3"]["final_table_ids"] == ["source#t3"]
    assert result["rankings"]["R4"]["final_table_ids"] == ["source#t4"]
    assert set(result["rankings"]["R3"]["candidate_table_ids"]) == set(
        result["rankings"]["R4"]["candidate_table_ids"]
    )
    assert metadata == before
    assert result["final_context_assembly_observed"] is False


def test_bm25_applies_filter_to_scoring_candidates_before_limit() -> None:
    index = BM25Retriever([
        {"id": "wrong", "payload": {"content": "收入收入收入"}},
        {"id": "right", "payload": {"content": "收入"}},
    ])
    provider = bm25_search_provider(index)
    assert provider("收入", frozenset({"right"}), 1)[0]["id"] == "right"
    assert provider("收入", frozenset(), 1) == []
    with pytest.raises(ValueError, match="unknown_points"):
        provider("收入", frozenset({"missing"}), 1)


def test_ambiguous_query_does_not_invent_company_and_unknown_metadata_is_retained() -> None:
    _, metadata = fixture()
    scope = query_scope("医药行业的情况", metadata)
    assert eligible_points(scope, metadata) is None
    assert eligible_points(query_scope("甲公司2024年", metadata), metadata) == frozenset({"2", "3"})
    assert eligible_points(query_scope("甲公司与乙公司2024年", metadata), metadata) == frozenset({"0", "2", "3"})


@pytest.mark.parametrize("order", [
    lambda pool: [pool[0]["table_id"]],
    lambda pool: [item["table_id"] for item in pool] + ["new-gold-table"],
    lambda pool: [pool[0]["table_id"]] * len(pool),
])
def test_reranker_cannot_add_delete_or_duplicate_tables(order: Any) -> None:
    docs, metadata = fixture()

    def search(query: str, allowed: frozenset[str] | None, depth: int) -> list[dict[str, Any]]:
        return docs

    with pytest.raises(ValueError, match="reranker_changed_same_candidate_pool"):
        compare_retrieval_arms("问题", metadata, search, search, lambda query, pool: order(pool))


def test_provider_ignoring_prefilter_is_rejected() -> None:
    docs, metadata = fixture()

    def search(query: str, allowed: frozenset[str] | None, depth: int) -> list[dict[str, Any]]:
        return docs

    with pytest.raises(ValueError, match="provider_did_not_apply_prefilter"):
        compare_retrieval_arms("甲公司2024年利润", metadata, search, search, lambda query, pool: [])


def test_unmapped_hits_never_receive_file_parent_table_credit() -> None:
    docs, metadata = fixture()
    metadata["0"]["table_id"] = None
    docs[0]["payload"]["parent_id"] = "whole-file"

    def search(query: str, allowed: frozenset[str] | None, depth: int) -> list[dict[str, Any]]:
        return docs

    result = compare_retrieval_arms(
        "问题", metadata, search, search, lambda query, pool: [item["table_id"] for item in pool],
    )
    assert result["calls"][0]["unmapped_point_ids"] == ["0"]
    assert "whole-file" not in result["rankings"]["R0"]["candidate_table_ids"]


def test_duplicate_or_foreign_point_return_blocks_comparison() -> None:
    docs, metadata = fixture()

    def duplicate(query: str, allowed: frozenset[str] | None, depth: int) -> list[dict[str, Any]]:
        return [docs[0], docs[0]]

    with pytest.raises(ValueError, match="invalid_or_duplicate_retrieval_hits"):
        compare_retrieval_arms("问题", metadata, duplicate, duplicate, lambda query, pool: [])

    def foreign(query: str, allowed: frozenset[str] | None, depth: int) -> list[dict[str, Any]]:
        return [{**docs[0], "id": "foreign"}]

    with pytest.raises(ValueError, match="not_in_bound_snapshot"):
        compare_retrieval_arms("问题", metadata, foreign, foreign, lambda query, pool: [])


def test_known_point_id_cannot_carry_content_from_a_different_snapshot() -> None:
    docs, metadata = fixture()
    metadata["0"]["payload_content_sha256"] = hashlib.sha256(b"bound-content").hexdigest()

    def changed(query: str, allowed: frozenset[str] | None, depth: int) -> list[dict[str, Any]]:
        return docs

    with pytest.raises(ValueError, match="retrieval_payload_changed_from_snapshot"):
        compare_retrieval_arms("问题", metadata, changed, changed, lambda query, pool: [])


def test_report_title_year_is_not_automatically_a_financial_period() -> None:
    _, metadata = fixture()
    assert query_scope("根据《2025年半年度预告》，甲公司2024A收入是多少", metadata)["years"] == ["2024"]
    assert query_scope("《2024年净利增长》基本信息表中的甲公司市值", metadata)["years"] == []


def test_qdrant_filter_is_passed_to_server_before_topk_with_native_point_ids() -> None:
    payload = {"content": "已绑定原行"}
    metadata = {
        "7": {"id": 7, "payload_content_sha256": hashlib.sha256(payload["content"].encode()).hexdigest()},
        "9": {"id": 9},
    }
    client = Mock()
    client.query_points.return_value = SimpleNamespace(points=[SimpleNamespace(id=7, score=0.8, payload=payload)])
    embed = Mock(return_value=[0.1, 0.2])
    provider = qdrant_search_provider(client, "bound_collection", embed, metadata)
    assert provider("查收入", frozenset({"7"}), 1)[0]["id"] == 7
    arguments = client.query_points.call_args.kwargs
    assert arguments["query_filter"].must[0].has_id == [7]
    assert arguments["limit"] == 1
    assert arguments["collection_name"] == "bound_collection"
    assert arguments["with_payload"] is True
    assert client.method_calls[0][0] == "query_points"
    provider("查收入", None, 1)
    assert client.query_points.call_args.kwargs["query_filter"] is None
    assert embed.call_count == 2


def test_dense_empty_or_unknown_allowlist_never_embeds_or_queries() -> None:
    client, embed = Mock(), Mock()
    provider = qdrant_search_provider(client, "collection", embed, {"1": {"id": 1}})
    assert provider("问题", frozenset(), 1) == []
    with pytest.raises(ValueError, match="unknown_points"):
        provider("问题", frozenset({"missing"}), 1)
    embed.assert_not_called()
    client.query_points.assert_not_called()


def test_dense_exact_candidate_is_explicit_and_default_request_is_unchanged() -> None:
    client = Mock()
    client.query_points.return_value = SimpleNamespace(points=[])
    metadata = {"1": {"id": 1}}
    qdrant_search_provider(client, "collection", lambda query: [0.1], metadata)("问题", None, 1)
    assert "search_params" not in client.query_points.call_args.kwargs
    qdrant_search_provider(
        client, "collection", lambda query: [0.1], metadata, exact=True,
    )("问题", frozenset({"1"}), 1)
    assert client.query_points.call_args.kwargs["search_params"].exact is True
    assert client.query_points.call_args.kwargs["query_filter"].must[0].has_id == [1]
    with pytest.raises(ValueError, match="invalid_dense_snapshot_identity"):
        qdrant_search_provider(client, "collection", lambda query: [0.1], metadata, exact="true")


def test_dense_server_ignoring_allowlist_is_rejected_not_silently_postfiltered() -> None:
    client = Mock()
    client.query_points.return_value = SimpleNamespace(
        points=[SimpleNamespace(id=2, score=0.7, payload={"content": "错来源"})],
    )
    provider = qdrant_search_provider(client, "collection", lambda query: [0.1], {"1": {"id": 1}, "2": {"id": 2}})
    with pytest.raises(ValueError, match="provider_did_not_apply_prefilter"):
        provider("问题", frozenset({"1"}), 1)


def test_invalid_embedding_blocks_dense_request() -> None:
    client = Mock()
    provider = qdrant_search_provider(client, "collection", lambda query: [float("nan")], {"1": {"id": 1}})
    with pytest.raises(ValueError, match="invalid_query_embedding"):
        provider("问题", None, 1)
    client.query_points.assert_not_called()
