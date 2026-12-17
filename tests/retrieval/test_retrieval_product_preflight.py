"""完整产品接线预检的离线边界，不以替身排名或答案充当真实效果。"""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from qdrant_client import models

from config.rag_config import RAGConfig
from eval.retrieval.retrieval_product_preflight import (
    ARMS, _IndexedPoints, _offline_scroll, audit_query_wiring, comparison_protocol, final_retrieval_protocol,
    product_arm_config,
)
from eval.retrieval.retrieval_routes import deny_network


def _config(root: Path) -> RAGConfig:
    config = RAGConfig()
    config.CITATION_CORPUS_ROOT = str(root)
    config.ADAPTIVE_EVIDENCE_ENABLED = False
    config.ENTITY_GATE_ENABLED = True
    config.TABLE_EVIDENCE_REPAIR_ENABLED = True
    config.CITATION_CHECK_ON_QUERY = True
    config.CITATION_FILTER_MISSING = True
    config.CITATION_FILTER_ZERO_HIT = True
    config.GENERATOR_CONTEXT_TOP_N = 10
    config.RERANK_MODEL = "qwen3-rerank"
    return config


def _hits(root: Path) -> list[dict]:
    document = (
        "图表1：合成公司财务预测\n<table><tr><td>指标</td><td>2024A</td>"
        "<td>2025E</td></tr><tr><td>市盈率(倍)</td><td>12.34</td><td>11.11</td>"
        "</tr><tr><td>市净率(倍)</td><td>2.34</td><td>2.11</td></tr></table>"
    )
    (root / "合成公司.md").write_text(document, encoding="utf-8")
    return [{
        "id": "1", "score": 0.99, "payload": {
            "source": "合成公司.md", "stock_name": "合成公司", "is_table_row": True,
            "parent_id": "合成公司.md_tables", "row_index": 1,
            "content": "指标: 市盈率(倍); 2024A: 12.34; 2025E: 11.11",
        },
    }]


def test_protocol_has_adjacent_single_factor_pairs_and_balanced_schedule() -> None:
    tasks = [{"task_id": f"BLIND|{index:02}", "query": "公开问题"} for index in range(20)]
    protocol = comparison_protocol(tasks)
    assert len(protocol["schedule"]) == 80
    for first, second, expected in (
        ("P0", "P1", {"TABLE_REQUIRED_FACTS_ENABLED", "TABLE_QUERY_ROWS_ENABLED"}),
        ("P1", "P2", {"VECTOR_SEARCH_EXACT"}),
        ("P2", "P3", {"TABLE_RERANK_REPRESENTATION"}),
    ):
        assert {name for name in ARMS[first] if ARMS[first][name] != ARMS[second][name]} == expected
    for arm in ARMS:
        assert sum(item["arm"] == arm for item in protocol["schedule"][::4]) == 5
    assert protocol["budget_draft"]["approved"] is False
    assert protocol["budget_draft"]["requires_reestimate_after_image_title_branch_discovery"]
    assert protocol["measurement"]["agent_completion"] is None


def test_final_protocol_separates_matcher_from_delivery_and_never_enables_exact() -> None:
    tasks = [{"task_id": f"DEV{index:02}", "query": "公开问题"} for index in range(20)]
    protocol = final_retrieval_protocol(tasks)
    assert len(protocol["schedule"]) == 60
    assert protocol["arms"]["J0"] == protocol["arms"]["J1"]
    assert protocol["matcher_by_arm"]["J0"] != protocol["matcher_by_arm"]["J1"]
    assert protocol["matcher_by_arm"]["J1"] == protocol["matcher_by_arm"]["J2"]
    assert {key for key in protocol["arms"]["J1"]
            if protocol["arms"]["J1"][key] != protocol["arms"]["J2"][key]} == {
        "TABLE_REQUIRED_FACTS_ENABLED", "TABLE_QUERY_ROWS_ENABLED",
    }
    assert all(not values["VECTOR_SEARCH_EXACT"] for values in protocol["arms"].values())
    assert [sum(item["arm"] == arm for item in protocol["schedule"][::3])
            for arm in protocol["arms"]] == [7, 7, 6]
    assert protocol["holdout_allowed"] is False


@pytest.mark.parametrize("offset", [None, 1, 3])
def test_indexed_snapshot_scroll_preserves_filters_order_and_pagination(offset: int | None) -> None:
    points = [
        {"id": index, "payload": {"parent_id": "p" if index % 2 else "other", "stockName": "甲"}}
        for index in range(8)
    ]
    options = {
        "scroll_filter": models.Filter(must=[
            models.FieldCondition(key="parent_id", match=models.MatchValue(value="p")),
            models.FieldCondition(key="stockName", match=models.MatchValue(value="甲")),
        ]),
        "offset": offset, "limit": 2,
    }
    plain, next_plain = _offline_scroll(points, **options)
    indexed, next_indexed = _offline_scroll(_IndexedPoints(points), **options)
    assert [(point.id, point.payload) for point in plain] == [
        (point.id, point.payload) for point in indexed
    ]
    assert next_plain == next_indexed


@pytest.mark.parametrize("change", ["gold", "count", "duplicate", "blank"])
def test_protocol_rejects_private_fields_and_invalid_public_schedule(change: str) -> None:
    tasks = [{"task_id": f"BLIND|{index:02}", "query": "问题"} for index in range(20)]
    if change == "gold":
        tasks[0]["answer"] = "不得进入推理"
    elif change == "count":
        tasks.pop()
    elif change == "duplicate":
        tasks[0]["task_id"] = tasks[1]["task_id"]
    else:
        tasks[0]["query"] = " "
    with pytest.raises(ValueError, match="twenty_public_queries"):
        comparison_protocol(tasks)


def test_arm_copy_preserves_unrelated_configuration_and_disables_caches() -> None:
    base = SimpleNamespace(QUERY_CACHE_ENABLED=True, SEMANTIC_CACHE_ENABLED=True,
                           ADAPTIVE_EVIDENCE_ENABLED=False, RETRIEVAL_K=50)
    before = deepcopy(base.__dict__)
    candidate = product_arm_config(base, "P3")
    assert base.__dict__ == before
    assert candidate.RETRIEVAL_K == 50
    assert candidate.QUERY_CACHE_ENABLED is candidate.SEMANTIC_CACHE_ENABLED is False
    assert candidate.VECTOR_SEARCH_EXACT
    with pytest.raises(ValueError, match="unknown"):
        product_arm_config(base, "OLD_R4")
    base.ADAPTIVE_EVIDENCE_ENABLED = True
    with pytest.raises(ValueError, match="nonadaptive"):
        product_arm_config(base, "P0")


@pytest.mark.parametrize("arm", list(ARMS))
def test_full_query_uses_real_restoration_aggregation_and_citations_without_network(
    tmp_path: Path, arm: str,
) -> None:
    hits = _hits(tmp_path)
    with deny_network() as attempts:
        result = audit_query_wiring("合成公司2024年市净率是多少？", hits, hits, _config(tmp_path), arm)
    assert attempts == []
    assert result["status"] == "completed", result["error"]
    assert result["parent_aggregation_executed"]
    assert result["input_unchanged"] and result["reference_count"] == 1
    assert "_restore_candidate_table_evidence" in result["stage_order"]
    assert "_filter_citations" in result["stage_order"]
    assert result["product_hit10"] is result["answer_accuracy"] is None
    assert result["exact_search_exercised"] is False
    if result["generator_called"]:
        assert len(result["actual_generator_contexts"]) == result["reference_count"]
        if arm in {"P1", "P2", "P3"}:
            assert "2.34" in result["actual_generator_contexts"][0]


def test_rejected_source_does_not_fabricate_generator_material(tmp_path: Path) -> None:
    hits = [{"id": "missing", "score": 0.9, "payload": {
        "source": "不存在.md", "content": "原数值3.14", "stock_name": "合成公司",
    }}]
    result = audit_query_wiring("合成公司收入是多少？", hits, hits, _config(tmp_path), "P1")
    assert result["status"] == "completed"
    assert result["reference_count"] == 0
    assert result["generator_called"] is False
    assert result["actual_generator_contexts"] is None


def test_image_reference_uses_real_title_cache_and_records_additional_model_path(tmp_path: Path) -> None:
    text = "正文存在图片，营业收入12.34。\n![](images/chart.jpg)"
    (tmp_path / "含图正文.md").write_text(text, encoding="utf-8")
    hits = [{"id": "image", "score": 0.9, "payload": {
        "source": "含图正文.md", "content": text, "chunk_type": "prose",
    }}]
    with deny_network() as attempts:
        result = audit_query_wiring("营业收入是多少？", hits, hits, _config(tmp_path), "P0")
    assert attempts == []
    assert result["status"] == "completed", result["error"]
    assert result["mock_image_title_model_calls"] == 1
    assert result["mock_filter_model_calls"] == 1
    assert result["reference_count"] == 1
    assert "image_title_model" in result["external_components_mocked"]


def test_full_query_covers_local_parent_scroll_instead_of_disabling_aggregation(tmp_path: Path) -> None:
    (tmp_path / "普通表.md").write_text("收入: 12.34\n收入: 23.45", encoding="utf-8")
    points = [
        {"id": str(index), "score": 0.9, "payload": {
            "source": "普通表.md", "parent_id": "parent1", "table_id": "table1",
            "is_table_row": True, "row_index": index, "content": content,
        }} for index, content in enumerate(("收入: 12.34", "收入: 23.45"))
    ]
    result = audit_query_wiring("表格显示什么？", points[:1], points, _config(tmp_path), "P0")
    assert result["status"] == "completed", result["error"]
    assert result["scroll_calls"] == [{"returned": 2, "has_next_page": False}]
    assert "23.45" in result["actual_generator_contexts"][0]


def test_local_scroll_respects_all_constraints_pagination_and_input_immutability() -> None:
    points = [
        {"id": str(index), "payload": {
            "parent_id": "same_parent", "source": "甲.md" if index < 3 else "乙.md",
            "table_id": "t1", "content": str(index),
        }} for index in range(4)
    ]
    conditions = models.Filter(must=[
        models.FieldCondition(key="parent_id", match=models.MatchValue(value="same_parent")),
        models.FieldCondition(key="source", match=models.MatchValue(value="甲.md")),
        models.FieldCondition(key="table_id", match=models.MatchValue(value="t1")),
    ])
    first, cursor = _offline_scroll(points, scroll_filter=conditions, limit=2)
    second, final = _offline_scroll(points, scroll_filter=conditions, limit=2, offset=cursor)
    assert [point.id for point in first + second] == ["0", "1", "2"]
    assert final is None
    first[0].payload["content"] = "替身改动"
    assert points[0]["payload"]["content"] == "0"


def test_preflight_captures_candidate_budget_failure_before_reranker(tmp_path: Path) -> None:
    hits = _hits(tmp_path)
    config = _config(tmp_path)
    config.TABLE_RERANK_REQUEST_BYTES = 1
    result = audit_query_wiring("合成公司2024年市净率", hits, hits, config, "P3")
    assert result["status"] == "blocked"
    assert "exceed_budget" in result["error"]["reason"]
    assert result["rerank_documents"] == []
    assert result["actual_generator_contexts"] is None
