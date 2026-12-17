# -*- coding: utf-8 -*-
"""core.rerankers 的每文件多样性选择单测（零外部依赖）。"""
from core.rerankers import apply_file_diversity, file_keys_from_candidates, select_query_evidence
from core.table_evidence import restore_table_evidence
import pytest


def _rr(indices):
    return [{"index": i, "relevance_score": 1.0, "document": f"d{i}"} for i in indices]


def test_file_keys_from_candidates_basename():
    cands = [
        {"payload": {"file_path": "D:/x/个股研报/华润三九.md"}},
        {"payload": {"file_path": ""}},
        {"payload": {}},
    ]
    assert file_keys_from_candidates(cands) == ["华润三九.md", "", ""]


def test_diversity_cap_one_dedupes_per_file():
    rr = _rr([0, 1, 2, 3])
    keys = ["A.md", "A.md", "B.md", "C.md"]
    sel = apply_file_diversity(rr, keys, top_n=3, max_per_file=1)
    assert [s["index"] for s in sel] == [0, 2, 3]


def test_diversity_cap_two_keeps_two_then_other_file():
    rr = _rr([0, 1, 2, 3])
    keys = ["A.md", "A.md", "A.md", "B.md"]
    sel = apply_file_diversity(rr, keys, top_n=3, max_per_file=2)
    assert [s["index"] for s in sel] == [0, 1, 3]


def test_diversity_off_returns_top_n():
    rr = _rr([0, 1, 2, 3])
    keys = ["A.md"] * 4
    sel = apply_file_diversity(rr, keys, top_n=2, max_per_file=0)
    assert [s["index"] for s in sel] == [0, 1]


def test_diversity_short_candidates_no_crash():
    rr = _rr([0, 1])
    sel = apply_file_diversity(rr, ["A.md", "A.md"], top_n=5, max_per_file=1)
    assert [s["index"] for s in sel] == [0]


def test_named_report_can_use_full_budget_and_never_borrow_other_sources() -> None:
    candidates = [{"payload": {"source": "目录/甲报告.md"}} for _ in range(12)]
    candidates.insert(0, {"payload": {"source": "乙报告.md"}})
    selected = select_query_evidence("根据《甲报告》回答", _rr(range(13)), candidates, 10, 2)
    assert [item["index"] for item in selected] == list(range(1, 11))
    assert select_query_evidence("根据《不存在的报告》回答", _rr(range(13)), candidates, 10, 2) == []


def test_named_multiple_report_budget_is_shared_and_unscoped_cap_is_preserved() -> None:
    candidates = [{"payload": {"source": name, "file_path": name}} for name in ["甲.md"] * 7 + ["乙.md"] * 7]
    ranked = _rr(range(14))
    assert [item["index"] for item in select_query_evidence("《甲》和《乙》", ranked, candidates, 6, 2)] == [0, 1, 2, 7, 8, 9]
    assert [item["index"] for item in select_query_evidence("普通问题", ranked, candidates, 6, 2)] == [0, 1, 7, 8]
    assert select_query_evidence("《甲》", ranked, candidates, 0, 2) == []


def test_named_report_cannot_smuggle_extra_source_inside_composite_candidate() -> None:
    candidates = [
        {"payload": {"source": "甲.md;乙.md"}},
        {"payload": {"file_path": "目录\\甲.md"}},
    ]
    assert [item["index"] for item in select_query_evidence("《甲》", _rr([0, 1]), candidates, 10, 2)] == [1]


def test_weekly_target_and_date_can_reserve_slots_without_forging_rerank_score() -> None:
    candidates = [{"payload": {"source": "合成周报.md", "content": text}} for text in [
        "无关表行", "本周区间3月3日至3月7日。", "名称: 合成甲; 本周表现: 12%",
    ]]
    candidates.append({"payload": {"source": "其他周报.md", "content": "名称: 合成甲; 本周表现: 99%"}})
    selected = select_query_evidence(
        "《合成周报》合成甲当周涨跌幅及统计区间？", _rr([0, 3]), candidates, 2, 2,
    )
    assert [item["index"] for item in selected] == [2, 1]
    assert all(item["relevance_score"] is None for item in selected)


def test_refinement_deduplicates_same_source_content_and_keeps_independent_sources() -> None:
    candidates = [{"payload": {"source": source, "content": content}} for source, content in [
        ("甲.md", "原文12亿元"), ("甲.md", "原文12亿元"),
        ("乙.md", "原文12亿元"), ("甲.md", "# 免责声明\n本报告仅供参考。"),
    ]]
    selected = select_query_evidence("问题", _rr(range(4)), candidates, 10, 0, refine=True)
    assert [item["index"] for item in selected] == [0, 2]
    legacy = select_query_evidence("问题", _rr(range(4)), candidates, 10, 0, refine=False)
    assert len(legacy) == 4


def test_declared_questions_risk_sections_and_mixed_body_are_not_removed() -> None:
    candidates = [{"payload": {"source": "甲.md", "content": content}} for content in [
        "# 分析师声明\n作者声明。",
        "# 风险提示\n可能政策降价。",
        "# 分析师声明\n作者声明。\n# 行业观点\n利润改善。",
    ]]
    assert [item["index"] for item in select_query_evidence(
        "行业风险有哪些", _rr(range(3)), candidates, 10, 0, refine=True,
    )] == [1, 2]
    assert len(select_query_evidence(
        "分析师声明是什么", _rr(range(3)), candidates, 10, 0, refine=True,
    )) == 3


def test_broker_disclaimer_with_its_profile_is_removed_but_business_facts_are_preserved() -> None:
    disclaimer = (
        "中邮证券及其所属关联机构可能会持有证券。\n"
        "# 公司简介\n中邮证券经营证券业务。\n# 中邮证券研究所\n地址：北京。"
    )
    candidates = [{"payload": {"source": "甲.md", "content": text}} for text in [
        disclaimer, disclaimer + "\n# 公司业务\n营业收入12亿元。",
    ]]
    assert [item["index"] for item in select_query_evidence(
        "交易预付款是多少", _rr([0, 1]), candidates, 10, 0, refine=True,
    )] == [1]
    assert len(select_query_evidence(
        "证券公司的公司简介是什么", _rr([0, 1]), candidates, 10, 0, refine=True,
    )) == 2


def test_full_parent_deduplication_keeps_distinct_compact_rows() -> None:
    candidates = [{"payload": {
        "source": "甲.md", "content": content,
        "source_table_binding": {"source_text_sha256": "same-document", "table_index": 0},
        "table_evidence": {"projection": projection},
    }} for content, projection in [
        ("原行甲\n整表甲乙", "whole_parent_preserved"),
        ("原行乙\n整表甲乙", "whole_parent_preserved"),
        ("表头\n原行甲", "original_row_with_headers"),
        ("表头\n原行乙", "original_row_with_headers"),
    ]]
    selected = select_query_evidence("问题", _rr(range(4)), candidates, 10, 0, refine=True)
    assert [item["index"] for item in selected] == [0, 2, 3]


def test_score_threshold_is_explicit_and_never_forces_top_k_padding() -> None:
    candidates = [{"payload": {"source": "甲.md", "content": f"原文{index}"}} for index in range(3)]
    ranked = [{"index": index, "relevance_score": score} for index, score in enumerate([0.8, 0.4, None])]
    assert len(select_query_evidence("问题", ranked, candidates, 10, 0, refine=True)) == 3
    assert [item["index"] for item in select_query_evidence(
        "问题", ranked, candidates, 10, 0, refine=True, min_score=0.6,
    )] == [0]
    with pytest.raises(ValueError, match="finite"):
        select_query_evidence("问题", ranked, candidates, 10, 0, refine=True, min_score=float("nan"))


def test_bound_valuation_requirement_survives_omission_from_rerank_without_forging_score() -> None:
    document = (
        "<table><tr><td>板块</td><td>2025PE</td><td>2026PE</td></tr>"
        "<tr><td>合成甲</td><td>20.04</td><td>17.41</td></tr></table>"
    )
    candidates = [{"payload": {
        "source": "合成估值.md", "content": f"无关板块{index}",
    }} for index in range(10)]
    candidates.append({"payload": {
        "source": "合成估值.md", "content": "板块: 合成甲; 2025PE: 20.04; 2026PE: 17.41",
        "is_table_row": True, "parent_id": "合成估值.md_tables",
    }})
    candidates = restore_table_evidence(candidates, lambda source: document)
    selected = select_query_evidence(
        "《合成估值》合成甲2025PE与2026PE", _rr(range(10)),
        candidates, 2, 2, refine=True,
    )
    assert selected[0]["index"] == 10 and selected[0]["relevance_score"] is None
    assert selected[0]["evidence_selection"] == "bound_table_requirement"
    assert len(selected) == 2
    assert all(item["index"] != 10 for item in select_query_evidence(
        "《另一报告》合成甲2025PE", _rr(range(10)), candidates, 2, 2, refine=True,
    ))
