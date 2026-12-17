"""同源父表恢复及并排周度字段绑定的纯离线回归。"""

import hashlib
from pathlib import Path

import pytest

from core.percentage_comparison import build_weekly_result
from core.source_tables import (
    parse_source_tables, read_unique_source, recover_legacy_parent, recover_weekly_parent,
)
from pipelines.citation_validator import CitationValidator


QUESTION = "根据《合成周报》合成乙当周涨跌幅及统计区间是多少？"
TABLE = (
    "<table><tr><td></td><td></td><td colspan='2'>板块甲</td><td colspan='2'>板块乙</td></tr>"
    "<tr><td rowspan='2'>涨幅前5</td><td>1</td>"
    "<td>合成甲</td><td>12.34</td><td>合成乙</td><td>7.89</td></tr>"
    "<tr><td>2</td><td>合成丙</td><td>3.21</td><td>合成丁</td><td>1.23</td></tr></table>"
)


def _document(
    caption: str = "图表5：本周各子板块个股涨跌幅（%）",
    header: str = "# 医药生物行业报告（2025.02.24-2025.02.28）",
    table: str = TABLE,
) -> str:
    return header + "\n\n" + caption + "\n\n" + table


def test_parallel_cells_keep_source_offsets_spans_and_requested_values() -> None:
    document = _document()
    restored = recover_weekly_parent(QUESTION, parse_source_tables(document))
    binding = restored["binding"]
    assert binding["source_text_sha256"] == hashlib.sha256(document.encode("utf-8")).hexdigest()
    assert document[binding["source_char_start"]:binding["source_char_end"]] == TABLE
    assert binding["merged_cells"]
    assert binding["selected_cells"] == [{
        "subject": "合成乙", "value": "7.89", "source_row_index": 1,
        "subject_col_index": 4, "value_col_index": 5,
    }]
    result = build_weekly_result(QUESTION, [{
        "paper_path": "合成周报.md", "evidence_id": "E1", "full_text": restored["content"],
    }])
    assert result["calculation_contract"]["facts"][0]["value"] == "7.89"
    assert "2025年2月24日至2025年2月28日" in result["content"]
    assert "12.34" not in result["content"] and "合成丁" in restored["content"]


def test_rowspan_second_row_and_two_subject_difference_are_bound() -> None:
    question = "《合成周报》合成乙与合成丁当周涨跌幅，前者减后者相差多少个百分点？"
    restored = recover_weekly_parent(question, parse_source_tables(_document()))
    result = build_weekly_result(question, [{
        "paper_path": "合成周报.md", "evidence_id": "E1", "full_text": restored["content"],
    }])
    assert result["calculation_contract"]["comparison"]["result"] == "6.66"


@pytest.mark.parametrize("caption,header", [
    ("图表5：20250224-20250228 各子板块个股涨跌幅（%）", ""),
    ("图表5：本周各子板块个股涨跌幅（%）", "# 行业报告（2025-02-24-2025-02-28）"),
])
def test_only_explicit_weekly_title_or_dated_return_caption_supplies_period(caption: str, header: str) -> None:
    assert recover_weekly_parent(QUESTION, parse_source_tables(_document(caption, header))) is not None


@pytest.mark.parametrize("caption,header", [
    ("图表5：本月各子板块个股涨跌幅（%）", ""),
    ("图表5：本月各子板块个股涨跌幅（%）", "# 行业报告（2025.02.24-2025.02.28）"),
    ("图表5：本周各子板块毛利率（%）", "# 行业报告（2025.02.24-2025.02.28）"),
    ("图表5：本周各子板块个股涨跌幅", "# 行业报告（2025.02.24-2025.02.28）"),
    ("图表5：本周各子板块个股涨跌幅（%）", "公司于2025.02.24-2025.02.28签订合同"),
    ("图表5：20250303-20250307 各子板块个股涨跌幅（%）", "# 行业报告（2025.02.24-2025.02.28）"),
])
def test_ambiguous_metric_unit_or_period_never_supplies_a_weekly_fact(caption: str, header: str) -> None:
    assert recover_weekly_parent(QUESTION, parse_source_tables(_document(caption, header))) is None


def test_conflicting_tables_values_and_unsigned_declines_are_not_guessed() -> None:
    duplicate = _document() + "\n" + _document(table=TABLE.replace("7.89", "8.90"))
    assert recover_weekly_parent(QUESTION, parse_source_tables(duplicate)) is None
    unsigned = _document(table=TABLE.replace("涨幅前5", "跌幅前5"))
    assert recover_weekly_parent(QUESTION, parse_source_tables(unsigned)) is None
    signed = _document(table=TABLE.replace("涨幅前5", "跌幅前5").replace("7.89", "-7.89"))
    restored = recover_weekly_parent(QUESTION, parse_source_tables(signed))
    assert restored["binding"]["selected_cells"][0]["value"] == "-7.89"


def test_auto_description_does_not_supply_missing_subject() -> None:
    text = _document(table=TABLE.replace("合成乙", "合成戊"))
    text += "\n\n**表格说明：** 本周合成乙涨跌幅7.89%。"
    assert recover_weekly_parent(QUESTION, parse_source_tables(text)) is None


def test_legacy_anchor_requires_one_original_table_and_honors_budget() -> None:
    table = (
        "<table><tr><th>名称</th><th>本周表现</th></tr>"
        "<tr><td>合成甲</td><td>12%</td></tr>"
        "<tr><td>合成乙</td><td>7%</td></tr></table>"
    )
    payload = {
        "is_table_row": True, "parent_id": "合成周报.md_tables",
        "content": "名称: 合成甲; 本周表现: 12%",
    }
    tables = parse_source_tables(table)
    assert "合成乙" in recover_legacy_parent(payload, tables)["content"]
    assert recover_legacy_parent(payload, parse_source_tables(table + table)) is None
    assert recover_legacy_parent(payload, tables, max_chars=10) is None
    assert recover_weekly_parent(QUESTION, parse_source_tables(_document()), max_chars=10) is None
    assert recover_legacy_parent({**payload, "content": "名称: 不存在; 本周表现: 12%"}, tables) is None


def test_filename_fallback_rejects_duplicate_sources_but_accepts_exact_directory(tmp_path: Path) -> None:
    for subdir in ("甲", "乙"):
        path = tmp_path / subdir / "合成周报.md"
        path.parent.mkdir()
        path.write_text(subdir + _document(), encoding="utf-8")
    validator = CitationValidator(corpus_root=str(tmp_path))
    assert read_unique_source("旧目录/合成周报.md", validator) == ""
    assert read_unique_source(f"旧目录/{tmp_path.name}/乙/合成周报.md", validator).startswith("乙")
    assert read_unique_source(str(tmp_path / "甲" / "合成周报.md"), validator).startswith("甲")
    assert read_unique_source("甲.md;乙.md", validator) == ""


def test_generated_table_only_is_not_an_original_parent() -> None:
    assert parse_source_tables("**表格说明：** 模型生成\n" + TABLE) == []
