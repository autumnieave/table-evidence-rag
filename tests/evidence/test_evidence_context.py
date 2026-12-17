# -*- coding: utf-8 -*-
"""证据上下文元数据前缀单测：零外部依赖。"""
from __future__ import annotations

from core.evidence_context import (
    build_contexts_from_hits, build_evidence_context, prepare_evidence_hits, strip_generated_descriptions,
)


def test_prefixes_metadata() -> None:
    """公司/代码/报告期/表名都前置，正文保持不变。"""
    text = build_evidence_context(
        "| 营业收入 | 10058 | 10788 |",
        {
            "stockName": "片仔癀",
            "stockCode": 600436,
            "report_period": "2024A",
            "table_id": "首次覆盖报告.md#t9",
        },
    )
    assert text.startswith("【公司：片仔癀｜代码：600436｜报告期：2024A｜表：首次覆盖报告.md#t9】\n")
    assert text.endswith("| 营业收入 | 10058 | 10788 |")


def test_snake_case_fields() -> None:
    """兼容 stock_name / stock_code 的 payload 口径。"""
    text = build_evidence_context(
        "正文",
        {"stock_name": "太极集团", "stock_code": "600129"},
    )
    assert text.startswith("【公司：太极集团｜代码：600129】\n正文")


def test_no_metadata_keeps_content() -> None:
    """没有元数据时不添加空前缀。"""
    assert build_evidence_context("正文", {}) == "正文"


def test_build_contexts_from_hits() -> None:
    """批量转换 hits，逐条带上前缀。"""
    contexts = build_contexts_from_hits(
        [
            {"payload": {"content": "A", "stockName": "片仔癀"}},
            {"payload": {"content": "B"}},
        ]
    )
    assert contexts[0].startswith("【公司：片仔癀】\nA")
    assert contexts[1] == "B"


def test_source_title_survives_windows_paths_and_aggregation() -> None:
    """报告标题可对应引用来源，路径分隔符兼容Windows。"""
    text = build_evidence_context("ROIC: 15%", {"paper_path": r"D:\研报\报告甲.md; D:\研报\报告乙.md"})
    assert "报告：报告甲.md；报告乙.md" in text
    assert text.endswith("ROIC: 15%")


def test_generated_chart_and_table_descriptions_are_removed_without_removing_original_facts() -> None:
    content = (
        "原文：报告列出项目阶段。\n\n"
        "**图表说明：** 自动估计投入999.9亿元。\n这是自动说明续行。\n\n"
        "原文：2024A营业收入10亿元。\n\n"
        "**表格说明：** 自动断言已获批。\n\n"
        "# 后续原文\n药品尚在申请阶段。"
    )
    cleaned = strip_generated_descriptions(content)
    assert "999.9" not in cleaned and "已获批" not in cleaned
    assert "10亿元" in cleaned and "申请阶段" in cleaned and "报告列出项目阶段" in cleaned


def test_generated_description_does_not_consume_next_heading_without_blank_line() -> None:
    cleaned = strip_generated_descriptions("**图表说明：** 自动估计。\n# 原文标题\n原文保留。")
    assert cleaned == "# 原文标题\n原文保留。"
    assert strip_generated_descriptions("报告原文的图表说明及注：口径为单季。") == "报告原文的图表说明及注：口径为单季。"


def test_evidence_preparation_drops_description_only_hits_and_does_not_mutate_index_payloads() -> None:
    description = {"id": 1, "payload": {"content": "**图表说明：** 自动数据999。"}}
    mixed = {"id": 2, "payload": {
        "content": "原文10亿元。\n\n**表格说明：** 自动数据999。",
        "summary": "预生成摘要也包含999。",
    }}
    row = {"id": 3, "payload": {"content": "指标: 收入; 2024A: 10", "is_table_row": True}}
    prepared = prepare_evidence_hits([description, mixed, row])
    assert [hit["id"] for hit in prepared] == [2, 3]
    assert prepared[0]["payload"]["summary"] == ""
    assert prepared[0]["payload"]["generated_description_removed"] is True
    assert prepared[0]["payload"]["content"] == "原文10亿元。"
    assert "999" in mixed["payload"]["content"]
    assert prepared[1] is row
