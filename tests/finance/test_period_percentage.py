"""双期间表格比较的来源、方向、歧义与引用复算回归。"""

from copy import deepcopy
from decimal import Decimal

import pytest

from core.period_percentage import (
    build_period_result, is_period_question, period_percentage_proof,
    period_percentage_result,
)
from core.percentage_comparison import verify_percentage_claim
from core.source_tables import parse_source_tables, recover_period_parent
from tools.claim_evidence_locator import locate_claims_per_reference


QUESTION = "按《合成报告》，板块甲持仓占比从2024Q1到2023Q1如何变化？列两期数值并计算百分点变化。"
TABLE = (
    "<table><tr><td>比例</td><td>板块甲</td><td>板块乙</td></tr>"
    "<tr><td>2023Q1</td><td>30.12%</td><td>69.88%</td></tr>"
    "<tr><td>2024Q1</td><td>25.25%</td><td>74.75%</td></tr></table>"
)


def references() -> list[dict]:
    """虚构同源原表，报告名与真实评测无关。"""
    return [{"paper_path": "目录/合成报告.md", "evidence_id": "E1", "full_text": "# 表1内部轮动情况\n" + TABLE}]


def test_explicit_direction_and_independent_claim_recomputation() -> None:
    refs = references()
    result = period_percentage_result(QUESTION, refs)
    assert result["calculation_contract"]["result"] == "4.87"
    assert "2024Q1 为 25.25%" in result["content"]
    formula = result["calculation_contract"]["formula"]
    assert verify_percentage_claim(formula, QUESTION, refs)["result"] == "4.87"
    assert verify_percentage_claim(formula.replace("4.87", "99.99"), QUESTION, refs) is None
    blocks = locate_claims_per_reference(formula, refs, question=QUESTION)
    assert "verified_arithmetic" in str(blocks)


@pytest.mark.parametrize("mutate", [
    lambda refs: refs[0].update(paper_path="其他报告.md"),
    lambda refs: refs[0].update(evidence_id="fake"),
    lambda refs: refs[0].update(full_text=TABLE),
    lambda refs: refs[0].update(full_text=refs[0]["full_text"].replace("30.12%", "30.12亿元")),
    lambda refs: refs[0].update(full_text=refs[0]["full_text"] + refs[0]["full_text"].replace("25.25%", "11.11%")),
    lambda refs: refs[0].update(full_text=refs[0]["full_text"].replace("</table>", "<tr><td>2024Q1</td><td>25.25%</td><td>74.75%</td></tr></table>")),
])
def test_unknown_scope_units_repeated_rows_and_conflicting_tables_block(mutate: object) -> None:
    refs = deepcopy(references())
    mutate(refs)
    assert period_percentage_proof(QUESTION, refs) is None


def test_no_implicit_direction_or_generated_description_as_operands() -> None:
    assert period_percentage_proof(QUESTION.replace("从2024Q1到2023Q1", "跨期"), references()) is None
    refs = references()
    refs[0]["full_text"] = "**图表说明：** " + refs[0]["full_text"]
    assert period_percentage_proof(QUESTION, refs) is None


def test_period_question_separates_monthly_metric_from_weekly_handler() -> None:
    question = (
        "按《合成报告》，合成甲本期涨跌幅与月涨跌幅分别是多少，"
        "月涨跌减本期涨跌相差多少个百分点？"
    )
    table = (
        "<table><tr><td></td><td>合成甲</td><td>合成乙</td></tr>"
        "<tr><td>本期涨跌</td><td>1.78%</td><td>0.2%</td></tr>"
        "<tr><td>月涨跌</td><td>4.12%</td><td>2.0%</td></tr></table>"
    )
    refs = references()
    refs[0]["full_text"] = "# 图表1本期表现\n" + table
    result = build_period_result(question, refs)
    assert is_period_question(question)
    assert result is not None
    assert result["calculation_contract"]["values"] == ["4.12", "1.78"]
    assert result["calculation_contract"]["result"] == "2.34"


@pytest.mark.parametrize(
    ("question", "report_period", "headers", "row", "expected"),
    [
        (
            "按《合成报告》，合成甲在2025年6月至报告统计日与"
            "2025-06-16至2025-06-20的涨跌幅各是多少，前项减后项为多少个百分点？",
            "25/6/16-25/6/20",
            ["排序", "名称", "本周表现", "本月至今表现", "年初至今表现"],
            ["1", "合成甲", "21.21%", "112.08%", "142.34%"],
            ["112.08", "21.21"],
        ),
        (
            "按《合成报告》，合成甲在2025年初至报告统计日与"
            "2025-07-14至2025-07-18的涨跌幅各是多少，前项减后项为多少个百分点？",
            "25/7/14-25/7/18",
            ["排序", "名称", "本周表现", "本月至今表现", "年初至今表现"],
            ["1", "合成甲", "42.35%", "60.66%", "186.22%"],
            ["186.22", "42.35"],
        ),
    ],
)
def test_period_and_weekly_columns_are_bound_by_semantic_headers(
    question: str, report_period: str, headers: list[str],
    row: list[str], expected: list[str],
) -> None:
    header_html = "".join(f"<td>{cell}</td>" for cell in headers)
    row_html = "".join(f"<td>{cell}</td>" for cell in row)
    refs = references()
    refs[0]["full_text"] = (
        f"# 合成行业周报（{report_period}）\n# 图表1本期表现\n"
        f"<table><tr>{header_html}</tr><tr>{row_html}</tr></table>"
    )
    result = build_period_result(question, refs)
    assert result is not None
    assert result["calculation_contract"]["values"] == expected


@pytest.mark.parametrize(
    ("question", "report_period", "target", "headers", "row", "expected", "periods"),
    [
        (
            "按《合成报告》，合成甲在2025年6月至报告统计日与"
            "2025-06-16至2025-06-20的涨跌幅各是多少，前项减后项为多少个百分点？",
            "25/6/16-25/6/20", "合成甲",
            ["排名", "证券代码", "名称", "本周表现", "本月至今表现", "年初至今表现"],
            ["1", "000001.SZ", "合成甲", "21.21%", "112.08%", "142.34%"],
            ["112.08", "21.21"],
            ["月至报告统计日", "2025-06-16至2025-06-20"],
        ),
        (
            "按《合成报告》，合成乙在2025年初至报告统计日与"
            "2025-07-14至2025-07-18的涨跌幅各是多少，前项减后项为多少个百分点？",
            "25/7/14-25/7/18", "合成乙",
            ["排名", "证券代码", "名称", "本周表现", "本月至今表现", "年初至今表现"],
            ["1", "000002.SZ", "合成乙", "42.35%", "60.66%", "186.22%"],
            ["186.22", "42.35"],
            ["年初至报告统计日", "2025-07-14至2025-07-18"],
        ),
    ],
)
def test_ranked_period_tables_bind_entity_column_and_source_week(
    question: str,
    report_period: str,
    target: str,
    headers: list[str],
    row: list[str],
    expected: list[str],
    periods: list[str],
) -> None:
    header_html = "".join(f"<td>{cell}</td>" for cell in headers)
    target_html = "".join(f"<td>{cell}</td>" for cell in row)
    decoy = ["1", "000099.SZ", "其他公司", "99.99%", "99.99%", "99.99%"]
    decoy_html = "".join(f"<td>{cell}</td>" for cell in decoy)
    table = (
        f"<table><tr>{header_html}</tr><tr>{target_html}</tr>"
        f"<tr>{decoy_html}</tr></table>"
    )
    refs = references()
    refs[0]["full_text"] = (
        f"# 合成行业周报（{report_period}）\n"
        f"<table><tr>{header_html}</tr><tr>{decoy_html}</tr></table>\n{table}"
    )

    result = build_period_result(question, refs)

    assert result is not None
    assert result["calculation_contract"]["subject"] == target
    assert result["calculation_contract"]["values"] == expected
    assert result["calculation_contract"]["result"] == str(Decimal(expected[0]) - Decimal(expected[1]))
    assert result["calculation_contract"]["periods"] == periods


def test_ranked_period_table_rejects_week_range_conflicting_with_source() -> None:
    question = (
        "按《合成报告》，合成甲在2025年6月至报告统计日与"
        "2025-06-16至2025-06-20的涨跌幅各是多少，前项减后项为多少个百分点？"
    )
    headers = ["排名", "证券代码", "名称", "本周表现", "本月至今表现", "年初至今表现"]
    row = ["1", "000001.SZ", "合成甲", "21.21%", "112.08%", "142.34%"]
    table_html = "".join(
        f"<tr>{''.join(f'<td>{cell}</td>' for cell in cells)}</tr>"
        for cells in (headers, row)
    )
    refs = references()
    refs[0]["full_text"] = (
        "# 合成行业周报（25/6/23-25/6/27）\n"
        f"<table>{table_html}</table>"
    )

    assert build_period_result(question, refs) is None


def test_recovered_period_parent_retains_report_week_for_recomputation() -> None:
    question = (
        "按《合成报告》，合成甲在2025年6月至报告统计日与"
        "2025-06-16至2025-06-20的涨跌幅各是多少，前项减后项为多少个百分点？"
    )
    headers = ["排名", "名称", "本周表现", "本月至今表现", "年初至今表现"]
    row = ["1", "合成甲", "21.21%", "112.08%", "142.34%"]
    header_html = "".join(f"<td>{cell}</td>" for cell in headers)
    row_html = "".join(f"<td>{cell}</td>" for cell in row)
    document = (
        "# 合成行业周报（25/6/16-25/6/20）\n"
        "# 图表1：本周表现\n"
        f"<table><tr>{header_html}</tr><tr>{row_html}</tr></table>"
    )
    table = recover_period_parent(question, parse_source_tables(document))
    assert table is not None
    refs = references()
    refs[0]["full_text"] = table["content"]

    result = build_period_result(question, refs)

    assert result is not None
    assert result["calculation_contract"]["values"] == ["112.08", "21.21"]
    assert result["calculation_contract"]["result"] == "90.87"
