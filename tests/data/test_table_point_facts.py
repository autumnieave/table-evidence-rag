"""表格点查逐来源事实绑定，全部使用合成证据。"""

from typing import Any

import pytest

from core.table_point_facts import build_table_point_result, recover_revenue_growth_pair


def _evidence(content: str, number: int, **overrides: Any) -> dict[str, Any]:
    payload = {
        "is_table_row": True, "stockName": "合成甲", "stockCode": "001234",
        "content": content, **overrides,
    }
    return {
        "payload": payload,
        "reference": {
            "paper_path": f"报告{number}.md", "evidence_id": f"Rsynthetic-E{number}", "text": content,
        },
    }


def test_different_values_are_bound_to_their_own_sources_without_explaining_disagreement() -> None:
    evidence = [
        _evidence("项目: ROE(归属母公司)(摊薄); 2023: 20.35%; 2024: 23.52%; 2025E: 25.26%", 1),
        _evidence("指标: ROE(%); 2023A: 20.3; 2024A: 23.5; 2025E: 21.3", 2),
        _evidence(": ROE; 2024A: 24%; 2025E: 25%", 3),
        _evidence(": 合成甲; PE(2024E): 14; ROE: 20.19%", 4),
    ]
    result = build_table_point_result("研报中合成甲2024年的ROE是多少？", evidence)
    facts = result["calculation_contract"]["facts"]
    assert [(fact["period"], fact["value"], fact["evidence_id"]) for fact in facts] == [
        ("2024", "23.52%", "Rsynthetic-E1"),
        ("2024A", "23.5%", "Rsynthetic-E2"),
        ("2024A", "24%", "Rsynthetic-E3"),
    ]
    for line in result["content"].splitlines():
        if line.startswith("-") and "23.5%" in line:
            assert "Rsynthetic-E2" in line and "Rsynthetic-E3" not in line
    assert len(result["references"]) == 3
    assert "2024E" not in result["content"] and "20.19%" not in result["content"]
    assert "不足以解释差异" in result["content"]


@pytest.mark.parametrize("question", [
    "合成甲2024年ROE与净利率是多少？", "合成甲2023和2024年ROE是多少？",
    "合成甲2024年ROE同比增长多少？", "合成甲2024年ROE为什么变化？",
    "行业2024年ROE是多少？", "合成甲2024年ROE与EPS有什么关系？",
    "合成甲2024年ROE比行业均值高多少？", "合成甲2024年ROE如何计算，公式是多少？",
    "合成甲2024年第一季度ROE是多少？", "合成甲2024年Q3 ROE是多少？",
])
def test_complex_or_unscoped_questions_keep_original_generation(question: str) -> None:
    assert build_table_point_result(question, [_evidence("ROE; 2024A: 24%", 1)]) is None


@pytest.mark.parametrize("overrides", [
    {"stockName": "合成乙", "stockCode": "004321"},
    {"is_table_row": False}, {"content": "ROE同比; 2024A: 24%"},
    {"content": "毛利率; 2024A: 24%"}, {"content": "ROE; 2023A: 24%"},
    {"content": "ROE; 2024A: 24%（估算）"},
])
def test_wrong_company_metric_year_or_ambiguous_value_is_not_bound(overrides: dict[str, Any]) -> None:
    item = _evidence("ROE; 2024A: 24%", 1)
    item["payload"].update(overrides)
    assert build_table_point_result("合成甲2024年ROE是多少？", [item]) is None


def test_forecast_flag_and_negative_original_value_survive() -> None:
    result = build_table_point_result(
        "根据研报预测合成甲2027年的EPS是多少？",
        [_evidence("指标: EPS(元); 2026E: 1.20; 2027E: -1.25", 1)],
    )
    fact = result["calculation_contract"]["facts"][0]
    assert fact["period"] == "2027E" and fact["value"] == "-1.25"
    assert "EPS(元)" in result["content"]


def test_unverified_reference_or_merged_source_cannot_bind_a_fact() -> None:
    item = _evidence("ROE; 2024A: 24%", 1)
    item["reference"]["paper_path"] = "甲.md; 乙.md"
    assert build_table_point_result("合成甲2024年ROE是多少？", [item]) is None
    item["reference"]["paper_path"] = "甲.md"
    item["reference"].pop("evidence_id")
    assert build_table_point_result("合成甲2024年ROE是多少？", [item]) is None


@pytest.mark.parametrize("question,content", [
    ("合成甲2024年加权ROE是多少？", "ROE(摊薄); 2024A: 24%"),
    ("合成甲2024年扣非净利率是多少？", "净利率; 2024A: 24%"),
    ("合成甲2024年实际ROE是多少？", "ROE; 2024E: 24%"),
    ("合成甲2024年预计ROE是多少？", "ROE; 2024A: 24%"),
])
def test_metric_qualifiers_and_actual_forecast_requirements_are_not_silently_replaced(
    question: str, content: str,
) -> None:
    assert build_table_point_result(question, [_evidence(content, 1)]) is None


def _revenue_html(growth_label: str = "增长率(%)", period: str = "2027E") -> str:
    return (
        f"<table><tr><td>项目</td><td>{period}</td></tr>"
        "<tr><td>营业收入(百万元)</td><td>321</td></tr>"
        f"<tr><td>{growth_label}</td><td>6.78</td></tr></table>"
    )


def test_growth_is_paired_by_unique_original_table_and_same_forecast_column() -> None:
    question = "合成甲2027年预计营业收入多少百万元？对应同比增长率多少？"
    item = _evidence("项目: 营业收入(百万元); 2027E: 321", 1)
    pair = recover_revenue_growth_pair(question, item["payload"], _revenue_html())
    assert pair is not None
    item["payload"].update({"content": pair["content"], "revenue_growth_binding": pair})
    result = build_table_point_result(question, [item])
    fact = result["calculation_contract"]["facts"][0]
    assert fact["revenue"] == "321" and fact["growth"] == "6.78%"
    assert fact["period"] == "2027E" and fact["evidence_id"] == "Rsynthetic-E1"


@pytest.mark.parametrize("document", [
    _revenue_html() * 2,
    _revenue_html("净利润增长率(%)"),
    _revenue_html().replace(
        "<tr><td>增长率(%)", "</table><table><tr><td>项目</td><td>2027E</td></tr><tr><td>增长率(%)",
    ),
    _revenue_html().replace(
        "<tr><td>增长率(%)", "<tr><td>归母净利润</td><td>10</td></tr><tr><td>增长率(%)",
    ),
    _revenue_html(period="2027A"),
])
def test_duplicate_cross_table_other_metric_or_other_year_cannot_supply_growth(document: str) -> None:
    item = _evidence("项目: 营业收入(百万元); 2027E: 321", 1)
    assert recover_revenue_growth_pair(
        "合成甲2027年预计营业收入多少？同比增长率多少？", item["payload"], document,
    ) is None


def test_unbound_or_wrong_forecast_growth_pair_does_not_bypass_generation() -> None:
    question = "合成甲2027年预计营业收入多少？同比增长率多少？"
    item = _evidence("项目: 营业收入(百万元); 2027A: 321\n项目: 增长率(%); 2027A: 6.78", 1)
    assert build_table_point_result(question, [item]) is None
    item["payload"]["revenue_growth_binding"] = {"binding": "unique_original_table_adjacent_row"}
    assert build_table_point_result(question, [item]) is None


@pytest.mark.parametrize("question", [
    "合成甲2027Q3营业收入多少？同比增长率多少？",
    "行业2027年平均营业收入多少？同比增长率多少？",
    "合成甲2027年营业总收入多少？同比增长率多少？",
])
def test_growth_pair_does_not_replace_quarter_industry_or_total_revenue_semantics(question: str) -> None:
    item = _evidence("项目: 营业收入(百万元); 2027E: 321", 1)
    assert recover_revenue_growth_pair(question, item["payload"], _revenue_html()) is None
