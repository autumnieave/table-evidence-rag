"""指定报告周度原值和日期的离线边界回归，不依赖外部模型。"""

from core.percentage_comparison import build_weekly_result
from core.source_tables import parse_source_tables, recover_weekly_parent
from core.weekly_evidence import bind_weekly_period, weekly_anchor_indices, weekly_values
import pytest


def _reference(text: str, number: int = 1) -> dict:
    return {"paper_path": "合成周报.md", "evidence_id": f"R012345abcdef-E{number}", "full_text": text}


def test_real_extraction_shapes_bind_nested_parentheses_and_weekly_column() -> None:
    question = "《合成周报》合成甲与合成乙当周涨跌幅，前者减后者相差多少个百分点？"
    result = build_weekly_result(question, [
        _reference("本周（3月3日至3月7日）涨幅居前为合成甲（ $( 7 5 . 2 5 \\% )$ ）。"),
        _reference("名称: 合成乙; 本周表现: -14.31%; 本月至今表现: 999%", 2),
    ])
    assert result["calculation_contract"]["comparison"]["result"] == "89.56"
    assert "89.56个百分点" in result["content"] and "999" not in result["content"]
    assert "年份缺少" in result["content"]


def test_missing_operand_never_falls_back_to_model_arithmetic() -> None:
    result = build_weekly_result(
        "《合成周报》合成甲与合成乙当周涨跌幅，前者减后者相差多少个百分点？",
        [_reference("本周合成甲涨跌幅。名称: 合成乙; 本月表现: 14.31%")],
    )
    assert result["calculation_contract"]["comparison"] is None
    assert "未计算" in result["content"]


def test_date_year_comes_from_weekly_title_not_unrelated_event() -> None:
    result = build_weekly_result("根据《合成周报》合成甲当周涨跌幅及统计区间？", [
        _reference("2023年2月开展合作。本周（7.14-7.18）涨幅居前为合成甲（12.34%）。"),
        _reference("医药行业周报（25/7/14-25/7/18）", 2),
    ])
    assert result["calculation_contract"]["period"]["year"] == 2025
    assert "2025年7月14日至2025年7月18日" in result["content"]
    assert "2023" not in result["content"]


@pytest.mark.parametrize("publication,year", [
    ("hyzqdatemark2025 年 03 月 09 日", 2025),
    ("# 合成行业周报\n2025年03月09日", 2025),
    ("2024年2月公司签订合同", None),
    ("hyzqdatemark2025年12月30日", None),
    ("hyzqdatemark2024年03月09日\nhyzqdatemark2025年03月09日", None),
])
def test_missing_year_requires_unique_nearby_publication(publication: str, year: int | None) -> None:
    period = bind_weekly_period([_reference("本周（3.3-3.7）"), _reference(publication, 2)])
    assert period["year"] == year


def test_cross_year_publication_and_conflicting_weekly_ranges() -> None:
    refs = [_reference("本周（12月30日至1月3日）"), _reference("发布日期：2025年1月5日", 2)]
    period = bind_weekly_period(refs)
    assert (period["year"], period["end_year"]) == (2024, 2025)
    assert bind_weekly_period(refs + [_reference("本周（1.6-1.10）", 3)]) is None


def test_anchor_selection_keeps_target_date_and_year_within_explicit_scope() -> None:
    documents = [{"payload": {"content": text}} for text in [
        "本周区间为3月3日至3月7日。",
        "指数名称: 合成甲; 区间涨跌幅: -1.23",
        "hyzqdatemark2025年03月09日",
        "名称: 合成乙; 本周表现: 99%",
    ]]
    question = "《合成周报》合成甲指数当周涨跌幅及统计区间"
    anchors = weekly_anchor_indices(question, documents, [0, 1, 2])
    assert anchors == [1, 0, 2] and 3 not in anchors


def test_conflicting_values_and_unrelated_requests_are_not_computed() -> None:
    question = "《合成周报》合成甲当周涨跌幅及统计区间"
    refs = [_reference("本周合成甲涨跌幅。\n名称: 合成甲; 本周表现: 12%"),
            _reference("名称: 合成甲; 本周表现: 13%", 2)]
    result = build_weekly_result(question, refs)
    assert result["calculation_contract"]["facts"] == []
    assert "冲突" in result["content"]
    assert build_weekly_result(question + "及原因", refs) is None
    assert build_weekly_result(question + "，比较《其他报告》", refs) is None


def test_original_weekly_operand_offsets_remain_verifiable() -> None:
    text = "本周涨幅居前为合成甲（(+ 7.25%)）。\n其他文字"
    fact = weekly_values("合成甲当周涨跌幅", text)[0]
    assert text[fact["start"]:fact["end"]] == fact["text"]


def test_ranked_source_tables_override_rounded_prose_only_with_bound_rows() -> None:
    question = (
        "根据《合成报告》，南模生物与南新制药当周涨跌幅各是多少，"
        "前者减后者相差多少个百分点？"
    )
    headers = ["排序", "证券代码", "名称", "本周表现", "本月至今表现"]
    positive_rows = [
        ["1", "688265.SH", "南模生物", "42.48%", "41.36%"],
        ["2", "300584.SZ", "其他公司", "41.29%", "36.26%"],
    ]
    negative_rows = [
        ["1", "688189.SH", "南新制药", "-18.50%", "-16.45%"],
        ["2", "002287.SZ", "其他公司乙", "-16.11%", "-7.74%"],
    ]

    def table(rows: list[list[str]]) -> str:
        return "".join(
            f"<tr>{''.join(f'<td>{cell}</td>' for cell in row)}</tr>"
            for row in [headers, *rows]
        )

    document = (
        "# 合成行业周报（25/6/16-25/6/20）\n"
        "正文约述南模生物涨幅33%，南新制药跌幅18%。\n"
        "# 图表1：当周涨幅Top10\n"
        f"<table>{table(positive_rows)}</table>\n"
        "# 图表2：当周跌幅Top10\n"
        f"<table>{table(negative_rows)}</table>"
    )

    recovered = recover_weekly_parent(
        question, parse_source_tables(document), source_text=document,
    )

    assert recovered is not None
    selected = recovered["binding"]["selected_cells"]
    assert [(fact["subject"], fact["value"]) for fact in selected] == [
        ("南模生物", "42.48"),
        ("南新制药", "-18.50"),
    ]
    assert recovered["binding"]["period"] == "2025年6月16日至2025年6月20日"
    assert "南模生物涨幅33%" not in recovered["content"]
    result = build_weekly_result(question, [{
        "paper_path": "合成报告.md", "evidence_id": "E1",
        "full_text": recovered["content"],
    }])
    assert result["calculation_contract"]["comparison"]["result"] == "60.98"
    assert result["calculation_contract"]["facts"][0]["value"] == "42.48"
    assert result["calculation_contract"]["facts"][1]["value"] == "-18.50"


def test_ranked_source_tables_do_not_claim_complete_pair_when_operand_missing() -> None:
    question = (
        "根据《合成报告》，南模生物与南新制药当周涨跌幅各是多少，"
        "前者减后者相差多少个百分点？"
    )
    document = (
        "# 合成行业周报（25/6/16-25/6/20）\n"
        "# 图表1：当周涨幅Top10\n"
        "<table><tr><td>排序</td><td>名称</td><td>本周表现</td></tr>"
        "<tr><td>1</td><td>南模生物</td><td>42.48%</td></tr></table>"
    )

    assert recover_weekly_parent(
        question, parse_source_tables(document), source_text=document,
    ) is None
