"""同周百分比差值的原文绑定、计算及引用边界离线回归。"""

from copy import deepcopy

import pytest

from core.claim_faithfulness import evaluate_claim_faithfulness
from core.percentage_comparison import build_percentage_comparison, verify_percentage_claim
from tools.claim_evidence_locator import locate_claims_per_reference


QUESTION = "根据《合成周报》，合成药业与医院指数在同一统计区间的涨跌幅分别是多少，前者减后者相差多少个百分点？"


def _references(first: str = "21.74", second: str = "-15.63") -> list[dict]:
    return [
        {
            "paper_path": "目录/合成周报.md", "evidence_id": "R012345abcdef-E1", "chunk_index": 1,
            "full_text": f"本周（2月5日-2月14日）涨幅居前为合成药业（ $+ {first} \\%$ ）。",
        },
        {
            "paper_path": "目录/合成周报.md", "evidence_id": "R012345abcdef-E2", "chunk_index": 2,
            "full_text": f"代码: 851564.SI; 指数名称: 医院; 区间涨跌幅: {second}; 25年全年涨跌幅: 999",
        },
    ]


@pytest.mark.parametrize("first,second,result", [
    ("75.25", "14.31", "60.94"),
    ("21.74", "-15.63", "37.37"),
    ("33.09", "-36.28", "69.37"),
    ("0.3", "0.2", "0.1"),
])
def test_recomputes_original_operands_with_decimal_and_preserves_offsets(
    first: str, second: str, result: str,
) -> None:
    references = _references(first, second)
    proof = build_percentage_comparison(QUESTION, references)
    assert proof is not None and proof["result"] == result
    assert verify_percentage_claim(proof["formula"] + "。", QUESTION, references) == proof
    for operand in proof["operands"]:
        reference = next(ref for ref in references if ref["evidence_id"] == operand["evidence_id"])
        assert reference["full_text"][operand["start"]:operand["end"]] == operand["text"]


@pytest.mark.parametrize("question", [
    QUESTION.replace("前者减后者相差多少个百分点", "是否值得投资"),
    QUESTION.replace("合成药业", "其他公司"),
    QUESTION.replace("涨跌幅", "毛利率"),
    QUESTION.replace("同一统计区间", "2024年全年"),
    QUESTION.replace("同一统计区间", "本月"),
    QUESTION.replace("《合成周报》", "《合成周报》和《另一份周报》"),
])
def test_does_not_compute_unrequested_incompatible_or_unknown_operands(question: str) -> None:
    assert build_percentage_comparison(question, _references()) is None


@pytest.mark.parametrize("change", [
    "other_source", "other_metric", "other_period", "missing_operand", "ambiguous_value", "duplicate_id",
])
def test_missing_ambiguous_or_wrong_source_cannot_supply_operands(change: str) -> None:
    references = _references()
    if change == "other_source":
        references[1]["paper_path"] = "另一份周报.md"
    elif change == "other_metric":
        references[1]["full_text"] = references[1]["full_text"].replace("区间涨跌幅", "毛利率")
    elif change == "other_period":
        references[1]["full_text"] = references[1]["full_text"].replace("区间涨跌幅", "25年全年涨跌幅")
    elif change == "missing_operand":
        references[1]["full_text"] = ""
    elif change == "duplicate_id":
        references[1]["evidence_id"] = references[0]["evidence_id"]
    else:
        duplicate = deepcopy(references[1])
        duplicate.update({"evidence_id": "R012345abcdef-E3", "full_text": duplicate["full_text"].replace("-15.63", "-16.63")})
        references.append(duplicate)
    assert build_percentage_comparison(QUESTION, references) is None


def test_two_prose_operands_keep_negative_sign_and_reject_non_market_percentages() -> None:
    references = _references()
    references[1]["full_text"] = "本周跌幅居前为医院（ $- 1 5 . 6 3 \\%$ ）。"
    assert build_percentage_comparison(QUESTION, references)["result"] == "37.37"
    references[1]["full_text"] = "本周涨幅居前为另一公司（10%），医院毛利率（-15.63%）。"
    assert build_percentage_comparison(QUESTION, references) is None


@pytest.mark.parametrize("suffix", [
    "; 期间: 上周", "; 统计区间: 本月", "; 区间涨跌幅: -12.34",
])
def test_table_period_or_duplicate_metric_cannot_be_silently_overridden(suffix: str) -> None:
    references = _references()
    references[1]["full_text"] += suffix
    assert build_percentage_comparison(QUESTION, references) is None


def test_conflicting_weekly_intervals_are_not_comparable() -> None:
    references = _references()
    references[1]["full_text"] += "\n本周统计区间为2月15日-2月21日。"
    assert build_percentage_comparison(QUESTION, references) is None


def test_same_month_day_in_different_years_is_not_same_week() -> None:
    references = _references()
    references[0]["full_text"] += "\n医药行业周报（24/2/5-24/2/14）"
    references[1]["full_text"] += "\n医药行业周报（25/2/5-25/2/14）"
    assert build_percentage_comparison(QUESTION, references) is None


def test_unsigned_decline_magnitude_is_not_silently_treated_as_positive_return() -> None:
    references = _references()
    references[1]["full_text"] = "本周跌幅居前为医院（15.63%）。"
    assert build_percentage_comparison(QUESTION, references) is None


def test_product_and_faithfulness_verify_calculation_without_inventing_original_value() -> None:
    references = _references()
    proof = build_percentage_comparison(QUESTION, references)
    formula = proof["formula"] + "。"
    product = locate_claims_per_reference(formula, references, question=QUESTION)
    assert all(block[0]["evidence"][0]["hit_type"] == "verified_arithmetic" for block in product)
    assert all("37.37" in block[0]["matched_numbers"] for block in product)
    assert all("37.37" not in reference["full_text"] for reference in references)
    hits = [
        {"payload": {
            "file_path": reference["paper_path"], "content": reference["full_text"],
            "evidence_id": reference["evidence_id"], "chunk_index": reference["chunk_index"],
        }} for reference in references
    ]
    output = evaluate_claim_faithfulness(formula, hits, question=QUESTION)
    assert output["claims"][0]["supported"] is True
    assert output["claims"][0]["support_basis"] == "verified_arithmetic"
    assert output["claims"][0]["missing_numbers"] == []
    for bad_formula in (
        formula.replace("37.37", "38.37"), formula.replace("-E2", "-E99"),
        formula.rstrip("。") + "，无依据新增100个百分点。",
    ):
        assert locate_claims_per_reference(bad_formula, references, question=QUESTION) == [[], []]
        assert evaluate_claim_faithfulness(bad_formula, hits, question=QUESTION)["summary"]["n_supported"] == 0
    assert locate_claims_per_reference(formula, references) == [[], []]
    extended = evaluate_claim_faithfulness(formula + "无依据新增100个百分点。", hits, question=QUESTION)
    assert extended["summary"]["n_supported"] == 1
    assert extended["summary"]["n_unsupported"] == 1


@pytest.mark.parametrize("spans", [[], None, [[0, 99999]], [[True, 999]], [[0]], "all"])
def test_verified_calculation_never_borrows_operand_outside_answer_scope(spans: object) -> None:
    references = _references()
    formula = build_percentage_comparison(QUESTION, references)["formula"] + "。"
    references[1]["answer_spans"] = spans
    assert locate_claims_per_reference(formula, references, question=QUESTION) == [[], []]
