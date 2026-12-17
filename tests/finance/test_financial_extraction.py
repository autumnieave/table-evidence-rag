"""财报抽取保真、缺值阻断及真实入口接线的离线回归。"""

from copy import deepcopy
from decimal import Decimal
import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from tools.financial_extraction import (
    FinancialRecordValidator, bind_report_identity, dataframe_to_markdown, parse_extraction_record,
)


def four_records() -> list[dict]:
    """构造归母8、合并10、现金流包含其他影响的虚构公司，顺序为核心、利润、资产、现金。"""
    identity = {"stock_code": "123456", "stock_abbr": "样例公司", "report_year": 2025, "report_period": "FY"}
    records = [dict(identity) for _ in range(4)]
    records[0].update({
        "total_operating_revenue": "100", "net_profit_10k_yuan": "8",
        "gross_profit_margin": "40", "net_profit_margin": "10",
    })
    records[1].update({"total_operating_revenue": "100", "net_profit": "10", "operating_expense_cost_of_sales": "60"})
    records[2].update({
        "asset_total_assets": "100", "liability_total_liabilities": "40",
        "equity_total_equity": "60", "asset_liability_ratio": "40",
    })
    records[3].update({
        "operating_cf_net_amount": "1", "investing_cf_net_amount": "0",
        "financing_cf_net_amount": "0", "net_cash_flow": "10010",
    })
    return records


@pytest.fixture
def entrypoint(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """导入真实脚本但替换凭据配置，并将任何未Mock的模型或数据库调用设为失败。"""
    config = SimpleNamespace(
        DASHSCOPE_API_KEY="", MYSQL_HOST="invalid.example", MYSQL_PORT=3306,
        MYSQL_USER="offline", MYSQL_PASSWORD="", MYSQL_DATABASE="offline",
        FINANCIAL_EXTRACTION_AMOUNT_TOLERANCE_10K_YUAN="0.02",
        FINANCIAL_EXTRACTION_RATIO_TOLERANCE_PP="0.02",
    )
    monkeypatch.setattr("config.rag_config.get_config", lambda: config)
    monkeypatch.setattr("pymysql.connect", Mock(side_effect=AssertionError("禁止真实数据库调用")))
    path = Path(__file__).resolve().parents[2] / "src/tools/data_scripts/pdf处理+校验入库.py"
    spec = importlib.util.spec_from_file_location("offline_financial_extractor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "OpenAI", Mock(side_effect=AssertionError("禁止真实模型调用")))
    return module


@pytest.mark.parametrize("source", ["14222253668.62", "18294356745.03", "17767651578.68"])
def test_markdown_preserves_large_amounts_and_leading_zero_code(source: str) -> None:
    """三处已确认风险的同量级原文数字不再变为6位科学计数法。"""
    frame = pd.DataFrame({"资产总计": [source], "代码": ["000423"]})
    rendered = dataframe_to_markdown(frame)
    assert source in rendered
    assert "000423" in rendered
    assert "e+10" not in rendered


def test_original_table_cleaning_to_prompt_preserves_zero_negative_and_decimal(entrypoint: ModuleType) -> None:
    """验证旧清理函数与新格式化实际串联，不只测试手工构造的最终字符串。"""
    cleaned = entrypoint.clean_table_data([["14,222,253,668.62", "-57,721,288.63", "0.00", None]])
    text = dataframe_to_markdown(pd.DataFrame(cleaned, columns=["资产", "现金流", "零值", "缺失"]))
    assert "14222253668.62" in text
    assert "-57721288.63" in text
    assert "0.00" in text
    assert cleaned[0][-1] == ""


def test_json_and_sql_driver_keep_decimal_without_dataframe_coercion(entrypoint: ModuleType) -> None:
    """模型JSON到数据库参数的实际路径保留小数，不经过float或DataFrame推断。"""
    record = parse_extraction_record(
        '{"amount":14222253668.62,"stock_code":"000423","extraction_notes":"原值为元"}',
        ["amount", "stock_code"],
    )
    assert isinstance(record["amount"], Decimal)
    assert record["amount"] == Decimal("14222253668.62")
    cursor = Mock()
    entrypoint.SingleRecordValidator({})._insert_one_table(cursor, "income_sheet", record)
    parameters = cursor.execute.call_args.args[1]
    assert parameters == (Decimal("14222253668.62"), "000423")
    assert isinstance(parameters[0], Decimal)


@pytest.mark.parametrize("content", [
    "[]", "null", '{"amount":NaN}', '{"amount":Infinity}',
    '{"extraction_notes":"缺字段"}',
    '{"amount":1,"extraction_notes":"说明","unexpected":5}',
    '{"amount":1}',
])
def test_malformed_or_incomplete_responses_are_rejected(content: str) -> None:
    """缺字段、未知列及非标准数值必须在入库前阻断。"""
    with pytest.raises(ValueError):
        parse_extraction_record(content, ["amount"])


def test_fenced_json_decimal_and_explicit_null_are_supported() -> None:
    """兼容整段JSON围栏，但不吞字段缺失，也不丢失高精度小数。"""
    record = parse_extraction_record(
        '```json\n{"amount":0.123456789012345678901,"optional":null,"extraction_notes":"缺失已披露"}\n```',
        ["amount", "optional"],
    )
    assert record["amount"] == Decimal("0.123456789012345678901")
    assert record["optional"] is None


def test_known_identity_only_fills_missing_without_overwriting_year_or_renamed_abbreviation() -> None:
    """文件身份不能消灭不同年份或简称变更的原始信息。"""
    original = {"stock_code": None, "stock_abbr": "新简称", "report_year": 2024}
    bound = bind_report_identity([original], "123456", "旧简称")[0]
    assert bound == {"stock_code": "123456", "stock_abbr": "新简称", "report_year": 2024}
    assert original["stock_code"] is None
    with pytest.raises(ValueError, match="stock_code"):
        bind_report_identity([{"stock_code": "654321"}], "123456", "样例公司")


def test_legitimate_different_profit_scopes_and_other_cash_effects_are_not_rejected() -> None:
    """归母与合并差异、未认证的汇率影响均不能构成强制相等的误杀。"""
    validator = FinancialRecordValidator()
    assert validator.validate_all(*four_records()) == (True, [])
    excluded = [item for item in validator.checks if item["status"] == "not_comparable"]
    assert len(excluded) == 2
    assert all("reason" in item for item in excluded)


def test_original_missing_field_reproduction_now_fails_without_any_database_access(entrypoint: ModuleType) -> None:
    """重放前轮四表只有代码和期间的漏洞，连日志数据库也不允许触碰。"""
    validator = entrypoint.SingleRecordValidator({})
    incomplete = [{"stock_code": "123456", "report_period": "FY"} for _ in range(4)]
    accepted, errors = validator.validate_and_insert(*incomplete)
    assert not accepted
    assert any("年度" in item for item in errors)
    assert any("关键数值" in item for item in errors)
    entrypoint.pymysql.connect.assert_not_called()


@pytest.mark.parametrize(("table_index", "field", "value"), [
    (0, "net_profit_10k_yuan", None),
    (1, "operating_expense_cost_of_sales", None),
    (2, "equity_total_equity", None),
    (3, "operating_cf_net_amount", None),
    (1, "net_profit", True),
    (2, "asset_total_assets", "NaN"),
    (3, "net_cash_flow", "Infinity"),
    (0, "gross_profit_margin", "非法数值"),
])
def test_missing_required_or_invalid_optional_values_block_acceptance(
    table_index: int, field: str, value: object,
) -> None:
    """缺关键操作数不能当作正常零，可选指标存在但非法也不能静默忽略。"""
    records = four_records()
    records[table_index][field] = value
    accepted, errors = FinancialRecordValidator().validate_all(*records)
    assert not accepted
    assert any(field in item for item in errors)


@pytest.mark.parametrize(("field", "value"), [
    ("stock_code", "654321"), ("report_year", 2024), ("report_period", "Q3"),
])
def test_cross_table_identity_mismatch_is_not_overwritten(field: str, value: object) -> None:
    """四表必须属于同一代码、年度和期间，不拿首表年度覆盖其他三表。"""
    records = four_records()
    records[1][field] = value
    assert FinancialRecordValidator().validate_all(*records) == (False, ["四表公司、年度或期间不一致"])


def test_zero_values_are_checked_and_negative_profits_are_preserved() -> None:
    """零利润仍核验净利率，亏损不被误当成缺值。"""
    records = four_records()
    records[1]["net_profit"] = "0"
    records[0]["net_profit_margin"] = "1"
    assert "合并销售净利率计算不一致" in FinancialRecordValidator().validate_all(*records)[1]
    records[1]["net_profit"] = "-10"
    records[0]["net_profit_10k_yuan"] = "-8"
    records[0]["net_profit_margin"] = "-10"
    assert FinancialRecordValidator().validate_all(*records) == (True, [])


def test_zero_denominator_and_optional_null_are_reported_not_passed() -> None:
    """合法零资产和可选比率缺值不造数，相应算式必须明确未比较。"""
    records = four_records()
    records[2].update({"asset_total_assets": "0", "liability_total_liabilities": "0", "equity_total_equity": "0"})
    records[0]["gross_profit_margin"] = None
    validator = FinancialRecordValidator()
    assert validator.validate_all(*records) == (True, [])
    checks = {item["rule"]: item["status"] for item in validator.checks}
    assert checks["资产负债率计算不一致"] == "not_comparable"
    assert checks["毛利率计算不一致"] == "not_comparable"
    assert checks["资产负债表不平衡"] == "passed"


def test_real_discrepancy_still_fails_and_validator_state_resets() -> None:
    """取消错误跨口径检查不应放松真实金额约束，下一次校验不携带上次错误。"""
    validator = FinancialRecordValidator()
    records = four_records()
    records[2]["asset_total_assets"] = "104.63"
    assert "资产负债表不平衡" in validator.validate_all(*records)[1]
    assert validator.validate_all(*four_records()) == (True, [])
    assert not any(item["status"] == "failed" for item in validator.checks)


@pytest.mark.parametrize("value", ["-0.01", "NaN", "Infinity"])
def test_invalid_tolerances_are_rejected(value: str) -> None:
    """错误阈值不能使所有检查通过。"""
    with pytest.raises(ValueError, match="阈值"):
        FinancialRecordValidator(amount_tolerance=value)


def test_real_process_table_keeps_missing_table_slot_and_uses_registered_prompt(
    entrypoint: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """实际入口用Mock响应完整走通，检查缺表不导致后续表错位且所有数字完整送模。"""
    from prompts.extraction import EXTRACTION_SYSTEM_PROMPT

    start = {"page": 1, "y_top": 0, "text_preview": "合并报表"}
    end = {"page": 2, "y_top": 100}
    monkeypatch.setattr(entrypoint, "locate_markers", Mock(return_value=(start, end)))
    monkeypatch.setattr(entrypoint, "extract_tables_in_range", Mock(side_effect=[
        [], [{"table": [["利润表"], ["14222253668.62"]]}],
        [{"table": [["现金流量表"], ["-57721288.63"]]}],
    ]))
    monkeypatch.setattr(entrypoint, "merge_and_save", lambda tables: pd.DataFrame(tables[0]["table"][1:], columns=tables[0]["table"][0]))
    monkeypatch.setattr(entrypoint, "extract_non_table_text", Mock(return_value="2025年度报告，原表单位元"))
    monkeypatch.setattr(entrypoint, "extract_key_metrics_text", Mock(return_value=""))
    core, income, balance, cash = deepcopy(four_records())
    ordered = [balance, income, cash, core]
    for record in ordered:
        record["extraction_notes"] = "合并与归母分别取数，原表元转目标万元，累计期间。"
    rules = [pd.DataFrame({"字段名称": list(record)}) for record in ordered]
    client = Mock()
    client.chat.completions.create.side_effect = [
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(record, ensure_ascii=False)))])
        for record in ordered
    ]
    monkeypatch.setattr(entrypoint, "OpenAI", Mock(return_value=client))
    result, year = entrypoint.process_table(
        ["资产负债表", "利润表", "现金流量表"], "年度报告", "offline.pdf", rules, "123456", "样例公司",
    )
    assert year == 2025
    assert result[1]["利润表"]["net_profit"] == "10"
    assert client.chat.completions.create.call_count == 4
    messages = client.chat.completions.create.call_args_list[0].kwargs["messages"]
    assert messages[0]["content"] == EXTRACTION_SYSTEM_PROMPT
    text = messages[1]["content"]
    assert "## 合并资产负债表\n未提取到此表" in text
    assert "## 合并利润表" in text
    assert "## 合并现金流量表" in text
    assert "14222253668.62" in text
    assert "-57721288.63" in text
    entrypoint.pymysql.connect.assert_not_called()
