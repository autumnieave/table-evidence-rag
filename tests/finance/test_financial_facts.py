"""金额原值、占比及原生链路接入的离线回归。"""

from decimal import Decimal
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tools.financial_facts import (
    annual_comparison_sql, money_source_sql, prepare_annual_comparison,
    render_annual_comparison, render_money_facts,
)
from tools.native_financial import _generate_analysis, _generate_sql, native_financial_query


def _plan(fields: list[str]) -> dict:
    """构造单公司单年计划，全部数据为合成数据。"""
    return {
        "standard_fields": fields,
        "time_grain": {"mode": "annual_fy", "years": [2022]},
        "calculation": {"kind": "raw"},
        "filter_terms": {"company": "甲公司", "scope": "named"},
    }


def test_money_and_ratios_are_computed_from_same_raw_values() -> None:
    fields = ["operating_expense_rnd_expenses", "operating_expense_selling_expenses", "total_operating_revenue"]
    result = render_money_facts("两项费用占收入比例", _plan(fields), [{
        fields[0]: "23456.78", fields[1]: "345678.90", fields[2]: "1000000.00",
    }])
    assert "2.3457" in result["content"] and "23456.78万元" in result["content"]
    assert "34.5679" in result["content"] and "345678.90万元" in result["content"]
    assert "2.35%" in result["content"] and "34.57%" in result["content"]
    contract = result["calculation_contract"]
    assert Decimal(contract["facts"][0]["yuan"]) == Decimal("234567800")
    assert Decimal(contract["ratios"][0]["percent"]) == Decimal("2.345678")


def test_explicit_revenue_proportion_wording_computes_ratios() -> None:
    fields = ["operating_expense_rnd_expenses", "total_operating_revenue"]
    result = render_money_facts("研发费用占营业总收入比例", _plan(fields), [{
        fields[0]: "1000", fields[1]: "10000",
    }])
    assert "10.00%" in result["content"]


@pytest.mark.parametrize("unit,expected", [
    ("元", "-123456789.00"), ("万元", "-12345.6789"), ("亿元", "-1.2346"),
])
def test_explicit_money_unit_preserves_raw_value_and_decimal_precision(unit: str, expected: str) -> None:
    result = render_money_facts(
        f"金额保留原值并换算为{unit}", _plan(["total_profit"]), [{"total_profit": "-12345.6789"}],
    )
    assert f"金额（{unit}）" in result["content"] and expected in result["content"]
    assert "-12345.6789万元" in result["content"]
    assert Decimal(result["calculation_contract"]["facts"][0]["yuan"]) == Decimal("-123456789")


def test_yuan_exception_and_missing_raw_values_are_not_guessed() -> None:
    result = render_money_facts("现金流", _plan(["net_cash_flow"]), [{"net_cash_flow": "100000000"}])
    assert "1.0000" in result["content"] and "100000000元" in result["content"]
    result = render_money_facts("收入", _plan(["total_operating_revenue"]), [{"total_operating_revenue": None}])
    assert "缺失" in result["content"] and result["calculation_contract"]["facts"][0]["yuan"] is None


@pytest.mark.parametrize("denominator", ["0", "-100", None, "NaN"])
def test_ratio_with_invalid_revenue_cannot_produce_percentage(denominator: str | None) -> None:
    fields = ["operating_expense_rnd_expenses", "total_operating_revenue"]
    result = render_money_facts("研发费用占比", _plan(fields), [{fields[0]: "100", fields[1]: denominator}])
    assert "不能计算" in result["content"]
    assert result["calculation_contract"]["ratios"] == []


def test_primary_business_and_profit_semantic_boundaries_are_explicit() -> None:
    result = render_money_facts(
        "主营业务收入", _plan(["total_operating_revenue"]), [{"total_operating_revenue": "1200"}],
    )
    assert "不等同于主营业务收入" in result["content"]
    result = render_money_facts("净利润", _plan(["net_profit"]), [{"net_profit": "123.45"}])
    assert "合并口径未认证" in result["content"] and "123.45万元" in result["content"]


@pytest.mark.parametrize("row", [
    {"total_profit": 1, "report_year": 2023},
    {"total_profit": 1, "report_period": "Q3"},
    {"total_profit": 1, "stock_abbr": "乙公司"},
])
def test_wrong_scope_is_rejected_instead_of_relabeling(row: dict) -> None:
    with pytest.raises(ValueError, match="与查询计划不一致"):
        render_money_facts("利润", _plan(["total_profit"]), [row])


def test_unhandled_plan_keeps_existing_path() -> None:
    plan = _plan(["unknown_metric"])
    assert render_money_facts("未知指标", plan, [{"unknown_metric": 1}]) is None
    assert render_money_facts("费用", _plan(["total_profit"]), [{"total_profit": 1}, {"total_profit": 2}]) is None


def test_native_entry_uses_deterministic_money_without_analysis_or_chart_model() -> None:
    plan = _plan(["operating_expense_rnd_expenses"])
    rag = SimpleNamespace(config=SimpleNamespace(
        MYSQL_USER="rag_reader", MYSQL_HOST="unused", MYSQL_PASSWORD="unused", MYSQL_DATABASE="unused",
    ))
    with (
        patch("tools.native_financial._load_schema_conn", return_value=({}, object())),
        patch("pymysql.connect"),
        patch("tools.typo_normalizer.load_company_abbrs", return_value=[]),
        patch("tools.native_financial._standardize_metrics", return_value=plan),
        patch("tools.native_financial._generate_sql", return_value=("SELECT 1", [])),
        patch("tools.native_financial._execute_sql", return_value=[{"operating_expense_rnd_expenses": "23456.78"}]),
        patch("tools.native_financial._generate_analysis", side_effect=AssertionError("不得调用分析模型")) as analysis,
        patch("tools.native_financial._generate_chart", side_effect=AssertionError("不得重绘数值")) as chart,
    ):
        result = json.loads(native_financial_query(rag, "甲公司2022年研发费用"))
    assert "2.3457" in result["content"]
    assert result["calculation_contract"]["version"] == "money_facts_v1"
    analysis.assert_not_called()
    chart.assert_not_called()


def test_analysis_model_input_uses_defined_units_instead_of_magnitude() -> None:
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="库内原值"))],
    )
    rag = SimpleNamespace(config=SimpleNamespace(LLM_MODEL="offline"), llm_generator=SimpleNamespace(client=client))
    _generate_analysis(rag, "甲公司净利润", [{"net_profit": 12345}])
    text = client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "net_profit 单位为元" not in text
    assert "金额列默认万元" in text and "禁止按数值大小猜测" in text


def test_money_source_sql_preserves_raw_fields_and_same_period_join() -> None:
    plan = _plan(["total_operating_revenue", "operating_cf_net_amount"])
    sql = money_source_sql("两项金额保留原值并换算为元", plan)
    assert "m0.total_operating_revenue AS total_operating_revenue" in sql
    assert "m1.operating_cf_net_amount AS operating_cf_net_amount" in sql
    assert "LEFT JOIN cash_flow_sheet m1" in sql
    assert "m1.stock_code=m0.stock_code" in sql
    assert "m1.report_year=m0.report_year" in sql
    assert "m1.report_period=m0.report_period" in sql
    assert "m0.stock_abbr='甲公司'" in sql and "report_year=2022" in sql
    assert "report_period='FY'" in sql and "10000" not in sql


@pytest.mark.parametrize("field,table", [
    ("net_cash_flow", "cash_flow_sheet"),
    ("operating_cf_net_amount", "cash_flow_sheet"),
    ("net_profit_10k_yuan", "core_performance_indicators_sheet"),
])
def test_money_source_sql_respects_field_table_and_cumulative_period(field: str, table: str) -> None:
    plan = _plan([field])
    plan["time_grain"] = {"mode": "single", "report_year": 2022, "report_period": "Q3"}
    plan["filter_terms"] = {"company": "000123", "scope": "named"}
    sql = money_source_sql("金额换算成亿元", plan)
    assert f"FROM {table} m0" in sql
    assert "stock_code='000123'" in sql and "report_period='Q3'" in sql


@pytest.mark.parametrize("change", [
    {"calculation": {"kind": "compare"}},
    {"filter_terms": {"companies": ["甲公司", "乙公司"]}},
    {"filter_terms": {"company": "甲公司", "threshold": ">100"}},
    {"time_grain": {"mode": "annual_fy", "years": [2021, 2022]}},
    {"time_grain": {"mode": "single", "report_year": 2022, "report_period": "unknown"}},
    {"standard_fields": ["roe"]},
    {"unsupported_metrics": ["主营业务收入"]},
])
def test_money_source_sql_does_not_take_over_unsupported_plans(change: dict) -> None:
    plan = {**_plan(["total_operating_revenue"]), **change}
    assert money_source_sql("金额换算为元", plan) is None


def test_money_source_sql_keeps_unspecified_display_on_existing_path() -> None:
    assert money_source_sql("查询全年营收", _plan(["total_operating_revenue"])) is None


def test_money_source_sql_preserves_validation_and_compile_gates() -> None:
    rag = SimpleNamespace(config=SimpleNamespace(AGENT_FEW_SHOT_MODE="none"))
    plan = _plan(["total_operating_revenue", "operating_cf_net_amount"])
    with (
        patch("tools.sql_validator.validate_sql", return_value=(True, [])) as validate,
        patch("tools.sql_validator.compile_check", return_value="") as compile_check,
    ):
        sql, errors = _generate_sql(rag, "两项金额换算为元", {}, object(), 0, plan)
    assert sql and not errors and "LIMIT 100" in sql
    validate.assert_called_once()
    compile_check.assert_called_once()
    with (
        patch("tools.sql_validator.validate_sql", return_value=(False, ["字段拒绝"])),
        patch("tools.sql_validator.compile_check") as compile_check,
    ):
        sql, errors = _generate_sql(rag, "两项金额换算为元", {}, object(), 0, plan)
    assert not sql and "字段拒绝" in errors
    compile_check.assert_not_called()


@pytest.mark.parametrize("cashflow", ["-7654.32", "9876.54"])
def test_native_money_conversion_keeps_both_raw_units_without_analysis_model(cashflow: str) -> None:
    plan = _plan(["total_operating_revenue", "operating_cf_net_amount"])
    rag = SimpleNamespace(config=SimpleNamespace(
        MYSQL_USER="rag_reader", MYSQL_HOST="unused", MYSQL_PASSWORD="unused", MYSQL_DATABASE="unused",
        AGENT_FEW_SHOT_MODE="none",
    ))
    with (
        patch("tools.native_financial._load_schema_conn", return_value=({}, object())),
        patch("pymysql.connect"),
        patch("tools.typo_normalizer.load_company_abbrs", return_value=[]),
        patch("tools.native_financial._standardize_metrics", return_value=plan),
        patch("tools.sql_validator.validate_sql", return_value=(True, [])),
        patch("tools.sql_validator.compile_check", return_value=""),
        patch("tools.native_financial._execute_sql", return_value=[{
            "stock_code": "000123", "stock_abbr": "甲公司", "report_year": 2022, "report_period": "FY",
            "total_operating_revenue": "12345.67", "operating_cf_net_amount": cashflow,
        }]) as execute,
        patch("tools.native_financial._generate_analysis", side_effect=AssertionError("不得重写金额")),
        patch("tools.native_financial._generate_chart", side_effect=AssertionError("不得重绘金额")),
    ):
        result = json.loads(native_financial_query(
            rag, "甲公司2022年全年营业总收入和经营活动现金流量净额，保留原值并换算为元",
        ))
    assert "10000" not in execute.call_args.args[1]
    assert "金额（元）" in result["content"] and "123456700" in result["content"]
    assert f"{cashflow}万元" in result["content"] and "12345.67万元" in result["content"]
    facts = result["calculation_contract"]["facts"]
    assert len(facts) == 2 and all(fact["source_unit"] == "万元" for fact in facts)
    assert Decimal(facts[1]["yuan"]) == Decimal(cashflow) * 10000


def test_rejected_sql_is_recorded_for_diagnosis_without_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "sql_attempts.jsonl"
    monkeypatch.setenv("NATIVE_FINANCIAL_DUMP_ROWS", str(path))
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="DELETE FROM income_sheet"))],
    )
    rag = SimpleNamespace(
        config=SimpleNamespace(LLM_MODEL="offline", AGENT_FEW_SHOT_MODE="none"),
        llm_generator=SimpleNamespace(client=client),
    )
    with patch("tools.sql_validator.compile_check") as compile_check:
        sql, errors = _generate_sql(rag, "甲公司2022年利润总额", {}, object(), 0, _plan(["total_profit"]))
    assert not sql and errors
    compile_check.assert_not_called()
    event = json.loads(path.read_text(encoding="utf-8").strip())
    assert event["stage"] == "sql_rejected" and event["SQL"] == "DELETE FROM income_sheet"
    assert event["rows"][0]["errors"]


_COMPARISON_FIELDS = [
    "operating_expense_rnd_expenses", "operating_expense_selling_expenses", "total_operating_revenue",
]


def _comparison_plan() -> dict:
    """构造不依赖开发题内容的年度比较计划。"""
    return prepare_annual_comparison("费用占比及对收入涨跌有什么影响", _plan(_COMPARISON_FIELDS))


def _annual_row(year: int, revenue: str = "10000", rnd: str = "1000") -> dict:
    """构造带明确公司、期间及金额单位的原始行。"""
    return {
        "stock_code": "000123", "stock_abbr": "甲公司", "report_year": year, "report_period": "FY",
        "total_operating_revenue": revenue, "operating_expense_rnd_expenses": rnd,
        "operating_expense_selling_expenses": "2000",
    }


def test_annual_comparison_expands_only_relevant_plan_without_mutating_input() -> None:
    original = _plan(_COMPARISON_FIELDS)
    prepared = prepare_annual_comparison("费用对销售收入涨跌影响", original)
    assert prepared["time_grain"]["years"] == [2021, 2022]
    assert original["time_grain"]["years"] == [2022]
    assert prepare_annual_comparison("本年费用占比是多少", original) == original
    original["time_grain"] = {"mode": "single", "report_year": 2022, "report_period": "Q3"}
    assert prepare_annual_comparison("费用对收入涨跌影响", original) == original


def test_annual_source_sql_uses_core_revenue_and_same_period_income() -> None:
    sql = annual_comparison_sql(_comparison_plan())
    assert "c.total_operating_revenue AS total_operating_revenue" in sql
    assert "i.report_year=c.report_year AND i.report_period=c.report_period" in sql
    assert "IN (2021,2022)" in sql and "c.report_period='FY'" in sql
    assert "c.stock_abbr='甲公司'" in sql


@pytest.mark.parametrize("grain", [
    {"mode": "single", "report_year": 2022, "report_period": "FY"},
    {"mode": "annual_fy", "report_year": 2022},
    {"mode": "single", "years": [2022], "report_period": "FY"},
])
def test_equivalent_annual_grains_share_the_same_comparison_contract(grain: dict) -> None:
    plan = _plan(_COMPARISON_FIELDS)
    plan["time_grain"] = grain
    prepared = prepare_annual_comparison("费用对销售收入涨跌有什么影响", plan)
    assert prepared["time_grain"] == {"mode": "annual_fy", "years": [2021, 2022]}
    assert "IN (2021,2022)" in annual_comparison_sql(prepared)
    assert plan["time_grain"] == grain


def test_annual_comparison_calculates_both_years_changes_and_ratios() -> None:
    result = render_annual_comparison("费用占比与收入涨跌", _comparison_plan(), [
        _annual_row(2022, "8000", "1200"), _annual_row(2021),
    ])
    contract = result["calculation_contract"]
    changes = {item["field"]: item for item in contract["changes"]}
    assert Decimal(changes["total_operating_revenue"]["growth_percent"]) == Decimal("-20")
    assert Decimal(changes["operating_expense_rnd_expenses"]["growth_percent"]) == Decimal("20")
    assert changes["total_operating_revenue"]["delta_10k_yuan"] == "-2000"
    assert contract["annual_facts"]["2022"]["ratios"][0]["percent"] == "15.00"
    assert "2021年全年" in result["content"] and "2022年全年" in result["content"]
    assert "不能证明费用变化导致收入涨跌" in result["content"]
    assert "| --- | --- | --- | --- |\n| 研发费用" in result["content"]
    assert "| 描述性变化，不证明因果 |\n| 销售费用" in result["content"]


def test_missing_prior_year_keeps_current_answer_without_invented_history() -> None:
    result = render_annual_comparison("费用占比与收入涨跌", _comparison_plan(), [_annual_row(2022)])
    assert result["calculation_contract"]["missing_years"] == [2021]
    assert "2021年全年原料缺失" in result["content"]
    assert all(item["growth_percent"] is None for item in result["calculation_contract"]["changes"])
    assert "2022年全年" in result["content"] and "10.00%" in result["content"]


@pytest.mark.parametrize("baseline", ["0", "-100", None, "NaN"])
def test_nonpositive_or_invalid_annual_baseline_has_no_growth(baseline: str | None) -> None:
    result = render_annual_comparison("收入涨跌", _comparison_plan(), [
        _annual_row(2021, baseline), _annual_row(2022),
    ])
    revenue = next(item for item in result["calculation_contract"]["changes"] if item["field"] == "total_operating_revenue")
    assert revenue["growth_percent"] is None


@pytest.mark.parametrize("rows", [
    [_annual_row(2022), _annual_row(2022)],
    [_annual_row(2020)],
    [{**_annual_row(2021), "stock_abbr": "乙公司"}],
    [{**_annual_row(2021), "report_period": "Q3"}],
    [{**_annual_row(2021), "stock_abbr": None, "stock_code": None}],
])
def test_annual_comparison_rejects_duplicate_and_wrong_scope_rows(rows: list[dict]) -> None:
    with pytest.raises(ValueError, match="计划外公司/期间"):
        render_annual_comparison("收入涨跌", _comparison_plan(), rows)


def test_annual_source_sql_still_runs_validation_and_compile_gate() -> None:
    rag = SimpleNamespace(config=SimpleNamespace(AGENT_FEW_SHOT_MODE="none"))
    with (
        patch("tools.sql_validator.validate_sql", return_value=(True, [])) as validate,
        patch("tools.sql_validator.compile_check", return_value="") as compile_check,
    ):
        sql, errors = _generate_sql(rag, "费用对收入涨跌影响", {}, object(), 0, _comparison_plan())
    assert sql and not errors and "LIMIT 100" in sql
    validate.assert_called_once()
    compile_check.assert_called_once()
    with patch("tools.sql_validator.validate_sql", return_value=(False, ["拒绝跨库"])) as validate:
        sql, errors = _generate_sql(rag, "费用对收入涨跌影响", {}, object(), 0, _comparison_plan())
    assert not sql and "拒绝跨库" in errors


def test_native_annual_comparison_never_uses_analysis_or_chart_model() -> None:
    rag = SimpleNamespace(config=SimpleNamespace(
        MYSQL_USER="rag_reader", MYSQL_HOST="unused", MYSQL_PASSWORD="unused", MYSQL_DATABASE="unused",
    ))
    with (
        patch("tools.native_financial._load_schema_conn", return_value=({}, object())),
        patch("pymysql.connect"),
        patch("tools.typo_normalizer.load_company_abbrs", return_value=[]),
        patch("tools.native_financial._standardize_metrics", return_value=_plan(_COMPARISON_FIELDS)),
        patch("tools.native_financial._generate_sql", return_value=("SELECT 1", [])),
        patch("tools.native_financial._execute_sql", return_value=[_annual_row(2021), _annual_row(2022)]),
        patch("tools.native_financial._generate_analysis", side_effect=AssertionError("不能回退自由分析")),
        patch("tools.native_financial._generate_chart", side_effect=AssertionError("不得重绘数值")),
    ):
        result = json.loads(native_financial_query(rag, "费用占比，对销售收入涨跌有什么影响"))
    assert result["calculation_contract"]["version"] == "annual_money_comparison_v1"
    assert result["calculation_contract"]["missing_years"] == []
