"""单季取数与完整清单的离线回归，不读取评测金标或连接外部服务。"""

from __future__ import annotations

import sqlite3
import json
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tools.financial_quarter import (
    build_quarter_plan, evaluate_quarter_rows, explicit_quarter,
    quarter_source_sql, render_quarter_result,
    render_quarter_chart,
)
from tools.native_financial import _execute_sql, _generate_sql, native_financial_query
from tools.sql_validator import validate_sql


def _metric_plan(screening: bool = False) -> dict:
    """构造与真实评测问题无关的三条件计划。"""
    return {
        "standard_fields": ["total_operating_revenue"] + (
            ["asset_liability_ratio", "operating_cf_net_amount"] if screening else []
        ),
        "time_grain": {"mode": "single", "report_year": 2024, "report_period": "Q3"},
        "calculation": {"kind": "raw"},
        "filter_terms": {
            "scope": "all",
            "thresholds": [
                {"field": "total_operating_revenue", "op": ">", "value": 100000},
                {"field": "asset_liability_ratio", "op": "<", "value": 40},
                {"field": "operating_cf_net_amount", "op": ">", "value": 0},
            ] if screening else [],
        },
    }


@pytest.mark.parametrize(("question", "expected"), [
    ("2024年第三季度营业收入", (2024, "Q3", "HY")),
    ("2024年第2季度营业收入", (2024, "HY", "Q1")),
    ("2024年单季Q4营业收入", (2024, "FY", "Q3")),
    ("2024年第一季度营业收入", (2024, "Q1", None)),
    ("2024年Q3营业收入", None),
    ("2024年前三季度累计营业收入", None),
    ("2024年第三季度与2023年第三季度比较", None),
    ("2024年第三季度收入同比增长", (2024, "Q3", "HY")),
])
def test_explicit_quarter_scope(question: str, expected: tuple | None) -> None:
    assert explicit_quarter(question) == expected


def _database() -> sqlite3.Connection:
    """创建三家公司，其中一家缺前期、一家门槛边界不满足。"""
    connection = sqlite3.connect(":memory:")
    connection.executescript("""
        CREATE TABLE income_sheet (
            stock_code TEXT, stock_abbr TEXT, report_year INTEGER,
            report_period TEXT, total_operating_revenue NUMERIC
        );
        CREATE TABLE cash_flow_sheet (
            stock_code TEXT, report_year INTEGER, report_period TEXT, operating_cf_net_amount NUMERIC
        );
        CREATE TABLE balance_sheet (
            stock_code TEXT, report_year INTEGER, report_period TEXT, asset_liability_ratio NUMERIC
        );
        INSERT INTO income_sheet VALUES
            ('001', '甲', 2024, 'Q3', 500000), ('001', '甲', 2024, 'HY', 250000),
            ('002', '乙', 2024, 'Q3', 700000),
            ('003', '丙', 2024, 'Q3', 200000), ('003', '丙', 2024, 'HY', 100000);
        INSERT INTO cash_flow_sheet VALUES
            ('001', 2024, 'Q3', 9000), ('001', 2024, 'HY', 8000),
            ('002', 2024, 'Q3', 5000),
            ('003', 2024, 'Q3', 9000), ('003', 2024, 'HY', 8000);
        INSERT INTO balance_sheet VALUES
            ('001', 2024, 'Q3', 20), ('002', 2024, 'Q3', 30), ('003', 2024, 'Q3', 40);
    """)
    return connection


@pytest.mark.parametrize(("field", "expected"), [("net_profit", Decimal(60)), ("net_profit_10k_yuan", Decimal(250))])
def test_quarter_profit_columns_keep_distinct_tables_values_and_semantic_warning(field: str, expected: Decimal) -> None:
    metric = _metric_plan()
    metric["standard_fields"] = ["asset_liability_ratio", field]
    plan = build_quarter_plan("2024年第三季度净利润和资产负债率", metric)
    sql = quarter_source_sql(plan)
    with _database() as connection:
        connection.executescript("""
            ALTER TABLE income_sheet ADD COLUMN net_profit NUMERIC;
            ALTER TABLE balance_sheet ADD COLUMN stock_abbr TEXT;
            UPDATE balance_sheet SET stock_abbr='甲' WHERE stock_code='001';
            UPDATE income_sheet SET net_profit=100 WHERE report_period='Q3';
            UPDATE income_sheet SET net_profit=40 WHERE report_period='HY';
            CREATE TABLE core_performance_indicators_sheet (
                stock_code TEXT, stock_abbr TEXT, report_year INTEGER,
                report_period TEXT, net_profit_10k_yuan NUMERIC
            );
            INSERT INTO core_performance_indicators_sheet VALUES
                ('001', '甲', 2024, 'Q3', 900), ('001', '甲', 2024, 'HY', 650);
        """)
        rows = _execute_sql(connection, sql)
    result = evaluate_quarter_rows(plan, rows)
    first = next(row for row in result["matched"] if row["stock_code"] == "001")
    assert first[field] == expected
    assert result["profit_basis"] == "unverified_not_consolidated"
    assert "合并口径尚未认证" in render_quarter_result(plan, result)
    if field == "net_profit_10k_yuan":
        assert "core_performance_indicators_sheet" in sql and "income_sheet" not in sql
        assert first["_source_values"][field] == {"current": 900, "previous": 650}
    else:
        assert "income_sheet" in sql and "core_performance_indicators_sheet" not in sql


def test_real_sql_preserves_scope_and_filters_single_quarter() -> None:
    plan = build_quarter_plan("2024年第三季度查询", _metric_plan(True))
    with _database() as connection:
        raw = _execute_sql(connection, quarter_source_sql(plan))
    result = evaluate_quarter_rows(plan, raw)
    assert result["sample_count"] == result["returned_count"] == 3
    assert [row["stock_abbr"] for row in result["matched"]] == ["甲"]
    assert [row["stock_abbr"] for row in result["unknown"]] == ["乙"]
    assert [row["stock_abbr"] for row in result["excluded"]] == ["丙"]
    assert result["matched"][0]["total_operating_revenue"] == Decimal("250000")
    assert result["matched"][0]["operating_cf_net_amount"] == Decimal("1000")
    assert result["matched"][0]["asset_liability_ratio"] == Decimal("20")
    text = render_quarter_result(plan, result)
    assert "25.00（250000万元）" in text
    assert "缺数据待定 1 家" in text
    assert "乙" in text and "HY" in text


def test_missing_input_never_becomes_zero_and_false_condition_wins() -> None:
    plan = build_quarter_plan("2024年第三季度查询", _metric_plan(True))
    raw = [
        {
            "stock_code": "001", "stock_abbr": "甲", "report_year": 2024, "report_period": "Q3",
            "total_operating_revenue__current": 500000, "total_operating_revenue__previous": None,
            "asset_liability_ratio__current": 45, "operating_cf_net_amount__current": 9,
            "operating_cf_net_amount__previous": None,
        },
        {"_sample_count": 1},
    ]
    result = evaluate_quarter_rows(plan, raw)
    assert len(result["excluded"]) == 1 and not result["unknown"]
    assert result["excluded"][0]["total_operating_revenue"] is None


@pytest.mark.parametrize("quarter", ["第一季度", "第二季度", "第三季度", "第四季度"])
def test_decimal_difference_all_quarters(quarter: str) -> None:
    plan = build_quarter_plan(f"2024年{quarter}收入", _metric_plan())
    raw = [{
        "stock_code": "001", "stock_abbr": "甲", "report_year": 2024, "report_period": plan["period"],
        "total_operating_revenue__current": Decimal("300.03"),
        "total_operating_revenue__previous": Decimal("100.01"),
    }, {"_sample_count": 1}]
    value = evaluate_quarter_rows(plan, raw)["matched"][0]["total_operating_revenue"]
    assert value == Decimal("200.02") if plan["previous"] else value == Decimal("300.03")


def test_full_list_is_not_limited_by_llm_output_budget() -> None:
    plan = build_quarter_plan("2024年第三季度收入", _metric_plan())
    raw = [{
        "stock_code": f"{index:06}", "stock_abbr": f"公司{index}",
        "report_year": 2024, "report_period": "Q3",
        "total_operating_revenue__current": 200001, "total_operating_revenue__previous": 100000,
    } for index in range(1, 74)] + [{"_sample_count": 73}]
    text = render_quarter_result(plan, evaluate_quarter_rows(plan, raw))
    assert "公司73" in text and text.count("（100001万元）") == 73
    assert "数值完整 73 家" in text
    result = evaluate_quarter_rows(plan, raw[:-1] + [{"_sample_count": 150}])
    assert "另有 77 家未取回" in render_quarter_result(plan, result)


@pytest.mark.parametrize("change", [
    {"standard_fields": ["net_profit_margin"]},
    {"calculation": {"kind": "rank"}},
    {"filter_terms": {"scope": "named"}},
    {"filter_terms": {"thresholds": [{"field": "total_operating_revenue", "op": ">", "value": "NaN"}]}},
])
def test_unsupported_or_ambiguous_plan_not_silently_compiled(change: dict) -> None:
    plan = _metric_plan()
    plan.update(change)
    assert build_quarter_plan("2024年第三季度收入", plan) is None


@pytest.mark.parametrize("join", ["LEFT JOIN", "LEFT OUTER JOIN", "INNER JOIN", "RIGHT JOIN"])
def test_join_whitelist_and_columns_remain_checked(join: str) -> None:
    schema = {"income_sheet": {"stock_code": "varchar"}, "balance_sheet": {"stock_code": "varchar"}}
    sql = f"SELECT t2.stock_code FROM income_sheet t1 {join} balance_sheet t2 ON t1.stock_code=t2.stock_code"
    assert validate_sql(sql, schema) == (True, [])
    assert not validate_sql(sql.replace("balance_sheet", "secret_table"), schema)[0]
    assert not validate_sql(sql.replace("SELECT t2.stock_code", "SELECT t2.no_such_column"), schema)[0]


def test_deterministic_source_sql_still_passes_original_gates() -> None:
    rag = SimpleNamespace(
        config=SimpleNamespace(LLM_MODEL="offline", AGENT_FEW_SHOT_MODE="none"),
        llm_generator=SimpleNamespace(client=Mock()),
    )
    schema = {"income_sheet": dict.fromkeys(
        ("stock_code", "stock_abbr", "report_year", "report_period", "total_operating_revenue"), "numeric"
    )}
    with patch("tools.sql_validator.compile_check", return_value="") as compile_check:
        sql, errors = _generate_sql(rag, "2024年第三季度收入", schema, object(), 0, _metric_plan())
    assert sql and not errors
    assert sql.count("LIMIT 100") == 2
    compile_check.assert_called_once()
    rag.llm_generator.client.chat.completions.create.assert_not_called()
    with patch("tools.sql_validator.compile_check", return_value="EXPLAIN rejected"):
        sql, errors = _generate_sql(rag, "2024年第三季度收入", schema, object(), 0, _metric_plan())
    assert not sql and errors


def test_missing_count_and_duplicate_company_are_rejected() -> None:
    plan = build_quarter_plan("2024年第三季度收入", _metric_plan())
    with pytest.raises(ValueError, match="样本计数"):
        evaluate_quarter_rows(plan, [])
    raw = {"stock_code": "001", "report_year": 2024, "report_period": "Q3"}
    with pytest.raises(ValueError, match="重复"):
        evaluate_quarter_rows(plan, [raw, raw, {"_sample_count": 2}])


def test_profit_total_yoy_uses_two_years_of_single_quarter_amounts() -> None:
    metric = _metric_plan()
    metric["standard_fields"] = ["total_profit"]
    plan = build_quarter_plan("2023年第三季度利润总额同比", metric)
    assert plan["source_years"] == [2022, 2023]
    assert "total_profit_yoy_growth" in plan["fields"]
    raw = [{
        "stock_code": "001", "stock_abbr": "甲", "report_year": year, "report_period": "Q3",
        "total_profit__current": current, "total_profit__previous": previous,
    } for year, current, previous in [(2022, 700, 400), (2023, 1000, 790)]] + [{"_sample_count": 2}]
    result = evaluate_quarter_rows(plan, raw)
    assert result["matched"][0]["total_profit"] == Decimal(210)
    assert result["matched"][0]["total_profit_yoy_growth"] == Decimal(-30)
    text = render_quarter_result(plan, result)
    assert "-30.000000" in text and "上年同季" in text and "210万元" in text


def _mean_plan() -> dict:
    """保留均值请求的比率及两个校验原料字段。"""
    metric = _metric_plan()
    metric["standard_fields"] = ["asset_liability_ratio", "liability_total_liabilities", "asset_total_assets"]
    metric["calculation"] = {"kind": "industry_mean"}
    return metric


def test_quarter_mean_keeps_actual_sample_and_includes_ratio_when_other_fields_missing() -> None:
    plan = build_quarter_plan("计算2024年第三季度5家公司的资产负债率行业均值", _mean_plan())
    raw = [{
        "stock_code": str(index), "stock_abbr": f"甲{index}", "report_year": 2024, "report_period": "Q3",
        "asset_liability_ratio__current": ratio,
        "liability_total_liabilities__current": None, "asset_total_assets__current": None,
    } for index, ratio in enumerate([10, 20, 60, None], start=1)] + [{"_sample_count": 4}]
    result = evaluate_quarter_rows(plan, raw)
    text = render_quarter_result(plan, result)
    assert "30.000000%" in text
    assert "数据库当期样本 4 家" in text and "比率有效 3 家，比率缺值 1 家" in text
    assert "题目要求 5 家" in text and "不能冒充" in text
    assert render_quarter_chart(plan, result) is None
    result["sample_count"] = 10
    assert "取回数据不完整" in render_quarter_result(plan, result)


def test_quarter_mean_source_sql_keeps_compile_whitelist_and_return_limit() -> None:
    metric = _mean_plan()
    schema = {"balance_sheet": dict.fromkeys([
        "stock_code", "stock_abbr", "report_year", "report_period", *metric["standard_fields"],
    ], "numeric")}
    rag = SimpleNamespace(
        config=SimpleNamespace(AGENT_FEW_SHOT_MODE="none"),
        llm_generator=SimpleNamespace(client=Mock()),
    )
    with patch("tools.sql_validator.compile_check", return_value="") as compile_check:
        sql, errors = _generate_sql(rag, "2024年第三季度5家公司的资产负债率均值", schema, object(), 0, metric)
    assert sql and not errors and sql.count("LIMIT 100") == 2
    assert "COUNT(*) AS _sample_count" in sql and "AVG(" not in sql
    compile_check.assert_called_once()
    rag.llm_generator.client.chat.completions.create.assert_not_called()
    del schema["balance_sheet"]["asset_total_assets"]
    with patch("tools.sql_validator.compile_check") as compile_check:
        sql, errors = _generate_sql(rag, "2024年第三季度资产负债率均值", schema, object(), 0, metric)
    assert not sql and errors
    compile_check.assert_not_called()


def test_unsupported_calculation_is_not_misreported_as_retried_sql_format_failure() -> None:
    from tools.native_financial import _gen_stats, _sql_failure_reply

    metric = _metric_plan()
    metric["calculation"] = {"kind": "rank"}
    sql, errors = _generate_sql(SimpleNamespace(), "2024年第三季度收入排名", {}, None, 2, metric)
    assert not sql and _gen_stats().last()["reason"] == "unsupported_quarter_calculation"
    reply, _ = _sql_failure_reply(errors)
    assert "未执行SQL" in reply and "格式校验" not in reply and "已自动重试" not in reply


def test_missing_metric_plan_does_not_silently_return_cumulative_values() -> None:
    rag = SimpleNamespace(config=SimpleNamespace(
        MYSQL_USER="rag_reader", MYSQL_HOST="unused", MYSQL_PASSWORD="unused", MYSQL_DATABASE="unused"
    ))
    with (
        patch("tools.native_financial._load_schema_conn", return_value=({}, object())),
        patch("pymysql.connect"),
        patch("tools.typo_normalizer.load_company_abbrs", return_value=[]),
        patch("tools.native_financial._standardize_metrics", return_value=None),
        patch("tools.native_financial._generate_sql") as generate,
    ):
        result = native_financial_query(rag, "2024年第三季度营业收入")
    generate.assert_not_called()
    assert "未能可靠识别单季指标" in result


def _comparison_database() -> sqlite3.Connection:
    """用累计毛利率与单季毛利率明显不同的合成数据检验期间计算。"""
    connection = sqlite3.connect(":memory:")
    connection.executescript("""
        CREATE TABLE income_sheet (
            stock_code TEXT, stock_abbr TEXT, report_year INTEGER, report_period TEXT,
            total_operating_revenue NUMERIC, operating_expense_cost_of_sales NUMERIC
        );
        INSERT INTO income_sheet VALUES
            ('001', '甲', 2022, 'Q3', 1000, 600), ('001', '甲', 2022, 'HY', 600, 400),
            ('001', '甲', 2023, 'Q3', 1500, 700), ('001', '甲', 2023, 'HY', 1000, 500);
    """)
    return connection


def test_single_quarter_yoy_uses_prior_year_differences_and_preserves_units() -> None:
    metric = _metric_plan()
    metric["standard_fields"] += ["operating_revenue_yoy_growth"]
    plan = build_quarter_plan("2023年第三季度营业收入及同比", metric)
    with _comparison_database() as connection:
        raw = _execute_sql(connection, quarter_source_sql(plan))
    result = evaluate_quarter_rows(plan, raw)
    assert plan["source_years"] == [2022, 2023]
    assert result["matched"][0]["total_operating_revenue"] == Decimal("500")
    assert result["matched"][0]["operating_revenue_yoy_growth"] == Decimal("25")
    assert len(result["matched"]) == 1
    text = render_quarter_result(plan, result)
    assert "0.05（500万元）" in text
    assert "25.000000" in text
    assert "Q3=1500万元，HY=1000万元" in text
    assert "条公司-期间原料" in text


def test_same_quarter_margin_comparison_recomputes_from_income_and_cost() -> None:
    metric = _metric_plan()
    metric["standard_fields"] = ["gross_profit_margin"]
    metric["calculation"] = {"kind": "compare"}
    plan = build_quarter_plan("2022年第三季度和2023年第3季度销售毛利率变化", metric)
    with _comparison_database() as connection:
        raw = _execute_sql(connection, quarter_source_sql(plan))
    result = evaluate_quarter_rows(plan, raw)
    assert [row["gross_profit_margin"] for row in result["matched"]] == [Decimal(50), Decimal(60)]
    assert "gross_profit_margin" not in quarter_source_sql(plan)
    text = render_quarter_result(plan, result)
    assert "+10.000000 个百分点" in text
    assert "营业成本不等同于原材料成本" in text
    assert "其他期间展望只作背景" in text


def test_bounded_single_quarter_history_accepts_null_model_year_without_changing_plan() -> None:
    metric = _metric_plan()
    metric["standard_fields"] = [
        "gross_profit_margin", "total_operating_revenue", "operating_expense_cost_of_sales",
    ]
    metric["calculation"] = {"kind": "multi_period_history"}
    metric["time_grain"] = {"mode": "single", "report_year": None, "report_period": "Q3"}
    original = json.loads(json.dumps(metric))
    plan = build_quarter_plan("合成公司2022-2023年第三季度销售毛利率变化", metric)
    assert plan["years"] == plan["source_years"] == [2022, 2023]
    assert metric == original
    with _comparison_database() as connection:
        raw = _execute_sql(connection, quarter_source_sql(plan))
    result = evaluate_quarter_rows(plan, raw)
    assert [row["gross_profit_margin"] for row in result["matched"]] == [Decimal(50), Decimal(60)]
    assert "+10.000000 个百分点" in render_quarter_result(plan, result)


def test_quarter_history_includes_intermediate_years_in_explicit_range() -> None:
    metric = _metric_plan()
    metric["calculation"] = {"kind": "multi_period_history"}
    plan = build_quarter_plan("2021年至2024年第三季度营业收入变化", metric)
    assert plan["years"] == [2021, 2022, 2023, 2024]
    assert "IN (2021,2022,2023,2024)" in quarter_source_sql(plan)


@pytest.mark.parametrize(("question", "mode", "period"), [
    ("2023年第三季度毛利率", "single", "Q3"),
    ("2022-2023年第三季度毛利率", "full_history", "Q3"),
    ("2022-2023年第三季度毛利率", "single", "FY"),
    ("历年第三季度毛利率", "full_history", "Q3"),
    ("2022-2023年前三季度累计毛利率", "single", "Q3"),
])
def test_unbounded_or_inconsistent_history_plan_is_not_enabled(
    question: str, mode: str, period: str,
) -> None:
    metric = _metric_plan()
    metric["calculation"] = {"kind": "multi_period_history"}
    metric["standard_fields"] = ["gross_profit_margin"]
    metric["time_grain"] = {"mode": mode, "report_year": None, "report_period": period}
    assert build_quarter_plan(question, metric) is None


def test_history_margin_missing_previous_cumulative_period_stays_unknown() -> None:
    metric = _metric_plan()
    metric["standard_fields"] = ["gross_profit_margin"]
    metric["calculation"] = {"kind": "multi_period_history"}
    plan = build_quarter_plan("2022-2023年第三季度销售毛利率变化", metric)
    with _comparison_database() as connection:
        connection.execute("DELETE FROM income_sheet WHERE report_year=2022 AND report_period='HY'")
        raw = _execute_sql(connection, quarter_source_sql(plan))
    result = evaluate_quarter_rows(plan, raw)
    assert result["unknown"][0]["gross_profit_margin"] is None
    assert result["matched"][0]["gross_profit_margin"] == Decimal(60)
    text = render_quarter_result(plan, result)
    assert "原料缺失" in text and "+10.000000 个百分点" not in text


def test_bounded_history_source_sql_still_passes_limit_whitelist_and_compile_gates() -> None:
    metric = _metric_plan()
    metric["standard_fields"] = ["gross_profit_margin"]
    metric["calculation"] = {"kind": "multi_period_history"}
    rag = SimpleNamespace(config=SimpleNamespace(AGENT_FEW_SHOT_MODE="none"))
    schema = {"income_sheet": dict.fromkeys((
        "stock_code", "stock_abbr", "report_year", "report_period",
        "total_operating_revenue", "operating_expense_cost_of_sales",
    ), "numeric")}
    question = "2022-2023年第三季度销售毛利率变化"
    with patch("tools.sql_validator.compile_check", return_value="") as compile_check:
        sql, errors = _generate_sql(rag, question, schema, object(), 0, metric)
    assert sql and not errors and sql.count("LIMIT 100") == 2
    compile_check.assert_called_once()
    del schema["income_sheet"]["operating_expense_cost_of_sales"]
    with patch("tools.sql_validator.compile_check") as compile_check:
        sql, errors = _generate_sql(rag, question, schema, object(), 0, metric)
    assert not sql and errors
    compile_check.assert_not_called()


@pytest.mark.parametrize(("baseline", "current", "expected"), [
    (100, 120, Decimal("20")),
    (100, 0, Decimal("-100")),
    (0, 120, None),
    (-100, 120, None),
    (None, 120, None),
    (100, None, None),
])
def test_yoy_missing_zero_negative_base_never_falls_back_to_cumulative(
    baseline: int | None, current: int | None, expected: Decimal | None,
) -> None:
    plan = build_quarter_plan("2023年第一季度营业收入同比", _metric_plan())
    raw = [
        {"stock_code": "001", "stock_abbr": "甲", "report_year": year, "report_period": "Q1",
         "total_operating_revenue__current": value}
        for year, value in ((2022, baseline), (2023, current))
    ] + [{"_sample_count": 2}]
    result = evaluate_quarter_rows(plan, raw)
    row = (result["matched"] + result["unknown"])[0]
    assert row["operating_revenue_yoy_growth"] == expected
    assert bool(result["unknown"]) == (expected is None)


def test_absent_prior_year_is_unknown_not_silently_excluded() -> None:
    plan = build_quarter_plan("2023年第一季度收入同比", _metric_plan())
    result = evaluate_quarter_rows(plan, [{
        "stock_code": "001", "stock_abbr": "甲", "report_year": 2023, "report_period": "Q1",
        "total_operating_revenue__current": 100,
    }, {"_sample_count": 1}])
    assert len(result["unknown"]) == 1
    assert "不用累计同比替代" in render_quarter_result(plan, result)


@pytest.mark.parametrize(("revenue", "cost"), [(0, 5), (-10, 5), (10, None), (None, 5)])
def test_margin_invalid_input_remains_unknown(revenue: int | None, cost: int | None) -> None:
    metric = _metric_plan()
    metric["standard_fields"] = ["gross_profit_margin"]
    plan = build_quarter_plan("2023年第一季度毛利率", metric)
    result = evaluate_quarter_rows(plan, [{
        "stock_code": "001", "stock_abbr": "甲", "report_year": 2023, "report_period": "Q1",
        "total_operating_revenue__current": revenue, "operating_expense_cost_of_sales__current": cost,
    }, {"_sample_count": 1}])
    assert result["unknown"][0]["gross_profit_margin"] is None
    assert "原料缺失" in render_quarter_result(plan, result)


@pytest.mark.parametrize("question", [
    "2023年第三季度收入排名",
    "2022年第三季度和2023年第三季度收入排名",
    "2023年第三季度收入环比",
])
def test_unhandled_explicit_quarter_never_uses_freeform_llm_sql(question: str) -> None:
    metric = _metric_plan()
    metric["calculation"] = {"kind": "rank"}
    rag = SimpleNamespace(llm_generator=SimpleNamespace(client=Mock()))
    sql, errors = _generate_sql(rag, question, {}, None, 2, metric)
    assert not sql and "不能回退累计值" in errors[0]
    rag.llm_generator.client.chat.completions.create.assert_not_called()


def test_derived_quarter_sql_keeps_field_whitelist_and_compile_gate() -> None:
    metric = _metric_plan()
    metric["standard_fields"] = ["gross_profit_margin"]
    rag = SimpleNamespace(config=SimpleNamespace(AGENT_FEW_SHOT_MODE="none"))
    schema = {"income_sheet": dict.fromkeys((
        "stock_code", "stock_abbr", "report_year", "report_period",
        "total_operating_revenue", "operating_expense_cost_of_sales",
    ), "numeric")}
    with patch("tools.sql_validator.compile_check", return_value="") as compile_check:
        sql, errors = _generate_sql(
            rag, "2022年第三季度和2023年第三季度毛利率", schema, object(), 0, metric,
        )
    assert sql and not errors and sql.count("LIMIT 100") == 2
    compile_check.assert_called_once()
    del schema["income_sheet"]["operating_expense_cost_of_sales"]
    with patch("tools.sql_validator.compile_check") as compile_check:
        sql, errors = _generate_sql(rag, "2023年第三季度毛利率", schema, object(), 0, metric)
    assert not sql and errors
    compile_check.assert_not_called()


def test_unrequested_period_in_source_is_rejected() -> None:
    plan = build_quarter_plan("2023年第三季度收入", _metric_plan())
    with pytest.raises(ValueError, match="计划外期间"):
        evaluate_quarter_rows(plan, [
            {"stock_code": "001", "report_year": 2023, "report_period": "HY"},
            {"_sample_count": 1},
        ])


def test_quarter_chart_uses_derived_values_not_nested_cumulative_sources() -> None:
    plan = build_quarter_plan("2024年第三季度查询", _metric_plan(True))
    with _database() as connection:
        raw = _execute_sql(connection, quarter_source_sql(plan))
    result = evaluate_quarter_rows(plan, raw)
    chart = render_quarter_chart(plan, result)
    assert chart["xAxis"]["data"] == ["甲 2024Q3"]
    assert chart["series"][0]["data"] == [25.0]
    assert chart["series"][1]["data"] == [20.0]
    assert chart["series"][1]["yAxisIndex"] == 1
    assert chart["series"][2]["data"] == [0.1]
    assert chart["yAxis"][0]["name"] == "金额（亿元）"
    assert chart["yAxis"][1]["name"] == "百分比（%）"


def test_quarter_chart_keeps_all_companies_and_correct_yuan_exception() -> None:
    metric = _metric_plan()
    metric["standard_fields"] = ["net_cash_flow"]
    plan = build_quarter_plan("2024年第一季度净现金流量", metric)
    raw = [
        {"stock_code": f"{index:06}", "stock_abbr": f"甲{index}", "report_year": 2024,
         "report_period": "Q1", "net_cash_flow__current": Decimal("200000000")}
        for index in range(73)
    ] + [{"_sample_count": 73}]
    chart = render_quarter_chart(plan, evaluate_quarter_rows(plan, raw))
    assert len(chart["xAxis"]["data"]) == len(chart["series"][0]["data"]) == 73
    assert chart["series"][0]["data"] == [2.0] * 73
    assert render_quarter_chart(plan, {"matched": []}) is None


def test_margin_yoy_means_percentage_points_not_cumulative_percentage_subtraction() -> None:
    metric = _metric_plan()
    metric["standard_fields"] = ["gross_profit_margin"]
    plan = build_quarter_plan("2023年第三季度毛利率同比变化", metric)
    assert plan["years"] == [2022, 2023]
    with _comparison_database() as connection:
        raw = _execute_sql(connection, quarter_source_sql(plan))
    result = evaluate_quarter_rows(plan, raw)
    assert "+10.000000 个百分点" in render_quarter_result(plan, result)
    assert render_quarter_chart(plan, result)["series"][0]["data"] == [50.0, 60.0]


def test_native_quarter_output_does_not_call_llm_for_analysis_or_chart() -> None:
    rag = SimpleNamespace(config=SimpleNamespace(
        MYSQL_USER="rag_reader", MYSQL_HOST="unused", MYSQL_PASSWORD="unused", MYSQL_DATABASE="unused"
    ))
    metric = _metric_plan()
    plan = build_quarter_plan("2024年第三季度营业收入", metric)
    with _database() as connection:
        raw = _execute_sql(connection, quarter_source_sql(plan))
    with (
        patch("tools.native_financial._load_schema_conn", return_value=({}, object())),
        patch("pymysql.connect"),
        patch("tools.typo_normalizer.load_company_abbrs", return_value=[]),
        patch("tools.native_financial._standardize_metrics", return_value=metric),
        patch("tools.native_financial._generate_sql", return_value=("SELECT safe_source", [])),
        patch("tools.native_financial._execute_sql", return_value=raw),
        patch("tools.native_financial._generate_analysis") as analysis,
        patch("tools.native_financial._generate_chart") as chart,
    ):
        result = json.loads(native_financial_query(rag, "2024年第三季度营业收入"))
    analysis.assert_not_called()
    chart.assert_not_called()
    assert result["chart_json"]["series"][0]["data"] == [25.0, 10.0]
    assert "250000万元" in result["content"]
    assert result["calculation_contract"]["version"] == "single_quarter_v1"
    assert result["calculation_contract"]["unavailable_values"] == [
        {"report_year": 2024, "fields": ["total_operating_revenue"]},
    ]


def test_native_margin_contract_records_unavailable_year_and_metric() -> None:
    rag = SimpleNamespace(config=SimpleNamespace(
        MYSQL_USER="rag_reader", MYSQL_HOST="unused", MYSQL_PASSWORD="unused", MYSQL_DATABASE="unused",
    ))
    metric = _metric_plan()
    metric["standard_fields"] = ["gross_profit_margin"]
    metric["calculation"] = {"kind": "compare"}
    question = "2022-2023年第三季度毛利率变化"
    plan = build_quarter_plan(question, metric)
    with _comparison_database() as connection:
        connection.execute("DELETE FROM income_sheet WHERE report_year=2022 AND report_period='HY'")
        raw = _execute_sql(connection, quarter_source_sql(plan))
    with (
        patch("tools.native_financial._load_schema_conn", return_value=({}, object())),
        patch("pymysql.connect"),
        patch("tools.typo_normalizer.load_company_abbrs", return_value=[]),
        patch("tools.native_financial._standardize_metrics", return_value=metric),
        patch("tools.native_financial._generate_sql", return_value=("SELECT safe_source", [])),
        patch("tools.native_financial._execute_sql", return_value=raw),
    ):
        result = json.loads(native_financial_query(rag, question))
    assert result["calculation_contract"]["unavailable_values"] == [
        {"report_year": 2022, "fields": ["gross_profit_margin"]},
    ]
    assert "60.000000" in result["content"]
    assert "2022年较" not in result["content"]


@pytest.mark.parametrize("missing_plan", [True, False])
def test_native_financial_failure_has_explicit_stage_and_no_execution(
    missing_plan: bool,
) -> None:
    rag = SimpleNamespace(config=SimpleNamespace(
        MYSQL_USER="rag_reader", MYSQL_HOST="unused", MYSQL_PASSWORD="unused", MYSQL_DATABASE="unused",
    ))
    with (
        patch("tools.native_financial._load_schema_conn", return_value=({}, object())),
        patch("pymysql.connect"),
        patch("tools.typo_normalizer.load_company_abbrs", return_value=[]),
        patch("tools.native_financial._standardize_metrics", return_value=None if missing_plan else _metric_plan()),
        patch("tools.native_financial._generate_sql", return_value=("", ["单季期间/指标计算契约未支持"])),
        patch("tools.native_financial._execute_sql") as execute,
    ):
        result = json.loads(native_financial_query(rag, "2024年第三季度营业收入"))
    assert result["execution_error"] == {
        "version": "financial_execution_error_v1",
        "stage": "metric_standardization" if missing_plan else "sql_generation",
    }
    assert result["content"] and result["sql"] == ""
    execute.assert_not_called()


def test_financial_connection_failure_does_not_expose_driver_details() -> None:
    rag = SimpleNamespace(config=SimpleNamespace(
        MYSQL_USER="rag_reader", MYSQL_HOST="unused", MYSQL_PASSWORD="unused", MYSQL_DATABASE="unused",
    ))
    with (
        patch("tools.native_financial._load_schema_conn", return_value=({}, object())),
        patch("pymysql.connect", side_effect=RuntimeError("driver-private-detail")),
    ):
        result = json.loads(native_financial_query(rag, "2024年第三季度营业收入"))
    assert result["execution_error"]["stage"] == "database_connection"
    assert "MySQL 连接失败" in result["content"]
    assert "driver-private-detail" not in json.dumps(result)


def test_cached_quarter_result_keeps_calculation_contract() -> None:
    cache = Mock()
    cache.get.return_value = None
    rag = SimpleNamespace(query_cache=cache, config=SimpleNamespace(
        MYSQL_USER="rag_reader", MYSQL_HOST="unused", MYSQL_PASSWORD="unused", MYSQL_DATABASE="unused"
    ))
    metric = _metric_plan()
    plan = build_quarter_plan("2024年第三季度营业收入", metric)
    with _database() as connection:
        raw = _execute_sql(connection, quarter_source_sql(plan))
    with (
        patch("tools.native_financial._load_schema_conn", return_value=({}, object())),
        patch("pymysql.connect"),
        patch("tools.typo_normalizer.load_company_abbrs", return_value=[]),
        patch("tools.native_financial._standardize_metrics", return_value=metric),
        patch("tools.native_financial._generate_sql", return_value=("SELECT safe_source", [])) as generate,
        patch("tools.native_financial._execute_sql", return_value=raw),
    ):
        first = json.loads(native_financial_query(rag, "2024年第三季度营业收入"))
        cache.get.return_value = cache.set.call_args.args[1]
        second = json.loads(native_financial_query(rag, "2024年第三季度营业收入"))
    generate.assert_called_once()
    assert first["calculation_contract"] == second["calculation_contract"]
    assert first["content"] == second["content"]
    assert first["chart_json"] == second["chart_json"]


def _cash_profit_metric() -> dict:
    """构造合成的闭区间分组计划，不读取题库或金标。"""
    return {
        "standard_fields": ["operating_cf_net_amount", "net_profit"],
        "time_grain": {"mode": "single", "report_year": 2021, "report_period": "Q3"},
        "calculation": {
            "kind": "cash_profit_groups",
            "ratio_range": {"lower": 0.7, "upper": 1.3, "inclusive": True},
        },
        "filter_terms": {"scope": "all"},
    }


def _cash_profit_rows() -> list[dict]:
    """生成含两个闭区间边界、偏离、负利润、零利润和缺原料的六家公司。"""
    rows = []
    for index, cash, profit in (
        (1, 70, 100), (2, 130, 100), (3, 150, 100),
        (4, -100, -100), (5, 100, 0), (6, None, 100),
    ):
        rows.append({
            "stock_code": f"{index:06}", "stock_abbr": f"合成公司{index}",
            "report_year": 2021, "report_period": "Q3",
            "operating_cf_net_amount__current": cash + 200 if cash is not None else None,
            "operating_cf_net_amount__previous": 200,
            "net_profit__current": profit + 200, "net_profit__previous": 200,
            "asset_liability_ratio__current": 20 if index == 1 else (None if index == 2 else 40),
            "asset_accounts_receivable__current": 100,
            "asset_inventory__current": 200,
            "asset_total_assets__current": 0 if index == 2 else 1000,
        })
    return rows + [{"_sample_count": 6}]


_RATIO_QUESTION = "2021年第三季度经营现金流净额/净利润比值在0.7-1.3之间的公司与偏离公司资产质量对比"


def test_cash_profit_groups_difference_first_closed_interval_and_negative_isolation() -> None:
    plan = build_quarter_plan(_RATIO_QUESTION, _cash_profit_metric())
    result = evaluate_quarter_rows(plan, _cash_profit_rows())
    assert {key: len(rows) for key, rows in result["cash_profit_groups"].items()} == {
        "positive_in": 2, "positive_out": 1, "negative": 1, "zero": 1, "missing": 1,
    }
    assert [row["cash_profit_ratio"] for row in result["matched"]] == [Decimal("0.7"), Decimal("1.3")]
    assert result["cash_profit_groups"]["negative"][0]["cash_profit_ratio"] == 1
    assert result["cash_profit_groups"]["zero"][0]["cash_profit_ratio"] is None
    assert result["profit_basis"] == "unverified_not_consolidated"
    assert result["semantic_pending_count"] == result["sample_count"] == 6
    assert result["consolidated_verified_count"] == 0


def test_cash_profit_proxies_use_own_valid_denominators_without_changing_ratio_groups() -> None:
    plan = build_quarter_plan(_RATIO_QUESTION, _cash_profit_metric())
    result = evaluate_quarter_rows(plan, _cash_profit_rows())
    statistics = result["group_statistics"]["positive_in"]
    assert statistics["asset_liability_ratio"] == {
        "mean": Decimal(20), "median": Decimal(20), "valid_n": 1, "missing_n": 1,
    }
    assert statistics["receivable_to_assets_pct"]["mean"] == Decimal(10)
    assert statistics["inventory_to_assets_pct"]["median"] == Decimal(20)
    assert statistics["inventory_to_assets_pct"]["valid_n"] == 1
    assert statistics["inventory_to_assets_pct"]["missing_n"] == 1
    assert len(result["matched"]) == 2


def test_cash_profit_source_sql_fetches_all_groups_and_preserves_security_gates(caplog: pytest.LogCaptureFixture) -> None:
    metric = _cash_profit_metric()
    plan = build_quarter_plan(_RATIO_QUESTION, metric)
    sql = quarter_source_sql(plan)
    assert "LEFT JOIN income_sheet t1p" in sql
    assert "LEFT JOIN cash_flow_sheet" in sql
    assert "LEFT JOIN balance_sheet" in sql
    assert "BETWEEN" not in sql.upper() and " / " not in sql
    assert "t1p.report_period='HY'" in sql
    schema = {
        table: dict.fromkeys((
            "stock_code", "stock_abbr", "report_year", "report_period", *fields,
        ), "numeric")
        for table, fields in {
            "income_sheet": ["net_profit"],
            "cash_flow_sheet": ["operating_cf_net_amount"],
            "balance_sheet": [
                "asset_liability_ratio", "asset_accounts_receivable", "asset_inventory", "asset_total_assets",
            ],
        }.items()
    }
    rag = SimpleNamespace(config=SimpleNamespace(AGENT_FEW_SHOT_MODE="none"))
    with patch("tools.sql_validator.compile_check", return_value="") as compile_check:
        generated, errors = _generate_sql(rag, _RATIO_QUESTION, schema, object(), 0, metric)
    assert not errors and generated.count("LIMIT 100") == 2
    compile_check.assert_called_once()
    assert "字段差异（审计）" not in caplog.text
    del schema["income_sheet"]["net_profit"]
    with patch("tools.sql_validator.compile_check") as compile_check:
        generated, errors = _generate_sql(rag, _RATIO_QUESTION, schema, object(), 0, metric)
    assert not generated and errors
    compile_check.assert_not_called()


def test_cash_profit_sql_executes_complete_population_and_left_joins_missing_prior() -> None:
    plan = build_quarter_plan(_RATIO_QUESTION, _cash_profit_metric())
    with sqlite3.connect(":memory:") as connection:
        connection.executescript("""
            CREATE TABLE income_sheet (
                stock_code TEXT, stock_abbr TEXT, report_year INTEGER, report_period TEXT, net_profit NUMERIC
            );
            CREATE TABLE cash_flow_sheet (
                stock_code TEXT, report_year INTEGER, report_period TEXT, operating_cf_net_amount NUMERIC
            );
            CREATE TABLE balance_sheet (
                stock_code TEXT, report_year INTEGER, report_period TEXT,
                asset_liability_ratio NUMERIC, asset_accounts_receivable NUMERIC,
                asset_inventory NUMERIC, asset_total_assets NUMERIC
            );
        """)
        for row in _cash_profit_rows()[:-1]:
            for period, suffix in (("Q3", "current"), ("HY", "previous")):
                connection.execute("INSERT INTO income_sheet VALUES (?, ?, ?, ?, ?)", (
                    row["stock_code"], row["stock_abbr"], 2021, period, row[f"net_profit__{suffix}"],
                ))
                if row["stock_code"] != "000006" or period == "Q3":
                    connection.execute("INSERT INTO cash_flow_sheet VALUES (?, ?, ?, ?)", (
                        row["stock_code"], 2021, period, row[f"operating_cf_net_amount__{suffix}"],
                    ))
            connection.execute("INSERT INTO balance_sheet VALUES (?, ?, ?, ?, ?, ?, ?)", (
                row["stock_code"], 2021, "Q3", row["asset_liability_ratio__current"],
                row["asset_accounts_receivable__current"], row["asset_inventory__current"],
                row["asset_total_assets__current"],
            ))
        raw = _execute_sql(connection, quarter_source_sql(plan))
    result = evaluate_quarter_rows(plan, raw)
    assert result["sample_count"] == result["returned_count"] == 6
    assert len(result["matched"]) == 2 and len(result["unknown"]) == 1
    assert result["unknown"][0]["stock_code"] == "000006"
    assert result["unknown"][0]["operating_cf_net_amount"] is None


@pytest.mark.parametrize("change", [
    {"kind": "raw"},
    {"kind": "cash_profit_groups", "ratio_range": {"lower": 0.8, "upper": 1.2, "inclusive": True}},
    {"kind": "cash_profit_groups", "ratio_range": {"lower": 0.7, "upper": 1.3, "inclusive": False}},
    {"kind": "cash_profit_groups", "ratio_range": {"lower": "NaN", "upper": 1.3, "inclusive": True}},
])
def test_cash_profit_plan_rejects_invented_or_unsupported_intervals(change: dict) -> None:
    metric = _cash_profit_metric()
    metric["calculation"] = change
    assert build_quarter_plan(_RATIO_QUESTION, metric) is None


@pytest.mark.parametrize("term", ["应收账款周转率", "存货周转天数", "开区间", "不含边界"])
def test_cash_profit_does_not_silently_replace_explicit_unsupported_semantics(term: str) -> None:
    assert build_quarter_plan(_RATIO_QUESTION + term, _cash_profit_metric()) is None


def test_cash_profit_missing_sources_never_become_false_negative_or_empty_group_mean() -> None:
    plan = build_quarter_plan(_RATIO_QUESTION, _cash_profit_metric())
    rows = _cash_profit_rows()[5:]
    rows[0]["net_profit__previous"] = None
    rows[-1]["_sample_count"] = 1
    result = evaluate_quarter_rows(plan, rows)
    assert len(result["unknown"]) == 1 and result["unknown"][0]["net_profit"] is None
    for summary in result["group_statistics"]["positive_out"].values():
        assert summary == {"mean": None, "median": None, "valid_n": 0, "missing_n": 0}
    with pytest.raises(ValueError, match="小于明细"):
        evaluate_quarter_rows(plan, rows[:-1] + [{"_sample_count": 0}])


def test_cash_profit_report_keeps_every_group_and_semantic_pending_and_truncation() -> None:
    plan = build_quarter_plan(_RATIO_QUESTION, _cash_profit_metric())
    raw = _cash_profit_rows()
    raw[-1]["_sample_count"] = 106
    result = evaluate_quarter_rows(plan, raw)
    text = render_quarter_result(plan, result)
    assert all(f"合成公司{index}" in text for index in range(1, 7))
    assert "闭区间[0.7, 1.3]" in text and "缺失N" in text
    assert "合并口径已认证0家，口径待核106家" in text
    assert "不表示没有满足条件的公司" in text
    assert "100家未取回" in text and "不能声称完整" in text
    assert "不得把归母当作合并净利润" in text
    assert render_quarter_chart(plan, result) is None


def test_native_cash_profit_keeps_partial_business_contract_without_model_rewrite() -> None:
    rag = SimpleNamespace(config=SimpleNamespace(
        MYSQL_USER="rag_reader", MYSQL_HOST="unused", MYSQL_PASSWORD="unused", MYSQL_DATABASE="unused",
    ))
    with (
        patch("tools.native_financial._load_schema_conn", return_value=({}, object())),
        patch("pymysql.connect"),
        patch("tools.typo_normalizer.load_company_abbrs", return_value=[]),
        patch("tools.native_financial._standardize_metrics", return_value=_cash_profit_metric()),
        patch("tools.native_financial._generate_sql", return_value=("SELECT safe_source", [])),
        patch("tools.native_financial._execute_sql", return_value=_cash_profit_rows()),
        patch("tools.native_financial._generate_analysis") as analysis,
        patch("tools.native_financial._generate_chart") as chart,
    ):
        result = json.loads(native_financial_query(rag, _RATIO_QUESTION))
    analysis.assert_not_called()
    chart.assert_not_called()
    assert result["chart_json"] is None
    assert result["calculation_contract"]["version"] == "single_quarter_v1"
    assert result["calculation_contract"]["business_complete"] is False
    assert result["calculation_contract"]["profit_basis"] == "unverified_not_consolidated"
    assert "候选" in result["content"] and "负利润" in result["content"]
