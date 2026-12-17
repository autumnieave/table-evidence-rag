"""来源认证的纯离线边界测试：合成清单不读取本地财报或评测答案。"""

from copy import deepcopy
from decimal import Decimal
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tools.financial_facts import cumulative_profit_plan, money_source_sql, render_money_facts
from tools.financial_quarter import build_quarter_plan, evaluate_quarter_rows, render_quarter_result
from tools.financial_sources import load_financial_sources, verify_profit_source
from tools.native_financial import native_financial_query


def _record(period: str = "Q3", value: str = "100.00") -> dict:
    """构造独立于真实公司及评测题的累计利润来源。"""
    return {
        "table": "income_sheet", "field": "net_profit",
        "stock_code": "000001", "report_year": 2022, "report_period": period,
        "value": value, "scope": "consolidated_net_profit", "period_basis": "year_to_date",
        "source_sha256": "a" * 64, "physical_page_1based": 2,
        "source_path": "synthetic.pdf", "cross_period_certified": False,
    }


def _manifest() -> dict:
    """生成两期合成来源；不提供任何跨期认证。"""
    return {
        "version": "financial_source_v1", "snapshot_sha256": "b" * 64,
        "records": [_record(), _record("HY", "40.00")],
        "cross_period_certifications": [],
    }


def _config(tmp_path: Path, manifest: dict) -> SimpleNamespace:
    """写入临时目录并由精确字节计算独立配置指纹。"""
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return SimpleNamespace(
        FINANCIAL_SOURCE_MANIFEST_PATH=str(path),
        FINANCIAL_SOURCE_MANIFEST_SHA256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def test_source_manifest_requires_explicit_path_and_pinned_hash(tmp_path: Path) -> None:
    with patch("tools.financial_sources.Path.read_bytes") as read:
        assert load_financial_sources(SimpleNamespace()) is None
        read.assert_not_called()
    config = _config(tmp_path, _manifest())
    assert load_financial_sources(config) == _manifest()
    config.FINANCIAL_SOURCE_MANIFEST_SHA256 = "c" * 64
    assert load_financial_sources(config) is None


@pytest.mark.parametrize(("field", "value"), [
    ("scope", "parent_profit"), ("table", "core_performance_indicators_sheet"),
    ("value", "NaN"), ("source_sha256", "bad"), ("report_period", "Q2"),
    ("report_year", True), ("stock_code", "1"), ("physical_page_1based", 0),
    ("period_basis", "single_quarter"),
])
def test_malformed_source_cannot_certify_any_row(tmp_path: Path, field: str, value: object) -> None:
    manifest = _manifest()
    manifest["records"][0][field] = value
    assert load_financial_sources(_config(tmp_path, manifest)) is None


def test_duplicate_source_identity_fails_closed(tmp_path: Path) -> None:
    manifest = _manifest()
    manifest["records"].append(deepcopy(manifest["records"][0]))
    assert load_financial_sources(_config(tmp_path, manifest)) is None


@pytest.mark.parametrize(("field", "value"), [
    ("stock_code", "000002"), ("report_year", 2021), ("report_period", "FY"),
    ("net_profit", "100.01"), ("net_profit", None), ("net_profit", "Infinity"),
])
def test_live_key_or_value_drift_cannot_reuse_certification(field: str, value: object) -> None:
    row = {"stock_code": "000001", "report_year": 2022, "report_period": "Q3", "net_profit": "100.00"}
    row[field] = value
    assert verify_profit_source(_manifest(), row, "net_profit", row["net_profit"]) is None


def test_equal_values_do_not_certify_another_table() -> None:
    row = {"stock_code": "000001", "report_year": 2022, "report_period": "Q3"}
    assert verify_profit_source(_manifest(), row, "net_profit", Decimal("100"))
    assert verify_profit_source(_manifest(), row, "net_profit_10k_yuan", Decimal("100")) is None


def test_cumulative_answer_uses_only_verified_profit_label() -> None:
    plan = {
        "standard_fields": ["net_profit", "net_profit_10k_yuan"],
        "time_grain": {"mode": "single", "report_year": 2022, "report_period": "Q3"},
        "calculation": {"kind": "raw"}, "filter_terms": {"company": "甲公司"},
    }
    row = {
        "stock_code": "000001", "stock_abbr": "甲公司", "report_year": 2022, "report_period": "Q3",
        "net_profit": "100.00", "net_profit_10k_yuan": "100.00",
    }
    result = render_money_facts("前三季度净利润", plan, [row], _manifest())
    facts = result["calculation_contract"]["facts"]
    assert facts[0]["source_verification"]["scope"] == "consolidated_net_profit"
    assert "source_verification" not in facts[1]
    assert "合并净利润（累计来源已核）" in result["content"]
    assert "未匹配来源清单" in result["content"]
    plan["standard_fields"] = ["net_profit"]
    row.pop("net_profit_10k_yuan")
    result = render_money_facts("前三季度净利润", plan, [row], _manifest())
    assert "已匹配来源清单和本次SQL原值" in result["content"]
    assert "不代表跨报告差分" in result["content"]


@pytest.mark.parametrize("changed_previous", [False, True])
def test_cumulative_proofs_never_implicitly_certify_quarter_difference(changed_previous: bool) -> None:
    metric = {
        "standard_fields": ["net_profit"],
        "time_grain": {"mode": "single", "report_year": 2022, "report_period": "Q3"},
        "calculation": {"kind": "raw"}, "filter_terms": {"company": "甲公司"},
    }
    plan = build_quarter_plan("2022年第三季度净利润", metric)
    rows = [{
        "stock_code": "000001", "stock_abbr": "甲公司", "report_year": 2022, "report_period": "Q3",
        "net_profit__current": "100.00", "net_profit__previous": "40.01" if changed_previous else "40.00",
    }, {"_sample_count": 1}]
    result = evaluate_quarter_rows(plan, rows, _manifest())
    assert result["profit_source_verified_count"] == (0 if changed_previous else 1)
    proof = result["source_rows"][0]["_profit_source_verification"]["net_profit"]
    assert proof["cross_period_certified"] is False
    assert "尚未认证" in render_quarter_result(plan, result)
    if not changed_previous:
        assert result["profit_basis"] == "consolidated_sources_verified_cross_period_pending"
        assert result["matched"][0]["net_profit"] == Decimal("60")


def test_cash_profit_groups_separate_source_verification_from_quarter_certification() -> None:
    metric = {
        "standard_fields": ["operating_cf_net_amount", "net_profit"],
        "calculation": {"kind": "cash_profit_groups", "ratio_range": {"lower": 0.7, "upper": 1.3, "inclusive": True}},
        "filter_terms": {"scope": "all"},
    }
    plan = build_quarter_plan("2022年第三季度经营现金流净额/净利润比值在0.7-1.3之间", metric)
    rows = [{
        "stock_code": "000001", "stock_abbr": "甲", "report_year": 2022, "report_period": "Q3",
        "net_profit__current": "100.00", "net_profit__previous": "40.00",
        "operating_cf_net_amount__current": "120", "operating_cf_net_amount__previous": "60",
        "asset_total_assets__current": "1000", "asset_accounts_receivable__current": "10",
        "asset_inventory__current": "20", "asset_liability_ratio__current": "30",
    }, {"_sample_count": 1}]
    result = evaluate_quarter_rows(plan, rows, _manifest())
    assert result["profit_source_verified_count"] == 1
    assert result["consolidated_verified_count"] == 0
    assert result["semantic_pending_count"] == 1
    text = render_quarter_result(plan, result)
    assert "1家两期利润原值已匹配" in text
    assert "跨报告合并范围可比性仍未认证" in text
    assert "历史入库规则却要求" not in text


def test_invalid_source_manifest_cannot_replay_previously_certified_cache(tmp_path: Path) -> None:
    config = _config(tmp_path, _manifest())
    config.FINANCIAL_SOURCE_MANIFEST_SHA256 = "c" * 64
    cache = Mock()
    cache.get.return_value = {"content": "不可重放的过期认证"}
    rag = SimpleNamespace(config=config, query_cache=cache)
    with patch("tools.native_financial._load_schema_conn", side_effect=ValueError("offline")):
        result = json.loads(native_financial_query(rag, "合成问题"))
    cache.get.assert_not_called()
    assert "不可重放" not in result["content"]


def test_native_cache_key_changes_with_pinned_source_manifest(tmp_path: Path) -> None:
    config = _config(tmp_path, _manifest())
    cache = Mock()
    cache.get.return_value = {"content": "cached"}
    rag = SimpleNamespace(config=config, query_cache=cache)
    native_financial_query(rag, "合成问题")
    first_key = cache.get.call_args.args[0]
    manifest = _manifest()
    manifest["snapshot_sha256"] = "d" * 64
    rag.config = _config(tmp_path, manifest)
    native_financial_query(rag, "合成问题")
    assert cache.get.call_args.args[0] != first_key


@pytest.mark.parametrize("unit", ["", "，换算为元"])
def test_native_profit_binds_certified_field_and_checks_live_row(tmp_path: Path, unit: str) -> None:
    manifest = _manifest()
    manifest["records"][1].update(value="-12.30", source_path=r"D:\private\example.pdf")
    config = _config(tmp_path, manifest)
    config.MYSQL_USER, config.MYSQL_HOST = "rag_reader", "unused"
    config.MYSQL_PASSWORD, config.MYSQL_DATABASE = "unused", "unused"
    config.AGENT_FEW_SHOT_MODE = "none"
    rag = SimpleNamespace(config=config, query_cache=Mock())
    question = f"查财务库，甲公司（000001）2022年上半年累计合并净利润是多少？原值及原单位{unit}，不用归母净利润替代。"
    row = {
        "stock_code": "000001", "stock_abbr": "甲公司", "report_year": 2022,
        "report_period": "HY", "net_profit": Decimal("-12.30"),
    }
    with (
        patch("tools.native_financial._load_schema_conn", return_value=({"income_sheet": dict.fromkeys(row, "decimal")}, object())),
        patch("pymysql.connect"),
        patch("tools.typo_normalizer.load_company_abbrs", return_value=["甲公司"]),
        patch("tools.native_financial._standardize_metrics") as standardize,
        patch("tools.sql_validator.compile_check", return_value="") as compile_check,
        patch("tools.native_financial._execute_sql", return_value=[row]),
    ):
        result = json.loads(native_financial_query(rag, question))
    rag.query_cache.get.assert_not_called()
    standardize.assert_not_called()
    compile_check.assert_called_once()
    sql = result["sql"]
    assert "FROM income_sheet" in sql and "net_profit_10k_yuan" not in sql
    assert "stock_code='000001'" in sql and "report_year=2022" in sql and "report_period='HY'" in sql
    assert "LIMIT 100" in sql
    assert "-12.30 万元" in result["content"] and ("-123000.00 元" in result["content"]) == bool(unit)
    assert "example.pdf，PDF 第2页" in result["content"] and "private" not in json.dumps(result)
    assert result["calculation_contract"]["facts"][0]["yuan"] == "-123000.00"


@pytest.mark.parametrize("text", [
    "上半年归母净利润", "上半年合并净利润和归母净利润", "第三季度合并净利润", "前三季度合并净利润同比",
    "上半年合并净利润和营业收入", "上半年合并净利润及毛利率", "上半年和前三季度合并净利润",
    "前三季度合并净利润和2021年比较", "上半年合并净利润及000002的情况", "上半年预测合并净利润",
    "上半年合并净利润率", "上半年合并净利润及研报评级", "上半年合并净利润是否高于100万元",
])
def test_other_financial_scopes_keep_existing_planner(text: str) -> None:
    assert cumulative_profit_plan("000001在2022年" + text, _manifest(), []) is None


def test_profit_source_is_bound_before_sql_and_reverified_after_execution() -> None:
    question = "甲公司（000001）2022年前三季度累计合并净利润，不要用归母替代"
    manifest = _manifest()
    for key, value in [
        ("stock_code", "000002"), ("report_period", "FY"), ("report_year", 2021),
        ("scope", "parent_profit"), ("period_basis", "single_quarter"),
    ]:
        other = deepcopy(manifest)
        other["records"][0][key] = value
        with pytest.raises(ValueError, match="认证来源"):
            cumulative_profit_plan(question, other, ["甲公司"])
    with pytest.raises(ValueError, match="认证来源"):
        cumulative_profit_plan(question, None, [])
    plan = cumulative_profit_plan(question, manifest, ["甲公司"])
    row = {
        "stock_code": "000001", "stock_abbr": "甲公司", "report_year": 2022,
        "report_period": "Q3", "net_profit": Decimal("100.00"),
    }
    for change in [
        {"stock_code": "000002"}, {"stock_abbr": "乙公司"}, {"report_period": "HY"},
        {"report_year": 2021}, {"net_profit": "99.99"}, {"net_profit": None}, {"net_profit_10k_yuan": 100},
    ]:
        with pytest.raises(ValueError, match="无法认证"):
            render_money_facts(question, plan, [{**row, **change}], manifest)
    with pytest.raises(ValueError, match="唯一"):
        render_money_facts(question, plan, [row, row], manifest)
    manifest["records"][0].update(table="core_performance_indicators_sheet", field="net_profit_10k_yuan")
    plan = cumulative_profit_plan(question, manifest, [])
    assert "FROM core_performance_indicators_sheet" in money_source_sql(question, plan)
