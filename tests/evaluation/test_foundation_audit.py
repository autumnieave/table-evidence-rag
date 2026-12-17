"""基础审查必须区分缺值、算术差异和真实来源认证，不把诊断当成正确率。"""

import argparse
from copy import deepcopy
from decimal import Decimal
import hashlib
import json
from pathlib import Path

import pytest

from eval.benchmark_runtime import TABLES
from eval.benchmark_runtime import snapshot_tables
import eval.foundation.foundation_audit as foundation_audit
from eval.foundation.foundation_audit import (
    assert_asset_projection, asset_preview_sql, build_asset_preview, inspect_extraction_source,
    inspect_financial_data, inspect_source_identity, numeric, run_audit,
)


def snapshot() -> dict:
    """构造同一虚构公司的四表数据，不读取项目评测答案。"""
    identity = {"stock_code": "123456", "stock_abbr": "样例公司", "report_year": 2025, "report_period": "FY"}
    result = {table: [dict(identity)] for table in TABLES}
    result["balance_sheet"][0].update({
        "asset_total_assets": "100", "liability_total_liabilities": "40",
        "equity_total_equity": "60", "asset_liability_ratio": "40",
    })
    result["income_sheet"][0].update({
        "total_operating_revenue": "100", "operating_expense_cost_of_sales": "60", "net_profit": "8",
    })
    result["core_performance_indicators_sheet"][0].update({
        "total_operating_revenue": "100", "gross_profit_margin": "40", "net_profit_10k_yuan": "7",
    })
    return result


@pytest.mark.parametrize("value", [None, True, False, "NaN", "Infinity", "不是数字"])
def test_invalid_numeric_is_not_zero(value: object) -> None:
    """缺失与非法值不能被补零或计作通过。"""
    assert numeric(value) is None


def test_zero_and_negative_are_real_values() -> None:
    """零资产无定义比率须跳过，但零金额与负利润是合法原值。"""
    data = snapshot()
    data["balance_sheet"][0].update({
        "asset_total_assets": "0", "liability_total_liabilities": "0", "equity_total_equity": "0",
    })
    data["income_sheet"][0]["net_profit"] = "-5"
    result = inspect_financial_data(data)
    assert result["rules"]["balance_assets_equal_liabilities_plus_equity"]["within_tolerance"] == 1
    assert result["rules"]["asset_liability_ratio"]["not_comparable"] == 1
    assert numeric("-5") == Decimal("-5")


def test_missing_fields_are_not_silently_passed() -> None:
    """缺字段应明确未比较，不能复现旧校验器的静默放行语义。"""
    data = snapshot()
    del data["balance_sheet"][0]["equity_total_equity"]
    data["core_performance_indicators_sheet"][0]["gross_profit_margin"] = None
    result = inspect_financial_data(data)
    assert result["rules"]["balance_assets_equal_liabilities_plus_equity"]["not_comparable"] == 1
    assert result["rules"]["cross_table_gross_margin"]["not_comparable"] == 1
    assert result["tables"]["core_performance_indicators_sheet"]["null_counts"]["gross_profit_margin"] == 1


def test_duplicates_do_not_choose_one_row_for_cross_table_comparison() -> None:
    """重复业务键须报告，跨表比较不能任意取第一行。"""
    data = snapshot()
    data["income_sheet"].append(deepcopy(data["income_sheet"][0]))
    result = inspect_financial_data(data)
    assert len(result["tables"]["income_sheet"]["duplicate_business_keys"]) == 1
    assert result["rules"]["cross_table_revenue"]["not_comparable"] == 1


def test_arithmetic_discrepancy_is_review_candidate_not_confirmed_error() -> None:
    """算术差异不能直接升级为原文抽取错误，利润口径也不能强制相等。"""
    data = snapshot()
    data["balance_sheet"][0]["equity_total_equity"] = "50"
    result = inspect_financial_data(data)
    candidate = result["rules"]["balance_assets_equal_liabilities_plus_equity"]["candidates"][0]
    assert candidate["difference"] == "10"
    assert candidate["status"] == "requires_source_review_not_confirmed_error"
    assert len(result["profit_value_differences"]) == 1
    assert "profit" not in result["rules"]
    assert result["diagnostic_policy"]["semantic_accuracy"] is None


def test_missing_table_key_is_coverage_gap() -> None:
    """各表缺期保留覆盖缺口，不构造零行补齐。"""
    data = snapshot()
    data["cash_flow_sheet"] = []
    assert inspect_financial_data(data)["cross_table_missing_keys"][0]["missing_tables"] == ["cash_flow_sheet"]


@pytest.mark.parametrize("tolerance", [Decimal("-1"), Decimal("NaN"), Decimal("Infinity")])
def test_invalid_tolerance_rejected(tolerance: Decimal) -> None:
    """非法阈值不能制造全部通过或无法比较的假象。"""
    with pytest.raises(ValueError, match="tolerances"):
        inspect_financial_data(snapshot(), amount_tolerance=tolerance)


def test_source_hash_and_current_values_are_independent_requirements(tmp_path: Path) -> None:
    """原值相同不能补偿PDF字节变化，认证清单也不能回填缺失数据库记录。"""
    source = tmp_path / "source.pdf"
    source.write_bytes(b"original document")
    manifest = {
        "version": "financial_source_v1", "snapshot_sha256": "a" * 64,
        "records": [{
            "table": "income_sheet", "field": "net_profit", "stock_code": "123456",
            "report_year": 2025, "report_period": "FY", "value": "8",
            "scope": "consolidated_net_profit", "period_basis": "year_to_date",
            "source_path": "source.pdf", "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "physical_page_1based": 1,
        }],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    source.write_bytes(b"changed document")
    data = snapshot()
    result = inspect_source_identity(data, "a" * 64, path, expected, tmp_path)
    assert result["matched_values"] == 1
    assert result["matched_source_files"] == 0
    data["income_sheet"] = []
    assert inspect_source_identity(data, "a" * 64, path, expected, tmp_path)["matched_values"] == 0
    with pytest.raises(ValueError, match="manifest_invalid"):
        inspect_source_identity(data, "a" * 64, path, "b" * 64, tmp_path)


def test_extraction_audit_does_not_import_entrypoint(tmp_path: Path) -> None:
    """含顶层副作用的旧脚本只做AST审查，不能导入以免调用模型或入库。"""
    source = tmp_path / "legacy.py"
    source.write_text(
        'raise RuntimeError("must not execute")\n'
        'instruction = "净利润一律取归属于母公司股东的净利润"\n'
        'class SingleRecordValidator:\n'
        '    def validate(self):\n'
        '        try:\n'
        '            raise ValueError()\n'
        '        except:\n'
        '            pass\n',
        encoding="utf-8",
    )
    result = inspect_extraction_source(source)
    assert len(result["profit_scope_instructions"]) == 1
    assert result["silently_ignored_validation_exceptions"] == [7]


def test_existing_output_rejected_before_reading_inputs() -> None:
    """不得覆盖既有审查原件，也不得为无效参数连接服务。"""
    with pytest.raises(ValueError, match="new_workspace"):
        run_audit(argparse.Namespace(out_dir=str(Path(__file__).resolve().parent)))


@pytest.fixture
def asset_inputs(tmp_path: Path) -> tuple[dict, dict]:
    """三份虚构已核来源仅验证绑定与舍入，绝不连接服务或使用真实财务金标。"""
    data = snapshot()
    data["balance_sheet"] = []
    records = []
    for index in range(3):
        code = str(123456 + index)
        source = tmp_path / f"{code}.pdf"
        source.write_bytes(f"reviewed source {code}".encode())
        data["balance_sheet"].append({
            "stock_code": code, "stock_abbr": "样例公司", "report_year": 2025,
            "report_period": "FY", "asset_total_assets": "101.00",
            "liability_total_liabilities": "40.00", "equity_total_equity": "60.00",
            "asset_liability_ratio": "40.00", "asset_total_assets_yoy_growth": "5.00",
        })
        records.append({
            "key": [code, "2025", "FY"], "company": "样例公司", "diagnostic_kind": "asset",
            "status": "confirmed_amount_precision_loss_relative_to_source_and_decimal_2_storage",
            "source_path": source.name, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "source_values_yuan": [{"value": "1000050", "physical_page_1based": 2}],
            "database_value_10k_yuan": "101.00", "source_converted_10k_yuan": "100.01",
            "review_method": "synthetic fixture",
        })
    return data, {"records": records}


def test_asset_preview_rounds_without_mutating_input_or_claiming_application(
    asset_inputs: tuple[dict, dict], tmp_path: Path,
) -> None:
    """万元半步长按十进制四舍五入，计划与正反SQL均不能宣称写入。"""
    data, review = asset_inputs
    original = deepcopy(data)
    projected, result = build_asset_preview(data, review, tmp_path)
    assert data == original
    assert result["write_status"] == "not_applied"
    assert result["database_writes"] == 0
    assert result["runtime_qualification_issued"] is False
    assert all(row["asset_total_assets"] == "100.01" for row in projected["balance_sheet"])
    assert result["operations"][0]["projected_relations"]["balance_residual_10k_yuan"] == "0.01"
    for reverse in (False, True):
        sql = asset_preview_sql(result["operations"], reverse)
        assert sql.count("UPDATE ") == 3 and sql.endswith("ROLLBACK;\n") and "COMMIT" not in sql
    assert "SET `asset_total_assets`=101.00" in asset_preview_sql(result["operations"], True)
    assert_asset_projection(data, projected, result["operations"])


@pytest.mark.parametrize("failure", [
    "old_value_drift", "duplicate_snapshot_key", "duplicate_review_key", "missing_review",
    "source_changed", "source_outside_root", "wrong_rounding", "invalid_amount", "invalid_page",
    "unreviewed", "company_mismatch", "year_injection", "decimal_overflow", "missing_old_value",
])
def test_asset_preview_blocks_unbound_inputs(
    failure: str, asset_inputs: tuple[dict, dict], tmp_path: Path,
) -> None:
    """旧值、身份、原文件、舍入或审阅状态不匹配时停止，不生成可应用计划。"""
    data, review = asset_inputs
    record = review["records"][0]
    if failure == "old_value_drift":
        data["balance_sheet"][0]["asset_total_assets"] = "102.00"
    elif failure == "duplicate_snapshot_key":
        data["balance_sheet"].append(deepcopy(data["balance_sheet"][0]))
    elif failure == "duplicate_review_key":
        review["records"][1] = deepcopy(record)
    elif failure == "missing_review":
        review["records"].pop()
    elif failure == "source_changed":
        (tmp_path / record["source_path"]).write_bytes(b"modified source")
    elif failure == "source_outside_root":
        record["source_path"] = "../outside.pdf"
    elif failure == "wrong_rounding":
        record["source_converted_10k_yuan"] = "100.00"
    elif failure == "invalid_amount":
        record["source_values_yuan"][0]["value"] = "NaN"
    elif failure == "invalid_page":
        record["source_values_yuan"][0]["physical_page_1based"] = True
    elif failure == "unreviewed":
        record["status"] = "pending"
    elif failure == "company_mismatch":
        record["company"] = "另一公司"
    elif failure == "year_injection":
        record["key"][1] = "2025 OR 1=1"
    elif failure == "decimal_overflow":
        record["source_values_yuan"][0]["value"] = "9999999999999999999999.99"
    elif failure == "missing_old_value":
        record["database_value_10k_yuan"] = None
        data["balance_sheet"][0]["asset_total_assets"] = None
    with pytest.raises(ValueError):
        build_asset_preview(data, review, tmp_path)


@pytest.mark.parametrize("extra_change", ["another_field", "another_table", "added_row", "removed_column"])
def test_asset_projection_rejects_changes_outside_three_cells(
    extra_change: str, asset_inputs: tuple[dict, dict], tmp_path: Path,
) -> None:
    """正向计划不能夹带修改关联金额、其他表、行数或字段结构。"""
    data, review = asset_inputs
    projected, result = build_asset_preview(data, review, tmp_path)
    if extra_change == "another_field":
        projected["balance_sheet"][0]["liability_total_liabilities"] = "41.00"
    elif extra_change == "another_table":
        projected["income_sheet"][0]["net_profit"] = "9"
    elif extra_change == "added_row":
        projected["balance_sheet"].append({"stock_code": "654321", "report_year": 2025, "report_period": "FY"})
    elif extra_change == "removed_column":
        del projected["balance_sheet"][0]["asset_liability_ratio"]
    with pytest.raises(ValueError):
        assert_asset_projection(data, projected, result["operations"])


@pytest.mark.parametrize("binding_failure", [None, "snapshot", "review", "live_proof"])
def test_asset_audit_entrypoint_requires_bindings_and_saves_only_projection(
    binding_failure: str | None, asset_inputs: tuple[dict, dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """统一入口先核验指纹与只读证明，预演输出不覆盖来源清单或旧快照。"""
    data, review = asset_inputs
    monkeypatch.setattr(foundation_audit, "ROOT", tmp_path)
    extractor = tmp_path / "src/tools/data_scripts/pdf处理+校验入库.py"
    extractor.parent.mkdir(parents=True)
    extractor.write_text('"""isolated fixture"""\n', encoding="utf-8")
    snapshot_path = tmp_path / "snapshot.json"
    snapshot_path.write_text(json.dumps(data), encoding="utf-8")
    snapshot_hash = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    review_path = tmp_path / "review.json"
    review_path.write_text(json.dumps(review), encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "version": "financial_source_v1", "snapshot_sha256": snapshot_hash,
        "records": [{
            "table": "income_sheet", "field": "net_profit", "stock_code": "123456",
            "report_year": 2025, "report_period": "FY", "value": "8",
            "scope": "consolidated_net_profit", "period_basis": "year_to_date",
            "source_path": review["records"][0]["source_path"],
            "source_sha256": review["records"][0]["source_sha256"], "physical_page_1based": 2,
        }],
    }), encoding="utf-8")
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    proof = {
        "verified": True, "snapshot_sha256": snapshot_hash,
        "probe": {"readonly_verified": True, "tables": snapshot_tables(snapshot_path)},
    }
    if binding_failure == "live_proof":
        proof["probe"]["tables"]["balance_sheet"]["sha256"] = "0" * 64
    proof_path = tmp_path / "proof.json"
    proof_path.write_text(json.dumps(proof), encoding="utf-8")
    args = argparse.Namespace(
        out_dir=str(tmp_path / "output"), sql_snapshot=str(snapshot_path),
        sql_snapshot_sha256="0" * 64 if binding_failure == "snapshot" else snapshot_hash,
        source_manifest=str(manifest_path), source_manifest_sha256=manifest_hash,
        live_proof=str(proof_path), asset_review=str(review_path),
        asset_review_sha256="0" * 64 if binding_failure == "review" else hashlib.sha256(review_path.read_bytes()).hexdigest(),
    )
    if binding_failure is not None:
        with pytest.raises(ValueError):
            run_audit(args)
        assert not Path(args.out_dir).exists()
        return
    result = run_audit(args)
    assert result["live_connection_in_this_command"] is False
    assert result["asset_preview"]["status"] == "dry_run_passed_not_applied"
    assert result["asset_preview"]["database_writes"] == 0
    saved = json.loads((Path(args.out_dir) / "projected_four_tables.json").read_text(encoding="utf-8"))
    assert saved["balance_sheet"][0]["asset_total_assets"] == "100.01"
    assert hashlib.sha256(snapshot_path.read_bytes()).hexdigest() == snapshot_hash
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == manifest_hash
