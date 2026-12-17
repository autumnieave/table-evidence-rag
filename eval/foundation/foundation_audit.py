"""基础验收：离线诊断冻结财务数据、来源身份与旧抽取入口，不调用模型或写库。"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

from eval.benchmark_runtime import TABLES, snapshot_tables
from tools.financial_sources import load_financial_sources


ROOT = Path(__file__).resolve().parents[2]
IDENTITY_FIELDS = {"serial_number", "stock_code", "stock_abbr", "report_year", "report_period"}


def numeric(value: Any) -> Decimal | None:
    """将有限数值转换为Decimal；缺失、布尔值及非法文本返回None。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        result = Decimal(str(value))
        return result if result.is_finite() else None
    except (ValueError, InvalidOperation):
        return None


def row_key(row: dict[str, Any]) -> tuple[str, str, str]:
    """返回公司、年度、期间业务键，不合并单季与累计语义。"""
    return tuple(str(row.get(field, "")) for field in ("stock_code", "report_year", "report_period"))


def inspect_financial_data(
    snapshot: dict[str, list[dict[str, Any]]],
    amount_tolerance: Decimal = Decimal("0.02"),
    ratio_tolerance: Decimal = Decimal("0.02"),
) -> dict[str, Any]:
    """统计身份、字段缺失和算术诊断；差异只列待核，不自动认定抽取错误。"""
    if set(snapshot) != set(TABLES):
        raise ValueError("four_tables_required")
    if (
        not amount_tolerance.is_finite() or not ratio_tolerance.is_finite()
        or amount_tolerance < 0 or ratio_tolerance < 0
    ):
        raise ValueError("finite_nonnegative_tolerances_required")
    grouped: dict[str, dict[tuple[str, str, str], list[dict[str, Any]]]] = {}
    tables = {}
    for table in TABLES:
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        nulls: Counter[str] = Counter()
        invalid_numbers: Counter[str] = Counter()
        invalid_keys = []
        fields = sorted(set().union(*(set(row) for row in snapshot[table])) - IDENTITY_FIELDS)
        for row in snapshot[table]:
            key = row_key(row)
            groups[key].append(row)
            if (
                re.fullmatch(r"\d{6}", key[0]) is None
                or re.fullmatch(r"20\d{2}", key[1]) is None
                or key[2] not in {"FY", "Q1", "HY", "Q3"}
                or not str(row.get("stock_abbr") or "").strip()
            ):
                invalid_keys.append(key)
            for field in fields:
                if row.get(field) is None:
                    nulls[field] += 1
                elif numeric(row[field]) is None:
                    invalid_numbers[field] += 1
        grouped[table] = groups
        tables[table] = {
            "rows": len(snapshot[table]), "unique_business_keys": len(groups),
            "duplicate_business_keys": [key for key, rows in groups.items() if len(rows) > 1],
            "invalid_identity_rows": invalid_keys,
            "null_counts": dict(nulls), "invalid_numeric_counts": dict(invalid_numbers),
            "period_counts": dict(Counter(row_key(row)[2] for row in snapshot[table])),
        }
    rules: dict[str, dict[str, Any]] = {}

    def check(name: str, key: tuple[str, str, str], actual: Any, expected: Any, tolerance: Decimal) -> None:
        """每条规则显式区分可比、待核差异与缺值未比较。"""
        result = rules.setdefault(name, {"compared": 0, "within_tolerance": 0, "not_comparable": 0, "candidates": []})
        left, right = numeric(actual), numeric(expected)
        if left is None or right is None:
            result["not_comparable"] += 1
            return
        result["compared"] += 1
        if abs(left - right) <= tolerance:
            result["within_tolerance"] += 1
        else:
            result["candidates"].append({
                "key": key, "actual": str(left), "calculated": str(right),
                "difference": str(left - right), "tolerance": str(tolerance),
                "status": "requires_source_review_not_confirmed_error",
            })

    for row in snapshot["balance_sheet"]:
        assets, liabilities, equity, ratio = (
            numeric(row.get(field)) for field in (
                "asset_total_assets", "liability_total_liabilities", "equity_total_equity", "asset_liability_ratio",
            )
        )
        total = liabilities + equity if liabilities is not None and equity is not None else None
        check("balance_assets_equal_liabilities_plus_equity", row_key(row), assets, total, amount_tolerance)
        calculated = liabilities / assets * 100 if assets not in (None, 0) and liabilities is not None else None
        check("asset_liability_ratio", row_key(row), ratio, calculated, ratio_tolerance)
    profit_differences = []
    union_keys = sorted(set().union(*(set(groups) for groups in grouped.values())))
    coverage = []
    for key in union_keys:
        absent = [table for table in TABLES if key not in grouped[table]]
        if absent:
            coverage.append({"key": key, "missing_tables": absent})
        core_rows = grouped["core_performance_indicators_sheet"].get(key, [])
        income_rows = grouped["income_sheet"].get(key, [])
        if len(core_rows) != 1 or len(income_rows) != 1:
            check("cross_table_revenue", key, None, None, amount_tolerance)
            check("cross_table_gross_margin", key, None, None, ratio_tolerance)
            continue
        core, income = core_rows[0], income_rows[0]
        revenue, cost = numeric(income.get("total_operating_revenue")), numeric(income.get("operating_expense_cost_of_sales"))
        check("cross_table_revenue", key, core.get("total_operating_revenue"), revenue, amount_tolerance)
        margin = (revenue - cost) / revenue * 100 if revenue not in (None, 0) and cost is not None else None
        check("cross_table_gross_margin", key, core.get("gross_profit_margin"), margin, ratio_tolerance)
        core_profit, income_profit = numeric(core.get("net_profit_10k_yuan")), numeric(income.get("net_profit"))
        if core_profit is not None and income_profit is not None and core_profit != income_profit:
            profit_differences.append({
                "key": key, "core_profit": str(core_profit), "income_profit": str(income_profit),
                "status": "accounting_scope_may_differ_not_an_equality_failure",
            })
    return {
        "tables": tables, "rules": rules, "cross_table_missing_keys": coverage,
        "profit_value_differences": profit_differences,
        "diagnostic_policy": {
            "amount_tolerance_10k_yuan": str(amount_tolerance),
            "ratio_tolerance_percentage_points": str(ratio_tolerance),
            "scope": "仅算术诊断阈值，不替代原财报精度或题目评分容差；NULL不计通过",
            "profit": "核心指标与利润表可能为归母和合并口径，不强制相等",
            "cash_flow": "不以三类现金流之和硬判净增加额错误，未核汇率等其他影响",
            "semantic_accuracy": None,
        },
    }


def inspect_source_identity(
    snapshot: dict[str, list[dict[str, Any]]], snapshot_hash: str,
    path: Path, expected_hash: str, root: Path,
) -> dict[str, Any]:
    """核对既有认证清单、当前原值与PDF字节；不重新认证页内语义或跨期可比性。"""
    manifest = load_financial_sources(SimpleNamespace(
        FINANCIAL_SOURCE_MANIFEST_PATH=str(path), FINANCIAL_SOURCE_MANIFEST_SHA256=expected_hash,
    ))
    if manifest is None:
        raise ValueError("source_manifest_invalid")
    groups = {
        table: defaultdict(list) for table in TABLES
    }
    for table, rows in snapshot.items():
        for row in rows:
            groups[table][row_key(row)].append(row)
    root = root.resolve()
    hashes: dict[Path, str | None] = {}
    records = []
    for record in manifest["records"]:
        key = (record["stock_code"], str(record["report_year"]), record["report_period"])
        rows = groups[record["table"]].get(key, [])
        path_value = Path(record["source_path"])
        source = (root / path_value).resolve()
        if source not in hashes:
            hashes[source] = (
                hashlib.sha256(source.read_bytes()).hexdigest()
                if source.is_relative_to(root) and source.is_file() else None
            )
        matching_value = len(rows) == 1 and numeric(rows[0].get(record["field"])) == numeric(record["value"])
        records.append({
            "key": key, "table": record["table"], "field": record["field"],
            "database_value_matches": matching_value,
            "source_file_hash_matches": hashes[source] == record["source_sha256"],
            "physical_page_1based": record["physical_page_1based"],
            "source_path": record["source_path"], "cross_period_certified": False,
        })
    return {
        "manifest_sha256": expected_hash,
        "snapshot_binding_matches": manifest["snapshot_sha256"] == snapshot_hash,
        "records": records, "record_count": len(records),
        "matched_values": sum(record["database_value_matches"] for record in records),
        "matched_source_files": sum(record["source_file_hash_matches"] for record in records),
        "unique_source_files": len(hashes),
        "scope": "复验既有认证身份与原值，非新增PDF语义审阅；不代表全库字段准确率",
    }


def inspect_extraction_source(path: Path) -> dict[str, Any]:
    """静态检查抽取脚本的口径指令和吞异常位置，不导入或执行其入口。"""
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    validator = next(
        (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SingleRecordValidator"),
        None,
    )
    swallowed = []
    if validator is not None:
        for node in ast.walk(validator):
            if isinstance(node, ast.ExceptHandler) and all(isinstance(item, ast.Pass) for item in node.body):
                swallowed.append(node.lineno)
    conflicts = [
        {"line": index, "text": line.strip()}
        for index, line in enumerate(text.splitlines(), 1)
        if "净利润" in line and "一律" in line and "归属于母公司" in line
    ]
    return {
        "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "profit_scope_instructions": conflicts, "silently_ignored_validation_exceptions": sorted(swallowed),
        "historical_data_attribution": "仅确认当前保留入口风险，不据此判定所有历史记录错误或推断历史生成版本",
        "business_code_changed": False,
    }


def assert_asset_projection(
    before: dict[str, Any], projected: dict[str, Any], operations: list[dict[str, Any]],
) -> None:
    """逐格核对预计快照，只允许清单中的资产总额变化，不允许增删行或改关联字段。"""
    if set(before) != set(TABLES) or set(projected) != set(TABLES):
        raise ValueError("four_tables_required")
    expected = {
        (tuple(operation["key"]), "asset_total_assets"): (
            operation["old_value"], operation["new_value"],
        ) for operation in operations
    }
    if len(expected) != 3 or any(operation["table"] != "balance_sheet" for operation in operations):
        raise ValueError("exactly_three_asset_cells_required")
    changed = {}
    for table in TABLES:
        original_rows = {row_key(row): row for row in before[table]}
        future_rows = {row_key(row): row for row in projected[table]}
        if (
            len(original_rows) != len(before[table]) or len(future_rows) != len(projected[table])
            or set(original_rows) != set(future_rows)
        ):
            raise ValueError("snapshot_keys_changed_or_duplicated")
        for key, original in original_rows.items():
            future = future_rows[key]
            if set(original) != set(future):
                raise ValueError("snapshot_columns_changed")
            for field, value in original.items():
                if value != future[field]:
                    if table != "balance_sheet":
                        raise ValueError("unexpected_non_asset_change")
                    changed[(key, field)] = (value, future[field])
    if changed != expected:
        raise ValueError("unexpected_asset_projection_changes")


def _asset_relations(row: dict[str, Any]) -> dict[str, Any]:
    """记录当前存储金额的资产平衡和负债率残差，不将算术一致替代原文正确性。"""
    assets, liabilities, equity, ratio = (
        numeric(row.get(field)) for field in (
            "asset_total_assets", "liability_total_liabilities", "equity_total_equity", "asset_liability_ratio",
        )
    )
    residual = assets - liabilities - equity if all(value is not None for value in (assets, liabilities, equity)) else None
    calculated = liabilities / assets * 100 if assets not in (None, 0) and liabilities is not None else None
    return {
        "balance_residual_10k_yuan": str(residual) if residual is not None else None,
        "calculated_liability_ratio_percentage": str(calculated) if calculated is not None else None,
        "stored_ratio_difference_pp": str(ratio - calculated) if ratio is not None and calculated is not None else None,
        "stored_liability_ratio": row.get("asset_liability_ratio"),
        "stored_assets_yoy": row.get("asset_total_assets_yoy_growth"),
    }


def build_asset_preview(
    snapshot: dict[str, Any], review: dict[str, Any], root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """绑定已核原页与旧库值，返回三格预计快照及预演清单；不连接数据库或认证新运行资格。"""
    records = [record for record in review["records"] if record.get("diagnostic_kind") == "asset"]
    if len(records) != 3 or len({tuple(record["key"]) for record in records}) != 3:
        raise ValueError("exactly_three_asset_cells_required")
    projected = deepcopy(snapshot)
    operations = []
    root = root.resolve()
    for record in records:
        key = tuple(record["key"])
        if (
            len(key) != 3 or re.fullmatch(r"\d{6}", str(key[0])) is None
            or re.fullmatch(r"20\d{2}", str(key[1])) is None or key[2] not in {"Q1", "HY", "Q3", "FY"}
            or record["status"] != "confirmed_amount_precision_loss_relative_to_source_and_decimal_2_storage"
        ):
            raise ValueError("asset_review_identity_or_status_invalid")
        source = (root / record["source_path"]).resolve()
        if (
            not source.is_relative_to(root) or source.suffix.lower() != ".pdf" or not source.is_file()
            or hashlib.sha256(source.read_bytes()).hexdigest() != record["source_sha256"]
        ):
            raise ValueError("asset_source_pdf_changed")
        values = record["source_values_yuan"]
        if len(values) != 1 or type(values[0]["physical_page_1based"]) is not int or values[0]["physical_page_1based"] < 1:
            raise ValueError("single_reviewed_source_page_required")
        yuan = numeric(values[0]["value"])
        if yuan is None or yuan <= 0 or yuan >= Decimal("1e22"):
            raise ValueError("asset_source_amount_invalid")
        amount = (yuan / 10000).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if amount >= Decimal("1e18") or amount != numeric(record["source_converted_10k_yuan"]):
            raise ValueError("asset_source_rounding_mismatch")
        rows = [row for row in projected["balance_sheet"] if row_key(row) == key]
        if len(rows) != 1 or rows[0].get("stock_abbr") != record["company"]:
            raise ValueError("asset_snapshot_identity_not_unique")
        row = rows[0]
        old = row.get("asset_total_assets")
        if numeric(old) is None or numeric(old) != numeric(record["database_value_10k_yuan"]) or numeric(old) == amount:
            raise ValueError("asset_old_value_precondition_failed")
        original_relations = _asset_relations(row)
        row["asset_total_assets"] = str(amount)
        operations.append({
            "table": "balance_sheet", "field": "asset_total_assets", "key": list(key),
            "company": record["company"], "old_value": old, "new_value": str(amount),
            "storage_unit": "万元", "storage_precision": "DECIMAL(20,2)",
            "source_value_yuan": str(yuan), "source_path": record["source_path"],
            "source_sha256": record["source_sha256"], "physical_page_1based": values[0]["physical_page_1based"],
            "review_method": record["review_method"],
            "before_relations": original_relations, "projected_relations": _asset_relations(row),
        })
    assert_asset_projection(snapshot, projected, operations)
    return projected, {
        "status": "dry_run_passed_not_applied", "write_status": "not_applied",
        "changed_cells": len(operations), "operations": operations,
        "database_writes": 0, "model_calls": 0, "index_writes": 0,
        "runtime_qualification_issued": False,
        "boundary": "仅预计三格资产原值；不修改负债、权益、比率、同比、缓存、旧评分或认证清单。",
    }


def asset_preview_sql(operations: list[dict[str, Any]], reverse: bool = False) -> str:
    """为已校验的三格计划生成审阅SQL，含旧值条件并始终回滚，不提供应用入口。"""
    lines = ["-- 未应用的审阅稿；不是数据库修正完成凭证。", "START TRANSACTION;"]
    for operation in operations:
        code, year, period = operation["key"]
        old, new = operation["old_value"], operation["new_value"]
        if reverse:
            old, new = new, old
        lines.append(
            f"UPDATE `balance_sheet` SET `asset_total_assets`={new}"
            f" WHERE `stock_code`='{code}' AND `report_year`={year}"
            f" AND `report_period`='{period}' AND `asset_total_assets`={old};"
        )
    return "\n".join([*lines, "ROLLBACK;", ""])


def run_audit(args: argparse.Namespace) -> dict[str, Any]:
    """读取显式冻结资产并另存审查结果；本入口不连接数据库或供应商。"""
    output = Path(args.out_dir).resolve()
    if output.exists() or not output.is_relative_to(ROOT):
        raise ValueError("new_workspace_audit_directory_required")
    snapshot_path = Path(args.sql_snapshot)
    snapshot_hash = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    review_path = getattr(args, "asset_review", None)
    if review_path and snapshot_hash != getattr(args, "sql_snapshot_sha256", None):
        raise ValueError("asset_snapshot_hash_mismatch")
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8-sig"))
    proof = json.loads(Path(args.live_proof).read_text(encoding="utf-8-sig"))
    expected = snapshot_tables(snapshot_path)
    live_matches = (
        proof.get("verified") is True and proof.get("snapshot_sha256") == snapshot_hash
        and proof.get("probe", {}).get("readonly_verified") is True
        and all(proof.get("probe", {}).get("tables", {}).get(table, {}).get("sha256") == expected[table]["sha256"] for table in TABLES)
    )
    if not live_matches:
        raise ValueError("recorded_readonly_proof_does_not_bind_snapshot")
    source_path = Path(args.source_manifest)
    sources = inspect_source_identity(snapshot, snapshot_hash, source_path, args.source_manifest_sha256, ROOT)
    if sources["snapshot_binding_matches"] is not True:
        raise ValueError("source_manifest_snapshot_mismatch")
    data = inspect_financial_data(snapshot)
    extraction = inspect_extraction_source(ROOT / "src/tools/data_scripts/pdf处理+校验入库.py")
    extra_outputs = []
    preview_summary = None
    if review_path:
        review_file = Path(review_path)
        review_hash = hashlib.sha256(review_file.read_bytes()).hexdigest()
        if review_hash != getattr(args, "asset_review_sha256", None):
            raise ValueError("asset_review_hash_mismatch")
        projected, preview = build_asset_preview(
            snapshot, json.loads(review_file.read_text(encoding="utf-8-sig")), ROOT,
        )
        preview.update(snapshot_sha256=snapshot_hash, review_sha256=review_hash)
        projected_data = inspect_financial_data(projected)
        preview["diagnostic_candidate_counts"] = {
            name: {"before": len(rule["candidates"]), "projected": len(projected_data["rules"][name]["candidates"])}
            for name, rule in data["rules"].items()
        }
        extra_outputs = [
            ("asset_preview.json", preview), ("projected_four_tables.json", projected),
            ("projected_financial_diagnostics.json", projected_data),
        ]
        preview_summary = {
            key: value for key, value in preview.items()
            if key not in {"operations"}
        }
    result = {
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "status": "diagnostics_completed_not_global_quality_pass",
        "snapshot_sha256": snapshot_hash, "readonly_proof_sha256": hashlib.sha256(Path(args.live_proof).read_bytes()).hexdigest(),
        "readonly_proof_checked_at": proof.get("checked_at"),
        "live_connection_in_this_command": False,
        "source_identity": {key: value for key, value in sources.items() if key != "records"},
        "tables": data["tables"],
        "rule_counts": {
            name: {key: value for key, value in rule.items() if key != "candidates"} | {"review_candidates": len(rule["candidates"])}
            for name, rule in data["rules"].items()
        },
        "cross_table_missing_keys": len(data["cross_table_missing_keys"]),
        "profit_value_differences": len(data["profit_value_differences"]),
        "extraction": extraction, "diagnostic_policy": data["diagnostic_policy"],
        "model_calls": 0, "database_writes": 0, "index_writes": 0,
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if preview_summary is not None:
        result["asset_preview"] = preview_summary
    output.mkdir(parents=True)
    for name, content in [
        ("summary.json", result), ("financial_diagnostics.json", data), ("source_identity.json", sources),
        *extra_outputs,
    ]:
        with (output / name).open("x", encoding="utf-8") as stream:
            json.dump(content, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    if preview_summary is not None:
        for reverse, name in ((False, "review_forward.sql"), (True, "review_rollback.sql")):
            with (output / name).open("x", encoding="utf-8") as stream:
                stream.write(asset_preview_sql(preview["operations"], reverse))
    return result


def cmd_foundation_audit(args: argparse.Namespace) -> int:
    """通过统一eval入口执行基础离线审查，阻断项返回非零且不伪造通过。"""
    try:
        result = run_audit(args)
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f"基础审查停止：{type(error).__name__}: {error}")
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
