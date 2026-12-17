"""三处已核资产金额的定向迁移；默认只读预检，显式apply才允许事务写入。"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

from dotenv import dotenv_values
import pymysql

from config.rag_config import RAGConfig
from eval.benchmark_runtime import TABLES, verify_live_snapshot
from eval.foundation.foundation_audit import assert_asset_projection, build_asset_preview, inspect_source_identity
from tools.financial_sources import load_financial_sources


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "训练结果数据/评测计划_20261126/五格定向修正_应用_20261201T154706"
PREVIEW = ROOT / "训练结果数据/三处资产金额修正预演_20261207"
REVIEW = ROOT / "训练结果数据/基础验收_20261207/08_十二份原文检查结论.json"
SNAPSHOT_SHA256 = "584bff2345ad96db894762fd7524a061427da230f892d1b80597b7c8a35b6f03"
MANIFEST_SHA256 = "dba4ce31d538e6e2596c355af71accb1a1cfdf89765d95638e88b52237be4004"
EXPECTED_KEYS = {("600129", "2025", "Q3"), ("600436", "2024", "Q1"), ("600535", "2023", "Q1")}


def digest(path: Path) -> str:
    """返回本地原件的SHA256，不输出内容。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    """读取已登记本地JSON，不执行其中的SQL。"""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path: Path, content: Any) -> None:
    """排他保存阶段原件，拒绝覆盖。"""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(content, stream, ensure_ascii=False, indent=2, default=str)
        stream.write("\n")


def has_asset_update(grants: list[str], database: str) -> bool:
    """识别当前账号对目标字段的有效直接UPDATE授权，不推断角色继承。"""
    scopes = {"*.*", f"`{database}`.*", f"`{database}`.`balance_sheet`"}
    for grant in grants:
        match = re.fullmatch(r"GRANT (.+) ON (.+?) TO .+", grant, re.IGNORECASE)
        if not match or match[2] not in scopes:
            continue
        privileges = match[1].upper()
        if re.search(r"(?:^|,\s*)(?:UPDATE|ALL PRIVILEGES)(?:,|$)", privileges):
            return True
        for columns in re.findall(r"\bUPDATE\s*\(([^)]+)\)", privileges):
            if "ASSET_TOTAL_ASSETS" in {column.strip().strip("`") for column in columns.split(",")}:
                return True
    return False


def validate_bound_plan() -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, str]]:
    """重建并核对既有预演和PDF来源，只接受固定三格及原快照。"""
    manifest = read_json(PREVIEW / "manifest.json")
    for name, expected in manifest["files_sha256"].items():
        target = (PREVIEW / name).resolve()
        if not target.is_relative_to(PREVIEW.resolve()) or digest(target) != expected:
            raise ValueError("preview_artifact_changed")
    snapshot_path = BASE / "after_four_tables.json"
    source_path = BASE / "financial_source_manifest.json"
    if digest(snapshot_path) != SNAPSHOT_SHA256 or digest(source_path) != MANIFEST_SHA256:
        raise ValueError("original_snapshot_or_manifest_changed")
    preview = read_json(PREVIEW / "02_离线预演/asset_preview.json")
    if digest(REVIEW) != preview["review_sha256"] or preview["snapshot_sha256"] != SNAPSHOT_SHA256:
        raise ValueError("asset_review_binding_changed")
    before = read_json(snapshot_path)
    projected, rebuilt = build_asset_preview(before, read_json(REVIEW), ROOT)
    if (
        preview["status"] != "dry_run_passed_not_applied" or preview["write_status"] != "not_applied"
        or rebuilt["operations"] != preview["operations"]
        or {tuple(operation["key"]) for operation in rebuilt["operations"]} != EXPECTED_KEYS
        or projected != read_json(PREVIEW / "02_离线预演/projected_four_tables.json")
    ):
        raise ValueError("asset_plan_does_not_match_reviewed_preview")
    sources = inspect_source_identity(before, SNAPSHOT_SHA256, source_path, MANIFEST_SHA256, ROOT)
    if not sources["snapshot_binding_matches"] or sources["matched_values"] != 152 or sources["matched_source_files"] != 152:
        raise ValueError("existing_profit_source_binding_failed")
    paths = [snapshot_path, source_path, REVIEW, PREVIEW / "manifest.json", Path(__file__)]
    paths.extend(ROOT / operation["source_path"] for operation in rebuilt["operations"])
    return before, projected, rebuilt["operations"], {str(path.relative_to(ROOT)): digest(path) for path in paths}


def read_tables(connection: Any, locked: bool = False) -> dict[str, Any]:
    """按统一顺序读取四表；应用事务锁定全部现有记录并阻止并发写入漂移。"""
    result = {}
    with connection.cursor() as cursor:
        for table in TABLES:
            lock_clause = (" FOR UPDATE" if table == "balance_sheet" else " LOCK IN SHARE MODE") if locked else ""
            cursor.execute(
                f"SELECT * FROM `{table}` ORDER BY stock_code,report_year,report_period"
                + lock_clause,
            )
            result[table] = json.loads(json.dumps(cursor.fetchall(), default=str))
    return result


def assert_same_snapshot(expected: dict[str, Any], observed: dict[str, Any]) -> None:
    """比较每格与业务键，忽略行顺序但拒绝重复键或任何额外变化。"""
    if set(expected) != set(TABLES) or set(observed) != set(TABLES):
        raise ValueError("four_tables_required")
    for table in TABLES:
        indexes = []
        for data in (expected, observed):
            rows = data[table]
            indexed = {tuple(str(row[name]) for name in ("stock_code", "report_year", "report_period")): row for row in rows}
            if len(indexed) != len(rows):
                raise ValueError("duplicate_snapshot_key")
            indexes.append(indexed)
        if indexes[0] != indexes[1]:
            raise ValueError(f"snapshot_drift:{table}")


def apply_cells(connection: Any, operations: list[dict[str, Any]]) -> None:
    """参数化更新固定三格并断言每次仅一行，不在此提交事务。"""
    if (
        len(operations) != 3 or {tuple(operation["key"]) for operation in operations} != EXPECTED_KEYS
        or any(operation["table"] != "balance_sheet" or operation["field"] != "asset_total_assets" for operation in operations)
    ):
        raise ValueError("fixed_three_asset_operations_required")
    with connection.cursor() as cursor:
        for operation in operations:
            code, year, period = operation["key"]
            cursor.execute(
                "UPDATE `balance_sheet` SET `asset_total_assets`=%s"
                " WHERE `stock_code`=%s AND `report_year`=%s AND `report_period`=%s"
                " AND `asset_total_assets`=%s",
                (Decimal(operation["new_value"]), code, int(year), period, Decimal(operation["old_value"])),
            )
            if cursor.rowcount != 1:
                raise ValueError("unexpected_asset_write_rowcount")


def rebind_profit_manifest(snapshot: dict[str, Any], snapshot_path: Path) -> dict[str, Any]:
    """仅重绑定仍匹配的152条利润来源，不追加资产认证或改变跨期声明。"""
    manifest = deepcopy(read_json(BASE / "financial_source_manifest.json"))
    for record in manifest["records"]:
        matches = [row for row in snapshot[record["table"]] if all(
            str(row[name]) == str(record[name]) for name in ("stock_code", "report_year", "report_period")
        )]
        if len(matches) != 1 or Decimal(str(matches[0][record["field"]])) != Decimal(record["value"]):
            raise ValueError("profit_certified_value_changed")
    manifest.update(snapshot_path=str(snapshot_path.relative_to(ROOT)), snapshot_sha256=digest(snapshot_path))
    return manifest


def run_migration(output: Path, apply: bool = False) -> dict[str, Any]:
    """默认预检权限与实时旧值；应用需独立维护连接，事务外另用业务只读账号复验。"""
    output = output.resolve()
    if output.exists() or not output.is_relative_to(ROOT):
        raise ValueError("new_workspace_output_required")
    before, projected, operations, bindings = validate_bound_plan()
    config = RAGConfig()
    if config.MYSQL_HOST not in {"127.0.0.1", "localhost"} or config.MYSQL_DATABASE != "financial_database":
        raise ValueError("local_database_required")
    credentials = dotenv_values(ROOT / ".env.maintenance.local")
    user = credentials.get("FINANCIAL_MAINTENANCE_MYSQL_USER")
    password = credentials.get("FINANCIAL_MAINTENANCE_MYSQL_PASSWORD")
    if not user or not password or user == config.MYSQL_USER or user.lower() == "root":
        raise ValueError("independent_maintenance_credentials_required")
    proof = verify_live_snapshot(config, BASE / "after_four_tables.json")
    if not proof["verified"]:
        raise ValueError("live_readonly_snapshot_drift")
    output.mkdir(parents=True)
    save(output / "readonly_before.json", proof)
    save(output / "input_bindings.json", bindings)
    save(output / "write_plan.json", operations)
    connection = None
    committed = False
    result = {"database_writes": 0, "model_calls": 0, "index_writes": 0, "committed": False}
    try:
        connection = pymysql.connect(
            host=config.MYSQL_HOST, port=config.MYSQL_PORT, user=user, password=password,
            database=config.MYSQL_DATABASE, charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor,
            autocommit=False, connect_timeout=5, read_timeout=30, write_timeout=15,
        )
        with connection.cursor() as cursor:
            cursor.execute("SHOW GRANTS")
            grants = [next(iter(row.values())) for row in cursor.fetchall()]
            cursor.execute("SELECT CURRENT_ROLE() AS current_role")
            role = cursor.fetchone()["current_role"]
            allowed = has_asset_update(grants, config.MYSQL_DATABASE) and role in {None, "NONE"}
            schema = {}
            for table in TABLES:
                cursor.execute(
                    "SELECT ENGINE FROM information_schema.tables WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME=%s", (table,),
                )
                if cursor.fetchone()["ENGINE"] != "InnoDB":
                    raise ValueError("nontransactional_table")
                cursor.execute(f"SHOW COLUMNS FROM `{table}`")
                schema[table] = cursor.fetchall()
            if next(column["Type"].lower() for column in schema["balance_sheet"] if column["Field"] == "asset_total_assets") != "decimal(20,2)":
                raise ValueError("asset_storage_precision_changed")
            save(output / "schema.json", schema)
            save(output / "maintenance_permissions.json", {"account": user, "grants": grants, "current_role": role, "asset_update_allowed": allowed})
            if not allowed:
                result.update(status="blocked_missing_asset_update_privilege", required_privilege="UPDATE(asset_total_assets) ON financial_database.balance_sheet")
            else:
                cursor.execute("SET SESSION innodb_lock_wait_timeout=8")
                cursor.execute("SET SESSION TRANSACTION ISOLATION LEVEL SERIALIZABLE")
                cursor.execute("START TRANSACTION" if apply else "START TRANSACTION WITH CONSISTENT SNAPSHOT, READ ONLY")
        actual_before = read_tables(connection, locked=apply and allowed)
        assert_same_snapshot(before, actual_before)
        save(output / "before_four_tables.json", actual_before)
        if allowed and apply:
            apply_cells(connection, operations)
            actual_after = read_tables(connection, locked=True)
            assert_same_snapshot(projected, actual_after)
            assert_asset_projection(actual_before, actual_after, operations)
            after_path = output / "after_four_tables.json"
            save(after_path, actual_after)
            manifest_path = output / "financial_source_manifest.json"
            save(manifest_path, rebind_profit_manifest(actual_after, after_path))
            if load_financial_sources(SimpleNamespace(
                FINANCIAL_SOURCE_MANIFEST_PATH=str(manifest_path), FINANCIAL_SOURCE_MANIFEST_SHA256=digest(manifest_path),
            )) is None:
                raise ValueError("new_profit_manifest_rejected")
            for name, expected in bindings.items():
                if digest(ROOT / name) != expected:
                    raise ValueError("bound_input_changed_before_commit")
            connection.commit()
            committed = True
            result.update(database_writes=3, committed=True, status="committed_pending_readonly_recheck")
            save(output / "commit_receipt.json", result)
            after_proof = verify_live_snapshot(config, after_path)
            save(output / "readonly_after.json", after_proof)
            if not after_proof["verified"]:
                raise ValueError("committed_but_readonly_recheck_failed")
            result.update(status="committed_and_rechecked", snapshot_sha256=digest(after_path), source_manifest_sha256=digest(manifest_path))
        elif allowed:
            result.update(status="preflight_passed_not_applied")
        result.update(recorded_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), planned_cells=3, historical_scores_modified=False)
        save(output / "result.json", result)
        return result
    except Exception as error:
        save(output / "failure.json", {"error_type": type(error).__name__, "reason": str(error) if isinstance(error, ValueError) else "database_or_io_failure", "committed": committed, "database_writes": 3 if committed else 0})
        raise
    finally:
        if connection is not None:
            if not committed:
                connection.rollback()
            connection.close()


def main() -> None:
    """维护入口默认只读；终端仅显示状态，不泄漏凭据。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    try:
        result = run_migration(Path(args.out_dir), args.apply)
    except Exception as error:
        print(json.dumps({"status": "stopped", "error_type": type(error).__name__}, ensure_ascii=False))
        raise SystemExit(2) from None
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"].startswith("blocked"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
