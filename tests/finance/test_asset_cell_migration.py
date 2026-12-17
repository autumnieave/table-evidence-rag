"""三格维护迁移必须先检查权限、旧值和事务内快照，测试不连接真实数据库。"""

from copy import deepcopy
from decimal import Decimal
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from eval.benchmark_runtime import TABLES
from tools.data_scripts import repair_asset_cells as migration


@pytest.mark.parametrize("grant,allowed", [
    ("GRANT SELECT ON `financial_database`.`balance_sheet` TO `maintainer`@`localhost`", False),
    ("GRANT UPDATE (`asset_total_assets`) ON `financial_database`.`balance_sheet` TO `maintainer`@`localhost`", True),
    ("GRANT UPDATE (`asset_inventory`) ON `financial_database`.`balance_sheet` TO `maintainer`@`localhost`", False),
    ("GRANT UPDATE (`asset_total_assets`) ON `other_database`.`balance_sheet` TO `maintainer`@`localhost`", False),
    ("GRANT SELECT, UPDATE ON `financial_database`.`balance_sheet` TO `maintainer`@`localhost`", True),
    ("GRANT UPDATE (`asset_total_assets`, `asset_inventory`) ON `financial_database`.`balance_sheet` TO `maintainer`@`localhost`", True),
])
def test_asset_permission_requires_target_column_and_database(grant: str, allowed: bool) -> None:
    """其他表、字段或只读授权不能被视为资产字段可写。"""
    assert migration.has_asset_update([grant], "financial_database") is allowed


def synthetic_inputs() -> tuple[dict, dict, list[dict]]:
    """构造固定身份的虚拟金额，只验证三格边界，不读取项目答案。"""
    before = {table: [] for table in TABLES}
    operations = []
    for code, year, period in sorted(migration.EXPECTED_KEYS):
        identity = {"stock_code": code, "report_year": int(year), "report_period": period}
        before["balance_sheet"].append({**identity, "asset_total_assets": "100.00", "asset_inventory": "20.00"})
        operations.append({"table": "balance_sheet", "field": "asset_total_assets", "key": [code, year, period], "old_value": "100.00", "new_value": "99.99"})
    projected = deepcopy(before)
    for row in projected["balance_sheet"]:
        row["asset_total_assets"] = "99.99"
    return before, projected, operations


def test_update_uses_decimal_parameters_and_never_commits() -> None:
    """单元格更新包含旧值条件，不能自行提交，也不能把金额作为SQL文本拼接。"""
    connection = MagicMock()
    cursor = connection.cursor.return_value.__enter__.return_value
    cursor.rowcount = 1
    operations = synthetic_inputs()[2]
    migration.apply_cells(connection, operations)
    assert cursor.execute.call_count == 3
    statement, parameters = cursor.execute.call_args.args
    assert statement.count("%s") == 5
    assert "AND `asset_total_assets`=%s" in statement
    assert parameters[0] == Decimal("99.99") and isinstance(parameters[0], Decimal)
    connection.commit.assert_not_called()


@pytest.mark.parametrize("failure", ["wrong_field", "duplicate_key", "wrong_rowcount"])
def test_update_rejects_out_of_scope_or_wrong_row_count(failure: str) -> None:
    """禁止目标扩散；更新行数不是1时必须交由外层事务回滚。"""
    operations = synthetic_inputs()[2]
    if failure == "wrong_field":
        operations[0]["field"] = "asset_inventory"
    elif failure == "duplicate_key":
        operations[1] = deepcopy(operations[0])
    connection = MagicMock()
    connection.cursor.return_value.__enter__.return_value.rowcount = 0 if failure == "wrong_rowcount" else 1
    with pytest.raises(ValueError):
        migration.apply_cells(connection, operations)
    connection.commit.assert_not_called()


@pytest.mark.parametrize("scenario", ["missing_privilege", "preview", "apply", "drift", "wrong_rowcount", "recheck_failure"])
def test_migration_transaction_lifecycle(
    scenario: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """缺权限无写入，事务漂移回滚；提交后复验失败不能伪报回滚或成功。"""
    before, projected, operations = synthetic_inputs()
    monkeypatch.setattr(migration, "ROOT", tmp_path)
    monkeypatch.setattr(migration, "validate_bound_plan", lambda: (before, projected, operations, {}))
    monkeypatch.setattr(migration, "RAGConfig", lambda: SimpleNamespace(
        MYSQL_HOST="127.0.0.1", MYSQL_PORT=3306, MYSQL_DATABASE="financial_database", MYSQL_USER="reader",
    ))
    monkeypatch.setattr(migration, "dotenv_values", lambda path: {
        "FINANCIAL_MAINTENANCE_MYSQL_USER": "maintainer", "FINANCIAL_MAINTENANCE_MYSQL_PASSWORD": "fixture-only",
    })
    proofs = iter([{"verified": True}, {"verified": scenario != "recheck_failure"}])
    monkeypatch.setattr(migration, "verify_live_snapshot", lambda config, path: next(proofs))
    connection = MagicMock()
    monkeypatch.setattr(migration.pymysql, "connect", lambda **kwargs: connection)
    cursor = connection.cursor.return_value.__enter__.return_value
    grant = "GRANT SELECT " if scenario == "missing_privilege" else "GRANT SELECT, UPDATE (`asset_total_assets`) "
    grant += "ON `financial_database`.`balance_sheet` TO `maintainer`@`localhost`"
    cursor.fetchall.side_effect = [[{"grant": grant}], *[
        [{"Field": "asset_total_assets", "Type": "decimal(20,2)"}] for table in TABLES
    ]]
    cursor.fetchone.side_effect = [{"current_role": "NONE"}, *[{"ENGINE": "InnoDB"} for table in TABLES]]
    cursor.rowcount = 0 if scenario == "wrong_rowcount" else 1
    observed_after = deepcopy(projected)
    if scenario == "drift":
        observed_after["balance_sheet"][0]["asset_inventory"] = "21.00"
    reads = iter([before, observed_after])
    monkeypatch.setattr(migration, "read_tables", lambda connection, locked=False: next(reads))
    monkeypatch.setattr(migration, "rebind_profit_manifest", lambda snapshot, path: {"records": []})
    monkeypatch.setattr(migration, "load_financial_sources", lambda config: {"records": []})
    output = tmp_path / "delivery"
    apply = scenario != "preview"
    if scenario in {"drift", "wrong_rowcount", "recheck_failure"}:
        with pytest.raises(ValueError):
            migration.run_migration(output, apply)
        failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
        assert failure["committed"] is (scenario == "recheck_failure")
        assert not (output / "result.json").exists()
    else:
        result = migration.run_migration(output, apply)
        assert result["status"] == {
            "missing_privilege": "blocked_missing_asset_update_privilege",
            "preview": "preflight_passed_not_applied", "apply": "committed_and_rechecked",
        }[scenario]
        assert result["database_writes"] == (3 if scenario == "apply" else 0)
    updates = [call for call in cursor.execute.call_args_list if call.args[0].startswith("UPDATE ")]
    if scenario in {"missing_privilege", "preview"}:
        assert not updates
        assert not (output / "after_four_tables.json").exists()
    if scenario in {"apply", "recheck_failure"}:
        connection.commit.assert_called_once()
        connection.rollback.assert_not_called()
    else:
        connection.commit.assert_not_called()
        connection.rollback.assert_called_once()
    connection.close.assert_called_once()


def test_snapshot_check_rejects_extra_changes_and_duplicates() -> None:
    """迁移不能漏掉非目标字段变化或以字典覆盖掩盖重复业务键。"""
    before, projected, operations = synthetic_inputs()
    with pytest.raises(ValueError, match="snapshot_drift"):
        migration.assert_same_snapshot(before, projected)
    duplicated = deepcopy(before)
    duplicated["balance_sheet"].append(deepcopy(duplicated["balance_sheet"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        migration.assert_same_snapshot(before, duplicated)
    migration.assert_same_snapshot(before, {**before, "balance_sheet": list(reversed(before["balance_sheet"]))})


def test_only_target_table_needs_exclusive_lock() -> None:
    """非目标表使用只需读取权限的共享锁，避免要求为读取再扩UPDATE权限。"""
    connection = MagicMock()
    cursor = connection.cursor.return_value.__enter__.return_value
    cursor.fetchall.return_value = []
    migration.read_tables(connection, locked=True)
    statements = [call.args[0] for call in cursor.execute.call_args_list]
    assert len(statements) == 4
    assert sum(statement.endswith(" FOR UPDATE") for statement in statements) == 1
    assert next(statement for statement in statements if statement.endswith(" FOR UPDATE")).startswith("SELECT * FROM `balance_sheet`")
    assert sum(statement.endswith(" LOCK IN SHARE MODE") for statement in statements) == 3
