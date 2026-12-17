"""静态转储与实时只读数据的独立对账，不执行转储或参考SQL。"""

from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from eval.benchmark_assets import file_sha256


TABLES = ("income_sheet", "cash_flow_sheet", "balance_sheet", "core_performance_indicators_sheet")
TOKEN = re.compile(r"'(?:\\.|''|[^'\\])*'|NULL|[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|[(),]")
KEY_FIELDS = ("stock_code", "report_year", "report_period")


def parse_literals(text: str) -> list[list[Any]]:
    """只解析INSERT的数值、NULL及字符串字面量，拒绝函数与表达式。"""
    rows = []
    current = None
    end = 0
    for match in TOKEN.finditer(text):
        if text[end:match.start()].strip():
            raise ValueError("unsupported_dump_expression")
        token = match.group()
        end = match.end()
        if token == "(":
            if current is not None:
                raise ValueError("nested_dump_expression")
            current = []
        elif token == ")":
            if current is None:
                raise ValueError("invalid_dump_tuple")
            rows.append(current)
            current = None
        elif token == ",":
            continue
        elif current is None:
            raise ValueError("value_outside_dump_tuple")
        elif token == "NULL":
            current.append(None)
        elif token.startswith("'"):
            value = token[1:-1].replace("''", "'")
            value = re.sub(r"\\(.)", lambda item: {
                "n": "\n", "r": "\r", "t": "\t", "0": "\0", "b": "\b", "Z": "\x1a",
            }.get(item[1], item[1]), value)
            current.append(value)
        else:
            current.append(Decimal(token))
    if current is not None or text[end:].strip():
        raise ValueError("incomplete_dump_literals")
    return rows


def load_snapshot(path: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """读取四表字面量与列定义；不会连接数据库或执行文件内SQL。"""
    text = path.read_text(encoding="utf-8-sig")
    columns = {
        match[1]: re.findall(r"^\s*`([^`]+)`\s", match[2], re.M)
        for match in re.finditer(r"CREATE TABLE `([^`]+)` \((.*?)\) ENGINE=", text, re.S)
        if match[1] in TABLES
    }
    if set(columns) != set(TABLES):
        raise ValueError("required_snapshot_tables_missing")
    data: dict[str, list[dict[str, Any]]] = {table: [] for table in TABLES}
    for match in re.finditer(r"^INSERT INTO `([^`]+)` VALUES (.*);$", text, re.M):
        if match[1] not in data:
            continue
        for values in parse_literals(match[2]):
            if len(values) != len(columns[match[1]]):
                raise ValueError("snapshot_column_count_mismatch")
            data[match[1]].append(dict(zip(columns[match[1]], values)))
    return data, {
        "path": str(path), "sha256": file_sha256(path),
        "tables": {table: {"columns": columns[table], "rows": len(data[table])} for table in TABLES},
        "dump_statements_executed": 0,
    }


def scalar_equal(expected: Any, actual: Any) -> bool:
    """保持空值语义，对数值采用Decimal精确比较。"""
    if expected is None or actual is None:
        return expected is actual
    if isinstance(expected, Decimal):
        try:
            return expected == Decimal(str(actual))
        except InvalidOperation:
            return False
    return expected == actual


def compare_table(expected: list[dict[str, Any]], actual: list[dict[str, Any]], columns: list[str]) -> dict[str, Any]:
    """按公司、年度、期间逐字段对账，重复键和缺列均不能通过。"""
    def row_key(row: dict[str, Any]) -> tuple[str, ...]:
        return tuple(str(row[field]) for field in KEY_FIELDS)

    reference = {row_key(row): row for row in expected}
    live = {row_key(row): row for row in actual}
    missing = len(set(reference) - set(live))
    extra = len(set(live) - set(reference))
    differences = sum(
        field not in live[key] or not scalar_equal(reference[key][field], live[key].get(field))
        for key in set(reference) & set(live) for field in columns
    )
    field_counts = Counter()
    examples = []
    for key in sorted(set(reference) & set(live)):
        for field in columns:
            if field in live[key] and scalar_equal(reference[key][field], live[key][field]):
                continue
            field_counts[field] += 1
            if len(examples) < 30 and field != "serial_number":
                examples.append({
                    "key": list(key), "field": field,
                    "snapshot_value": str(reference[key][field]),
                    "live_value": str(live[key].get(field)),
                })
    duplicates = len(actual) - len(live)
    reference_duplicates = len(expected) - len(reference)
    return {
        "snapshot_rows": len(expected), "live_rows": len(actual),
        "missing_key_count": missing, "extra_key_count": extra,
        "duplicate_key_count": duplicates, "snapshot_duplicate_key_count": reference_duplicates,
        "differing_field_count": differences,
        "business_differing_field_count": differences - field_counts["serial_number"],
        "field_difference_counts": dict(field_counts),
        "missing_keys": [list(key) for key in sorted(set(reference) - set(live))],
        "extra_keys": [list(key) for key in sorted(set(live) - set(reference))],
        "difference_examples": examples,
        "matches": not any((missing, extra, differences, duplicates, reference_duplicates)),
    }


def compare_reference_cells(data: dict[str, list[dict[str, Any]]], reference: dict[str, Any]) -> dict[str, Any]:
    """独立参考单元格仅用于对账；完全不执行其中的reference_sql。"""
    results = []
    for cell in reference["records"]:
        rows = [
            row for row in data.get(cell["table"], [])
            if str(row["stock_code"]) == cell["stock_code"]
            and Decimal(str(row["report_year"])) == Decimal(str(cell["report_year"]))
            and row["report_period"] == cell["report_period"]
        ]
        matches = len(rows) == 1 and cell["column"] in rows[0] and scalar_equal(
            Decimal(cell["stored_value"]), rows[0][cell["column"]],
        )
        results.append({
            "task_id": cell["task_id"], "fact_id": cell["fact_id"], "matches": matches,
            "table": cell["table"], "column": cell["column"],
            "stock_code": cell["stock_code"], "report_year": cell["report_year"],
            "report_period": cell["report_period"], "snapshot_stored_value": cell["stored_value"],
            "matching_live_rows": len(rows),
            "live_stored_value": str(rows[0].get(cell["column"])) if len(rows) == 1 else None,
            "reason": "match" if matches else (
                "missing_or_duplicate_business_key" if len(rows) != 1 else "stored_value_differs"
            ),
        })
    counts = Counter(record["matches"] for record in results)
    return {
        "reference_cell_count": len(results), "matched_cells": counts[True],
        "mismatched_cells": counts[False], "items": results,
        "all_match": bool(results) and counts[False] == 0, "reference_sql_executed": 0,
    }
