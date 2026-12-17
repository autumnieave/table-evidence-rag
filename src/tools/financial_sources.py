"""财务原值的限定来源认证：按快照登记，逐表、字段、公司、期间及实时值匹配。"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import hashlib
import json
import logging
from pathlib import Path, PureWindowsPath
import re
from typing import Any


logger = logging.getLogger(__name__)
_PROFIT_TABLES = {
    "net_profit": "income_sheet",
    "net_profit_10k_yuan": "core_performance_indicators_sheet",
}


def certified_profit_fields(
    manifest: dict[str, Any] | None, code: str, year: int, period: str,
) -> list[str]:
    """返回同股票、报告期有累计合并认证的字段，利润表优先；不从清单取金额。"""
    return [
        field for field, table in _PROFIT_TABLES.items()
        if any(
            record.get("table") == table and record.get("field") == field
            and record.get("stock_code") == code and record.get("report_year") == year
            and record.get("report_period") == period
            and record.get("scope") == "consolidated_net_profit"
            and record.get("period_basis") == "year_to_date"
            for record in (manifest or {}).get("records", [])
        )
    ]


def load_financial_sources(config: Any) -> dict[str, Any] | None:
    """读取显式配置且指纹匹配的来源清单；缺失或无效时保持未认证。"""
    path = getattr(config, "FINANCIAL_SOURCE_MANIFEST_PATH", "")
    expected = getattr(config, "FINANCIAL_SOURCE_MANIFEST_SHA256", "")
    if not isinstance(path, str) or not isinstance(expected, str) or not path or not expected:
        return None
    try:
        if re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise ValueError("invalid_manifest_hash")
        content = Path(path).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("manifest_hash_mismatch")
        manifest = json.loads(content)
        if (
            manifest["version"] != "financial_source_v1"
            or re.fullmatch(r"[0-9a-f]{64}", manifest["snapshot_sha256"]) is None
            or not isinstance(manifest["records"], list)
        ):
            raise ValueError("unsupported_source_manifest")
        seen = set()
        for record in manifest["records"]:
            key = tuple(record[field] for field in ("table", "field", "stock_code", "report_year", "report_period"))
            if (
                record["table"] != _PROFIT_TABLES.get(record["field"])
                or record["scope"] != "consolidated_net_profit"
                or record["period_basis"] != "year_to_date"
                or record["report_period"] not in {"Q1", "HY", "Q3", "FY"}
                or type(record["report_year"]) is not int
                or re.fullmatch(r"\d{6}", record["stock_code"]) is None
                or re.fullmatch(r"[0-9a-f]{64}", record["source_sha256"]) is None
                or type(record["physical_page_1based"]) is not int
                or record["physical_page_1based"] < 1
                or not isinstance(record["source_path"], str) or not PureWindowsPath(record["source_path"]).name
                or not Decimal(record["value"]).is_finite()
                or key in seen
            ):
                raise ValueError("invalid_source_record")
            seen.add(key)
        return manifest
    except (OSError, ValueError, KeyError, TypeError, InvalidOperation):
        logger.warning("财务来源清单缺失或校验失败，保留原值未认证边界")
        return None


def verify_profit_source(
    manifest: dict[str, Any] | None, row: dict[str, Any], field: str, value: Any,
    period: str | None = None,
) -> dict[str, Any] | None:
    """只认证与来源清单精确匹配的累计原值，不由金额认证推导跨期可比性。"""
    if manifest is None or field not in _PROFIT_TABLES or value is None:
        return None
    try:
        actual = Decimal(str(value))
        year = int(row["report_year"])
        code = str(row["stock_code"])
        if not actual.is_finite():
            return None
        for record in manifest["records"]:
            if (
                record["table"] == _PROFIT_TABLES[field] and record["field"] == field
                and record["stock_code"] == code and record["report_year"] == year
                and record["report_period"] == (period or row.get("report_period"))
                and record["scope"] == "consolidated_net_profit"
                and record["period_basis"] == "year_to_date"
                and Decimal(record["value"]) == actual
            ):
                return {
                    "scope": "consolidated_net_profit", "period_basis": "year_to_date",
                    "snapshot_sha256": manifest["snapshot_sha256"],
                    "source_sha256": record["source_sha256"],
                    "source_file": PureWindowsPath(record.get("source_path", "")).name,
                    "physical_page_1based": record["physical_page_1based"],
                    "cross_period_certified": False,
                }
    except (KeyError, ValueError, TypeError, InvalidOperation):
        return None
    return None
