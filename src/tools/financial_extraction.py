"""财务抽取的数字保真与入库前纯校验，不连接模型或数据库。"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import json
import re
from typing import Any, Sequence

import pandas as pd


REQUIRED_VALUES = {
    "core": ("total_operating_revenue", "net_profit_10k_yuan"),
    "income": ("total_operating_revenue", "net_profit", "operating_expense_cost_of_sales"),
    "balance": ("asset_total_assets", "liability_total_liabilities", "equity_total_equity"),
    "cash": ("operating_cf_net_amount", "net_cash_flow"),
}
NON_NUMERIC_FIELDS = {
    "stock_code", "stock_abbr", "report_year", "report_period", "extraction_notes", "serial_number",
}


def finite_decimal(value: Any) -> Decimal | None:
    """解析有限数值；缺失、布尔值和非法文本返回None，不以零替代。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def dataframe_to_markdown(frame: pd.DataFrame | None) -> str:
    """将表格原值输出为Markdown，禁止tabulate再次将数字字符串转成浮点数。"""
    if frame is None:
        return "未提取到此表，不得从其他报表猜测补齐。"
    return frame.to_markdown(index=False, disable_numparse=True)


def parse_extraction_record(content: str, expected_fields: Sequence[str]) -> dict[str, Any]:
    """解析字段齐全的JSON对象，保留十进制精度并拒绝非有限值和未知字段。"""
    if not isinstance(content, str):
        raise ValueError("抽取响应必须为JSON文本")
    text = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()

    def reject_constant(value: str) -> None:
        """拒绝JSON标准之外的NaN和Infinity。"""
        raise ValueError(f"抽取结果包含非有限数值：{value}")

    record = json.loads(text, parse_float=Decimal, parse_constant=reject_constant)
    if not isinstance(record, dict):
        raise ValueError("抽取响应必须为JSON对象")
    missing = set(expected_fields) - set(record)
    unknown = set(record) - set(expected_fields) - {"extraction_notes"}
    if missing or unknown:
        raise ValueError(f"抽取字段不匹配：缺失={sorted(missing)}，未知={sorted(unknown)}")
    if not isinstance(record.get("extraction_notes"), str) or not record["extraction_notes"].strip():
        raise ValueError("抽取结果必须包含非空extraction_notes")
    return record


def bind_report_identity(
    records: Sequence[dict[str, Any]], stock_code: str | None, stock_abbr: str | None,
) -> list[dict[str, Any]]:
    """用已知身份补空值，代码冲突阻断；简称可能变更，不覆盖原简称或年度。"""
    bound = []
    for record in records:
        current = dict(record)
        for field, known in (("stock_code", stock_code), ("stock_abbr", stock_abbr)):
            if not known:
                continue
            if field == "stock_code" and current.get(field) not in (None, "", known):
                raise ValueError(f"抽取{field}与文件身份不一致")
            if current.get(field) in (None, ""):
                current[field] = known
        bound.append(current)
    return bound


class FinancialRecordValidator:
    """校验四表身份、关键原值和明确口径的算术关系，另存未比较状态。"""

    def __init__(
        self, amount_tolerance: Decimal | str = Decimal("0.02"),
        ratio_tolerance: Decimal | str = Decimal("0.02"),
    ) -> None:
        """接收万元和百分点阈值；阈值只用于新抽取验收，不修改题目评分。"""
        self.amount_tolerance = finite_decimal(amount_tolerance)
        self.ratio_tolerance = finite_decimal(ratio_tolerance)
        if (
            self.amount_tolerance is None or self.ratio_tolerance is None
            or self.amount_tolerance < 0 or self.ratio_tolerance < 0
        ):
            raise ValueError("抽取校验阈值必须是有限非负数")
        self.errors: list[str] = []
        self.checks: list[dict[str, Any]] = []

    def validate_format(self, record_dict: dict[str, Any]) -> list[str]:
        """核验代码、简称、年度及期间，禁止缺年度记录进入入库阶段。"""
        if not isinstance(record_dict, dict):
            return ["记录必须为字典"]
        errors = []
        code = record_dict.get("stock_code")
        if not isinstance(code, str) or re.fullmatch(r"\d{6}", code) is None:
            errors.append("股票代码格式错误")
        name = record_dict.get("stock_abbr")
        if not isinstance(name, str) or not name.strip():
            errors.append("股票简称缺失")
        if re.fullmatch(r"20\d{2}", str(record_dict.get("report_year", ""))) is None:
            errors.append("报告年度缺失或格式错误")
        if record_dict.get("report_period") not in ("FY", "Q1", "HY", "Q3"):
            errors.append("报告期格式错误")
        return errors

    def _compare(
        self, name: str, actual: Any, expected: Any, tolerance: Decimal, reason: str = "缺少操作数",
    ) -> list[str]:
        """保存通过、失败及不适用状态，未比较不能记作通过。"""
        actual_number, expected_number = finite_decimal(actual), finite_decimal(expected)
        if actual_number is None or expected_number is None:
            self.checks.append({"rule": name, "status": "not_comparable", "reason": reason})
            return []
        difference = actual_number - expected_number
        passed = abs(difference) <= tolerance
        self.checks.append({
            "rule": name, "status": "passed" if passed else "failed",
            "actual": str(actual_number), "expected": str(expected_number),
            "difference": str(difference), "tolerance": str(tolerance),
        })
        return [] if passed else [name]

    def validate_business_logic(
        self, core_dict: dict[str, Any], income_dict: dict[str, Any],
        balance_dict: dict[str, Any], cash_dict: dict[str, Any],
    ) -> list[str]:
        """按新抽取字段口径复算；不把归母等同合并，也不忽略汇率影响。"""
        errors = []
        revenue = finite_decimal(income_dict.get("total_operating_revenue"))
        cost = finite_decimal(income_dict.get("operating_expense_cost_of_sales"))
        profit = finite_decimal(income_dict.get("net_profit"))
        assets = finite_decimal(balance_dict.get("asset_total_assets"))
        liabilities = finite_decimal(balance_dict.get("liability_total_liabilities"))
        equity = finite_decimal(balance_dict.get("equity_total_equity"))
        total = liabilities + equity if liabilities is not None and equity is not None else None
        errors.extend(self._compare(
            "资产负债表不平衡", assets, total, self.amount_tolerance,
        ))
        ratio = liabilities / assets * 100 if assets is not None and assets > 0 and liabilities is not None else None
        errors.extend(self._compare(
            "资产负债率计算不一致", balance_dict.get("asset_liability_ratio"),
            ratio, self.ratio_tolerance, "缺少比率或操作数，或资产非正",
        ))
        errors.extend(self._compare(
            "利润表与核心表营业收入不一致", core_dict.get("total_operating_revenue"),
            revenue, self.amount_tolerance,
        ))
        margin = (revenue - cost) / revenue * 100 if revenue is not None and revenue > 0 and cost is not None else None
        errors.extend(self._compare(
            "毛利率计算不一致", core_dict.get("gross_profit_margin"),
            margin, self.ratio_tolerance, "缺少比率或操作数，或营业收入非正",
        ))
        net_margin = profit / revenue * 100 if revenue is not None and revenue > 0 and profit is not None else None
        errors.extend(self._compare(
            "合并销售净利率计算不一致", core_dict.get("net_profit_margin"),
            net_margin, self.ratio_tolerance, "缺少比率或操作数，或营业收入非正",
        ))
        self.checks.extend([
            {
                "rule": "归母与合并净利润跨表相等", "status": "not_comparable",
                "reason": "两字段口径不同，不要求相等",
            },
            {
                "rule": "三类现金流之和等于现金净增加额", "status": "not_comparable",
                "reason": "未认证汇率等其他影响及相应单位，不能据简单求和判错",
            },
        ])
        return errors

    def validate_all(
        self, core_dict: dict[str, Any], income_dict: dict[str, Any],
        balance_dict: dict[str, Any], cash_dict: dict[str, Any],
    ) -> tuple[bool, list[str]]:
        """执行入库前校验；关键缺值和非法数值阻断，可选缺值留存未比较状态。"""
        self.errors = []
        self.checks = []
        records = dict(zip(REQUIRED_VALUES, (core_dict, income_dict, balance_dict, cash_dict)))
        for table, record in records.items():
            self.errors.extend(f"{table}：{error}" for error in self.validate_format(record))
            if not isinstance(record, dict):
                continue
            for field in REQUIRED_VALUES[table]:
                if finite_decimal(record.get(field)) is None:
                    self.errors.append(f"{table}.{field}关键数值缺失或非法")
            for field, value in record.items():
                if field not in NON_NUMERIC_FIELDS and value is not None and finite_decimal(value) is None:
                    self.errors.append(f"{table}.{field}不是有限数值")
        if self.errors:
            self.checks.append({"rule": "基础字段及类型", "status": "failed"})
            return False, list(self.errors)
        identities = {
            tuple(str(record[field]) for field in ("stock_code", "report_year", "report_period"))
            for record in records.values()
        }
        if len(identities) != 1:
            self.errors.append("四表公司、年度或期间不一致")
            self.checks.append({"rule": "四表身份一致性", "status": "failed"})
            return False, list(self.errors)
        self.errors.extend(self.validate_business_logic(core_dict, income_dict, balance_dict, cash_dict))
        return not self.errors, list(self.errors)
