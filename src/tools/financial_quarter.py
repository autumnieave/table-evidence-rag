"""明确单季查数的受控取数、差分、筛选与完整清单输出。"""

from __future__ import annotations

import operator
import re
from decimal import Decimal, InvalidOperation
from statistics import median
from typing import Any

from tools.financial_sources import verify_profit_source

_INCOME_FIELDS = (
    "total_operating_revenue", "net_profit", "total_profit", "operating_profit", "other_income",
    "operating_expense_cost_of_sales", "operating_expense_selling_expenses",
    "operating_expense_administrative_expenses", "operating_expense_financial_expenses",
    "operating_expense_rnd_expenses", "operating_expense_taxes_and_surcharges",
    "total_operating_expenses", "asset_impairment_loss", "credit_impairment_loss",
)
_CASH_FIELDS = (
    "operating_cf_net_amount", "operating_cf_cash_from_sales", "investing_cf_net_amount",
    "investing_cf_cash_for_investments", "investing_cf_cash_from_investment_recovery",
    "financing_cf_net_amount", "financing_cf_cash_from_borrowing",
    "financing_cf_cash_for_debt_repayment", "net_cash_flow",
)
_BALANCE_FIELDS = (
    "asset_liability_ratio", "asset_total_assets", "liability_total_liabilities",
    "asset_cash_and_cash_equivalents", "asset_accounts_receivable", "asset_inventory",
    "equity_unappropriated_profit", "equity_total_equity",
)
_FIELD_TABLE = {
    **dict.fromkeys(_INCOME_FIELDS, "income_sheet"),
    **dict.fromkeys(_CASH_FIELDS, "cash_flow_sheet"),
    **dict.fromkeys(_BALANCE_FIELDS, "balance_sheet"),
    "net_profit_10k_yuan": "core_performance_indicators_sheet",
}
_PROFIT_FIELDS = {"net_profit", "net_profit_10k_yuan"}
_TAGS = {"stock_code", "stock_abbr", "report_year", "report_period"}
_OPS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le, "=": operator.eq}
_LABELS = {
    "total_operating_revenue": "营业总收入", "total_profit": "利润总额",
    "operating_cf_net_amount": "经营活动现金流量净额", "asset_liability_ratio": "资产负债率",
    "asset_total_assets": "总资产", "liability_total_liabilities": "总负债",
    "operating_expense_cost_of_sales": "营业成本",
    "gross_profit_margin": "销售毛利率",
    "operating_revenue_yoy_growth": "营业总收入同比",
    "total_profit_yoy_growth": "利润总额同比",
    "net_profit": "库内净利润（合并口径未认证）",
    "net_profit_10k_yuan": "库内指标表净利润（合并口径未认证）",
}
_GROWTH_BASES = {
    "operating_revenue_yoy_growth": "total_operating_revenue",
    "total_profit_yoy_growth": "total_profit",
}
_PERCENT_FIELDS = {"asset_liability_ratio", "gross_profit_margin", *_GROWTH_BASES}


def quarter_scope(question: str) -> tuple[list[int], str, str | None] | None:
    """解析明确单季的年份及累计原料期；不把含糊Q3或累计请求当单季。"""
    years = sorted({int(year) for year in re.findall(r"(?<!\d)(20\d{2})(?!\d)", question)})
    for start, end in re.findall(
        r"(?<!\d)(20\d{2})\s*年?\s*[-–—~～至到]\s*(20\d{2})(?!\d)", question,
    ):
        years = sorted(set(years) | set(range(int(start), int(end) + 1)))
    quarters = re.findall(r"第([一二三四1234])季度", question)
    if not quarters and ("单季" in question or "单季度" in question):
        quarters = re.findall(r"Q([1-4])", question, flags=re.IGNORECASE)
    numbers = {"一": 1, "二": 2, "三": 3, "四": 4, "1": 1, "2": 2, "3": 3, "4": 4}
    quarters = {numbers[value] for value in quarters}
    if not years or len(quarters) != 1:
        return None
    if any(term in question for term in ("累计", "前三季度", "上半年", "历年")):
        return None
    number = next(iter(quarters))
    return years, ("Q1", "HY", "Q3", "FY")[number - 1], (None, "Q1", "HY", "Q3")[number - 1]


def explicit_quarter(question: str) -> tuple[int, str, str | None] | None:
    """返回明确单年单季；兼容原值查询调用者，不把同比基期当成累计。"""
    scope = quarter_scope(question)
    if scope is None or len(scope[0]) != 1:
        return None
    return scope[0][0], scope[1], scope[2]


def build_quarter_plan(question: str, metric_plan: dict[str, Any] | None) -> dict[str, Any] | None:
    """编译单季原值、同比、跨年毛利率及现金流利润候选分组；未知语义不猜测。"""
    period = quarter_scope(question)
    if not period or not metric_plan or metric_plan.get("unsupported_metrics"):
        return None
    calculation = metric_plan.get("calculation", {})
    kind = calculation.get("kind")
    if "环比" in question or kind not in {
        "raw", "compare", "cash_profit_groups", "industry_mean", "multi_period_history",
    }:
        return None
    if kind == "multi_period_history" and (
        len(period[0]) < 2
        or metric_plan.get("time_grain", {}).get("mode") != "single"
        or metric_plan.get("time_grain", {}).get("report_period") != period[1]
    ):
        return None
    fields = [field for field in metric_plan.get("standard_fields", []) if field not in _TAGS]
    if not fields or any(field not in _FIELD_TABLE and field not in _PERCENT_FIELDS for field in fields):
        return None
    industry_mean = calculation.get("kind") == "industry_mean"
    if industry_mean and (
        "asset_liability_ratio" not in fields
        or set(fields) - {"asset_liability_ratio", "liability_total_liabilities", "asset_total_assets"}
        or len(period[0]) != 1
    ):
        return None
    cash_profit = "净利润" in question and "现金流" in question and any(
        word in question for word in ("比值", "匹配度", "/净利润", "／净利润", "与净利润之比")
    )
    ratio_range = None
    if cash_profit or calculation.get("kind") == "cash_profit_groups":
        if not cash_profit or calculation.get("kind") != "cash_profit_groups" or len(period[0]) != 1:
            return None
        if any(term in question for term in ("周转率", "周转天数", "开区间", "不含边界")):
            return None
        interval = calculation.get("ratio_range", {})
        bounds = re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)\s*[-–—~～至到]\s*(\d+(?:\.\d+)?)(?![\d.%％])", question)
        if len(bounds) != 1 or interval.get("inclusive") is not True:
            return None
        try:
            lower, upper = Decimal(str(interval["lower"])), Decimal(str(interval["upper"]))
            if not (lower.is_finite() and upper.is_finite() and lower <= upper):
                return None
            if (lower, upper) != tuple(Decimal(value) for value in bounds[0]):
                return None
        except (KeyError, InvalidOperation):
            return None
        if not {"operating_cf_net_amount", "net_profit"}.issubset(fields):
            return None
        if set(fields) - {
            "operating_cf_net_amount", "net_profit", "asset_liability_ratio",
            "asset_accounts_receivable", "asset_inventory", "asset_total_assets",
        }:
            return None
        if "归母" in question or "归属于母公司" in question:
            return None
        ratio_range = {"lower": lower, "upper": upper}
        fields = list(dict.fromkeys(fields + [
            "asset_liability_ratio", "asset_accounts_receivable", "asset_inventory", "asset_total_assets",
        ]))
    if "毛利率" in question and "gross_profit_margin" not in fields:
        return None
    if "同比" in question:
        if "total_profit" in fields:
            fields.append("total_profit_yoy_growth")
        elif any(field in _GROWTH_BASES for field in fields) or (
            "gross_profit_margin" not in fields and "total_operating_revenue" in fields
            and any(word in question for word in ("收入", "营收"))
        ):
            fields.append("operating_revenue_yoy_growth")
        elif "gross_profit_margin" not in fields:
            return None
    fields = list(dict.fromkeys(fields))
    source_fields = []
    for field in fields:
        source_fields.extend(
            ("total_operating_revenue", "operating_expense_cost_of_sales")
            if field == "gross_profit_margin" else (_GROWTH_BASES.get(field, field),)
        )
    filters = metric_plan.get("filter_terms", {})
    thresholds = filters.get("thresholds")
    if thresholds is None:
        thresholds = [filters["threshold"]] if filters.get("threshold") else []
    if not isinstance(thresholds, list):
        return None
    for threshold in thresholds:
        if not isinstance(threshold, dict):
            return None
        if threshold.get("field") not in fields or threshold.get("op") not in _OPS:
            return None
        try:
            if not Decimal(str(threshold["value"])).is_finite():
                return None
        except (KeyError, InvalidOperation):
            return None
    if ratio_range is not None and thresholds:
        return None
    companies = filters.get("companies") or ([filters["company"]] if filters.get("company") else [])
    if not isinstance(companies, list) or any(not isinstance(company, str) or not company for company in companies):
        return None
    if filters.get("scope") == "named" and not companies:
        return None
    if industry_mean and (companies or thresholds):
        return None
    years = period[0]
    if "同比" in question and "gross_profit_margin" in fields and len(years) == 1:
        years = [years[0] - 1, years[0]]
    yoy = any(field in _GROWTH_BASES for field in fields)
    source_years = sorted(set(years) | {year - 1 for year in years if yoy})
    requested_count = re.search(r"(\d+)\s*家(?:公司|企业)", question)
    return {
        "year": years[0], "years": years, "source_years": source_years,
        "period": period[1], "previous": period[2],
        "fields": fields, "source_fields": list(dict.fromkeys(source_fields)),
        "thresholds": thresholds, "companies": companies,
        "cash_profit_range": ratio_range,
        "industry_mean": industry_mean,
        "requested_count": int(requested_count.group(1)) if requested_count else None,
    }


def quarter_source_sql(plan: dict[str, Any]) -> str:
    """生成白名单累计原料查询与样本计数；调用方仍须执行全部SQL安全闸门。"""
    from pymysql.converters import escape_string

    fields = plan["source_fields"]
    tables = list(dict.fromkeys(_FIELD_TABLE[field] for field in fields))
    if "income_sheet" in tables:
        tables.remove("income_sheet")
        tables.insert(0, "income_sheet")
    aliases = {table: f"t{index + 1}" for index, table in enumerate(tables)}
    base = tables[0]
    selected = [f"t1.{tag}" for tag in ("stock_code", "stock_abbr", "report_year", "report_period")]
    joins = []
    for table, alias in aliases.items():
        if alias != "t1":
            joins.append(
                f"LEFT JOIN {table} {alias} ON {alias}.stock_code=t1.stock_code "
                f"AND {alias}.report_year=t1.report_year AND {alias}.report_period=t1.report_period"
            )
        flow_fields = [field for field in fields if _FIELD_TABLE[field] == table and field not in _BALANCE_FIELDS]
        if flow_fields and plan["previous"]:
            joins.append(
                f"LEFT JOIN {table} {alias}p ON {alias}p.stock_code={alias}.stock_code "
                f"AND {alias}p.report_year={alias}.report_year AND {alias}p.report_period='{plan['previous']}'"
            )
    for field in fields:
        alias = aliases[_FIELD_TABLE[field]]
        selected.append(f"{alias}.{field} AS {field}__current")
        if field not in _BALANCE_FIELDS and plan["previous"]:
            selected.append(f"{alias}p.{field} AS {field}__previous")
    year_filter = (
        f"t1.report_year={plan['source_years'][0]}" if len(plan["source_years"]) == 1
        else "t1.report_year IN (" + ",".join(map(str, plan["source_years"])) + ")"
    )
    where = f"{year_filter} AND t1.report_period='{plan['period']}'"
    if plan["companies"]:
        companies = []
        for company in plan["companies"]:
            if company.isdigit():
                companies.append(f"t1.stock_code='{escape_string(company.zfill(6))}'")
            else:
                companies.append(f"t1.stock_abbr='{escape_string(company)}'")
        where += " AND (" + " OR ".join(companies) + ")"
    return (
        "SELECT " + ", ".join(selected) + f" FROM {base} t1 " + " ".join(joins)
        + f" WHERE {where} ORDER BY t1.stock_code, t1.report_year;"
        + f" SELECT COUNT(*) AS _sample_count FROM {base} t1 WHERE {where}"
    )


def evaluate_quarter_rows(
    plan: dict[str, Any], rows: list[dict[str, Any]],
    source_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """对原料做Decimal差分与三值筛选；缺值不补零，明确失败优先于未知。"""
    matched, excluded, unknown = [], [], []
    sample_counts = [int(row["_sample_count"]) for row in rows if "_sample_count" in row]
    if len(sample_counts) != 1:
        raise ValueError("单季取数缺少独立样本计数")
    seen = set()
    sources = {}
    for raw in rows:
        if "_sample_count" in raw:
            continue
        key = (raw.get("stock_code"), raw.get("report_year"), raw.get("report_period"))
        if not key[0] or key in seen:
            raise ValueError("单季取数公司期间重复或缺少标识")
        seen.add(key)
        if raw.get("report_year") not in plan["source_years"] or raw.get("report_period") != plan["period"]:
            raise ValueError("单季取数返回了计划外期间")
        derived = {tag: raw.get(tag) for tag in _TAGS}
        derived["_source_values"] = {}
        for field in plan["source_fields"]:
            current, previous = raw.get(f"{field}__current"), raw.get(f"{field}__previous")
            needs_previous = field not in _BALANCE_FIELDS and plan["previous"] is not None
            derived["_source_values"][field] = {"current": current, "previous": previous}
            if current is None or (needs_previous and previous is None):
                derived[field] = None
            else:
                value = Decimal(str(current))
                prior = Decimal(str(previous)) if needs_previous else Decimal(0)
                derived[field] = value - prior if value.is_finite() and prior.is_finite() else None
        if source_manifest is not None and _PROFIT_FIELDS.intersection(plan["source_fields"]):
            derived["_profit_source_verification"] = {}
            for field in _PROFIT_FIELDS.intersection(plan["source_fields"]):
                values = derived["_source_values"][field]
                derived["_profit_source_verification"][field] = {
                    "current": verify_profit_source(source_manifest, raw, field, values["current"]),
                    "previous": verify_profit_source(source_manifest, raw, field, values["previous"], plan["previous"])
                    if plan["previous"] else None,
                    "cross_period_certified": False,
                }
        sources[(str(raw["stock_code"]), raw["report_year"])] = derived
    if plan.get("cash_profit_range") is not None:
        result = _evaluate_cash_profit_groups(plan, sources, sample_counts[0], len(seen))
        return _attach_profit_sources(plan, result) if source_manifest is not None else result
    for (code, year), derived in sources.items():
        if year not in plan["years"]:
            continue
        reasons = {}
        if "gross_profit_margin" in plan["fields"]:
            revenue, cost = derived["total_operating_revenue"], derived["operating_expense_cost_of_sales"]
            derived["gross_profit_margin"] = (
                (revenue - cost) / revenue * 100 if revenue is not None and revenue > 0 and cost is not None
                else None
            )
            if derived["gross_profit_margin"] is None:
                reasons["gross_profit_margin"] = "单季收入非正或收入/营业成本原料缺失"
        for field, base in _GROWTH_BASES.items():
            if field not in plan["fields"]:
                continue
            baseline = sources.get((code, year - 1), {}).get(base)
            value = derived[base]
            derived[field] = (value - baseline) / baseline * 100 if (
                value is not None and baseline is not None and baseline > 0
            ) else None
            if derived[field] is None:
                reasons[field] = "当期或上年同季原料缺失/非正基期，不用累计同比替代"
        missing = [field for field in plan["fields"] if derived[field] is None]
        decisions = [
            None if derived[item["field"]] is None else
            _OPS[item["op"]](derived[item["field"]], Decimal(str(item["value"])))
            for item in plan["thresholds"]
        ]
        derived["_missing_fields"] = missing
        derived["_missing_reasons"] = reasons
        if False in decisions:
            excluded.append(derived)
        elif missing:
            unknown.append(derived)
        else:
            matched.append(derived)
    if sample_counts[0] < len(seen):
        raise ValueError("单季取数样本计数小于明细数")
    result = {
        "matched": matched, "excluded": excluded, "unknown": unknown,
        "sample_count": sample_counts[0], "returned_count": len(seen),
        "source_rows": list(sources.values()),
        **({"profit_basis": "unverified_not_consolidated"} if _PROFIT_FIELDS.intersection(plan["fields"]) else {}),
    }
    return _attach_profit_sources(plan, result) if source_manifest is not None else result


def _attach_profit_sources(plan: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """区分累计原料认证与单季合并范围认证，未决差分不自动放行。"""
    fields = _PROFIT_FIELDS.intersection(plan["fields"])
    if not fields:
        return result
    verified = 0
    for row in result["source_rows"]:
        if row["report_year"] not in plan["years"]:
            continue
        proofs = row.get("_profit_source_verification", {})
        if all(
            proofs.get(field, {}).get("current")
            and (not plan["previous"] or proofs.get(field, {}).get("previous"))
            for field in fields
        ):
            verified += 1
    result["profit_source_verified_count"] = verified
    result["profit_source_pending_count"] = result["sample_count"] - verified
    if verified:
        result["profit_basis"] = "consolidated_sources_verified_cross_period_pending"
    return result


def computation_status(plan: dict[str, Any], result: dict[str, Any]) -> list[dict[str, Any]]:
    """提取逐公司、期间、字段的可用性与增减方向；不向研报解释泄漏金额或比率。"""
    statuses = []
    for group in ("matched", "excluded", "unknown"):
        for row in result.get(group) or []:
            for field in plan["fields"]:
                value = row.get(field)
                status = {
                    "company": row.get("stock_abbr"), "stock_code": row.get("stock_code"),
                    "report_year": row.get("report_year"), "period": plan["period"],
                    "field": field, "available": value is not None,
                }
                if field in _GROWTH_BASES and value is not None:
                    status["direction"] = "increase" if value > 0 else "decrease" if value < 0 else "unchanged"
                statuses.append(status)
    return statuses


def _evaluate_cash_profit_groups(
    plan: dict[str, Any], sources: dict[tuple[str, int], dict[str, Any]],
    sample_count: int, returned_count: int,
) -> dict[str, Any]:
    """按库内原值计算候选分组；分母语义未认证不伪装为合并口径金标。"""
    if sample_count < returned_count:
        raise ValueError("单季取数样本计数小于明细数")
    groups: dict[str, list[dict[str, Any]]] = {
        name: [] for name in ("positive_in", "positive_out", "negative", "zero", "missing")
    }
    lower, upper = (plan["cash_profit_range"][key] for key in ("lower", "upper"))
    for row in sources.values():
        cash, profit = row["operating_cf_net_amount"], row["net_profit"]
        row["cash_profit_ratio"] = cash / profit if cash is not None and profit not in (None, 0) else None
        if profit is None:
            group = "missing"
        elif profit < 0:
            group = "negative"
        elif profit == 0:
            group = "zero"
        elif cash is None:
            group = "missing"
        else:
            group = "positive_in" if lower <= row["cash_profit_ratio"] <= upper else "positive_out"
        row["_ratio_group"] = group
        assets = row["asset_total_assets"]
        row["receivable_to_assets_pct"] = (
            row["asset_accounts_receivable"] / assets * 100
            if assets is not None and assets > 0 and row["asset_accounts_receivable"] is not None else None
        )
        row["inventory_to_assets_pct"] = (
            row["asset_inventory"] / assets * 100
            if assets is not None and assets > 0 and row["asset_inventory"] is not None else None
        )
        groups[group].append(row)
    statistics = {}
    for name in ("positive_in", "positive_out"):
        statistics[name] = {}
        for field in ("asset_liability_ratio", "receivable_to_assets_pct", "inventory_to_assets_pct"):
            values = [row[field] for row in groups[name] if row[field] is not None]
            statistics[name][field] = {
                "mean": sum(values, Decimal(0)) / len(values) if values else None,
                "median": median(values) if values else None,
                "valid_n": len(values), "missing_n": len(groups[name]) - len(values),
            }
    return {
        "matched": groups["positive_in"], "excluded": groups["positive_out"] + groups["negative"] + groups["zero"],
        "unknown": groups["missing"], "source_rows": list(sources.values()),
        "sample_count": sample_count, "returned_count": returned_count,
        "cash_profit_groups": groups, "group_statistics": statistics,
        "profit_basis": "unverified_not_consolidated",
        "consolidated_verified_count": 0, "semantic_pending_count": sample_count,
    }


def _render_cash_profit_groups(plan: dict[str, Any], result: dict[str, Any]) -> str:
    """输出全样本候选名单、负利润隔离与代理统计，并保留利润口径缺口。"""
    lower, upper = (plan["cash_profit_range"][key] for key in ("lower", "upper"))
    scope_notice = (
        f"\n\n**累计原料来源：{result['profit_source_verified_count']}家两期利润原值"
        "已匹配合并利润来源；其余来源保持待核。"
        "跨报告合并范围可比性仍未认证，下面单季差分与比值分组仍为待核候选。**"
        if result.get("profit_source_verified_count") else
        "\n\n**口径限制：题目默认要求合并净利润；历史入库规则却要求净利润类字段取归母净利润，"
        "现库未提供逐行原始标签、少数股东损益及合并范围可比性证明。"
        "因此以下仅为库字段机械计算的待核候选，不是合并口径答案；不得把归母当作合并净利润。**"
    )
    text = (
        f"{plan['years'][0]}年单季计算："
        f"经营现金流与库内净利润均用{plan['period']}累计"
        + (f"减{plan['previous']}累计" if plan["previous"] else "值直接取第一季度")
        + "，两者同为万元，比值直接相除、不乘100、不差分累计比值。分组采用未舍入原值，表内展示六位小数。"
        + scope_notice
        + f"\n\n库内当期利润表样本{result['sample_count']}家，取回{result['returned_count']}家；"
        f"合并口径已认证{result['consolidated_verified_count']}家，口径待核{result['semantic_pending_count']}家"
        "（已认证0家表示未完成认证，不表示没有满足条件的公司）。"
        "这是库内样本，不代表行业全量。"
    )
    if result["sample_count"] > result["returned_count"]:
        text += (
            f" 安全行数上限导致{result['sample_count'] - result['returned_count']}家未取回，"
            "下列名单及统计仅覆盖已返回样本，不能声称完整。"
        )
    titles = {
        "positive_in": f"正利润、比值在闭区间[{lower}, {upper}]内",
        "positive_out": "正利润、比值偏离区间",
        "negative": "负利润（单独列示，不并入正利润两组）",
        "zero": "零利润（比值未定义）",
        "missing": "原料缺失（不补零）",
    }
    for name, entries in result["cash_profit_groups"].items():
        text += f"\n\n### 库字段候选：{titles[name]}，{len(entries)}家"
        if not entries:
            continue
        text += "\n\n| 代码 | 公司 | 单季经营现金流净额（万元） | 单季库内净利润（万元） | 比值（倍） | 缺失原料 |\n| --- | --- | --- | --- | --- | --- |"
        for row in entries:
            values = [row[field] for field in ("operating_cf_net_amount", "net_profit", "cash_profit_ratio")]
            cells = [str(row.get("stock_code") or ""), str(row.get("stock_abbr") or "")]
            cells.extend("缺失/未定义" if value is None else f"{value:.6f}" for value in values)
            missing = [
                f"{_LABELS.get(field, field)}{period}"
                for field, values in row["_source_values"].items()
                for period, key in ((plan["period"], "current"), (plan["previous"], "previous"))
                if period and values[key] is None and (key == "current" or field not in _BALANCE_FIELDS)
            ]
            cells.append("、".join(missing) or "无")
            text += "\n| " + " | ".join(cell.replace("|", "\\|").replace("\n", " ") for cell in cells) + " |"
    text += (
        "\n\n### 库字段候选分组的季末资产质量代理（非合并口径结论）"
        "\n\n应收占比=应收账款/总资产×100%，存货占比=存货/总资产×100%；"
        "总资产缺失或非正时占比未知，不补零。缺代理不改变比值分组。"
        "\n\n| 候选组 | 代理指标（%） | 均值 | 中位数 | 有效N | 缺失N |\n| --- | --- | --- | --- | --- | --- |"
    )
    labels = {
        "asset_liability_ratio": "资产负债率", "receivable_to_assets_pct": "应收账款/总资产",
        "inventory_to_assets_pct": "存货/总资产",
    }
    for name, statistics in result["group_statistics"].items():
        for field, summary in statistics.items():
            values = ["未知" if summary[key] is None else f"{summary[key]:.6f}" for key in ("mean", "median")]
            text += f"\n| {titles[name]} | {labels[field]} | " + " | ".join(values) + f" | {summary['valid_n']} | {summary['missing_n']} |"
    text += (
        "\n\n这些代理只能描述当前候选分组，不能证明整体资产质量或现金流匹配的因果效应。"
        "完成题目仍需同一合并范围、同期间的合并净利润原始证据；不能用候选数替代合并口径公司数。"
    )
    return text


def render_quarter_result(plan: dict[str, Any], result: dict[str, Any]) -> str:
    """用程序完整输出匹配与待定清单、单位、差分来源及样本覆盖边界。"""
    if plan.get("cash_profit_range") is not None:
        return _render_cash_profit_groups(plan, result)
    if plan.get("industry_mean"):
        values = [
            row["asset_liability_ratio"] for row in result["source_rows"]
            if row["asset_liability_ratio"] is not None
        ]
        mean = sum(values, Decimal(0)) / len(values) if values else None
        text = (
            f"{plan['year']}年{plan['period']}季末资产负债率，采用库内逐家公司比率的简单算术平均，"
            "不是总负债合计/总资产合计。"
            f"\n\n数据库当期样本 {result['sample_count']} 家，取回 {result['returned_count']} 家，"
            f"比率有效 {len(values)} 家，比率缺值 {result['returned_count'] - len(values)} 家。"
        )
        text += f"\n\n已取回有效样本均值：{mean:.6f}%。" if mean is not None else "\n\n无有效值，不能计算均值。"
        if result["sample_count"] != result["returned_count"]:
            text += "\n\n取回数据不完整，上述均值不能代表完整数据库样本。"
        if plan.get("requested_count") is not None:
            text += (
                f"\n\n题目要求 {plan['requested_count']} 家，但未提供可核验的指定名单；"
                f"上面的 {len(values)} 家库内有效样本不能冒充该指定样本或行业全集，"
                "请提供名单后重算指定样本。当前仅为有边界的部分回答。"
            )
        return text
    quarter = {"Q1": "第一季度", "HY": "第二季度", "Q3": "第三季度", "FY": "第四季度"}[plan["period"]]
    text = "、".join(str(year) for year in plan["years"]) + f"年{quarter}单季口径。"
    text += (
        f"流量指标按 {plan['period']} 累计减 {plan['previous']} 累计计算；"
        if plan["previous"] else "第一季度流量指标直接采用 Q1 累计值；"
    )
    text += "存量及资产负债率采用季末值，不做差分。"
    if _PROFIT_FIELDS.intersection(plan["fields"]):
        text += (
            f" 已匹配累计合并利润来源{result['profit_source_verified_count']}家；"
            "单季差分的跨报告合并范围尚未认证，不能把候选差分作为已认证合并利润。"
            if result.get("profit_source_verified_count") else
            " 库内净利润源自历史归母抽取规则，逐行合并口径尚未认证，不能作为合并净利润答案。"
        )
    if "gross_profit_margin" in plan["fields"]:
        text += "销售毛利率=(单季营业总收入−单季营业成本)/单季营业总收入×100%，不差分累计百分比。营业成本不等同于原材料成本。"
    if any(field in _GROWTH_BASES for field in plan["fields"]):
        text += "同比=(当期单季值−上年同季值)/上年同季值×100%，先对两个年份分别差分。"
    sample_unit = "条公司-期间原料" if len(plan["source_years"]) > 1 else "家"
    result_unit = "条公司-期间结果" if len(plan["years"]) > 1 else "家"
    text += (
        f"\n\n本次数据库样本 {result['sample_count']} {sample_unit}，实际取回 {result['returned_count']} {sample_unit}；"
        f"{'满足条件' if plan['thresholds'] else '数值完整'} {len(result['matched'])} {result_unit}，"
        f"明确不满足 {len(result['excluded'])} {result_unit}，缺数据待定 {len(result['unknown'])} {result_unit}。"
        "这是库内样本结果，不代表行业全量。"
    )
    if result["sample_count"] > result["returned_count"]:
        text += f" 安全行数上限导致另有 {result['sample_count'] - result['returned_count']} {sample_unit}未取回，不能声称完整名单。"
    for title, entries in (("匹配清单", result["matched"]), ("缺数据待定清单（不计入匹配）", result["unknown"])):
        if not entries:
            continue
        headers = ["代码", "公司", "年份"]
        for field in plan["fields"]:
            label = (
                "单季净利润差分候选（跨期可比待核）"
                if field in _PROFIT_FIELDS and result.get("profit_source_verified_count") else _LABELS.get(field, field)
            )
            headers.append(label + ("（%）" if field in _PERCENT_FIELDS else "（亿元；原值）"))
        headers.append("缺失字段")
        text += "\n\n" + title + "\n\n| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |"
        for row in entries:
            cells = [str(row.get("stock_code") or ""), str(row.get("stock_abbr") or ""), str(row["report_year"])]
            for field in plan["fields"]:
                value = row[field]
                unit = "元" if field == "net_cash_flow" else "万元"
                divisor = Decimal("100000000") if unit == "元" else Decimal("10000")
                cells.append(
                    "缺失" if value is None else
                    f"{value:.6f}" if field in _PERCENT_FIELDS else
                    f"{value / divisor:.2f}（{value:f}{unit}）"
                )
            cells.append("、".join(
                row["_missing_reasons"].get(field, field) for field in row["_missing_fields"]
            ) or "无")
            text += "\n| " + " | ".join(cell.replace("|", "\\|").replace("\n", " ") for cell in cells) + " |"
    if len(plan["years"]) == 2 and "gross_profit_margin" in plan["fields"]:
        by_company = {}
        for row in result["matched"] + result["unknown"] + result["excluded"]:
            by_company.setdefault(row["stock_code"], {})[row["report_year"]] = row
        earlier, later = sorted(plan["years"])
        for company_rows in by_company.values():
            before = company_rows.get(earlier, {}).get("gross_profit_margin")
            after = company_rows.get(later, {}).get("gross_profit_margin")
            if before is not None and after is not None:
                company = company_rows[later]["stock_abbr"]
                text += f"\n\n{company} {later}年较{earlier}年单季毛利率变化 {after - before:+.6f} 个百分点。"
    if set(plan["fields"]) != set(plan["source_fields"]) or len(plan["source_years"]) > 1:
        text += "\n\n累计原料（用于复算，非单季结果；金额保留数据库原值）："
        for row in result["source_rows"]:
            parts = []
            for field in plan["source_fields"]:
                unit = "%" if field in _PERCENT_FIELDS else ("元" if field == "net_cash_flow" else "万元")
                values = row["_source_values"][field]
                proofs = row.get("_profit_source_verification", {}).get(field, {})
                label = (
                    "合并净利润（累计来源已核）"
                    if proofs.get("current") and (not plan["previous"] or proofs.get("previous"))
                    else _LABELS.get(field, field)
                )
                parts.append(
                    f"{label} {plan['period']}={values['current'] if values['current'] is not None else '缺失'}{unit}"
                    + (f"，{plan['previous']}={values['previous'] if values['previous'] is not None else '缺失'}{unit}" if plan["previous"] else "")
                )
            text += f"\n- {row['stock_abbr']}（{row['stock_code']}）{row['report_year']}年：" + "；".join(parts)
    text += "\n\n数据库数值不能单独证明变动原因；原因须有同期间、同指标的独立材料，其他期间展望只作背景。"
    return text


def render_quarter_chart(plan: dict[str, Any], result: dict[str, Any]) -> dict[str, Any] | None:
    """只用已计算的单季结果构建图表；不把累计原料交给模型重新选数。"""
    if plan.get("cash_profit_range") is not None or plan.get("industry_mean"):
        return None
    entries = result["matched"]
    if not entries:
        return None
    fields = plan["fields"]
    monetary = any(field not in _PERCENT_FIELDS for field in fields)
    percent = any(field in _PERCENT_FIELDS for field in fields)
    axes = ([{"type": "value", "name": "金额（亿元）"}] if monetary else []) + (
        [{"type": "value", "name": "百分比（%）"}] if percent else []
    )
    series = []
    for field in fields:
        is_percent = field in _PERCENT_FIELDS
        divisor = Decimal(1) if is_percent else Decimal("100000000" if field == "net_cash_flow" else "10000")
        label = (
            "单季净利润差分候选（跨期可比待核）"
            if field in _PROFIT_FIELDS and result.get("profit_source_verified_count") else _LABELS.get(field, field)
        )
        series.append({
            "name": label + ("（%）" if is_percent else "（亿元）"),
            "type": "bar", "yAxisIndex": int(is_percent and monetary),
            "data": [float(row[field] / divisor) for row in entries],
        })
    return {
        "title": {"text": "单季结果（存量及资产负债率为季末）"},
        "tooltip": {"trigger": "axis"},
        "legend": {"data": [item["name"] for item in series]},
        "xAxis": {"type": "category", "data": [
            f"{row['stock_abbr']} {row['report_year']}{plan['period']}" for row in entries
        ]},
        "yAxis": axes, "series": series,
    }
