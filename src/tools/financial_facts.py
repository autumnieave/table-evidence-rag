"""将已执行SQL的单公司金额原值及同口径年度变化转换为可复算结果。"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from copy import deepcopy
import re
from typing import Any

from tools.financial_sources import certified_profit_fields, verify_profit_source

MONEY_FIELDS = {
    "total_operating_revenue": "营业总收入",
    "total_profit": "利润总额",
    "operating_profit": "营业利润",
    "net_profit": "库内净利润（合并口径未认证）",
    "net_profit_10k_yuan": "库内指标表净利润（合并口径未认证）",
    "operating_expense_rnd_expenses": "研发费用",
    "operating_expense_selling_expenses": "销售费用",
    "operating_expense_administrative_expenses": "管理费用",
    "operating_expense_financial_expenses": "财务费用",
    "operating_expense_cost_of_sales": "营业成本",
    "operating_cf_net_amount": "经营活动现金流量净额",
    "net_cash_flow": "现金及现金等价物净增加额",
}
_TAGS = {"stock_code", "stock_abbr", "report_year", "report_period"}
_ANNUAL_FIELDS = set(MONEY_FIELDS) - {"net_cash_flow", "operating_cf_net_amount", "net_profit_10k_yuan"}


def cumulative_profit_plan(
    question: str, manifest: dict[str, Any] | None, company_names: list[str],
) -> dict[str, Any] | None:
    """从用户原话绑定单股票、单期实际合并净利润；其他任务返回 None，缺认证时拒绝替代。"""
    text = re.sub(r"\s+", "", question)
    text = re.sub(
        r"(?:不(?:要|能|可|必|需要)?(?:使用|用|以|拿|取|查|采用)?|禁止(?:使用|用|以)?|而非|非)"
        r"归母(?:净利润|净利|口径)?(?:替代|代替)?", "", text,
    )
    if not re.search(r"合并(?:口径|报表|利润表)?(?:的)?(?:累计)?净利润(?!率)", text):
        return None
    if re.search(
        r"归母|母公司|少数股东|扣非|单季|当季|[第][二三四234]季|Q[24]|下半年|历年|同期|上年|去年|"
        r"同比|环比|差额|差值|比较|对比|增[长减]|变[动化]|比[例值重]|占比|预测|预计|预估|分析|原因|"
        r"平均|中位|排行|排名|超过|低于|高于|大于|小于|筛选|趋势|画图|研报|《|"
        r"营业|收入|营收|现金流|利润总额|净利率|每股|费用|资产|负债|毛利|股价|市值|ROE|EPS|"
        r"不(?:要|用|查|是|含|包括|考虑)?合并|非合并",
        text, re.I,
    ) or text.count("净利润") != 1:
        return None
    codes = set(re.findall(r"(?<!\d)\d{6}(?!\d)", text))
    years = set(re.findall(r"(?<!\d)20\d{2}(?!\d)", text))
    periods = [period for period, pattern in (
        ("HY", r"上半年|半年度|中报|H1|HY|前六个月"),
        ("Q3", r"前三季|前九个月|三季报|Q3累计|累计Q3"),
        ("Q1", r"一季报|Q1累计|累计Q1|第一季度累计"),
        ("FY", r"全年|(?<!半)年度|(?<!半)年报|FY"),
    ) if re.search(pattern, text, re.I)]
    names = {name for name in company_names if name and name in text}
    names = {name for name in names if not any(name != other and name in other for other in names)}
    if len(codes) != 1 or len(years) != 1 or len(periods) != 1 or len(names) > 1:
        return None
    code, year, period = codes.pop(), int(years.pop()), periods[0]
    fields = certified_profit_fields(manifest, code, year, period)
    if not fields:
        raise ValueError("未找到该股票和报告期的累计合并净利润认证来源，不能用其他口径替代。")
    return {
        "_certified_profit": True, "_requested_abbr": next(iter(names), None),
        "standard_fields": fields[:1], "calculation": {"kind": "raw"},
        "time_grain": {"mode": "single", "report_year": year, "report_period": period},
        "filter_terms": {"company": code, "scope": "named"},
    }


def annual_material_sql(
    slots: dict[str, Any], source_manifest: dict[str, Any] | None = None,
    *, allow_company_name: bool = False,
) -> str:
    """按唯一代码或获准的精确简称取年度原值；利润仍要求代码与来源认证。"""
    codes, years = slots.get("codes", []), slots.get("years", [])
    subjects = slots.get("subjects", [])
    metrics = slots.get("metrics", [])
    name_only = (
        allow_company_name and not codes and len(subjects) == 1
        and re.fullmatch(r"[\u3400-\u9fffA-Za-z0-9（）()·.*\- ]{1,80}", str(subjects[0]))
        is not None and "净利润" not in metrics
    )
    field_map = {
        "营业总收入": ("income_sheet", "total_operating_revenue"),
        "营业收入": ("income_sheet", "total_operating_revenue"),
        "经营活动现金流量净额": ("cash_flow_sheet", "operating_cf_net_amount"),
    }
    if (
        not (name_only or len(codes) == 1 and re.fullmatch(r"\d{6}", str(codes[0])))
        or not 1 <= len(years) <= 2
        or any(re.fullmatch(r"20\d{2}", str(year)) is None for year in years)
        or slots.get("periods") != ["annual:FY"]
        or len(slots.get("subjects", [])) != 1
        or not metrics or set(metrics) - (set(field_map) | {"净利润"})
        or slots.get("accounting_scope") not in ([], ["consolidated"])
        or slots.get("actuality") not in ([], ["actual"])
    ):
        raise ValueError("年度原料契约要求唯一代码或获准精确简称、实际FY及受支持金额指标")
    if "净利润" in metrics:
        candidates = []
        for table, field in (
            ("income_sheet", "net_profit"),
            ("core_performance_indicators_sheet", "net_profit_10k_yuan"),
        ):
            certified_years = {
                str(record.get("report_year"))
                for record in (source_manifest or {}).get("records", [])
                if record.get("table") == table and record.get("field") == field
                and record.get("stock_code") == codes[0]
                and record.get("report_period") == "FY"
                and record.get("scope") == "consolidated_net_profit"
                and record.get("period_basis") == "year_to_date"
                and str(record.get("report_year")) in years
            }
            if certified_years:
                candidates.append((table, field, certified_years))
        if not candidates:
            raise ValueError("合并净利润缺少匹配公司与年度的认证来源，禁止自由选表")
        complete = [candidate for candidate in candidates if set(years) <= candidate[2]]
        table, field, _ = (complete or candidates)[0]
        field_map["净利润"] = (table, field)
    sources = list(dict.fromkeys(field_map[metric] for metric in metrics))
    tables = list(dict.fromkeys(table for table, _ in sources))
    aliases = {table: f"m{index}" for index, table in enumerate(tables)}
    primary = aliases[tables[0]]
    selected = [
        f"{primary}.{field}" for field in ("stock_code", "stock_abbr", "report_year", "report_period")
    ]
    selected += [f"{aliases[table]}.{field} AS {field}" for table, field in sources]
    joins = [
        f" LEFT JOIN {table} {aliases[table]} ON "
        + " AND ".join(
            f"{aliases[table]}.{field}={primary}.{field}"
            for field in ("stock_code", "report_year", "report_period")
        ) for table in tables[1:]
    ]
    return (
        "SELECT " + ", ".join(selected) + f" FROM {tables[0]} {primary}" + "".join(joins)
        + (
            f" WHERE {primary}.stock_abbr='{subjects[0]}'" if name_only
            else f" WHERE {primary}.stock_code='{codes[0]}'"
        )
        + f" AND {primary}.report_year IN ({','.join(str(int(year)) for year in years)})"
        + f" AND {primary}.report_period='FY' ORDER BY {primary}.report_year"
    )


def _money_scope(plan: dict[str, Any] | None) -> tuple[list[str], str, int, str] | None:
    """识别单公司单期间的金额原值计划，不接管筛选、聚合或未知指标。"""
    if not plan or plan.get("unsupported_metrics"):
        return None
    fields = list(dict.fromkeys(field for field in plan.get("standard_fields", []) if field not in _TAGS))
    if not fields or any(field not in MONEY_FIELDS for field in fields):
        return None
    filters = plan.get("filter_terms") or {}
    companies = filters.get("companies") or ([filters["company"]] if filters.get("company") else [])
    grain = plan.get("time_grain") or {}
    years = grain.get("years") or ([grain["report_year"]] if grain.get("report_year") else [])
    if (
        len(companies) != 1 or plan.get("calculation", {}).get("kind") != "raw"
        or filters.get("threshold") or filters.get("thresholds")
        or len(years) != 1 or grain.get("mode") not in {"single", "annual_fy"}
        or re.fullmatch(r"20\d{2}", str(years[0])) is None
    ):
        return None
    period = "FY" if grain["mode"] == "annual_fy" else grain.get("report_period")
    if period not in {"Q1", "HY", "Q3", "FY"}:
        return None
    return fields, str(companies[0]), int(years[0]), period


def money_source_sql(question: str, plan: dict[str, Any] | None) -> str | None:
    """为明确换算金额的原值计划构造SELECT，返回SQL仍须通过既有全部闸门。"""
    scope = _money_scope(plan)
    if scope is None or not (
        plan.get("_certified_profit") or re.search(r"换算(?:为|成)\s*(?:亿元|万元|元)", question)
    ):
        return None
    from pymysql.converters import escape_string

    fields, company, year, period = scope
    field_tables = {
        field: (
            "cash_flow_sheet" if field in {"net_cash_flow", "operating_cf_net_amount"}
            else "core_performance_indicators_sheet" if field == "net_profit_10k_yuan"
            else "income_sheet"
        ) for field in fields
    }
    tables = list(dict.fromkeys(field_tables.values()))
    aliases = {table: f"m{index}" for index, table in enumerate(tables)}
    primary = aliases[tables[0]]
    selected = [f"{primary}.{field}" for field in ("stock_code", "stock_abbr", "report_year", "report_period")]
    selected += [f"{aliases[field_tables[field]]}.{field} AS {field}" for field in fields]
    joins = [
        f" LEFT JOIN {table} {aliases[table]} ON "
        + " AND ".join(f"{aliases[table]}.{field}={primary}.{field}" for field in (
            "stock_code", "report_year", "report_period",
        )) for table in tables[1:]
    ]
    company_field = "stock_code" if company.isdigit() else "stock_abbr"
    company_value = company.zfill(6) if company.isdigit() else company
    return (
        "SELECT " + ", ".join(selected) + f" FROM {tables[0]} {primary}" + "".join(joins)
        + f" WHERE {primary}.{company_field}='{escape_string(company_value)}'"
        + f" AND {primary}.report_year={year} AND {primary}.report_period='{period}'"
    )


def prepare_annual_comparison(
    question: str, plan: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """为明确的年度费用与收入变化问题补取上年，保留单公司及年度边界。"""
    if not plan or plan.get("_annual_comparison"):
        return plan
    grain = plan.get("time_grain") or {}
    years = grain.get("years") or ([grain["report_year"]] if grain.get("report_year") else [])
    filters = plan.get("filter_terms") or {}
    companies = filters.get("companies") or ([filters["company"]] if filters.get("company") else [])
    fields = [field for field in plan.get("standard_fields") or [] if field not in _TAGS]
    if (
        not (
            grain.get("mode") == "annual_fy"
            or grain.get("mode") == "single" and grain.get("report_period") == "FY"
        ) or len(years) != 1
        or len(companies) != 1 or filters.get("threshold") or filters.get("thresholds")
        or plan.get("unsupported_metrics") or any(field not in _ANNUAL_FIELDS for field in fields)
        or "total_operating_revenue" not in fields
        or not any(field.startswith("operating_expense_") for field in fields)
        or not re.search(r"(?:收入|营收).{0,12}(?:涨跌|变化|变动|增长|下降|同比)", question)
        or plan.get("calculation", {}).get("kind") not in {"raw", "compare", "multi_period_history"}
    ):
        return plan
    year = int(years[0])
    if not 2001 <= year <= 2099:
        return plan
    result = deepcopy(plan)
    result["_annual_comparison"] = {"current_year": year, "previous_year": year - 1}
    result["time_grain"] = {"mode": "annual_fy", "years": [year - 1, year]}
    result["calculation"] = {"kind": "raw"}
    result["standard_fields"] = list(dict.fromkeys(fields + sorted(_TAGS)))
    return result


def annual_comparison_sql(plan: dict[str, Any] | None) -> str | None:
    """生成固定两年同公司FY原料SELECT，仍须经过原有SQL校验与编译闸门。"""
    if not plan or not plan.get("_annual_comparison"):
        return None
    from pymysql.converters import escape_string

    filters = plan["filter_terms"]
    company = str((filters.get("companies") or [filters["company"]])[0])
    fields = [field for field in plan["standard_fields"] if field not in _TAGS]
    if any(field not in _ANNUAL_FIELDS for field in fields):
        raise ValueError("年度费用比较包含未支持的跨表字段")
    selected = ["c.stock_code", "c.stock_abbr", "c.report_year", "c.report_period"]
    selected += [
        f"{'c' if field == 'total_operating_revenue' else 'i'}.{field} AS {field}"
        for field in fields
    ]
    company_field = "stock_code" if company.isdigit() else "stock_abbr"
    company_value = company.zfill(6) if company.isdigit() else company
    years = plan["_annual_comparison"]
    return (
        "SELECT " + ", ".join(selected)
        + " FROM core_performance_indicators_sheet c LEFT JOIN income_sheet i"
        + " ON i.stock_code=c.stock_code AND i.report_year=c.report_year AND i.report_period=c.report_period"
        + f" WHERE c.{company_field}='{escape_string(company_value)}'"
        + f" AND c.report_year IN ({int(years['previous_year'])},{int(years['current_year'])})"
        + " AND c.report_period='FY' ORDER BY c.report_year"
    )


def render_annual_comparison(
    question: str, plan: dict[str, Any] | None, rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """逐年复用金额契约并计算差额/同比；缺年缺值或非正基期不补零、不作因果推断。"""
    if not plan or not plan.get("_annual_comparison"):
        return None
    comparison = plan["_annual_comparison"]
    years = [comparison["previous_year"], comparison["current_year"]]
    filters = plan["filter_terms"]
    company = str((filters.get("companies") or [filters["company"]])[0])
    by_year = {}
    for row in rows:
        year = row.get("report_year")
        if (
            year not in years or row.get("report_period") != "FY" or year in by_year
            or company not in {row.get("stock_abbr"), str(row.get("stock_code", "")).zfill(6)}
        ):
            raise ValueError("年度比较返回了重复行或计划外公司/期间")
        by_year[year] = row
    parts, contracts = [], {}
    for year in years:
        if year not in by_year:
            parts.append(f"{year}年全年原料缺失，不能用0或其他期间替代。")
            continue
        single = deepcopy(plan)
        single.pop("_annual_comparison")
        single["time_grain"] = {"mode": "annual_fy", "years": [year]}
        rendered = render_money_facts(question, single, [by_year[year]])
        if rendered is None:
            raise ValueError("年度比较原料不符合金额契约")
        parts.append(rendered["content"])
        contracts[str(year)] = rendered["calculation_contract"]
    changes = []
    change_lines = ["### 同口径年度变化\n\n| 指标 | 差额（万元） | 同比 | 说明 |\n| --- | --- | --- | --- |"]
    for field in plan["standard_fields"]:
        if field in _TAGS:
            continue
        previous = next((fact for fact in contracts.get(str(years[0]), {}).get("facts", []) if fact["field"] == field), {})
        current = next((fact for fact in contracts.get(str(years[1]), {}).get("facts", []) if fact["field"] == field), {})
        raw_previous, raw_current = previous.get("raw_value"), current.get("raw_value")
        baseline = Decimal(raw_previous) if previous.get("yuan") is not None else None
        value = Decimal(raw_current) if current.get("yuan") is not None else None
        delta = value - baseline if value is not None and baseline is not None else None
        growth = delta / baseline * 100 if delta is not None and baseline > 0 else None
        note = "描述性变化，不证明因果" if growth is not None else "原料缺失或非正基期，不计算同比"
        change_lines.append(
            f"| {MONEY_FIELDS[field]} | {f'{delta:f}' if delta is not None else '缺失'}"
            f" | {f'{growth:.2f}%' if growth is not None else '不可计算'} | {note} |"
        )
        changes.append({
            "field": field, "delta_10k_yuan": str(delta) if delta is not None else None,
            "growth_percent": str(growth) if growth is not None else None,
        })
    parts.append("\n".join(change_lines))
    parts.append(
        "\n费用和收入的同期增减仅说明共同变化，不能证明费用变化导致收入涨跌。"
        "研发投入可能滞后生效，销售费用也可能随收入反向调整；确认原因需要同期间独立证据。"
    )
    return {
        "content": "\n\n".join(parts), "chart_json": None,
        "calculation_contract": {
            "version": "annual_money_comparison_v1", "company": company, "years": years,
            "period": "FY", "annual_facts": contracts, "changes": changes,
            "missing_years": [year for year in years if year not in by_year],
        },
    }


def render_money_facts(
    question: str, plan: dict[str, Any] | None, rows: list[dict[str, Any]],
    source_manifest: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """按字段固定原始单位并遵从明确金额展示单位；不支持的计划返回None沿用原链路。"""
    scope = _money_scope(plan)
    certified = (plan or {}).get("_certified_profit")
    if certified:
        if scope is None or len(rows) != 1:
            raise ValueError("未取得唯一的累计合并净利润原值。")
        fields, code, year, period = scope
        row = rows[0]
        if (
            set(row) != _TAGS | set(fields) or row["stock_code"] != code
            or row["report_year"] != year or row["report_period"] != period
            or plan.get("_requested_abbr") and row["stock_abbr"] != plan["_requested_abbr"]
            or not verify_profit_source(source_manifest, row, fields[0], row[fields[0]])
        ):
            raise ValueError("财务库返回的公司、期间或原值与累计合并净利润来源不一致，无法认证。")
    if scope is None or len(rows) != 1:
        return None
    fields, requested_company, year, period = scope
    row = rows[0]
    if set(row) - set(fields) - _TAGS:
        return None
    if (
        row.get("report_year") is not None and str(row["report_year"]) != str(year)
        or row.get("report_period") is not None and row["report_period"] != period
        or row.get("stock_abbr") is not None and requested_company not in {
            row["stock_abbr"], row.get("stock_code"),
        }
    ):
        raise ValueError("金额结果的公司或期间与查询计划不一致")
    company = str(row.get("stock_abbr") or requested_company).replace("|", "\\|").replace("\n", " ")
    scope = {"Q1": "第一季度", "HY": "上半年累计", "Q3": "前三季度累计", "FY": "全年"}[period]
    requested_units = set(re.findall(
        r"(?:换算(?:为|成)|(?:金额|展示)(?:单位)?(?:为|用)|单位(?:为|是|[:：]))\s*(亿元|万元|元)", question,
    ))
    display_unit = next(iter(requested_units)) if len(requested_units) == 1 else ("万元" if certified else "亿元")
    divisor = {"元": Decimal(1), "万元": Decimal(10000), "亿元": Decimal(100000000)}[display_unit]
    content = (
        f"{company} {year}年{scope}，依据本次SQL返回原值计算。"
        f"\n\n| 指标 | 金额（{display_unit}） | 数据库原值 |"
        "\n| --- | --- | --- |"
    )
    facts, values = [], {}
    for field in fields:
        unit = "元" if field == "net_cash_flow" else "万元"
        raw = row.get(field)
        try:
            number = Decimal(str(raw))
            if not number.is_finite():
                raise InvalidOperation
        except (InvalidOperation, ValueError):
            number = None
        values[field] = number
        yuan = number * (1 if unit == "元" else 10000) if number is not None else None
        display_value = yuan / divisor if yuan is not None else None
        proof = verify_profit_source(source_manifest, row, field, raw)
        facts.append({
            "field": field, "raw_value": str(raw) if raw is not None else None,
            "source_unit": unit, "yuan": str(yuan) if yuan is not None else None,
            **({"source_verification": proof} if proof else {}),
        })
        label = "合并净利润（累计来源已核）" if proof else MONEY_FIELDS[field]
        displayed = (
            f"{display_value:.4f}" if display_unit == "亿元" else format(display_value, "f")
        ) if display_value is not None else "缺失"
        content += (
            f"\n| {label} | {displayed} | {number:f}{unit} |"
            if number is not None else f"\n| {label} | 缺失 | 缺失 |"
        )
    ratios = []
    if any(term in question for term in ("占比", "占收入", "占销售收入")) or re.search(
        r"占.{0,12}(?:比例|比重)", question,
    ):
        denominator = values.get("total_operating_revenue")
        numerators = [field for field in fields if field.startswith("operating_expense_")]
        if not numerators or denominator is None or denominator <= 0:
            content += "\n\n占比缺少可用的费用分子或正值营业总收入分母，不能计算。"
        else:
            for field in numerators:
                if values[field] is None:
                    content += f"\n\n{MONEY_FIELDS[field]}原值缺失，不能计算占比。"
                    continue
                ratio = values[field] / denominator * 100
                ratios.append({"numerator": field, "denominator": "total_operating_revenue", "percent": str(ratio)})
                content += f"\n\n{MONEY_FIELDS[field]}/营业总收入×100% = {ratio:.2f}%。"
    profit_facts = [fact for fact in facts if fact["field"] in {"net_profit", "net_profit_10k_yuan"}]
    if certified:
        fact = profit_facts[0]
        proof = fact["source_verification"]
        content = f"{company}（{requested_company}）{year}年{scope}合并净利润原值为 {fact['raw_value']} 万元"
        if display_unit != "万元":
            content += f"，换算为 {displayed} {display_unit}"
        content += f"。\n\n来源：{proof['source_file']}，PDF 第{proof['physical_page_1based']}页。"
        return {
            "content": content, "chart_json": None,
            "calculation_contract": {
                "version": "money_facts_v1", "company": company, "stock_code": requested_company,
                "year": year, "period": period, "display_unit": display_unit, "facts": facts, "ratios": [],
            },
        }
    if profit_facts:
        if all(fact.get("source_verification") for fact in profit_facts):
            content += "\n\n上述累计合并净利润已匹配来源清单和本次SQL原值；该认证不代表跨报告差分范围已经核实。"
        else:
            content += "\n\n未匹配来源清单的净利润仍未认证合并口径，不能把这些原值当作已确认的合并净利润。"
    if "主营业务收入" in question:
        content = "库内没有独立主营业务收入字段；以下营业总收入仅为备选，不等同于主营业务收入。\n\n" + content
    content += "\n\n原值用于复算，展示金额经四舍五入；数值不能单独证明收入涨跌的因果影响。"
    return {
        "content": content, "chart_json": None,
        "calculation_contract": {
            "version": "money_facts_v1", "company": company, "year": year,
            "period": period, "display_unit": display_unit, "facts": facts, "ratios": ratios,
        },
    }
