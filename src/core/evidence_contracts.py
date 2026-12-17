"""用户约束、来源绑定和受控计算；规则通过不等同于答案语义正确。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation, localcontext
import hashlib
import json
import re
from typing import Any, Sequence

from filters.entity_gate import query_entities
from tools.financial_facts import MONEY_FIELDS
from tools.financial_sources import verify_profit_source


SCHEMA_VERSION = "agent_contract_v1"
MONEY_UNITS = {"元": Decimal(1), "万元": Decimal(10000), "亿元": Decimal(100000000)}
_METRICS = (
    "营业总收入", "营业收入", "主营业务收入", "净利润", "归母净利润", "利润总额",
    "营业利润", "研发费用", "销售费用", "管理费用", "财务费用", "营业成本",
    "经营活动现金流量净额", "毛利率", "资产负债率", "涨跌幅", "持仓占比",
)
_PERIODS = (
    (r"前三季度", "cumulative:Q3"), (r"上半年|中报|H1", "cumulative:HY"),
    (r"第三季度|第三季|单季Q3|Q3单季", "single:Q3"),
    (r"第二季度|第二季", "single:Q2"), (r"第四季度|第四季", "single:Q4"),
    (r"第一季度|一季报|Q1", "single:Q1"), (r"全年|年度|年报", "annual:FY"),
)


def fingerprint(value: Any) -> str:
    """为结构化原料生成稳定指纹，不保存连接信息或执行原料中的指令。"""
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, default=str,
    ).encode("utf-8")).hexdigest()


def metric_scope_text(text: str) -> str:
    """提取会话和证据约束前移除明确排除的归母口径，不改变原始提问。"""
    if not re.search(r"合并(?:口径|报表|利润表)?的?(?:累计)?净利润", text):
        return text
    return re.sub(r"(?:不用|不要用|不要使用|不能用|不能使用|禁止用|而非)\s*归母(?:净利润|净利|口径)?(?:替代|代替)?", "", text)


def build_requirements(
    question: str, previous: dict[str, Any] | None = None,
    company_names: Sequence[str] = (), turn: int = 1,
) -> dict[str, Any]:
    """仅从用户原话及前轮用户槽位提取有限约束；未识别内容保留人工语义检查。"""
    previous = previous if (
        (previous or {}).get("schema_version") == SCHEMA_VERSION
        and previous.get("turn") == turn - 1
    ) else {}
    titles = re.findall(r"《([^《》]+)》", question)
    text = re.sub(r"《[^《》]+》", "", question)
    text = metric_scope_text(text)
    names, codes = query_entities(text, company_names)
    metrics = [metric for metric in _METRICS if metric in text]
    metrics = [metric for metric in metrics if not any(
        metric != other and metric in other for other in metrics
    )]
    if "营收" in text and not any("收入" in metric for metric in metrics):
        metrics.append("营业收入")
    if re.search(r"经营(?:性|活动产生的|活动)?(?:现金流|现金流量)(?:净额)?", text):
        metrics = [metric for metric in metrics if metric != "经营活动现金流量净额"]
        metrics.append("经营活动现金流量净额")
    periods = list(dict.fromkeys(label for pattern, label in _PERIODS if re.search(pattern, text, re.I)))
    if re.search(r"Q3", text, re.I) and not any("Q3" in period for period in periods):
        periods.append("ambiguous:Q3")
    if re.search(r"Q2|Q4", text, re.I) and not any(
        re.search(r"Q[24]", period) for period in periods
    ):
        periods += ["ambiguous:" + item.upper() for item in re.findall(r"Q[24]", text, re.I)]
    slots = {
        "subjects": names, "codes": codes,
        "years": list(dict.fromkeys(re.findall(r"(?<!\d)(20\d{2})(?!\d)", text))),
        "periods": periods, "metrics": metrics, "sources": titles,
        "accounting_scope": ["parent"] if "归母" in text else ["consolidated"] if "合并" in text else [],
        "actuality": ["forecast"] if re.search(r"预测|预计", text) else ["actual"] if "实际" in text else [],
        "display_unit": re.findall(r"换算(?:为|成)\s*(亿元|万元|元)", text),
    }
    followup = bool(previous) and bool(re.search(
        r"这家公司|该公司|同一|刚才|上面|上述|这两个|还是|那.{0,12}呢|改查|换成|改成|去年", text,
    ))
    old_slots = previous.get("slots", {})
    changed_company = bool(
        names and old_slots.get("subjects") and names != old_slots["subjects"]
        or codes and old_slots.get("codes") and codes != old_slots["codes"]
    )
    origins, revisions = {}, []
    for key, value in slots.items():
        if value:
            origins[key] = {"kind": "explicit_user", "turn": turn}
            if old_slots.get(key) and old_slots[key] != value:
                revisions.append({"field": key, "previous": old_slots[key], "current": value})
        elif followup and key not in {"sources", "display_unit"}:
            if changed_company and key in {"subjects", "codes", "accounting_scope", "actuality"}:
                continue
            if key in {"accounting_scope", "actuality"} and metrics and metrics != old_slots.get("metrics"):
                continue
            slots[key] = deepcopy(old_slots.get(key, []))
            if slots[key]:
                origins[key] = {
                    "kind": "inherited_user", "turn": turn,
                    "from_turn": previous.get("origins", {}).get(key, {}).get("turn"),
                }
    if "去年" in text and followup and not re.search(r"20\d{2}", text) and len(old_slots.get("years", [])) == 1:
        slots["years"] = [str(int(old_slots["years"][0]) - 1)]
        origins["years"] = {"kind": "relative_user", "turn": turn, "from_turn": previous.get("turn")}
    calculations = []
    if re.search(r"百分点", text):
        calculations.append("percentage_point_difference")
    elif re.search(r"差额|相差|差多少|增加或减少|增减多少|变化多少|变化额", text):
        calculations.append("difference")
    if re.search(r"占比|比例|比重", text) and not re.search(r"持仓|重仓|持股", text):
        calculations.append("ratio")
    if slots["display_unit"]:
        calculations.append("money_conversion")
    return {
        "schema_version": SCHEMA_VERSION, "turn": turn,
        "question": question, "slots": slots, "origins": origins,
        "revisions": revisions, "calculations": calculations,
        "facts_inherited": False, "semantic_requirements_status": "unreviewed",
    }


def merge_clarification_requirements(
    submitted_question: str, effective_question: str, pending_question: str,
    financial_context: dict[str, Any], previous: dict[str, Any] | None = None,
    company_names: Sequence[str] = (), turn: int = 1,
) -> dict[str, Any]:
    """合并同会话待澄清任务与用户补充；比较方向仅取已解析的用户槽位。"""
    submitted = build_requirements(submitted_question, previous, company_names, turn)
    result = build_requirements(effective_question, None, company_names, turn)
    result["submitted_question"] = submitted_question
    result["pending_question"] = pending_question
    result["clarification_resolved"] = True
    result["revisions"] = submitted["revisions"]
    for key, value in result["slots"].items():
        if value and value != submitted["slots"].get(key):
            result["origins"][key] = {"kind": "resolved_user", "turn": turn}
    direction = [financial_context.get("year"), financial_context.get("comparison_year")]
    if (
        "difference" in result["calculations"]
        and all(direction) and len(set(direction)) == 2
        and set(direction) == set(result["slots"]["years"])
        and result["slots"]["subjects"] == [financial_context.get("company")]
        and result["slots"]["metrics"] == build_requirements(
            "、".join(financial_context.get("metrics", [])),
        )["slots"]["metrics"]
        and result["slots"]["periods"] == ["annual:FY"]
    ):
        result["comparison_years"] = direction
    return result


@dataclass(frozen=True)
class EvidenceFact:
    """保留原值和定位的单个事实；绑定只认证明确记录的结构检查。"""

    fact_id: str
    subject: str
    metric: str
    period: str
    period_type: str
    raw_value: str | None
    raw_unit: str
    source_id: str
    source_version: str
    location: str
    origin_turn: int
    accounting_scope: str = "unknown"
    actuality: str = "unknown"
    aliases: tuple[str, ...] = ()
    binding_status: str = "candidate"

    def to_dict(self) -> dict[str, Any]:
        """返回可JSON持久化的事实，不包含SQL正文或数据库凭据。"""
        result = asdict(self)
        result["aliases"] = list(self.aliases)
        result["normalized_value"] = None
        result["normalized_unit"] = None
        try:
            number = Decimal(str(self.raw_value))
            if number.is_finite() and self.raw_unit in MONEY_UNITS:
                with localcontext() as context:
                    context.prec = 34
                    result["normalized_value"] = format(number * MONEY_UNITS[self.raw_unit], "f")
                    result["normalized_unit"] = "元"
        except InvalidOperation:
            pass
        result["support_status"] = "missing_value" if self.raw_value is None else "semantic_unreviewed"
        result["binding_checks"] = {
            "source_located": bool(self.source_id and self.source_version and self.location),
            "subject_period_present": bool(self.subject and self.period),
            "accounting_scope_known": self.accounting_scope != "unknown",
        }
        return result


def sql_row_facts(
    sql: str, rows: list[dict[str, Any]], source_version: str, turn: int,
    source_manifest: dict[str, Any] | None = None,
    allow_direct_aliases: bool = False,
) -> list[EvidenceFact]:
    """适配已过守卫并执行的原始SQL行，只接受白名单字段的直接列投影。"""
    import sqlparse
    from tools.sql_validator import parse_sql

    statements = sqlparse.split(sql)
    if len(statements) != 1 or not re.match(r"^\s*SELECT\b", sql, re.I):
        raise ValueError("executed_single_select_required")
    sql_text = sqlparse.format(sql, strip_comments=True)
    parsed = parse_sql(sql_text)
    if not parsed or parsed.get("subquery_tables") or re.search(r"\b(?:GROUP\s+BY|UNION|WITH)\b", sql_text, re.I):
        return []
    tables = parsed["tables"]
    allowed_tables = {"income_sheet", "cash_flow_sheet", "core_performance_indicators_sheet"}
    if not tables or set(tables.values()) - allowed_tables:
        return []
    direct_tags = set()
    fields = []
    selected = re.match(r"^\s*SELECT\s+(.*?)\s+FROM\b", sql_text, re.I | re.S)
    if not selected:
        return []
    for projection in selected[1].split(","):
        column = re.fullmatch(
            r"\s*(?:`?([A-Za-z_]\w*)`?\.)?`?([A-Za-z_]\w*)`?"
            r"(?:\s+AS\s+`?([A-Za-z_]\w*)`?)?\s*", projection, re.I,
        )
        if not column or column[3] and column[3] != column[2] and not (
            allow_direct_aliases and column[2] in MONEY_FIELDS
        ):
            continue
        qualifier, field = column[1], column[2]
        direct_tags.add(field)
        if field in MONEY_FIELDS:
            expected_table = (
                "cash_flow_sheet" if field in {"net_cash_flow", "operating_cf_net_amount"}
                else "core_performance_indicators_sheet" if field == "net_profit_10k_yuan"
                else "income_sheet"
            )
            accepted_tables = {expected_table}
            if field == "total_operating_revenue":
                accepted_tables.add("core_performance_indicators_sheet")
            eligible = tables.get(qualifier) in accepted_tables if qualifier else set(tables.values()) <= accepted_tables
            if eligible:
                fields.append((field, column[3] or field))
    if not {"report_year", "report_period"} <= direct_tags or not direct_tags & {"stock_abbr", "stock_code"}:
        return []
    if len(set(fields)) != len(fields):
        return []
    result = []
    for index, row in enumerate(rows):
        subject = str(row.get("stock_abbr") or row.get("stock_code") or "")
        year, period = str(row.get("report_year") or ""), str(row.get("report_period") or "")
        for field, output_key in fields:
            if output_key not in row:
                continue
            raw_value = row[output_key]
            proof = verify_profit_source(source_manifest, {**row, field: raw_value}, field, raw_value)
            metric = "净利润" if field in {"net_profit", "net_profit_10k_yuan"} else MONEY_FIELDS[field]
            unit = "元" if field == "net_cash_flow" else "万元"
            location = f"row:{index}.{output_key}"
            source_id = fingerprint(sql)
            result.append(EvidenceFact(
                fact_id=fingerprint([source_id, source_version, index, field, output_key, raw_value]),
                subject=subject, aliases=tuple(str(row[key]) for key in ("stock_abbr", "stock_code") if row.get(key)),
                metric=metric, period=f"{year}:{period}",
                period_type="annual" if period == "FY" else "single" if period == "Q1" else "cumulative",
                raw_value=str(raw_value) if raw_value is not None else None, raw_unit=unit,
                accounting_scope="consolidated" if proof else "unknown",
                actuality="actual", source_id=source_id, source_version=source_version,
                location=location, origin_turn=turn,
                binding_status="bound" if (
                    subject and re.fullmatch(r"20\d{2}", year)
                    and period in {"FY", "HY", "Q3", "Q1"} and source_version
                ) else "candidate",
            ))
    return result


def calculate(
    operation: str, operands: Sequence[EvidenceFact], target_unit: str | None = None,
    comparison_axis: str = "period",
) -> dict[str, Any]:
    """按白名单用Decimal计算；顺序为当前值、基值，不执行任意表达式。"""
    record: dict[str, Any] = {
        "operation": operation, "operand_ids": [fact.fact_id for fact in operands],
        "status": "blocked", "value": None, "unit": None,
    }

    def blocked(reason: str) -> dict[str, Any]:
        return {**record, "reason": reason}

    if operation not in {"money_conversion", "difference", "ratio", "percentage_point_difference"}:
        return blocked("operation_not_allowed")
    if len(operands) != (1 if operation == "money_conversion" else 2):
        return blocked("operand_count")
    if any(
        fact.binding_status != "bound" or not all((fact.subject, fact.metric, fact.period,
        fact.period_type, fact.source_id, fact.source_version, fact.location))
        or fact.actuality == "unknown" for fact in operands
    ):
        return blocked("unbound_evidence")
    try:
        numbers = [Decimal(str(fact.raw_value)) for fact in operands]
        if any(not number.is_finite() for number in numbers):
            return blocked("missing_or_nonfinite")
    except (ValueError, InvalidOperation):
        return blocked("missing_or_nonfinite")
    first = operands[0]
    if len(operands) == 2:
        second = operands[1]
        if first.actuality != second.actuality or first.period_type != second.period_type:
            return blocked("basis_mismatch")
        if any("利润" in fact.metric and fact.accounting_scope == "unknown" for fact in operands):
            return blocked("accounting_scope_unknown")
        if first.accounting_scope != second.accounting_scope:
            return blocked("accounting_scope_mismatch")
        if operation == "ratio":
            if first.subject != second.subject or first.period != second.period:
                return blocked("ratio_scope_mismatch")
        elif comparison_axis == "period":
            if first.subject != second.subject or first.metric != second.metric:
                return blocked("subject_or_metric_mismatch")
        elif comparison_axis == "subject":
            if first.period != second.period or first.metric != second.metric:
                return blocked("period_or_metric_mismatch")
        else:
            return blocked("comparison_axis_not_allowed")
    with localcontext() as context:
        context.prec = 34
        if operation == "percentage_point_difference":
            if any(fact.raw_unit != "%" for fact in operands):
                return blocked("percentage_unit_required")
            value, unit = numbers[0] - numbers[1], "个百分点"
        else:
            if any(fact.raw_unit not in MONEY_UNITS for fact in operands):
                return blocked("money_unit_required")
            normalized = [number * MONEY_UNITS[fact.raw_unit] for number, fact in zip(numbers, operands)]
            if operation == "ratio":
                if normalized[1] <= 0:
                    return blocked("nonpositive_denominator")
                value, unit = normalized[0] / normalized[1] * 100, "%"
            else:
                unit = target_unit or "元"
                if unit not in MONEY_UNITS:
                    return blocked("target_unit_not_allowed")
                value = (normalized[0] if operation == "money_conversion" else normalized[0] - normalized[1]) / MONEY_UNITS[unit]
    return {**record, "status": "computed", "value": format(value, "f"), "unit": unit,
            "method": "Decimal", "evidence": [fact.to_dict() for fact in operands]}


def inspect_requirements(
    contract: dict[str, Any], facts: Sequence[EvidenceFact],
    tool_records: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    """检查结构化覆盖、冲突与工具改写；不把关键词命中当成完整任务成功。"""
    slots = contract["slots"]
    missing, conflicts, query_drift = [], [], []
    bound = [fact for fact in facts if fact.binding_status == "bound"]
    for key in ("subjects", "codes", "years", "periods", "metrics", "sources", "accounting_scope", "actuality"):
        for value in slots[key]:
            if key == "sources":
                matches = []
            else:
                matches = [fact for fact in bound if (
                    value in (fact.subject, *fact.aliases) if key in {"subjects", "codes"}
                    else fact.period.split(":")[0] == value if key == "years"
                    else f"{fact.period_type}:{fact.period.split(':')[-1]}" == value if key == "periods"
                    else fact.metric == value if key == "metrics"
                    else getattr(fact, key) == value
                )]
            if not matches:
                missing.append({"field": key, "value": value, "status": "not_structurally_bound"})
    groups: dict[tuple[str, ...], set[str | None]] = {}
    for fact in bound:
        key = (fact.subject, fact.metric, fact.period, fact.period_type, fact.accounting_scope, fact.actuality, fact.raw_unit)
        groups.setdefault(key, set()).add(fact.raw_value)
    for key, values in groups.items():
        if len(values) > 1:
            conflicts.append({"binding": list(key), "raw_values": sorted(values, key=str)})
    for record in tool_records:
        query = str(record.get("query") or "")
        absent = [
            {"field": key, "value": value} for key in ("subjects", "codes", "years", "sources")
            for value in slots[key] if value not in query
        ]
        if absent:
            query_drift.append({"tool": record.get("tool"), "unmentioned_constraints": absent})
    return {
        "task_status": "pending_semantic_review", "business_success": None,
        "missing_bindings": missing, "conflicts": conflicts, "tool_query_review": query_drift,
        "required_calculations": contract["calculations"],
        "tool_success_is_task_success": False, "evidence_binding_is_truth": False,
    }


def propose_calculations(
    contract: dict[str, Any], facts: Sequence[EvidenceFact],
) -> list[dict[str, Any]]:
    """只为明确两年同指标或单值换算生成影子计算，不猜比较方向或历史操作数。"""
    slots = contract["slots"]
    eligible = [
        fact for fact in facts if fact.binding_status == "bound"
        and not slots["sources"]
        and (not slots["subjects"] or fact.subject in slots["subjects"])
        and (not slots["codes"] or bool(set(slots["codes"]) & set(fact.aliases)))
        and (not slots["metrics"] or fact.metric in slots["metrics"])
        and (not slots["years"] or fact.period.split(":")[0] in slots["years"])
        and (not slots["periods"] or f"{fact.period_type}:{fact.period.split(':')[-1]}" in slots["periods"])
        and (not slots["accounting_scope"] or fact.accounting_scope in slots["accounting_scope"])
        and (not slots["actuality"] or fact.actuality in slots["actuality"])
    ]
    results = []
    if "money_conversion" in contract["calculations"] and len(slots["display_unit"]) == 1:
        results += [calculate("money_conversion", [fact], slots["display_unit"][0]) for fact in eligible]
    if "difference" in contract["calculations"] and len(slots["years"]) == 2:
        years = sorted(slots["years"])
        for metric in slots["metrics"]:
            pair = [[fact for fact in eligible if fact.metric == metric and fact.period.startswith(year + ":")] for year in years]
            if all(len(candidates) == 1 for candidates in pair):
                results.append(calculate("difference", [pair[1][0], pair[0][0]], (slots["display_unit"] or ["元"])[0]))
    return results
