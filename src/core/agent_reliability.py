"""可关闭的有限纠正：用户槽位约束、真实SQL原值计算及同源父表恢复。"""

from __future__ import annotations

from copy import deepcopy
import re
from typing import Any, Sequence

from core.evidence_contracts import EvidenceFact, calculate, fingerprint, sql_row_facts
from memory.evidence_runtime import ContractObserver


FINANCIAL_METRICS = {
    "营业总收入", "营业收入", "净利润", "经营活动现金流量净额",
}
ROUTABLE_FINANCIAL_METRICS = FINANCIAL_METRICS | {
    "主营业务收入", "归母净利润", "利润总额", "营业利润", "研发费用", "销售费用",
    "管理费用", "财务费用", "营业成本", "毛利率", "资产负债率",
}


def active_requirements(
    contract: dict[str, Any], previous: dict[str, Any] | None,
) -> dict[str, Any]:
    """保留明确比较的前期槽位及相同展示单位，不继承历史助手数值。"""
    result = deepcopy(contract)
    previous = previous or {}
    if previous.get("turn") != result["turn"] - 1:
        return result
    question, slots = result["question"], result["slots"]
    old = previous.get("slots", {})
    if re.search(r"相同单位|同一单位|同样单位", question) and not slots["display_unit"]:
        slots["display_unit"] = deepcopy(old.get("display_unit", []))
    if (
        "difference" in result["calculations"]
        and re.search(r"与刚才|比刚才|与上面|与上述", question)
        and len(slots["years"]) == 1 and len(old.get("years", [])) == 1
        and slots["years"] != old["years"]
        and slots["subjects"] == old.get("subjects")
        and slots["codes"] == old.get("codes")
        and slots["metrics"] == old.get("metrics")
    ):
        result["comparison_years"] = [slots["years"][0], old["years"][0]]
        slots["years"] = list(dict.fromkeys(result["comparison_years"]))
    return result


def financial_request(contract: dict[str, Any]) -> str | None:
    """只为唯一主体、年度、受支持字段生成约束参数；不替换开放分析任务。"""
    slots = contract["slots"]
    if (
        len(slots["subjects"]) != 1 or len(slots["codes"]) > 1
        or not slots["years"] or len(slots["years"]) > 2
        or slots["periods"] != ["annual:FY"]
        or not slots["metrics"] or set(slots["metrics"]) - FINANCIAL_METRICS
        or re.search(
            r"原因|展望|为什么|为何|分析|解释|影响|归因|因果|预测|归母|排名|行业平均|贡献|驱动|建议|趋势|画图|折线图|柱状图",
            contract["question"],
        )
        or slots["accounting_scope"] == ["parent"]
        or slots["actuality"] == ["forecast"]
    ):
        return None
    company = slots["subjects"][0]
    code = f"（{slots['codes'][0]}）" if slots["codes"] else ""
    scope = "合并" if slots["accounting_scope"] == ["consolidated"] else ""
    metrics = "、".join(scope + metric if metric == "净利润" else metric for metric in slots["metrics"])
    years = "、".join(year + "年" for year in slots["years"])
    units = "、".join(slots["display_unit"] or ["元"])
    request = f"查询{company}{code}{years}全年{metrics}，分别保留数据库原值及原单位，换算为{units}。"
    direction = contract.get("comparison_years")
    if (
        "difference" in contract["calculations"]
        and direction and len(direction) == 2 and len(set(direction)) == 2
        and set(direction) == set(slots["years"])
    ):
        request += f"计算各指标{direction[0]}年减{direction[1]}年的差额（元）。"
    return request


def matching_facts(
    contract: dict[str, Any], facts: Sequence[EvidenceFact], year: str, metric: str,
) -> list[EvidenceFact]:
    """同时核验主体、代码、年度、字段与会计口径；冲突留待上层拒绝。"""
    slots = contract["slots"]
    candidates = [fact for fact in facts if (
        fact.binding_status == "bound" and fact.actuality == "actual"
        and fact.subject == slots["subjects"][0]
        and (not slots["codes"] or slots["codes"][0] in fact.aliases)
        and fact.period == year + ":FY" and fact.period_type == "annual"
        and fact.metric == metric
        and (not slots["accounting_scope"] or fact.accounting_scope in slots["accounting_scope"])
        and (metric != "净利润" or fact.accounting_scope == "consolidated")
    )]
    if not slots["codes"]:
        identities = {
            alias for fact in facts
            if fact.binding_status == "bound" and fact.subject == slots["subjects"][0]
            for alias in fact.aliases if re.fullmatch(r"\d{6}", alias)
        }
        if len(identities) > 1 or contract.get("clarification_resolved") and (
            len(identities) != 1 or any(
                {alias for alias in fact.aliases if re.fullmatch(r"\d{6}", alias)} != identities
                for fact in candidates
            )
        ):
            return []
    unique = {(fact.raw_value, fact.raw_unit, fact.accounting_scope): fact for fact in candidates}
    return list(unique.values())


class ReliabilityObserver(ContractObserver):
    """仅作用于当前请求；最多一次本地补证，不新增纠正模型或SQL调用。"""

    def __init__(self, contract: dict[str, Any], limit: int = 100, max_source_chars: int = 100000) -> None:
        super().__init__(contract, limit)
        self.actions: list[dict[str, Any]] = []
        self.calculations: list[dict[str, Any]] = []
        self.max_source_chars = max_source_chars
        self.repair_rounds = 0
        self.answer_modified = False

    def observe_sql(
        self, sql: str, rows: list[dict[str, Any]],
        source_manifest: dict[str, Any] | None = None,
    ) -> None:
        """仅放行直接白名单金额列的别名；表达式和聚合仍不能作为原值。"""
        facts = sql_row_facts(
            sql, rows[:self.limit], fingerprint(rows), self.contract["turn"],
            source_manifest, allow_direct_aliases=True,
        )
        with self._lock:
            remaining = self.limit - len(self.facts)
            self.facts.extend(facts[:remaining])
            self.truncated |= len(facts) > remaining or len(rows) > self.limit

    def constrain_tasks(self, tasks: list[dict[str, str]]) -> list[dict[str, str]]:
        """以本轮用户槽位约束工具；明确点名报告且无财务字段时只走研报。"""
        request = financial_request(self.contract)
        slots = self.contract["slots"]
        if request and not slots["sources"]:
            constrained = [{"agent": "financial", "query": request}]
        elif (
            slots["sources"] and not set(slots["metrics"]) & ROUTABLE_FINANCIAL_METRICS
            and not re.search(r"SQL|数据库|再查", self.contract["question"], re.I)
        ):
            constrained = [{"agent": "research", "query": self.contract["question"]}]
        elif request and slots["sources"]:
            constrained = [
                {"agent": "research", "query": self.contract["question"].split("；")[0]},
                {"agent": "financial", "query": request},
            ]
        else:
            return tasks
        self.actions.append({
            "action": "bind_tool_constraints", "before": deepcopy(tasks),
            "after": deepcopy(constrained), "additional_model_calls": 0,
        })
        return constrained

    def financial_source_sql(
        self, question: str, source_manifest: dict[str, Any] | None,
    ) -> str | None:
        """只接管本请求已约束的年度财务子任务；SQL仍交回原守卫审查。"""
        from tools.financial_facts import annual_material_sql

        request = financial_request(self.contract)
        slots = self.contract["slots"]
        name_only = (
            self.contract.get("clarification_resolved") and not slots["codes"]
            and "净利润" not in slots["metrics"]
        )
        if not request or question.strip() != request or not (len(slots["codes"]) == 1 or name_only):
            return None
        sql = annual_material_sql(slots, source_manifest, allow_company_name=bool(name_only))
        with self._lock:
            self.actions.append({
                "action": "bind_financial_materials", "status": "pending_sql_gates",
                "identity_columns": ["stock_code", "stock_abbr", "report_year", "report_period"],
                "profit_values_require_row_certification": True, "additional_model_calls": 0,
            })
        return sql

    def recover_documents(
        self, question: str, references: list[dict[str, Any]], validator: Any,
    ) -> list[dict[str, Any]]:
        """仅恢复已命中且唯一的点名原报告父表；预算在读取前原子占用。"""
        from core.source_tables import (
            parse_source_tables, read_unique_source, recover_period_parent,
            recover_weekly_parent,
        )
        from core.weekly_evidence import is_weekly_question
        from core.percentage_comparison import build_percentage_comparison
        from core.period_percentage import is_period_question, period_percentage_proof

        weekly = is_weekly_question(question)
        period_like = is_period_question(question)
        period = bool(re.search(r"从\s*20\d{2}Q[1-4]\s*到\s*20\d{2}Q[1-4]", question, re.I) and "百分点" in question)
        if not (weekly or period_like or period) or build_percentage_comparison(question, references) or period_percentage_proof(question, references):
            return references
        sources = {str(ref.get("paper_path") or "") for ref in references}
        if len(sources) != 1:
            return references
        with self._lock:
            if self.repair_rounds:
                return references
            self.repair_rounds = 1
        source = next(iter(sources))
        document = read_unique_source(source, validator)
        if not document or len(document) > self.max_source_chars:
            self.actions.append({"action": "same_source_parent", "status": "source_unavailable_or_over_limit"})
            return references
        tables = parse_source_tables(document)
        recovered = (
            recover_weekly_parent(question, tables, self.max_source_chars, document)
            if weekly else recover_period_parent(
                question, tables, self.max_source_chars, document,
            )
            if period_like else None
        )
        if period:
            candidate = {**references[0], "text": document, "_full_text": document}
            proof = period_percentage_proof(question, [candidate])
            if proof:
                binding = proof["binding"]
                start, end = binding["source_char_start"], binding["source_char_end"]
                recovered = {
                    "content": proof["scope_label"] + "\n" + document[start:end],
                    "binding": {**binding, "method": "original_period_percentage_cells"},
                }
        if not recovered:
            self.actions.append({"action": "same_source_parent", "status": "not_uniquely_bound"})
            return references
        reference = deepcopy(references[0])
        identifiers = [ref.get("evidence_id", "") for ref in references]
        if not all(re.fullmatch(r"(?:R[0-9a-f]{12}-)?E\d+", identifier) for identifier in identifiers):
            return references
        prefix = identifiers[0].rsplit("E", 1)[0]
        reference.update({
            "evidence_id": prefix + "E" + str(max(int(identifier.rsplit("E", 1)[1]) for identifier in identifiers) + 1),
            "text": recovered["content"], "full_text": recovered["content"],
            "_full_text": recovered["content"], "text_total": len(recovered["content"]),
            "text_truncated": False, "source_table_binding": recovered["binding"],
        })
        self.actions.append({
            "action": "same_source_parent", "status": "recovered",
            "source_id": source, "binding": recovered["binding"], "additional_model_calls": 0,
        })
        return [*references, reference]

    def finalize(self, result: dict[str, Any]) -> dict[str, Any]:
        """仅对完整受约束的窄财务查数直出原值和差额；无行及冲突显式保留。"""
        contract = self.contract
        if contract["slots"]["sources"] or not financial_request(contract):
            return result
        if not any(record["tool"] == "financial" for record in self.tools):
            return result
        if not self.facts and any(
            record["tool"] == "financial" and record["tool_status"] == "failed"
            for record in self.tools
        ):
            return result
        slots = contract["slots"]
        lines, bound, missing = [], {}, []
        for year in slots["years"]:
            for metric in slots["metrics"]:
                facts = matching_facts(contract, self.facts, year, metric)
                label = f"{slots['subjects'][0]}{year}年全年{metric}"
                if len(facts) != 1 or facts[0].raw_value is None:
                    missing.append({"year": year, "metric": metric, "reason": "missing_or_conflicting_value"})
                    lines.append(f"{label}：当前执行结果未提供唯一可绑定原值，不能用其他公司或年度替代。")
                    continue
                fact = facts[0]
                conversion = calculate("money_conversion", [fact], (slots["display_unit"] or ["元"])[0])
                if conversion["status"] != "computed":
                    missing.append({"year": year, "metric": metric, "reason": conversion.get("reason")})
                    lines.append(f"{label}：原值绑定未通过计算校验，暂不换算。")
                    continue
                self.calculations.append(conversion)
                bound[(year, metric)] = fact
                lines.append(
                    f"{label}：数据库原值 {fact.raw_value}{fact.raw_unit}，"
                    f"换算为 {conversion['value']}{conversion['unit']}。"
                )
        direction = contract.get("comparison_years")
        if "difference" in contract["calculations"]:
            if (
                direction and len(direction) == 2 and len(set(direction)) == 2
                and set(direction) == set(slots["years"])
            ):
                for metric in slots["metrics"]:
                    pair = [bound.get((year, metric)) for year in direction]
                    computation = calculate("difference", pair) if all(pair) else None
                    if computation and computation["status"] == "computed":
                        self.calculations.append(computation)
                        lines.append(
                            f"{metric}变化（{direction[0]}年减{direction[1]}年）："
                            f"{computation['value']}元。"
                        )
                    else:
                        missing.append({"metric": metric, "reason": "difference_operands_unavailable"})
                        lines.append(f"{metric}差额：操作数缺失、冲突或口径未通过，未计算。")
            else:
                missing.append({"reason": "comparison_direction_unbound"})
                lines.append("差额方向尚未唯一绑定，未猜测相减顺序。")
        if missing:
            lines.insert(0, "当前仅部分完成：以下缺项尚未取得可核验原值或计算条件，不能视为完整回答。")
        content = "\n\n".join(lines)
        self.answer_modified = content != result.get("content")
        return {
            **result, "content": content, "image": [], "chart_json": None,
            "calculation_contract": {
                "version": "bounded_numeric_v1", "calculations": deepcopy(self.calculations),
                "structural_status": "incomplete" if missing else "covered",
                "missing_requirements": missing,
                "business_success": None,
            },
            "reliability": {"version": "bounded_numeric_v1",
                            "status": "incomplete" if missing else "requires_semantic_review",
                            "missing_requirements": deepcopy(missing),
                            "calculations": deepcopy(self.calculations), "business_success": None},
        }

    def report(self) -> dict[str, Any]:
        """导出动作、操作数与计算；不自动宣称语义正确或业务成功。"""
        return {
            **super().report(), "mode": "bounded_correction",
            "actions": deepcopy(self.actions), "calculations": deepcopy(self.calculations),
            "repair_rounds": self.repair_rounds, "answer_modified": self.answer_modified,
            "additional_model_calls": 0,
        }
