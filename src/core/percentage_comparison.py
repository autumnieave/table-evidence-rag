"""对明确请求的同报告、同周涨跌幅比较进行原文绑定与十进制复算。"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any, Mapping, Sequence

from core.retrievers import explicit_report_indices
from pipelines.citation_validator import CitationValidator
from core.weekly_evidence import (
    bind_weekly_period, is_weekly_question, weekly_periods, weekly_values,
)


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", CitationValidator().normalize_for_match(text)).replace("\\", "").replace("$", "").replace("％", "%")


def _source(reference: Mapping[str, Any]) -> str:
    return str(reference.get("paper_path") or "").replace("\\", "/")


def build_percentage_comparison(
    question: str, references: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """从当前引用复算两主体同周涨跌幅的前者减后者；歧义或证据不足返回None。

    仅接管单份点名报告、明确要求“前者减后者”和“个百分点”的周度比较。
    操作数须来自带周度语境的涨跌幅正文或同报告的区间涨跌幅字段；
    不处理跨年、跨报告、其他指标或未经绑定的模型公式。
    返回原始证据偏移、操作数、结果及可独立复核的规范公式。
    """
    compact_question = _compact(re.sub(r"《[^《》]*》", "", question))
    titles = set(re.findall(r"《([^《》]+)》", question))
    if len(titles) != 1 or not all(
        term in compact_question for term in ("涨跌幅", "前者减后者", "个百分点")
    ) or re.search(r"20\d{2}|本月|全年|年初至今|上周|上月|去年|预测", compact_question):
        return None
    references = list(references)
    matching = explicit_report_indices(question, [
        {"payload": {"source": _source(reference)}} for reference in references
    ]) or []
    scoped = [references[index] for index in matching]
    sources = {_source(reference) for reference in scoped}
    if len(sources) != 1 or any(re.search(r"[;；]", source) for source in sources):
        return None
    ids = [reference.get("evidence_id") for reference in scoped]
    if any(not isinstance(identifier, str) or not re.fullmatch(
        r"(?:R[0-9a-f]{12}-)?E\d+", identifier,
    ) for identifier in ids) or len(set(ids)) != len(ids):
        return None
    weekly_contexts = [
        _compact(str(reference.get("full_text") or reference.get("_full_text") or reference.get("text") or ""))
        for reference in scoped
    ]
    if not any("本周" in text for text in weekly_contexts):
        return None
    intervals = {
        match.group() for text in weekly_contexts
        for match in re.finditer(r"\d{1,2}月\d{1,2}日[-至—]\d{1,2}月\d{1,2}日", text)
    }
    if len(intervals) > 1:
        return None
    period_keys = {
        (period["month"], period["day"], period["end_month"], period["end_day"])
        for reference in scoped for period in weekly_periods(
            str(reference.get("full_text") or reference.get("_full_text") or reference.get("text") or ""),
        )
    }
    if len(period_keys) > 1:
        return None
    years = {
        (period["year"], period["end_year"])
        for reference in scoped for period in weekly_periods(
            str(reference.get("full_text") or reference.get("_full_text") or reference.get("text") or ""),
        ) if period["year"] is not None
    }
    if len(years) > 1:
        return None
    facts: dict[str, list[dict[str, Any]]] = {}
    for reference in scoped:
        full = str(reference.get("full_text") or reference.get("_full_text") or reference.get("text") or "")
        for fact in weekly_values(question, full, shared_week=True):
            facts.setdefault(fact["subject"], []).append({
                **fact, "evidence_id": reference["evidence_id"], "paper_path": _source(reference),
            })
    if len(facts) != 2 or any(len({fact["value"] for fact in group}) != 1 for group in facts.values()):
        return None
    subjects = sorted(facts, key=compact_question.index)
    if subjects[0] in subjects[1] or subjects[1] in subjects[0]:
        return None
    operands = [facts[subject][0] for subject in subjects]
    result = Decimal(operands[0]["value"]) - Decimal(operands[1]["value"])
    result_text = format(result, "f")
    formula = (
        f"复算：{operands[0]['value']}% [{operands[0]['evidence_id']}]"
        f" - ({operands[1]['value']}%) [{operands[1]['evidence_id']}]"
        f" = {result_text}个百分点"
    )
    return {
        "version": "weekly_percentage_difference_v1", "operator": "subtract",
        "operands": operands, "result": result_text, "unit": "个百分点", "formula": formula,
    }


def build_weekly_result(
    question: str, references: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """直接输出已核引用中的有限周度原值、区间和复算，缺项明确保留而不调用模型补算。"""
    if not is_weekly_question(question):
        return None
    references = list(references)
    indices = explicit_report_indices(question, [
        {"payload": {"source": _source(reference)}} for reference in references
    ]) or []
    scoped = [references[index] for index in indices]
    if (
        not scoped or len({_source(reference) for reference in scoped}) != 1
        or any(re.search(r"[;；]", _source(reference)) for reference in scoped)
    ):
        return None
    identifiers = [reference.get("evidence_id") for reference in scoped]
    if (
        any(not isinstance(identifier, str) or not re.fullmatch(
            r"(?:R[0-9a-f]{12}-)?E\d+", identifier,
        ) for identifier in identifiers) or len(set(identifiers)) != len(identifiers)
    ):
        return None
    texts = [str(ref.get("full_text") or ref.get("_full_text") or ref.get("text") or "") for ref in scoped]
    shared_week = any("本周" in _compact(text) for text in texts)
    facts = {}
    for reference, text in zip(scoped, texts):
        for fact in weekly_values(question, text, shared_week):
            facts.setdefault(fact["subject"], []).append({
                **fact, "evidence_id": reference["evidence_id"], "paper_path": _source(reference),
            })
    body = _compact(re.sub(r"《[^《》]*》", "", question))
    parts, bound = [], []
    for subject in sorted(facts, key=body.index):
        group = facts[subject]
        if len({item["value"] for item in group}) != 1:
            parts.append(f"{subject}的同周原值存在冲突，不能选取一个值回答或复算。")
            continue
        fact = group[0]
        bound.append(fact)
        parts.append(f"{subject}：当周涨跌幅 {fact['value']}% [{fact['evidence_id']}]。")
    if not parts:
        parts.append("当前已核验引用未提供所问主体可唯一绑定的周度涨跌幅，不能用其他主体或期间替代。")
    period = bind_weekly_period(scoped)
    if period:
        citations = " ".join(f"[{identifier}]" for identifier in period["evidence_ids"])
        parts.append(f"报告统计区间：{period['display']} {citations}。")
        if period["year"] is None:
            parts.append("区间年份缺少唯一的报告日期依据，未从其他事件年份推断。")
    else:
        parts.append("当前引用缺少唯一可核验的周度日期区间，统计区间仍待补证。")
    proof = build_percentage_comparison(question, scoped)
    if "前者减后者" in body or "个百分点" in body:
        parts.append(
            proof["formula"] + "。" if proof else
            "差值原料未通过同报告、同周和主体唯一性核验，未计算个百分点差。"
        )
    return {
        "content": "\n\n".join(parts), "image": [], "references": scoped,
        "calculation_contract": {
            "version": "weekly_report_facts_v1", "facts": bound,
            "period": period, "comparison": proof,
        },
    }


def verify_percentage_claim(
    claim: str, question: str, references: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """重新绑定原文并复算规范公式；不接受模型自行声明的计算契约。"""
    proof = build_percentage_comparison(question, references)
    if proof is None:
        from core.period_percentage import period_percentage_proof

        proof = period_percentage_proof(question, references)
    if proof is None or claim.strip().rstrip("。") != proof["formula"]:
        return None
    return proof
