"""从用户明确输入维护财务查数槽位，不从模型答案继承公司、年份或指标。"""

from __future__ import annotations

import re
from typing import Any, Sequence


_METRICS = (
    "主营业务收入", "营业总收入", "营业收入", "销售收入", "研发费用", "销售费用",
    "利润总额", "归母净利润", "净利润", "毛利率", "资产负债率", "经营现金流",
    "经营活动产生的现金流量净额",
    "营收",
)
_REVENUE = {"销售收入", "营业收入", "营收"}
_BROAD = ("行业", "所有公司", "全部公司", "研报", "报告", "《", "排名")
_COMPANY_REFERENCES = ("这家公司", "该公司", "同一家公司", "上述公司")
_METRIC_REFERENCES = ("同一指标", "同一个指标", "这个指标", "该指标", "上述指标")
_BASELINE_REFERENCES = ("刚才那年", "之前那年", "刚才的年份", "之前年份", "上述年份", "上面那年")


def resolve_financial_context(
    question: str, previous: dict[str, Any], company_names: list[str],
    pending_question: str | None = None,
) -> tuple[str, dict[str, Any], str | None]:
    """解析用户槽位与待澄清指代，返回完整问题、持久化槽位及必要澄清。

    pending_question为同会话尚未补全的原问题；比较基期只取用户输入，
    不从模型回答或其他会话推断。
    """
    exact = sorted({name for name in company_names if name and name in question}, key=len, reverse=True)
    exact = [name for name in exact if not any(name != other and name in other for other in exact)]
    codes = re.findall(r"(?<!\d)\d{6}(?!\d)", question)
    if not exact and len(set(codes)) == 1:
        exact = codes[:1]
    scope_question = question
    for reference in _COMPANY_REFERENCES:
        scope_question = scope_question.replace(reference, "")
    if (
        any(term in question for term in _BROAD) or len(exact) > 1
        or re.search(r"(?:\d+|[一二三四五六七八九十百几多]+)家公司", scope_question)
    ):
        return question, {}, None
    metrics = [metric for metric in _METRICS if metric in question]
    metrics = [metric for metric in metrics if not any(metric != other and metric in other for other in metrics)]
    metrics = list(dict.fromkeys("营业总收入" if metric in _REVENUE else metric for metric in metrics))
    reference_question = pending_question or question
    company_reference = any(term in reference_question for term in _COMPANY_REFERENCES)
    metric_reference = any(term in reference_question for term in _METRIC_REFERENCES)
    financial_reference = (
        company_reference and (
            bool(metrics) or any(metric in reference_question for metric in _METRICS)
        )
        or metric_reference and (
            company_reference or bool(exact)
            or bool(re.search(r"财务|收入|利润|费用|金额|元|20\d{2}年", reference_question))
        )
    )
    comparison_reference = financial_reference and any(
        term in reference_question for term in _BASELINE_REFERENCES
    )
    baseline_match = re.search(
        r"(?:比较基期|对比基期|基期)(?:年份)?\s*(?:为|是|[:：])?\s*(20\d{2})年?",
        question,
    ) if comparison_reference else None
    current_question = (
        question[:baseline_match.start()] + question[baseline_match.end():]
        if baseline_match else question
    )
    years = re.findall(r"(?<!\d)(20\d{2})(?!\d)", current_question)
    quarters = re.findall(r"第[一二三四1234]季度|Q[1-4]|前三季度|上半年|全年|年度", question, re.IGNORECASE)
    if len(set(years)) > 1 or len(set(quarters)) > 1:
        return question, {}, None
    followup = financial_reference or bool(previous) and (
        bool(metrics) or bool(years) or bool(quarters) or bool(exact)
        or any(term in question for term in ("同比", "上面", "上述", "该公司", "为什么", "增长", "下降"))
    )
    candidates = sorted({
        name for name in company_names
        if len(name) >= 3 and name[-2:] in question and name not in exact
    })
    if not metrics and not followup:
        return question, {}, None
    if not exact and not candidates and not followup:
        return question, {}, None
    state = dict(previous) if followup else {}
    if exact and (
        state.get("company") and exact[0] != state["company"]
        or state.get("company_candidates") and exact[0] not in state["company_candidates"]
    ):
        state = {}
    if exact:
        state["company"] = exact[0]
        state.pop("company_candidates", None)
    elif candidates:
        state.pop("company", None)
        state["company_candidates"] = candidates
    if comparison_reference:
        if baseline_match:
            state["comparison_year"] = baseline_match.group(1)
        elif not pending_question:
            if (
                previous.get("company") and previous.get("company") == state.get("company")
                and previous.get("metrics") and previous.get("year")
            ):
                state["comparison_year"] = previous["year"]
            else:
                state.pop("comparison_year", None)
    else:
        state.pop("comparison_year", None)
    if years:
        state["year"] = years[0]
    if quarters:
        state["period"] = quarters[0]
    elif years and metrics:
        state["period"] = "全年"
    old_metrics = list(state.get("metrics") or [])
    if any(term in question for term in ("上面两个", "上述两个", "这两个")):
        metrics = list(dict.fromkeys(old_metrics + metrics))
    if metrics:
        state["metrics"] = metrics
        state["recent_metrics"] = list(dict.fromkeys(
            list(state.get("recent_metrics") or old_metrics) + metrics
        ))[-3:]
    if any(term in question for term in ("上面两个", "上述两个", "这两个")):
        state["metrics"] = list(dict.fromkeys(
            list(state.get("recent_metrics") or []) + metrics
        ))
    if financial_reference:
        missing = []
        if not state.get("company"):
            missing.append("公司全称或股票代码")
        if not state.get("metrics"):
            missing.append("财务指标")
        if not state.get("year") or not state.get("period"):
            missing.append("查询年份及期间")
        if comparison_reference and not state.get("comparison_year"):
            missing.append("比较基期年份（例如“基期2023年”）")
        if missing:
            return question, state, "请补充" + "、".join(missing) + "，当前会话没有足够信息解析这些指代。"
    if not state.get("company"):
        choices = "、".join(state.get("company_candidates") or [])
        return question, state, f"请确认公司全称或股票代码{f'（候选：{choices}）' if choices else ''}。"
    if not state.get("year") or not state.get("period"):
        return question, state, "请补充查询年份及期间（全年、具体季度或累计期间），我不会自动假定年份。"
    if not state.get("metrics"):
        return question, state, "请明确要查询的财务指标。"
    effective = (
        f"{state['company']} {state['year']}年{state['period']} "
        + "、".join(state["metrics"]) + "；" + question
    )
    if comparison_reference:
        effective += f"；比较基期：{state['comparison_year']}年"
    if pending_question and financial_reference:
        effective += "；待补全原问题：" + pending_question
    return effective, state, None


def bind_financial_task(
    question: str, task_query: str, company_names: Sequence[str] = (),
) -> str:
    """绑定用户原始查数约束；明确分隔的混合问题只保留财务分句及展示要求。

    参数为原问题、模型子任务和已有公司词表；不从模型补公司、期间或指标。
    无法可靠拆分或解析代词时返回原问题，交由既有财务边界处理。
    """
    original = re.sub(r"《[^《》]*》", "", question)
    if not re.search(r"20\d{2}", original) or not any(metric in original for metric in _METRICS):
        return task_query
    if not re.search(r"《|研报|报告|涨跌幅|股价|统计区间", question):
        return question
    clauses = [
        clause.strip(" ，,")
        for clause in re.split(
            r"[；;。！？\n]|(?:再查询|再查|另行查询|另查|同时查询|并查询|然后查询|然后查)",
            original,
        ) if clause.strip(" ，,")
    ]
    financial = [clause for clause in clauses if any(metric in clause for metric in _METRICS)]
    if not financial or any(
        re.search(r"研报|报告|涨跌幅|股价|统计区间", clause) for clause in financial
    ):
        return question
    financial_text = "；".join(financial)
    if not re.search(r"20\d{2}", financial_text):
        return question
    names = sorted({name for name in company_names if name and name in original}, key=len, reverse=True)
    names = [name for name in names if not any(name != other and name in other for other in names)]
    if not names:
        names = sorted(set(re.findall(r"(?<!\d)\d{6}(?!\d)", original)))
    if re.search(r"其|该公司|上述公司", financial_text):
        if len(names) != 1:
            return question
        financial_text = f"{names[0]}；{financial_text}"
    elif len(names) == 1 and names[0] not in financial_text:
        financial_text = f"{names[0]}；{financial_text}"
    elif len(names) > 1 and not all(name in financial_text for name in names):
        return question
    display = [
        clause for clause in clauses if clause not in financial
        and re.search(r"金额|单位|保留原值|换算|精度|小数|同比|单季|累计|合并|归母", clause)
        and not re.search(r"研报|报告|涨跌幅|股价|统计区间", clause)
    ]
    return "；".join([financial_text, *display])
