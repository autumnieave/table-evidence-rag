"""对单公司、单年度、单指标表格点查绑定原值与来源，不推断差异原因。"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from filters.entity_gate import code_matches, query_entities


_METRICS = {
    "ROE": ("净资产收益率", "ROE"),
    "ROIC": ("投入资本回报率", "投资资本回报率", "ROIC"),
    "净利率": ("销售净利率", "净利率"),
    "EPS": ("每股收益", "EPS"),
}

def is_revenue_growth_question(question: str) -> bool:
    """识别单年营收及其同比点查，不接管原因、比较或计算类任务。"""
    compact = re.sub(r"\s+", "", question)
    return (
        len(set(re.findall(r"(?<!\d)20\d{2}(?!\d)", compact))) == 1
        and bool(re.search(r"营业收入|营业总收入", compact))
        and bool(re.search(r"同比|增长率|增速", compact))
        and bool(re.search(r"多少", compact))
        and not re.search(
            r"原因|为什么|影响|比较|对比|分别|季度|半年|单季|累计|环比|计算|行业|排名|平均|[Qq][1-4]|[Hh][12]",
            compact,
        )
    )


def recover_revenue_growth_pair(
    question: str, payload: Mapping[str, Any], document: str,
) -> dict[str, Any] | None:
    """用原始HTML表的唯一精确锚点恢复紧邻增长行；不跨表、不计算增长率。"""
    if not is_revenue_growth_question(question) or not payload.get("is_table_row"):
        return None
    from data.splitter import parse_html_table

    anchor = str(payload.get("content") or "")
    label = re.sub(r"^[^:：]*[:：]", "", anchor.split(";")[0]).strip()
    if not re.fullmatch(r"营业(?:总)?收入[（(](?:百万元|万元|亿元|元)[）)]", label):
        return None
    if ("营业总收入" in question) != label.startswith("营业总收入"):
        return None
    normalize = lambda text: re.sub(r"\s+", "", text)
    matches = []
    for table_index, html in enumerate(re.findall(r"<table\b[^>]*>.*?</table>", document, re.S | re.I)):
        if re.search(r"\b(?:rowspan|colspan)\s*=", html, re.I):
            continue
        rows = parse_html_table(html)
        for row_index, row in enumerate(rows):
            if normalize(row) != normalize(anchor):
                continue
            growth = rows[row_index + 1] if row_index + 1 < len(rows) else ""
            growth_label = re.sub(r"^[^:：]*[:：]", "", growth.split(";")[0]).strip()
            headers = lambda text: [
                part.split(":", 1)[0].strip() for part in text.split(";")[1:]
            ]
            if not re.fullmatch(r"(?:同比)?(?:增长率|增速)[（(][%％][）)]", growth_label):
                matches.append(None)
            elif headers(row) != headers(growth):
                matches.append(None)
            else:
                matches.append({
                    "content": row + "\n" + growth,
                    "table_index": table_index, "row_index": row_index,
                    "binding": "unique_original_table_adjacent_row",
                })
    return matches[0] if len(matches) == 1 else None


def _build_revenue_growth_result(
    question: str, evidence: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """逐来源绑定营收与相邻增速的同一年份列，缺证据时保持原生成路径。"""
    vocabulary = {
        str((item.get("payload") or {}).get("stockName")
            or (item.get("payload") or {}).get("stock_name") or "").strip()
        for item in evidence
    } - {""}
    names, codes = query_entities(question, vocabulary)
    if len(names) > 1 or len(codes) > 1 or not (names or codes):
        return None
    year = re.search(r"(?<!\d)20\d{2}(?!\d)", question).group()
    facts, references, seen = [], [], set()
    for item in evidence:
        payload, reference = item.get("payload") or {}, item.get("reference") or {}
        binding = payload.get("revenue_growth_binding") or {}
        name = str(payload.get("stockName") or payload.get("stock_name") or "").strip()
        if binding.get("binding") != "unique_original_table_adjacent_row" or (
            name not in names and not any(
                code_matches(payload.get("stockCode") or payload.get("stock_code"), code) for code in codes
            )
        ):
            continue
        source, evidence_id = reference.get("paper_path"), reference.get("evidence_id")
        if not source or not evidence_id or re.search(r"[;；]", str(source)):
            continue
        rows = str(payload.get("content") or "").splitlines()
        if len(rows) != 2:
            continue
        values = []
        for row in rows:
            cells = row.split(";")
            label = re.sub(r"^[^:：]*[:：]", "", cells[0]).strip()
            matched = [
                match.groups() for cell in cells[1:]
                if (match := re.fullmatch(
                    rf"\s*({year}(?:[aAeE]|年)?)\s*:\s*([+-]?\d+(?:,\d{{3}})*(?:\.\d+)?%?)\s*", cell,
                ))
            ]
            if len(matched) != 1:
                break
            period, value = matched[0]
            values.append((label, period.upper(), value))
        if len(values) != 2 or values[0][1] != values[1][1]:
            continue
        if re.search(r"预测|预计", question) and not values[0][1].endswith("E"):
            continue
        if "实际" in question and not values[0][1].endswith("A"):
            continue
        key = (str(source), tuple(values))
        if key in seen:
            continue
        seen.add(key)
        facts.append({
            "company": name, "period": values[0][1],
            "revenue": values[0][2], "revenue_label": values[0][0],
            "growth": values[1][2].rstrip("%") + "%", "growth_label": values[1][0],
            "source": source, "evidence_id": evidence_id, "binding": dict(binding),
        })
        references.append(dict(reference))
    if not facts:
        return None
    lines = [f"本次检索到的{facts[0]['company']}{year}年原表预测/实际数据，按来源分别列示："]
    for fact in facts:
        title = str(fact["source"]).replace("\\", "/").rsplit("/", 1)[-1]
        lines.append(
            f"- {fact['period']}，{fact['revenue_label']}：**{fact['revenue']}**[{fact['evidence_id']}]；"
            f"对应同比{fact['growth_label']}：**{fact['growth']}**[{fact['evidence_id']}]；来源《{title}》。"
        )
    lines.append("营收和增速来自同一原表的相邻行与同一年份列；保留原单位及A/E标记，不跨报告配对或自行反算增速。")
    return {
        "content": "\n\n".join(lines), "image": [], "references": references,
        "calculation_contract": {"version": "table_point_facts_v1", "facts": facts},
    }


def build_table_point_result(
    question: str, evidence: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """从已核验引用的原始表行提取点查结果；复杂问题或缺少明确绑定时返回None。

    参数evidence包含payload和reference；仅使用本次检索证据，不接收金标或数据库补值。
    返回逐来源的正文、引用及事实契约；裸年份不推断实际/预测属性。
    """
    if is_revenue_growth_question(question):
        return _build_revenue_growth_result(question, evidence)
    compact = re.sub(r"\s+", "", question).upper()
    years = set(re.findall(r"(?<!\d)20\d{2}(?!\d)", compact))
    metrics = [
        metric for metric, aliases in _METRICS.items()
        if any(alias.upper() in compact for alias in aliases)
    ]
    if len(years) != 1 or len(metrics) != 1 or not re.search(r"多少|几元|几[%％]", compact) or re.search(
        r"同比|环比|增速|增长率|为什么|原因|关联|关系|影响|比|分别|差|占比|排名|及|和|与"
        r"|行业|同业|均值|平均|中位|最高|最低|高于|低于|超过|计算|怎么算|如何|定义|公式|合计|加总|年化"
        r"|季度|半年|单季|累计|[QH][1-4]|\d{1,2}月|年初|期初", compact,
    ):
        return None
    vocabulary = {
        str((item.get("payload") or {}).get("stockName")
            or (item.get("payload") or {}).get("stock_name") or "").strip()
        for item in evidence
    } - {""}
    names, codes = query_entities(question, vocabulary)
    if len(names) > 1 or len(codes) > 1 or not (names or codes):
        return None
    year = next(iter(years))
    metric = metrics[0]
    facts, references, seen = [], [], set()
    for item in evidence:
        payload, reference = item.get("payload") or {}, item.get("reference") or {}
        name = str(payload.get("stockName") or payload.get("stock_name") or "").strip()
        code = payload.get("stockCode") or payload.get("stock_code")
        if not payload.get("is_table_row") or (
            name not in names and not any(code_matches(code, wanted) for wanted in codes)
        ):
            continue
        content = str(payload.get("content") or "")
        cells = re.split(r"[;；\n]", content)
        label = re.sub(r"\s+", "", cells[0])
        label = re.sub(r"^[^:：]*[:：]", "", label).strip()
        normalized_label = re.sub(r"[%％()（）]", "", label).upper()
        if not any(
            normalized_label.startswith(alias.upper()) for alias in _METRICS[metric]
        ) or re.search(r"同比|环比|增长|增速|变动", label):
            continue
        if any(term in compact and term not in label for term in ("扣非", "加权", "摊薄")):
            continue
        if "归母" in compact and not re.search(r"归母|归属.*母公司", label):
            continue
        source, evidence_id = reference.get("paper_path"), reference.get("evidence_id")
        if not source or not evidence_id or ";" in str(source) or "；" in str(source):
            continue
        for cell in cells[1:]:
            match = re.fullmatch(
                rf"\s*({year}(?:[aAeE]|年)?)\s*[:：]\s*"
                r"([+-]?\d+(?:,\d{3})*(?:\.\d+)?\s*[%％]?)\s*", cell,
            )
            if not match:
                continue
            period, value = match.groups()
            if re.search(r"预测|预计", compact) and not period.upper().endswith("E"):
                continue
            if "实际" in compact and not period.upper().endswith("A"):
                continue
            value = re.sub(r"\s+", "", value).replace("％", "%")
            if "%" not in value and re.search(r"[%％]", label):
                value += "%"
            key = (str(source), label, period.upper(), value)
            if key in seen:
                continue
            seen.add(key)
            facts.append({
                "company": name, "stock_code": str(code or ""), "metric": metric,
                "original_label": label, "period": period, "value": value,
                "source": source, "evidence_id": evidence_id,
            })
            if reference not in references:
                references.append(dict(reference))
    if not facts or len({(fact["company"], fact["stock_code"]) for fact in facts}) != 1:
        return None
    lines = [f"本次检索到的{facts[0]['company']}{year}年{metric}表格原值如下："]
    for fact in facts:
        title = str(fact["source"]).replace("\\", "/").rsplit("/", 1)[-1]
        lines.append(
            f"- {fact['period']}，{fact['original_label']}：**{fact['value']}**；"
            f"来源《{title}》[{fact['evidence_id']}]。"
        )
    lines.append(
        "以上逐项保留原表指标、年份列及A/E标记；未标A/E的列不推断其实际或预测属性。"
        "不同报告的数值分别列示，当前证据不足以解释差异，不据此推断口径或舍入原因。"
    )
    return {
        "content": "\n\n".join(lines), "image": [], "references": references,
        "calculation_contract": {"version": "table_point_facts_v1", "facts": facts},
    }
