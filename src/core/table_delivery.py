"""根据问题显式口径保留已绑定表行，并对选中原表投影所问指标行。"""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Sequence

from core.evidence_context import build_evidence_context
from core.source_tables import parse_source_tables
from core.table_evidence import _markdown_row


_METRICS = {
    "pe": ("市盈率", "p/e", "pe"),
    "pb": ("市净率", "p/b", "pb"),
    "eps": ("每股收益", "eps"),
    "roe": ("净资产收益率", "roe"),
    "roic": ("投入资本回报率", "roic"),
    "gross_margin": ("毛利率",),
    "attributed_margin": ("归母净利率", "归属母公司净利率"),
    "net_margin": ("净利率", "净利润率"),
    "attributed_profit": ("归属母公司净利润", "归属于母公司净利润", "归母净利润"),
    "net_profit": ("净利润",),
    "total_revenue": ("营业总收入",),
    "revenue": ("营业收入",),
    "ebit_margin": ("息税前利润率",),
    "net_debt_ratio": ("净负债比率",),
}


def _compact(value: Any) -> str:
    return re.sub(r"\s+", "", str(value)).casefold()


def _metrics(text: str) -> set[str]:
    body = _compact(text)
    matches = []
    for name, aliases in _METRICS.items():
        for alias in aliases:
            pattern = re.escape(alias)
            if alias.isascii():
                pattern = r"(?<![a-z])" + pattern + r"(?![a-z])"
            matches.extend((match.start(), match.end(), name) for match in re.finditer(pattern, body))
    chosen: list[tuple[int, int, str]] = []
    for start, end, name in sorted(matches, key=lambda item: -(item[1] - item[0])):
        if not any(start < right and end > left for left, right, _ in chosen):
            chosen.append((start, end, name))
    return {name for _, _, name in chosen}


def _requests(question: str, payload: Mapping[str, Any]) -> tuple[str, set[str], dict[str, str]]:
    body = _compact(re.sub(r"《[^《》]+》", " ", question))
    entity = str(payload.get("stock_name") or payload.get("stockName") or "").strip()
    if not entity or _compact(entity) not in body or re.search(
        r"排除|不含|以外|之外|同比|环比|增速|增长率|下降率|复合增长|扣非|扣除非经常|季度|单季|上半年|下半年|20\d{2}(?:q[1-4]|h[12])",
        body,
    ):
        return "", set(), {}
    matches = list(re.finditer(r"(?<!\d)(20\d{2})([ae]?)(?!\d)", body))
    forecast = bool(re.search(r"预测|预计|预期|估计", body))
    if forecast and len(matches) > 1 and any(not match[2] for match in matches):
        return "", set(), {}
    periods: dict[str, str] = {}
    for match in matches:
        year, suffix = match[1], match[2].upper() or ("E" if forecast else "A")
        if year in periods and periods[year] != suffix:
            return "", set(), {}
        periods[year] = suffix
    return entity, _metrics(body), periods


def _valid_value(value: Any) -> bool:
    return bool(re.fullmatch(r"[+-]?(?:\d[\d,]*)(?:\.\d+)?[%％]?", _compact(value)))


def _unit_present(metric: str, label: str, header: str) -> bool:
    patterns = {
        "pe": "倍", "pb": "倍", "eps": "元",
        "roe": "[%％]", "roic": "[%％]", "gross_margin": "[%％]",
        "net_margin": "[%％]", "attributed_margin": "[%％]",
        "ebit_margin": "[%％]", "net_debt_ratio": "[%％]",
    }
    return bool(re.search(patterns.get(metric, "百万元|亿元|万元|千元|元"), label + header))


def _row_keys(
    question: str, payload: Mapping[str, Any], headers: Sequence[str], cells: Sequence[str],
) -> tuple[str, ...]:
    entity, requested, periods = _requests(question, payload)
    if not entity or not requested or not periods or len(headers) != len(cells) or not cells:
        return ()
    metrics = _metrics(str(cells[0])) & requested
    if not metrics or re.search(r"扣非|扣除非经常|同比|环比|增速|增长|下降|变动|复合", str(cells[0])):
        return ()
    keys = []
    for header, value in zip(headers[1:], cells[1:]):
        parsed = re.fullmatch(r"(20\d{2})([ae]?)", _compact(header))
        if not parsed or not _valid_value(value):
            continue
        year, suffix = parsed[1], parsed[2].upper() or "A"
        if periods.get(year) == suffix:
            keys.extend(
                f"{entity}:{metric}:{year}{suffix}" for metric in sorted(metrics)
                if _unit_present(metric, str(cells[0]), str(header))
            )
    return tuple(keys)


def bound_row_requirements(question: str, payload: Mapping[str, Any]) -> tuple[str, ...]:
    """返回已唯一绑定行显式覆盖的公司、指标、年度键；不根据答案或模糊指标猜测。"""
    evidence = payload.get("table_evidence") or {}
    binding = payload.get("source_table_binding") or {}
    if (
        binding.get("method") != "unique_original_table_excerpt"
        or not binding.get("source_text_sha256") or not binding.get("table_text_sha256")
        or type(binding.get("table_index")) is not int
        or evidence.get("projection") != "original_row_with_headers"
    ):
        return ()
    return _row_keys(question, payload, evidence.get("headers") or [], evidence.get("cells") or [])


def project_selected_rows(
    question: str, documents: Sequence[str], payloads: Sequence[Mapping[str, Any]],
    selected: Sequence[int], read_source: Callable[[str], str], *,
    max_added_chars: int, total_added_chars: int, max_context_chars: int,
) -> tuple[list[str], dict[int, dict[str, Any]], dict[str, Any]]:
    """仅从选中且唯一绑定的安全原表投影所问行，返回正文副本、元数据及限额审计。

    交付内容包含原始表头与完整行，原命中行及父表仍保存在溯源元数据。
    新增字符按单条及整批限制；原有上下文已超限时只允许不增长的重投影。
    不截断单元格、不更改候选或借其他来源补值，字符预算不含系统提示及引用编号。
    """
    if (
        any(type(value) is not int or value <= 0 for value in (max_added_chars, total_added_chars, max_context_chars))
        or len(documents) != len(payloads) or len(set(selected)) != len(selected)
        or any(type(index) is not int or not 0 <= index < len(documents) for index in selected)
    ):
        raise ValueError("invalid_table_delivery_budget_or_alignment")
    updated = list(documents)
    overrides: dict[int, dict[str, Any]] = {}
    baseline = sum(len(build_evidence_context(documents[index], payloads[index])) for index in selected)
    added = 0
    removed = 0
    delta = 0
    audits = []
    parsed_sources: dict[str, list[dict[str, Any]]] = {}
    for index in selected:
        payload = payloads[index]
        evidence = payload.get("table_evidence") or {}
        binding = payload.get("source_table_binding") or {}
        audit: dict[str, Any] = {"index": index, "added_chars": 0}
        audits.append(audit)
        if evidence.get("projection") != "original_row_with_headers" or binding.get("method") != "unique_original_table_excerpt":
            audit["reason"] = "not_unique_safe_row_or_parent_already_present"
            continue
        entity, metrics, periods = _requests(question, payload)
        if not entity or not metrics or not periods:
            audit["reason"] = "unsupported_or_implicit_query_scope"
            continue
        source = str(payload.get("source") or "")
        if source not in parsed_sources:
            text = read_source(source) if source else ""
            parsed_sources[source] = parse_source_tables(text) if text else []
        tables = [
            table for table in parsed_sources[source]
            if table["binding"]["table_index"] == binding.get("table_index")
            and table["binding"]["source_text_sha256"] == binding.get("source_text_sha256")
            and table["binding"]["table_text_sha256"] == binding.get("table_text_sha256")
        ]
        if len(tables) != 1:
            audit["reason"] = "original_table_binding_not_verified"
            continue
        grid = tables[0]["grid"]
        if not grid.has_header or any(
            span["row"] + span["rowspan"] > grid.consumed_rows for span in grid.raw_spans
        ):
            audit["reason"] = "unsafe_original_table_grid"
            continue
        original_index = evidence.get("row_index")
        if (
            type(original_index) is not int or not 0 <= original_index < len(grid.rows)
            or list(grid.rows[original_index]) != evidence.get("cells")
            or list(grid.headers) != evidence.get("headers")
        ):
            audit["reason"] = "original_projected_row_not_verified"
            continue
        existing = set(bound_row_requirements(question, payload))
        requested_keys = {f"{entity}:{metric}:{year}{suffix}" for metric in metrics for year, suffix in periods.items()}
        missing = requested_keys - existing
        row_candidates: dict[str, list[int]] = {}
        for row_index, row in enumerate(grid.rows):
            for key in set(_row_keys(question, payload, grid.headers, row)) & missing:
                row_candidates.setdefault(key, []).append(row_index)
        if any(len(indices) > 1 for indices in row_candidates.values()):
            audit["reason"] = "requested_row_ambiguous_in_original_table"
            continue
        indices = sorted({indices[0] for indices in row_candidates.values()})
        if not indices:
            audit["reason"] = "no_missing_explicit_row_found"
            continue
        keep_original = bool(_metrics(str(grid.rows[original_index][0])) & metrics)
        rows = sorted({*indices, *([original_index] if keep_original else [])})
        projected_content = "\n".join(part for part in (
            tables[0]["caption"], "\n".join([
                _markdown_row(grid.headers), _markdown_row(["---"] * len(grid.headers)),
                *[_markdown_row(grid.rows[row_index]) for row_index in rows],
            ]),
        ) if part)
        change = len(projected_content) - len(documents[index])
        size = max(0, change)
        if (
            size > max_added_chars or added + size > total_added_chars
            or (change > 0 and baseline + delta + change > max_context_chars)
        ):
            audit["reason"] = "generation_context_budget_exceeded"
            continue
        updated[index] = projected_content
        projected_evidence = {
            **evidence, "projection": "original_rows_with_headers",
            "delivered_rows": [
                {"row_index": row_index, "headers": list(grid.headers), "cells": list(grid.rows[row_index])}
                for row_index in rows
            ],
        }
        overrides[index] = {"table_evidence": projected_evidence}
        added += size
        removed += max(0, -change)
        delta += change
        audit.update({
            "reason": "explicit_same_table_rows_projected", "added_chars": size,
            "context_delta_chars": change, "delivered_row_indices": rows,
            "added_row_indices": indices, "original_row_kept_in_context": original_index in rows,
            "covered_requirements": sorted(row_candidates),
        })
    return updated, overrides, {
        "baseline_context_chars": baseline, "added_chars": added, "removed_chars": removed,
        "context_delta_chars": delta, "final_context_chars": baseline + delta, "items": audits,
    }
