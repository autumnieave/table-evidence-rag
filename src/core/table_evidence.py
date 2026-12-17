"""从已召回的唯一原表补齐表行上下文，不读取评测答案或扩大来源范围。"""

from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Sequence

from core.source_tables import parse_source_tables, recover_legacy_parent


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


def _markdown_row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(
        str(cell).replace("|", "\\|").replace("\n", " ") for cell in cells
    ) + " |"


def _row_labels(cells: Sequence[str]) -> list[str]:
    return [
        str(cell).strip() for cell in cells
        if len(str(cell).strip()) >= 2
        and re.search(r"[A-Za-z\u4e00-\u9fff]", str(cell))
        and not re.fullmatch(r"[-+()\d.,%％\s]+[A-Za-z]?", str(cell))
    ]


def _explicit_rows(question: str, tables: list[dict[str, Any]]) -> dict[int, tuple[int, str]]:
    """将明确表名、行名、列名绑定到唯一原表。重复表、重复行及预测/实际错列均不补。"""
    body = _compact(re.sub(r'《[^《》]+》', '', question))
    if re.search('排除|不含|以外|之外|不要查', body):
        return {}
    result = {}
    clauses = re.split(r'[。；;、，,]', body)
    for clause in clauses:
        labels = re.findall(r'[“「"]([^”」"]+)[”」"]', clause)
        periods = re.findall(r'(?<!\d)20\d{2}[ae](?![a-z0-9])', clause)
        if len(labels) != 1 or not periods:
            continue
        matches = []
        for table in tables:
            grid = table['grid']
            if not grid.has_header or not grid.headers or grid.raw_spans:
                continue
            headers = [_compact(cell) for cell in grid.headers]
            name = re.fullmatch(r'(.+?表)[（(](百万元|亿元|万元|千元|元)[）)]', headers[0])
            if not name or name[1] not in clause or any(headers.count(col) != 1 for col in periods):
                continue
            rows = [(i, row) for i, row in enumerate(grid.rows) if row and _compact(row[0]) == labels[0]]
            for i, row in rows:
                matches.append((table['binding']['table_index'], i, name[1], row, headers))
        if len(matches) != 1:
            continue
        number, index, name, row, headers = matches[0]
        if len(row) != len(headers) or not all(re.fullmatch(r'[+\-−]?\d[\d,]*(?:\.\d+)?',
                                                            _compact(row[headers.index(col)])) for col in periods):
            continue
        result.setdefault(number, (index, f'{name}:{labels[0]}:{"/".join(periods)}'))
    return result


def restore_table_evidence(
    hits: Sequence[dict[str, Any]],
    read_source: Callable[[str], str],
    max_chars: int = 25000,
    *,
    include_rerank_table: bool = False,
    question: str = "",
) -> list[dict[str, Any]]:
    """为候选范围内的旧表行恢复唯一原表和表头，逐来源只读取一次。

    参数为已召回候选、受来源约束的读取函数及单表字符上限。返回复制后的候选；
    唯一匹配失败、原表过长或表头不明确时不猜列义。已有专用恢复绑定保持原样。
    """
    tables_by_source: dict[str, list[dict[str, Any]]] = {}
    from core.retrievers import explicit_report_indices

    scope = set(explicit_report_indices(question, hits) or []) if len(re.findall(r"《[^《》]+》", question)) == 1 else set()
    requested = {}
    restored = []
    for position, hit in enumerate(hits):
        payload = hit.get("payload") or {}
        source = str(payload.get("source") or "")
        if (
            not payload.get("is_table_row")
            or not str(payload.get("parent_id") or "").endswith("_tables")
            or payload.get("table_id") or payload.get("source_table_binding")
            or payload.get("revenue_growth_binding") or not source
        ):
            restored.append(hit)
            continue
        if source not in tables_by_source:
            document = read_source(source)
            tables_by_source[source] = parse_source_tables(document) if document else []
        tables = tables_by_source[source]
        recovered = recover_legacy_parent(payload, tables, max_chars=max_chars)
        if recovered is None:
            restored.append(hit)
            continue
        table = next(
            table for table in tables
            if table["binding"]["table_index"] == recovered["binding"]["table_index"]
        )
        matches = [
            index for index, row in enumerate(table["legacy_rows"])
            if _compact(row) == _compact(str(payload.get("content") or ""))
        ]
        grid = table["grid"]
        row_index = matches[0] + 1 - grid.consumed_rows if len(matches) == 1 else -1
        safe_projection = (
            grid.has_header and not any(
                span["row"] + span["rowspan"] > grid.consumed_rows
                for span in grid.raw_spans
            )
            and 0 <= row_index < len(grid.rows)
            and all(
                not cell or _compact(cell) in _compact(str(payload["content"]))
                for cell in grid.rows[row_index]
            )
        )
        if safe_projection:
            cells = list(grid.rows[row_index])
            markdown = "\n".join((
                _markdown_row(grid.headers),
                _markdown_row(["---"] * len(grid.headers)),
                _markdown_row(cells),
            ))
            content = "\n".join(part for part in (
                str(payload["content"]), table["caption"], markdown,
            ) if part)
            evidence = {
                "row_index": row_index, "row_labels": _row_labels(cells),
                "headers": list(grid.headers), "cells": cells,
                "original_row": str(payload["content"]),
                "parent_markdown": table["markdown"],
                "projection": "original_row_with_headers",
            }
        else:
            content = recovered["content"]
            evidence = {
                "row_index": None, "row_labels": [], "headers": [], "cells": [],
                "original_row": str(payload["content"]),
                "parent_markdown": table["markdown"],
                "projection": "whole_parent_preserved",
                "rerank_content": "\n".join(part for part in (
                    str(payload["content"]), table["caption"], _markdown_row(grid.headers),
                ) if part),
            }
        if safe_projection and position in scope:
            if source not in requested:
                requested[source] = _explicit_rows(question, tables)
            target = requested[source].get(table["binding"]["table_index"])
            if target:
                target_index, key = target
                extra = _markdown_row(grid.rows[target_index])
                if target_index == row_index or len(content) + 1 + len(extra) <= max_chars:
                    if target_index != row_index:
                        content += "\n" + extra
                    evidence["explicit_row"] = {"index": target_index, "requirement": key}
        if include_rerank_table:
            first_row = grid.headers if grid.has_header else grid.rows[0] if grid.rows else []
            evidence["rerank_table"] = {
                "raw_html": table["raw_html"],
                "header_and_hit_row": (
                    f"表头：{' | '.join(grid.headers) if grid.has_header else ''}\n"
                    f"首行：{' | '.join(first_row)}\n命中行：{payload['content']}"
                ),
            }
        binding = {
            **recovered["binding"], "method": "unique_original_table_excerpt",
        }
        restored.append({
            **hit, "payload": {
                **payload, "content": content, "source_table_binding": binding,
                "table_evidence": evidence,
            },
        })
    return restored


def table_requirement_coverage(
    question: str, payload: Mapping[str, Any],
) -> tuple[str, ...]:
    """检查已绑定行是否同时覆盖问题显式主体及估值指标年份，返回可审计覆盖键。

    只为有原表绑定、非空单元格且列头明确的 PE/PB/EPS 预留证据位置；
    未知指标、缺列、缺值及多个年度不齐均不声称完整覆盖。
    """
    evidence = payload.get("table_evidence") or {}
    if not payload.get("source_table_binding") or evidence.get("projection") != "original_row_with_headers":
        return ()
    body = _compact(re.sub(r"《[^《》]+》", " ", question))
    if re.search(r"排除|不含|以外|之外", body):
        return ()
    aliases = {
        "pe": ("pe", "p/e", "市盈率"),
        "pb": ("pb", "p/b", "市净率"),
        "eps": ("eps", "每股收益"),
    }
    requested = {
        name: terms for name, terms in aliases.items()
        if any(re.search(r"(?<![a-z])" + re.escape(term) + r"(?![a-z])", body) for term in terms)
    }
    years = set(re.findall(r"(?<!\d)20\d{2}(?!\d)", body))
    labels = [
        label for label in evidence.get("row_labels", [])
        if _compact(label) in body
        and not any(_compact(label) in terms for terms in aliases.values())
    ]
    if not requested or not labels:
        return ()
    pairs = {
        (name, year)
        for name, terms in requested.items()
        for year in (years or {""})
        if any(
            (not year or year in _compact(header))
            and any(
                re.search(r"(?<![a-z])" + re.escape(term) + r"(?![a-z])", _compact(header))
                for term in terms
            )
            and str(value).strip() not in {"", "-", "--", "—", "/", "N/A", "n/a"}
            and re.search(r"\d", str(value))
            for header, value in zip(evidence["headers"], evidence["cells"])
        )
    }
    if len(pairs) != len(requested) * max(1, len(years)):
        return ()
    return tuple(
        f"{label}:{name}:{year}" for label in labels for name, year in sorted(pairs)
    )
