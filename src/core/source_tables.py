"""从检索命中的原始来源恢复单张父表，不借其他来源或评测参考答案补值。"""

from __future__ import annotations

import hashlib
import re
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

from core.evidence_context import strip_generated_descriptions
from core.weekly_evidence import bind_weekly_period, compact_weekly_text, is_weekly_question
from data.splitter import parse_html_table
from data.table_struct import parse_html_table_grid
from pipelines.citation_validator import CitationValidator


def read_unique_source(source: str, validator: CitationValidator) -> str:
    """读取已召回来源的Markdown；目录重定位优先，仅文件名兜底时必须唯一。"""
    if re.search(r"[;；]", source):
        return ""
    normalized = source.replace("\\", "/")
    if not normalized.lower().endswith(".md"):
        return ""
    status, located = validator.locate(source)
    if not located:
        return ""
    path = Path(located)
    if status != "exact":
        root = Path(validator.corpus_root) if validator.corpus_root else None
        source_parts = normalized.split("/")
        if root is None or not root.is_dir():
            return ""
        relocated = None
        if root.name in source_parts:
            root_index = len(source_parts) - 1 - source_parts[::-1].index(root.name)
            candidate = root.joinpath(*source_parts[root_index + 1:]).resolve()
            if candidate.is_relative_to(root.resolve()) and candidate.is_file():
                relocated = candidate
        if relocated != path.resolve():
            name_key = lambda name: re.sub(r"\s+", "", name).casefold()
            matches = [
                candidate for candidate in root.rglob("*.md")
                if name_key(candidate.name) == name_key(path.name)
            ]
            if len(matches) != 1:
                return ""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return ""


def parse_source_tables(document: str) -> list[dict[str, Any]]:
    """提取原HTML表、表头、合并信息及原文偏移，保留文档和表内容的SHA256。"""
    tables = []
    document_hash = hashlib.sha256(document.encode("utf-8")).hexdigest()
    header = "\n".join(
        line for line in strip_generated_descriptions(document[:2000]).splitlines()
        if re.match(r"^\s*#.*(?:行业报告|周报|周度)", line)
    )
    cleaned = strip_generated_descriptions(document)
    for table_index, match in enumerate(re.finditer(
        r"<table\b[^>]*>.*?</table>", document, re.S | re.I,
    )):
        raw = match.group()
        if raw not in cleaned:
            continue
        grid = parse_html_table_grid(raw)
        if grid is None:
            continue
        preceding = strip_generated_descriptions(document[:match.start()]).splitlines()
        caption = next((line.strip() for line in reversed(preceding) if line.strip()), "")
        if not re.match(r"^[#*\s]*(?:图表|表)\s*\d+\s*[:：]", caption):
            caption = ""
        rows = [grid.headers] + grid.rows if grid.has_header else grid.rows
        markdown_rows = [
            "| " + " | ".join(cell.replace("|", "\\|").replace("\n", " ") for cell in row) + " |"
            for row in rows
        ]
        if markdown_rows:
            markdown_rows.insert(1, "| " + " | ".join("---" for _ in rows[0]) + " |")
        tables.append({
            "caption": caption, "header": header, "grid": grid,
            "legacy_rows": parse_html_table(raw), "markdown": "\n".join(markdown_rows),
            "raw_html": raw,
            "binding": {
                "source_text_sha256": document_hash, "table_index": table_index,
                "table_text_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                "source_char_start": match.start(), "source_char_end": match.end(),
                "merged_cells": list(grid.raw_spans),
            },
        })
    return tables


def recover_legacy_parent(
    payload: Mapping[str, Any], tables: Sequence[Mapping[str, Any]], max_chars: int = 25000,
) -> dict[str, Any] | None:
    """仅用唯一原表行精确匹配恢复旧索引父表；重复表、超长表均保持原候选。"""
    if (
        not payload.get("is_table_row")
        or not str(payload.get("parent_id") or "").endswith("_tables")
        or payload.get("table_id") or payload.get("revenue_growth_binding")
        or payload.get("source_table_binding")
    ):
        return None
    normalize = lambda text: re.sub(r"\s+", "", text)
    anchor = normalize(str(payload.get("content") or ""))
    if not anchor:
        return None
    matches = [
        table for table in tables
        if any(normalize(row) == anchor for row in table["legacy_rows"])
    ]
    if len(matches) != 1:
        return None
    table = matches[0]
    content = "\n".join(part for part in (
        str(payload.get("content") or ""), table["caption"], table["markdown"],
    ) if part)
    if len(content) > max_chars:
        return None
    return {
        "content": content,
        "binding": {**table["binding"], "method": "unique_original_table_row"},
    }


def _recover_ranked_weekly_parent(
    question: str, tables: Sequence[Mapping[str, Any]], max_chars: int,
    source_text: str = "",
) -> dict[str, Any] | None:
    """从涨幅/跌幅排行原表恢复题目点名主体的精确周值。"""
    body = compact_weekly_text(re.sub(r"《[^《》]*》", "", question))
    title_count = len(set(re.findall(r"《([^《》]+)》", question)))
    required_subject_count = 2 if (
        re.search(r"前者|后者", body)
        or (title_count == 1 and re.search(r"与|和|及", body))
    ) else 1
    facts: dict[str, list[dict[str, Any]]] = {}
    selected_tables: dict[int, dict[str, Any]] = {}
    period_labels = set()
    document_period = bind_weekly_period([{
        "text": source_text, "evidence_id": "E1",
    }]) if source_text else None
    if source_text and not document_period:
        return None

    for table_index, table in enumerate(tables):
        caption = compact_weekly_text(str(table.get("caption") or ""))
        if not re.search(r"涨幅|跌幅", caption):
            continue
        grid = table["grid"]
        subject_columns = [
            index for index, header in enumerate(grid.headers)
            if re.search(r"名称|公司|股票|证券|主体|标的", compact_weekly_text(header))
        ]
        value_columns = [
            index for index, header in enumerate(grid.headers)
            if re.search(r"本周表现|区间涨跌幅", compact_weekly_text(header))
        ]
        subject_columns = [
            index for index in subject_columns
            if not re.search(r"代码|编号|序号|排名|排序", compact_weekly_text(grid.headers[index]))
        ]
        if len(subject_columns) != 1 or len(value_columns) != 1:
            continue
        period = document_period or bind_weekly_period([{
            "text": str(table.get("header") or "") + "\n" + caption,
            "evidence_id": "E1",
        }])
        if not period:
            continue
        subject_column, value_column = subject_columns[0], value_columns[0]
        for row_index, row in enumerate(grid.rows):
            if max(subject_column, value_column) >= len(row):
                continue
            subject = compact_weekly_text(row[subject_column])
            raw_value = compact_weekly_text(row[value_column]).rstrip("%")
            if not subject or subject not in body or not re.fullmatch(
                r"[+-]?\d+(?:\.\d+)?", raw_value,
            ):
                continue
            numeric_value = Decimal(raw_value)
            if (
                ("跌幅" in caption and numeric_value >= 0)
                or ("涨幅" in caption and numeric_value < 0)
            ):
                continue
            fact = {
                "subject": subject,
                "value": str(numeric_value),
                "unit": "%",
                "period": period["display"],
                "source_row_index": row_index + grid.consumed_rows,
                "subject_col_index": subject_column,
                "value_col_index": value_column,
                "table_index": table_index,
            }
            facts.setdefault(subject, []).append(fact)
            period_labels.add(period["display"])
            selected_tables[table_index] = {
                **table["binding"],
                "method": "original_weekly_ranked_table",
                "caption": table.get("caption", ""),
                "selected_cells": [],
                "raw_html": table.get("raw_html", ""),
            }
            selected_tables[table_index]["selected_cells"].append(fact)

    if (
        len(facts) != required_subject_count
        or any(len(matches) != 1 for matches in facts.values())
        or len(period_labels) != 1
    ):
        return None
    ordered_facts = sorted(
        (matches[0] for matches in facts.values()),
        key=lambda fact: body.find(fact["subject"]),
    )
    content_parts = [
        f"原报告周度统计区间：{next(iter(period_labels))}",
        *[
            f"名称: {fact['subject']}; 本周表现: {fact['value']}%; "
            f"期间: 本周; 统计区间: {fact['period']}"
            for fact in ordered_facts
        ],
    ]
    content_parts.extend(
        f"{item['caption']}\n{item['raw_html']}"
        for item in selected_tables.values()
    )
    content = "\n".join(content_parts)
    if len(content) > max_chars:
        return None
    return {
        "content": content,
        "binding": {
            "method": "original_weekly_ranked_table_cells",
            "selected_tables": list(selected_tables.values()),
            "selected_cells": ordered_facts,
            "period": next(iter(period_labels)),
        },
    }


def recover_weekly_parent(
    question: str, tables: Sequence[Mapping[str, Any]], max_chars: int = 25000,
    source_text: str = "",
) -> dict[str, Any] | None:
    """恢复指定报告中并排排行表的周度事实；必须同时有明确指标、单位、区间及唯一原表。"""
    if not is_weekly_question(question):
        return None
    ranked = _recover_ranked_weekly_parent(
        question, tables, max_chars, source_text,
    )
    if ranked:
        return ranked
    body = compact_weekly_text(re.sub(r"《[^《》]*》", "", question))
    candidates = []
    for table in tables:
        caption = compact_weekly_text(str(table["caption"]))
        if not re.search(r"涨跌幅[（(]%[）)]", caption) or re.search(
            r"本月|上月|年初|全年|季度|上周|去年|预测", caption,
        ):
            continue
        period_text = str(table["caption"]) + "\n" + str(table["header"])
        period = bind_weekly_period([{"text": period_text, "evidence_id": "E1"}])
        if period is None or period["year"] is None:
            continue
        grid = table["grid"]
        facts = []
        for row_index, row in enumerate(grid.rows):
            cells = [compact_weekly_text(cell) for cell in row]
            while cells and not cells[-1]:
                cells.pop()
            if (
                len(cells) < 4 or (len(cells) - 2) % 2
                or not re.fullmatch(r"(?:涨|跌)幅(?:前|后)\d+", cells[0])
                or not re.fullmatch(r"\d{1,2}", cells[1])
            ):
                continue
            pairs = list(zip(cells[2::2], cells[3::2]))
            if not all(
                re.fullmatch(r"[*\u4e00-\u9fffA-Za-z-]{2,30}", subject)
                and re.fullmatch(r"[+-]?\d+(?:\.\d+)?%?", value)
                for subject, value in pairs
            ):
                continue
            for pair_index, (subject, value) in enumerate(pairs):
                if subject not in body or (
                    "跌幅" in cells[0] and not value.startswith("-")
                ) or ("涨幅" in cells[0] and value.startswith("-")):
                    continue
                facts.append({
                    "subject": subject, "value": value.rstrip("%"),
                    "source_row_index": row_index + grid.consumed_rows,
                    "subject_col_index": 2 + 2 * pair_index,
                    "value_col_index": 3 + 2 * pair_index,
                })
        if not facts:
            continue
        if any(
            len({fact["value"] for fact in facts if fact["subject"] == subject}) != 1
            for subject in {fact["subject"] for fact in facts}
        ):
            return None
        lines = [
            f"名称: {fact['subject']}; 本周表现: {fact['value']}%; 期间: 本周"
            for fact in facts
        ]
        content = "\n".join([
            "本周统计区间：" + period["display"], *lines,
            str(table["caption"]), "原表（保留合并单元格展开后的列位置）：", str(table["markdown"]),
        ])
        if len(content) <= max_chars:
            candidates.append({
                "content": content,
                "binding": {
                    **table["binding"], "method": "original_weekly_ranking_cells",
                    "selected_cells": facts,
                },
            })
    return candidates[0] if len(candidates) == 1 else None


def recover_period_parent(
    question: str, tables: Sequence[Mapping[str, Any]], max_chars: int = 25000,
    source_text: str = "",
) -> dict[str, Any] | None:
    """恢复期间型问题唯一的原始HTML表，保留列标题和目标行。"""
    body = re.sub(r"《[^《》]+》", "", question)
    compact_body = re.sub(r"\s+", "", body)

    def mentions_subject(grid: Any) -> bool:
        labels = [*grid.headers, *(cell for row in grid.rows for cell in row)]
        for raw_label in labels:
            label = re.sub(r"\s+", "", str(raw_label or ""))
            if (
                len(label) < 2
                or re.fullmatch(r"[\d.+%％()/\-]+", label)
                or re.search(
                    r"代码|编号|排名|排序|市值|涨跌|表现|本期|本年|本月|"
                    r"年初|统计|区间|收益|百分点|PE|PEG|EPS|名称|简称|项目",
                    label, re.I,
                )
                or re.fullmatch(r"20\d{2}(?:M\d+|Q[1-4])?", label, re.I)
            ):
                continue
            aliases = {label, label.replace("板块", ""), label.replace("II", "")}
            if any(alias and alias in compact_body for alias in aliases):
                return True
        return False

    candidates = []
    for table in tables:
        grid = table["grid"]
        headers = " ".join(str(header) for header in grid.headers)
        table_text = headers + " " + " ".join(
            " ".join(map(str, row)) for row in grid.rows
        )
        if not re.search(r"涨跌|表现|至今|M\d+", table_text):
            continue
        if not mentions_subject(grid):
            continue
        candidates.append(table)
    if len(candidates) != 1:
        return None
    table = candidates[0]
    source_period = bind_weekly_period([{
        "text": source_text, "evidence_id": "E1",
    }]) if source_text and re.search(
        r"20\d{2}[-/.年]\d{1,2}[-/.月]\d{1,2}", question,
    ) else None
    content = "\n".join(part for part in (
        (
            f"原报告周度统计区间：{source_period['display']}"
            if source_period else ""
        ),
        str(table.get("header") or ""),
        str(table.get("caption") or ""), str(table.get("raw_html") or ""),
    ) if part)
    if len(content) > max_chars:
        return None
    return {
        "content": content,
        "binding": {**table["binding"], "method": "original_period_table"},
    }
