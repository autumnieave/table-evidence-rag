"""原始HTML表中的双期间百分数比较；不读取生成描述，不推断未知分母。"""

from __future__ import annotations

from decimal import Decimal
from datetime import date
import re
from typing import Any, Mapping, Sequence

from core.evidence_context import strip_generated_descriptions
from core.retrievers import explicit_report_indices
from core.source_tables import parse_source_tables
from core.weekly_evidence import weekly_periods


def is_period_question(question: str) -> bool:
    """识别包含月度、年初至今或明确跨期间涨跌幅的查询。"""
    body = re.sub(r"《[^《》]+》", "", question)
    return bool(
        "涨跌幅" in body
        and re.search(
            r"月涨跌|本月|月至|月度|年初至|年初以来|年度|"
            r"20\d{2}M\d+|20\d{2}年(?:初|\d{1,2}月)",
            body,
        )
    )


def _compact_period_text(text: str) -> str:
    """压缩期间表文本，保留百分号和列标题。"""
    return re.sub(r"\s+", "", str(text or "")).replace("％", "%")


def _expanded_headers(
    headers: Sequence[str], merged_spans: Sequence[Mapping[str, Any]] = (),
) -> list[tuple[str, str]]:
    """按合并跨度恢复压在单元格中的月份表头并补齐省略年份。"""
    result: list[tuple[str, str]] = []
    current_year = ""
    spans = {
        int(span["col"]): int(span["colspan"])
        for span in merged_spans
        if span.get("row") == 0 and int(span.get("colspan", 1)) > 1
    }
    index = 0
    while index < len(headers):
        raw = str(headers[index])
        value = _compact_period_text(raw)
        span = spans.get(index, 1)
        if span > 1:
            result.append((value, raw))
            index += span
            continue
        periods = re.findall(r"20\d{2}M\d+|M\d+(?:至今)?", value, re.I)
        labels = periods if len(periods) > 1 else [value]
        for label in labels:
            year_match = re.match(r"^(20\d{2})(M\d+)", label, re.I)
            if year_match:
                current_year = year_match.group(1)
            if re.fullmatch(r"M\d+(?:至今)?", label, re.I) and current_year:
                label = current_year + label
            result.append((label, raw))
        index += 1
    return result


def _requested_columns(
    question: str, headers: Sequence[str],
    merged_spans: Sequence[Mapping[str, Any]] = (),
) -> list[tuple[int, str]]:
    """按问题中的期间顺序绑定表列，不按列位置猜测。"""
    expanded = _expanded_headers(headers, merged_spans)
    compact_question = _compact_period_text(question)
    requested: list[tuple[int, str]] = []

    def add(index: int, label: str) -> None:
        if index and all(existing[0] != index for existing in requested):
            requested.append((index, label))

    if "本期涨跌幅" in compact_question:
        for index, (key, raw) in enumerate(expanded):
            if "本期涨跌" in key:
                add(index, raw)
                break
    if "月涨跌幅" in compact_question:
        for index, (key, raw) in enumerate(expanded):
            if "月涨跌" in key:
                add(index, raw)
                break
    if re.search(r"20\d{2}年\d{1,2}月至报告统计日", compact_question):
        for index, (key, _) in enumerate(expanded):
            if "本月至今表现" in key:
                add(index, "月至报告统计日")
                break
    if re.search(r"20\d{2}年初至报告统计日", compact_question):
        for index, (key, _) in enumerate(expanded):
            if "年初至今表现" in key:
                add(index, "年初至报告统计日")
                break

    explicit_months = re.findall(
        r"20\d{2}M\d+(?:至(?:报告统计日|今))?", compact_question, re.I,
    )
    for token in explicit_months:
        normalized = token.replace("报告统计日", "今")
        stem = re.sub(r"至今$", "", normalized)
        matches = []
        for index, (key, _) in enumerate(expanded):
            if key.casefold() in {normalized.casefold(), stem.casefold()}:
                matches.append(index)
        if len(matches) == 1:
            add(matches[0], token)

    chinese_months = re.findall(
        r"20\d{2}年(?:\d{1,2}月|初)(?:至报告统计日|至今)?",
        compact_question,
    )
    for token in chinese_months:
        if "初" in token:
            aliases = ("年初至今", "年初涨跌", "年涨跌")
        else:
            match = re.match(r"(20\d{2})年(\d{1,2})月", token)
            if not match:
                continue
            suffix = "至今" if "至" in token else ""
            aliases = (f"{match.group(1)}M{int(match.group(2))}{suffix}",)
        for index, (key, _) in enumerate(expanded):
            if key in aliases or any(alias in key for alias in aliases):
                add(index, token)
                break

    if "年初至报告统计日" in compact_question or "年初至今" in compact_question:
        for index, (key, _) in enumerate(expanded):
            if "年初至今" in key or "年涨跌" in key:
                add(index, "年初至报告统计日")
                break

    date_range = re.search(
        r"20\d{2}[-/.年]\d{1,2}[-/.月]\d{1,2}(?:日)?"
        r"(?:至|-)"
        r"(?:20\d{2}[-/.年])?\d{1,2}[-/.月]\d{1,2}(?:日)?",
        compact_question,
    )
    if date_range or "当周" in compact_question or "本周" in compact_question:
        for index, (key, _) in enumerate(expanded):
            if "本周表现" in key or "本期涨跌" in key:
                add(index, date_range.group() if date_range else "本周")
                break

    if "月至报告统计日" in compact_question or "本月至今" in compact_question:
        for index, (key, _) in enumerate(expanded):
            if "本月至今表现" in key or key.endswith("至今"):
                add(index, "月至报告统计日")
                break
    return requested


def _matching_row_subject(
    row: Sequence[str], question: str, headers: Sequence[str] = (),
) -> str | None:
    """按原表实体列绑定目标行主体，避免误用排行序号或日期。"""
    body = _compact_period_text(re.sub(r"《[^《》]+》", "", question))
    entity_columns = [
        index for index, header in enumerate(headers)
        if (
            re.search(r"名称|公司|股票简称|证券简称|行业|板块|主体|标的|指数名称", _compact_period_text(header))
            and not re.search(r"代码|编号|序号|排名|排序", _compact_period_text(header))
        )
    ]
    if entity_columns:
        labels = [
            _compact_period_text(row[index])
            for index in entity_columns if index < len(row)
        ]
    else:
        labels = [_compact_period_text(row[0])] if row else []
    for label in labels:
        if (
            not label
            or re.fullmatch(r"[+-]?\d+(?:\.\d+)?%?", label)
            or re.fullmatch(r"20\d{2}(?:年|M\d+|Q[1-4])?", label, re.I)
        ):
            continue
        aliases = {label, label.replace("板块", ""), label.replace("II", "")}
        if any(alias and alias in body for alias in aliases):
            return label
    return None


def _requested_week_range(question: str) -> tuple[date, date] | None:
    """解析题目明确指定的周区间，拒绝无法识别的日历日期。"""
    body = _compact_period_text(re.sub(r"《[^《》]+》", "", question))
    match = re.search(
        r"(?P<start_year>20\d{2})[-/.年](?P<start_month>\d{1,2})[-/.月]"
        r"(?P<start_day>\d{1,2})日?(?:至|-)"
        r"(?:(?P<end_year>20\d{2})[-/.年])?"
        r"(?P<end_month>\d{1,2})[-/.月](?P<end_day>\d{1,2})日?",
        body,
    )
    if not match:
        return None
    values = match.groupdict()
    end_year = int(values["end_year"] or values["start_year"])
    try:
        start = date(
            int(values["start_year"]), int(values["start_month"]),
            int(values["start_day"]),
        )
        end = date(end_year, int(values["end_month"]), int(values["end_day"]))
    except ValueError:
        return None
    return (start, end) if start <= end else None


def _source_week_range(document: str) -> tuple[date, date] | None:
    """从同一原报告提取唯一、带年份的周区间。"""
    ranges = set()
    for period in weekly_periods(document):
        if period.get("year") is None or period.get("end_year") is None:
            continue
        try:
            ranges.add((
                date(period["year"], period["month"], period["day"]),
                date(period["end_year"], period["end_month"], period["end_day"]),
            ))
        except (TypeError, ValueError):
            continue
    return next(iter(ranges)) if len(ranges) == 1 else None


def _transposed_period_values(
    question: str, grid: Any,
) -> tuple[str, list[str], list[str]] | None:
    """从期间行、主体列的矩阵中提取两个被明确要求的值。"""
    compact_question = _compact_period_text(question)
    if not ("本期涨跌幅" in compact_question and "月涨跌幅" in compact_question):
        return None
    body = _compact_period_text(re.sub(r"《[^《》]+》", "", question))
    subject_columns = [
        index for index, header in enumerate(grid.headers)
        if index and _compact_period_text(header).replace("II", "") in body
    ]
    if len(subject_columns) != 1:
        return None
    subject_column = subject_columns[0]
    values_by_period: dict[str, list[str]] = {"本期": [], "月度": []}
    for row in grid.rows:
        if not row:
            continue
        label = _compact_period_text(row[0])
        if "本期涨跌" in label:
            key = "本期"
        elif "月涨跌" in label:
            key = "月度"
        else:
            continue
        if subject_column >= len(row):
            return None
        value = row[subject_column].strip().rstrip("%")
        if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value):
            return None
        values_by_period[key].append(value)
    if any(len(values_by_period[key]) != 1 for key in ("本期", "月度")):
        return None
    values = [values_by_period["月度"][0], values_by_period["本期"][0]]
    return grid.headers[subject_column], ["月度", "本期"], values


def build_period_result(
    question: str, references: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """从原始HTML表绑定月度/年初/周度列并计算前项减后项。"""
    if not is_period_question(question):
        return None
    references = list(references)
    indices = explicit_report_indices(question, [
        {"payload": {"source": ref.get("paper_path", "")}} for ref in references
    ]) or []
    scoped = [references[index] for index in indices]
    if not scoped or len({str(ref.get("paper_path") or "") for ref in scoped}) != 1:
        return None
    requested_week = _requested_week_range(question)
    candidates: dict[tuple[str, tuple[int, ...], tuple[str, ...]], dict[str, Any]] = {}
    for reference in scoped:
        identifier = reference.get("evidence_id", "")
        if not isinstance(identifier, str) or not re.fullmatch(
            r"(?:R[0-9a-f]{12}-)?E\d+", identifier,
        ):
            continue
        original = str(
            reference.get("_full_text")
            or reference.get("full_text")
            or reference.get("text")
            or ""
        )
        if requested_week and _source_week_range(original) != requested_week:
            continue
        for table in parse_source_tables(original):
            columns = _requested_columns(
                question, table["grid"].headers, table["grid"].raw_spans,
            )
            transposed = _transposed_period_values(question, table["grid"])
            if transposed is not None:
                subject, labels, values = transposed
                difference = format(Decimal(values[0]) - Decimal(values[1]), "f")
                raw_table = original[
                    table["binding"]["source_char_start"]:table["binding"]["source_char_end"]
                ]
                proof = {
                    "version": "original_period_percentage_v2",
                    "subject": subject,
                    "periods": labels,
                    "values": values,
                    "result": difference,
                    "unit": "个百分点",
                    "scope_label": table["caption"],
                    "evidence_id": identifier,
                    "source_id": reference.get("paper_path"),
                    "binding": table["binding"],
                    "operands": [
                        {
                            "evidence_id": identifier, "period": label, "value": value,
                            "unit": "%", "text": raw_table,
                        }
                        for label, value in zip(labels, values)
                    ],
                    "formula": (
                        f"复算：{values[0]}% [{identifier}] - "
                        f"({values[1]}%) [{identifier}] = {difference}个百分点"
                    ),
                }
                key = (
                    table["binding"]["table_text_sha256"],
                    tuple(range(len(labels))),
                    tuple(values),
                )
                candidates[key] = proof
                continue
            if len(columns) < 2:
                continue
            matching_rows = [
                (row, subject)
                for row in table["grid"].rows
                if row and (subject := _matching_row_subject(
                    row, question, table["grid"].headers,
                ))
            ]
            if len(matching_rows) != 1:
                continue
            row, subject = matching_rows[0]
            if any(
                index >= len(row)
                or not re.fullmatch(r"[+-]?\d+(?:\.\d+)?%", row[index].strip())
                for index, _ in columns
            ):
                continue
            values = [row[index].strip().rstrip("%") for index, _ in columns]
            labels = [label for _, label in columns]
            difference = format(Decimal(values[0]) - Decimal(values[1]), "f")
            raw_table = original[
                table["binding"]["source_char_start"]:table["binding"]["source_char_end"]
            ]
            proof = {
                "version": "original_period_percentage_v2",
                "subject": subject,
                "periods": labels,
                "values": values,
                "result": difference,
                "unit": "个百分点",
                "scope_label": table["caption"],
                "evidence_id": identifier,
                "source_id": reference.get("paper_path"),
                "binding": table["binding"],
                "operands": [
                    {
                        "evidence_id": identifier,
                        "period": label,
                        "value": value,
                        "unit": "%",
                        "text": raw_table,
                    }
                    for label, value in zip(labels, values)
                ],
                "formula": (
                    f"复算：{values[0]}% [{identifier}] - "
                    f"({values[1]}%) [{identifier}] = {difference}个百分点"
                ),
            }
            key = (
                table["binding"]["table_text_sha256"],
                tuple(index for index, _ in columns),
                tuple(values),
            )
            candidates[key] = proof
    if len(candidates) != 1:
        return None
    proof = next(iter(candidates.values()))
    return {
        "content": (
            f"按原表“{proof['scope_label']}”列示。\n\n"
            f"{proof['subject']}：{proof['periods'][0]}为{proof['values'][0]}%，"
            f"{proof['periods'][1]}为{proof['values'][1]}%。\n\n"
            f"{proof['formula']}。"
        ),
        "image": [],
        "references": scoped,
        "calculation_contract": proof,
    }


def period_percentage_proof(
    question: str, references: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """只接受显式“从A到B”的同列双时点百分点差；表、行、列都必须唯一。"""
    body = re.sub(r"《[^《》]+》", "", question)
    relation = re.search(r"从\s*(20\d{2}Q[1-4])\s*到\s*(20\d{2}Q[1-4])", body, re.I)
    titles = re.findall(r"《([^《》]+)》", question)
    if not relation or len(titles) != 1 or "百分点" not in body or not re.search(r"占比|比重|比例", body):
        return None
    periods = [period.upper() for period in relation.groups()]
    if periods[0] == periods[1]:
        return None
    indices = explicit_report_indices(question, [
        {"payload": {"source": ref.get("paper_path", "")}} for ref in references
    ]) or []
    scoped = [references[index] for index in indices]
    if len({ref.get("paper_path") for ref in scoped}) != 1:
        return None
    candidates = {}
    for ref in scoped:
        identifier = ref.get("evidence_id", "")
        if not re.fullmatch(r"(?:R[0-9a-f]{12}-)?E\d+", identifier):
            continue
        original = str(ref.get("_full_text") or ref.get("full_text") or ref.get("text") or "")
        text = original
        for table in parse_source_tables(text):
            grid = table["grid"]
            if not grid.has_header:
                continue
            columns = [index for index, column in enumerate(grid.headers) if index and column and column in body]
            if len(columns) != 1:
                continue
            column = columns[0]
            rows = [[(index, row) for index, row in enumerate(grid.rows) if row[0].upper() == period] for period in periods]
            if any(len(matches) != 1 for matches in rows):
                continue
            values = [matches[0][1][column] for matches in rows]
            if not all(re.fullmatch(r"[+-]?\d+(?:\.\d+)?[%％]", value.strip()) for value in values):
                continue
            before = strip_generated_descriptions(text[:table["binding"]["source_char_start"]])
            heading = next((line.strip() for line in reversed(before.splitlines()) if line.strip()), "")
            if not re.search(r"(?:表|图表)\s*\d+.*(?:占比|比重|比例|轮动|配置)", heading):
                continue
            numbers = [value.strip().replace("％", "%")[:-1] for value in values]
            raw_table = text[table["binding"]["source_char_start"]:table["binding"]["source_char_end"]]
            if original.count(raw_table) != 1:
                continue
            start = original.index(raw_table)
            difference = format(Decimal(numbers[1]) - Decimal(numbers[0]), "f")
            formula = f"复算：{numbers[1]}% - ({numbers[0]}%) = {difference}个百分点 [{identifier}]"
            proof = {
                "version": "original_period_percentage_v1", "subject": grid.headers[column],
                "periods": periods, "values": numbers, "result": difference,
                "unit": "个百分点", "formula": formula, "scope_label": heading,
                "evidence_id": identifier, "source_id": ref.get("paper_path"),
                "binding": table["binding"], "column_index": column,
                "row_indices": [matches[0][0] for matches in rows],
                "operands": [{
                    "evidence_id": identifier, "value": number, "period": period,
                    "start": start, "end": start + len(raw_table), "text": raw_table,
                } for number, period in zip(numbers, periods)],
                "business_success": None,
            }
            candidates[(table["binding"]["table_text_sha256"], column, tuple(numbers), heading)] = proof
    return next(iter(candidates.values())) if len(candidates) == 1 else None


def period_percentage_result(
    question: str, references: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """输出原表限定范围、两个原值及明确方向的差，保留原引用供独立复算。"""
    proof = period_percentage_proof(question, references)
    if not proof:
        return None
    return {
        "content": (
            f"按原表“{proof['scope_label']}”的口径列示，不与其他分母的占比混用。\n\n"
            f"{proof['subject']}：{proof['periods'][0]} 为 {proof['values'][0]}%，"
            f"{proof['periods'][1]} 为 {proof['values'][1]}% [{proof['evidence_id']}]。\n\n"
            f"{proof['formula']}。"
        ),
        "image": [], "references": references, "calculation_contract": proof,
    }
