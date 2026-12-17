"""为指定报告周度查数保留主体、区间和发布日期，不从其他事件推测年份。"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from typing import Any, Mapping, Sequence

from core.evidence_context import strip_generated_descriptions
from pipelines.citation_validator import CitationValidator


def compact_weekly_text(text: str) -> str:
    """清除抽取产生的空白及数学定界符，保留数值符号与指标名。"""
    return re.sub(r"\s+", "", CitationValidator().normalize_for_match(text)).replace(
        "\\", "",
    ).replace("$", "").replace("％", "%")


def is_weekly_question(question: str) -> bool:
    """仅识别一份指定报告的周度涨跌幅点查或明确的前后项差值。"""
    body = re.sub(r"《[^《》]*》", "", question)
    if re.search(
        r"月涨跌|本月|月至|月度|年初至|年初以来|年度|"
        r"20\d{2}M\d+|20\d{2}年(?:初|\d{1,2}月)",
        body,
    ):
        return False
    return (
        len(set(re.findall(r"《([^《》]+)》", question))) == 1
        and "涨跌幅" in body
        and not re.search(
            r"原因|为什么|影响|相关|预测|年初至今|全年|本月|上月|上周|去年|排名|最高|最低|所有|全部|多少家",
            body,
        )
    )


def weekly_values(question: str, text: str, shared_week: bool = False) -> list[dict[str, Any]]:
    """提取用户点名主体的周度原值与行偏移；歧义字段、无符号跌幅不作猜测。"""
    body = compact_weekly_text(re.sub(r"《[^《》]*》", "", question))
    full = strip_generated_descriptions(text)
    facts, offset = [], 0
    for line in full.splitlines(keepends=True):
        compact = compact_weekly_text(line)
        pairs = re.findall(r"(?:^|[;；])([^:：;；]+)[:：]([^;；]+)", compact)
        cells = dict(pairs)
        matches = []
        subject = next((cells[key] for key in (
            "指数名称", "股票名称", "证券简称", "股票简称", "公司名称", "名称",
        ) if key in cells), "")
        value = cells.get("本周表现", cells.get("区间涨跌幅", ""))
        period = next((cells[key] for key in ("期间", "统计区间", "日期") if key in cells), "")
        compatible_period = not period or period in {"本周", "当周"}
        if (
            subject and len(pairs) == len(cells) and compatible_period
            and ("本周表现" in cells or shared_week or "本周" in compact)
            and re.fullmatch(r"[+-]?\d+(?:\.\d+)?%?", value)
        ):
            matches.append((subject, value.rstrip("%")))
        if "本周" in compact:
            for match in re.finditer(
                r"([\u4e00-\u9fffA-Za-z*]{2,30})[（(]+([+-]?\d+(?:\.\d+)?)%[）)]+", compact,
            ):
                subject = re.sub(r"^.*(?:居前为|个股为|包括|分别为)", "", match[1])
                governing = re.split(r"[。；;]", compact[:match.start()])[-1] + match[1]
                if not re.search(r"涨幅|跌幅|涨跌幅|上涨|下跌", governing):
                    continue
                if re.search(
                    r"毛利率|净利率|股权|持股|营收|收入|净利润|本月|全年|年初至今|预测|上周|上一周|去年|上年",
                    governing,
                ):
                    continue
                directions = re.findall(r"涨幅|跌幅|上涨|下跌", governing)
                if directions and directions[-1] in {"跌幅", "下跌"} and Decimal(match[2]) > 0:
                    continue
                matches.append((subject, match[2]))
        for subject, value in matches:
            if subject in body:
                facts.append({
                    "subject": subject, "metric": "涨跌幅", "period": "本周",
                    "value": str(Decimal(value)), "unit": "%",
                    "start": offset, "end": offset + len(line), "text": line,
                })
        offset += len(line)
    return facts


_INTERVAL = re.compile(
    r"(?<!\d)(?:(?P<year>20\d{2}|\d{2})[/年.-])?"
    r"(?P<month>\d{1,2})[月./-](?P<day>\d{1,2})日?"
    r"[-至—–~～]+"
    r"(?:(?P<end_year>20\d{2}|\d{2})[/年.-])?"
    r"(?P<end_month>\d{1,2})[月./-](?P<end_day>\d{1,2})日?"
)


def weekly_periods(text: str) -> list[dict[str, Any]]:
    """提取紧随本周或周报的日历区间，拒绝普通正文事件日期。"""
    periods = []
    for line in strip_generated_descriptions(text).splitlines():
        compact = compact_weekly_text(line)
        compact = re.sub(
            r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)", r"\1/\2/\3", compact,
        )
        for match in _INTERVAL.finditer(compact):
            prefix = compact[max(0, match.start() - 70):match.start()]
            report_heading = bool(re.fullmatch(r"#+[^。；]*行业报告[（(]?", prefix))
            weekly_caption = bool(re.fullmatch(r"(?:图表|表)\d+[:：]", prefix)) and bool(
                re.search(r"涨跌幅[（(]%[）)]", compact[match.end():]),
            )
            if not re.search(r"本周|当周|周报|周度", prefix) and not report_heading and not weekly_caption:
                continue
            values = match.groupdict()
            year = int(values["year"]) if values["year"] else None
            end_year = int(values["end_year"]) if values["end_year"] else year
            year = year + 2000 if year is not None and year < 100 else year
            end_year = end_year + 2000 if end_year is not None and end_year < 100 else end_year
            month, day = int(values["month"]), int(values["day"])
            end_month, end_day = int(values["end_month"]), int(values["end_day"])
            if year and not values["end_year"] and (end_month, end_day) < (month, day):
                end_year = year + 1
            try:
                start = date(year or 2000, month, day)
                end = date(end_year or (2001 if (end_month, end_day) < (month, day) else 2000), end_month, end_day)
            except ValueError:
                continue
            if not 0 <= (end - start).days <= 14:
                continue
            periods.append({
                "year": year, "end_year": end_year, "month": month, "day": day,
                "end_month": end_month, "end_day": end_day, "text": line,
            })
    return periods


def publication_dates(text: str) -> list[date]:
    """仅接受显式发布日期标记或报告头部独立日期，不使用事件叙述中的年份。"""
    cleaned = strip_generated_descriptions(text)
    header = bool(re.search(r"周报|行业.{0,8}(?:报告|研究)|证券研究报告", cleaned[:500]))
    found = []
    for line in cleaned.splitlines():
        compact = compact_weekly_text(line).lstrip("#")
        match = re.fullmatch(
            r"(?P<label>hyzqdatemark|发布日期[:：]?|报告日期[:：]?)?"
            r"(?P<year>20\d{2})年(?P<month>\d{1,2})月(?P<day>\d{1,2})日", compact,
        )
        if match and (match["label"] or header):
            try:
                found.append(date(int(match["year"]), int(match["month"]), int(match["day"])))
            except ValueError:
                continue
    return found


def bind_weekly_period(references: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """绑定同来源区间；缺年时仅用唯一可信发布日期及不超过21天的距离补年。"""
    periods, published = [], {}
    for reference in references:
        text = str(reference.get("full_text") or reference.get("_full_text") or reference.get("text") or "")
        for period in weekly_periods(text):
            periods.append({**period, "evidence_id": reference["evidence_id"]})
        for stamp in publication_dates(text):
            published.setdefault(stamp, reference["evidence_id"])
    keys = {(item["month"], item["day"], item["end_month"], item["end_day"]) for item in periods}
    if len(keys) != 1:
        return None
    explicit = {(item["year"], item["end_year"]) for item in periods if item["year"]}
    if len(explicit) > 1:
        return None
    period = dict(next((item for item in periods if item["year"]), periods[0]))
    ids = [period["evidence_id"]]
    if not explicit and len(published) == 1:
        stamp = next(iter(published))
        candidates = []
        for end_year in (stamp.year - 1, stamp.year):
            try:
                end = date(end_year, period["end_month"], period["end_day"])
                start_year = end_year - int((period["month"], period["day"]) > (period["end_month"], period["end_day"]))
                start = date(start_year, period["month"], period["day"])
                if 0 <= (stamp - end).days <= 21 and 0 <= (end - start).days <= 14:
                    candidates.append((start_year, end_year))
            except ValueError:
                continue
        if len(candidates) == 1:
            period["year"], period["end_year"] = candidates[0]
            ids.append(published[stamp])
    period["evidence_ids"] = list(dict.fromkeys(ids))
    start_prefix = f"{period['year']}年" if period["year"] else ""
    end_prefix = f"{period['end_year']}年" if period["end_year"] else ""
    period["display"] = (
        f"{start_prefix}{period['month']}月{period['day']}日"
        f"至{end_prefix}{period['end_month']}月{period['end_day']}日"
    )
    return period


def weekly_anchor_indices(
    question: str, documents: Sequence[Mapping[str, Any]], allowed: Sequence[int],
) -> list[int]:
    """在既有指定来源内优先保留两主体原值及区间、发布年锚点；不增加总预算。"""
    if not is_weekly_question(question):
        return []
    facts, periods, published = {}, [], []
    texts = {
        index: str((documents[index].get("payload") or {}).get("content") or "") for index in allowed
    }
    shared_week = any("本周" in compact_weekly_text(text) for text in texts.values())
    for index, text in texts.items():
        for fact in weekly_values(question, text, shared_week):
            subject = fact["subject"]
            if subject not in facts or len(text) < len(texts[facts[subject]]):
                facts[subject] = index
        if weekly_periods(text):
            periods.append(index)
        if publication_dates(text):
            published.append(index)
    body = compact_weekly_text(re.sub(r"《[^《》]*》", "", question))
    selected = [facts[name] for name in sorted(facts, key=body.index)[:2]]
    for candidates in (periods, published):
        if candidates and not any(index in selected for index in candidates):
            selected.append(min(candidates, key=lambda index: len(texts[index])))
    return list(dict.fromkeys(selected))
