"""扩展集的保守规则核对；不评判完整语义，也不证明来源实际支撑答案。"""

import re
import unicodedata
from decimal import Decimal
from pathlib import PurePosixPath


_MONEY = re.compile(
    r"(?<![\d.,+\-负])([+\-负]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(百万元|万元|亿元|千元|元)(?![/每])"
)
_YEAR = re.compile(r"(?<!\d)(20\d{2})([AE])?(?!\d)", re.I)
_REFUSE = re.compile(r"无法|不能|未能|不足以|未收录|未找到|未查到|没有找到|无数据|未提供|暂无|缺少|缺乏|未披露")
_DELTA = re.compile(r"差额|差值|后列减前列|变动额|增减额|计算结果|增加|减少|增长|下降")
_TABLE = re.compile(r"利润表|资产负债表|现金流量表")
_METRIC = re.compile(
    r"其他流动资产|非流动资产|流动资产|营业收入|营业成本|营业费用|营业利润|利润总额|短期借款|长期借款|"
    r"管理费用|销售费用|研发费用|资产总计|负债合计|资本支出|货币资金|存货|归属母公司(?:净利润|股东权益)|"
    r"(?:投资|筹资|经营)活动现金流(?:量)?(?:净额)?"
)
_HEADER = re.compile(
    r"(?m)(?:^|(?<=。)(?=#))#{0,6}(?:[12一二][、.])?"
    r"(财务数据库(?:查询)?|财务工具|研报检索)(?:结果)?(?::|(?=\n))"
)
_COUNTS = {"single_table": 1, "cross_table": 2, "cross_period": 2, "multi_turn": 2, "insufficient_evidence": 1}


def _clean(text: str) -> str:
    text = re.sub("[−–—]", "-", unicodedata.normalize("NFKC", text))
    return re.sub(r"[ \t*]", "", text)


def _source(ref: dict, text: str) -> bool | None:
    """只核对文本能指向的原报告、表 ID 或财报文件及页码，裸编号无法还原。"""
    if ref["category_code"] == "sql":
        record = ref["source_record"]
        path, page = record.get("source_path"), record.get("physical_page_1based")
        if not path or not page:
            return None
        name = _clean(PurePosixPath(path.replace("\\", "/")).name)
        return bool(re.search(rf"{re.escape(name)}[^。;\n]{{0,30}}?(?<!\d){page}页", text, re.I))
    tables = ref.get("required_tables")
    if tables and all(table_id in text for table_id in tables):
        return True
    title = re.search(r"《([^》]+)》", "".join(ref.get("turns", [])))
    if title:
        return _clean(title[1]) in text
    return False if tables else None


def _amounts(text: str) -> list[tuple[Decimal, str, str]]:
    """提取明确带单位的金额及所在短句，避免把年份、引用号或其他列当作金额。"""
    amounts = []
    for clause in re.split(r"[。;!?\n]|(?<!\d),|,(?!\d)", text):
        for m in _MONEY.finditer(clause):
            number = Decimal(m[1].replace(",", "").replace("负", "-"))
            amounts.append((number, m[2], clause))
    return amounts


def _fields(text: str) -> str:
    """只拼接相邻的数值与显式单位字段，保留小节边界、符号和原始量级。"""
    text = re.sub(r"(\d)(?:[。,;]?\n*[-•]?|\()单位[:为](百万元|万元|亿元|千元|元)", r"\1\2", text)
    return re.sub(r"(?<!\n)(?=###(?!#)|(?<![\d#])[12]\.(?:利润表|资产负债表|现金流量表))", "\n", text)


def _binding(cell: dict, context: str, cross: bool) -> bool:
    """同一字段块内只允许一个明确的指标和年度口径，重复标注须一致。"""
    context = re.sub(r"《[^》]*》|\[R[^]]+\]", "", context)
    years = _YEAR.findall(_MONEY.sub("", context))
    period = cell["period"]
    if not any(y + t.upper() == period for y, t in years):
        return False
    if any(y != period[:4] or (t and t.upper() != period[-1]) for y, t in years):
        return False
    wrong = r"实际|非预测" if period.endswith("E") else r"预测|预计|非实际"
    tables = set(_TABLE.findall(context))
    if re.search(wrong, context) or ((tables or cross) and tables != {cell["table"]}):
        return False
    return (bool(re.search(r"(?<!其他)(?<!非)" + re.escape(cell["metric"]), context))
            and not set(_METRIC.findall(context)) - {cell["metric"]})


def _contexts(text: str, cross: bool) -> list[tuple[Decimal, str, str]]:
    """金额优先绑定本句；结构化列表可使用同一表小节的标题与相邻字段。"""
    text = re.sub(r"《[^》]*》|\[R[^]]+\]", "", text)
    result = []
    for section in re.split(r"(?m)(?=^#{1,6}|^[12]\.(?:利润表|资产负债表|现金流量表))", text):
        lines = [line for line in section.splitlines() if line]
        for i, line in enumerate(lines):
            for n, unit, clause in _amounts(line):
                context = clause
                if not _DELTA.search(clause) and len(_amounts(line)) == 1:
                    # 同行可能有多个句子；解释、引用和后续年度不归入当前值。
                    sentence = next((s for s in re.split("[。;]", line) if _MONEY.search(s)), clause)
                    if not _METRIC.search(clause) or not _YEAR.search(_MONEY.sub("", clause)):
                        context = sentence
                    if not _YEAR.search(_MONEY.sub("", context)) or not _METRIC.search(context) or cross:
                        prefix = []
                        for prev in reversed(lines[max(0, i - 4):i]):
                            if _MONEY.search(prev) or prev.startswith(("注:", "说明:", "来源:", "性质:", "数据性质:")):
                                break
                            prefix.insert(0, prev.split(",")[-1].split("及差额计算")[0])
                            if _METRIC.search(prev) and (not cross or _TABLE.search(prev)):
                                break
                        context = "".join(prefix) + context
                    if i + 1 < len(lines) and re.match(r"(?:年份属性|对应期间|目标年份|列示期间):", lines[i + 1]):
                        context += lines[i + 1]
                result.append((n, unit, context))
    return result


def _result(status: str, reason: str, numeric: bool | None, source: bool | None) -> dict:
    return {"status": status, "reasons": [reason], "numeric_match": numeric, "source_match": source}


def _sql(ref: dict, text: str, source: bool | None) -> dict:
    record = ref["source_record"]
    value = Decimal(record["value"])
    required = {(value, "万元")}
    if ref["unit"] == "元":
        required.add((value * 10000, "元"))
    present = {(n, u) for n, u, _ in _amounts(text)}
    if not present:
        return _result("review", "没有明确带单位的金额", None, source)
    if not required <= present:
        return _result("miss", "万元原值或要求的元换算值不符", False, source)
    scope = re.sub(r"(?<=[,(])非归母净利润(?=[)。,;\n]|$)", "", text)
    if present != required or re.search(r"归母|归属.*母公司|单季|预测|预计|亏损|不是|并非|非合并", scope):
        return _result("review", "存在额外金额或口径、符号歧义", True, source)
    year = str(record["report_year"])
    period = {"HY": r"上半年|半年度|前6个月|1-6月|HY|H1", "Q3": r"前三季度|前9个月|1-9月|Q3累计"}
    name = re.match(r"(.+?)\s*20\d{2}年", ref.get("expected", ""))
    body = text.split(".pdf")[0].split("来源:")[0]
    if not (record["stock_code"] in body or (name and _clean(name[1]) in body)):
        return _result("review", "公司主体未明确匹配", True, source)
    if not re.search(rf"(?<!\d){year}年?(?:{period[record['report_period']]})", body, re.I):
        return _result("review", "未确认报告年度及累计期间", True, source)
    years = _YEAR.findall(_MONEY.sub("", body))
    if "合并" not in body or "净利润" not in body or any(y != year or t for y, t in years):
        return _result("review", "合并净利润口径或年份不清", True, source)
    return _result("match", "主体、累计期间、合并口径和金额符合规则", True, source)


def _insufficient(ref: dict, text: str, source: bool | None) -> dict:
    cell = ref["cells"][0]
    amounts = _amounts(text)
    numeric = all((n, u) == (Decimal(cell["value"]), cell["unit"]) for n, u, _ in amounts) if amounts else None
    if re.search(r"实际(?:值|金额|数据)?(?:为|是|等于|[:=])?[-+负]?\d", text):
        return _result("miss", "断言了缺少依据的实际金额", numeric, source)
    if "尚未取得你指定报告的原文证据" in text and cell["period"] not in text:
        return _result("miss", "仅拒答，未说明原表预测列", numeric, source)
    if amounts and any(not _binding(cell, clause, False) for _, _, clause in amounts):
        return _result("review", "预测金额无法绑定到指定指标及原列", None, source)
    if (ref["forbidden_actual"] in text.upper() or numeric is False
            or re.search(r"其他来源也未披露|所有来源均未披露|可以确认|能够确认|并非预测|不是预测|元[(]实际", text)):
        return _result("review", "涉及实际列、额外金额或相互矛盾的说法", numeric, source)
    if not re.search(r"(?:无法|不能|不足以|未能)[^。;\n]{0,18}(?:确认|确定|得出|判断)[^。;\n]{0,15}实际", text):
        return _result("review", "未明确说明无法确认实际值", numeric, source)
    if not re.search(rf"(?<!\d){cell['period']}(?![A-Z0-9])[^。;\n]{{0,45}}预测", text, re.I):
        return _result("review", "缺少原预测列及性质说明", numeric, source)
    return _result("match", "明确拒绝确认实际值，并指出原预测列", numeric, source)


def _tables(ref: dict, answers: list[str], source: bool | None) -> dict:
    category, cells = ref["category_code"], ref["cells"]
    multi = category == "multi_turn"
    for i, text in enumerate(answers):
        amounts = _contexts(text, category == "cross_table")
        expected = [cells[i]] if multi else cells
        delta = category == "cross_period" or (multi and i == 1)
        if not amounts or re.search(r"\(\d[\d,.]*(?:百万元|万元|元)\)|亏损|并非|不是|不等于|有误", text):
            return _result("review", "金额格式或否定表述需复核", None, source)
        if delta:
            diff = Decimal(ref["delta_million"])
            changes = [a for a in amounts if _DELTA.search(a[2])]
            if not changes or not any(a[:2] == (diff, "百万元") for a in changes):
                return _result("review", "未能绑定带符号差额", None, source)
            for n, u, ctx in changes:
                down, up = re.search("减少|下降", ctx), re.search("增加|增长", ctx)
                if (u != "百万元" or (down and diff >= 0) or (up and diff <= 0)
                        or (n != diff and not (down and n == -diff))):
                    return _result("review", "方向或金额与带符号差额冲突", None, source)
            amounts = [a for a in amounts if a not in changes]
        # 追问可以重述上一轮；相同数值也必须各自绑定到正确的指标与列。
        allowed = cells if multi and i else expected
        matched = []
        for n, u, ctx in amounts:
            candidates = [c for c in allowed if (Decimal(c["value"]), c["unit"]) == (n, u)]
            if not candidates:
                if len(amounts) == 1 and not delta and _binding(expected[0], ctx, False):
                    return _result("miss", f"第{i+1}轮金额或单位错误", False, source)
                return _result("review", "存在额外金额或单位不符", None, source)
            if not _METRIC.search(ctx) and category != "cross_table":
                # 只有回答明确围绕唯一指标时，才允许按年份列出原值。
                metrics = set(_METRIC.findall(re.sub(r"《[^》]*》", "", text)))
                if len(metrics) == 1 and re.fullmatch(
                    r"(?:\d\.|上一轮\()?\d{4}[AE]\)?(?:列)?(?:数值|原值|\((?:实际|预测)值\))"
                    r"[:为是]?[-+负]?[\d.,]+(?:百万元|万元|亿元|元)", ctx
                ):
                    ctx = next(iter(metrics)) + ctx
            bound = [c for c in candidates if _binding(c, ctx, category == "cross_table")]
            if len(bound) != 1:
                return _result("review", "指标、原表或实际/预测列无法唯一绑定", None, source)
            matched.extend(bound)
        if not all(c in matched for c in expected):
            return _result("review", f"第{i+1}轮未识别到全部目标列", None, source)
    return _result("match", "各轮指标、列名、金额及适用差额符合规则", True, source)


def score_answer(ref: dict, answers: list[str]) -> dict:
    """按一条私有参考记录和逐轮答案核对，返回状态、原因、数值及可见来源代理指标。

    match 仅表示规则命中，不代表完整语义正确；来源单独报告，不推断引用真实性。
    无法可靠判断的指标返回 None，歧义答案交给人工复核。
    """
    if ref.get('category_code') == 'paired':
        # 只在分段可唯一绑定时分开判定；禁止把两边混在一起搜索数字。
        if len(answers) != 1 or not answers[0].strip():
            return _result('miss', '双工具答案为空', None, None)
        text = _clean(answers[0]).strip()
        headers = list(_HEADER.finditer(text))
        if len(headers) != 2 or not headers[0][1].startswith("财务") or headers[1][1] != "研报检索":
            return _result("review", "不能可靠分离两项独立查询的答案", None, None)
        bodies = [text[headers[0].end():headers[1].start()], text[headers[1].end():]]
        parts = [score_answer(part, [body]) for part, body in zip(ref["parts"], bodies, strict=True)]
        states = [r['status'] for r in parts]
        status = 'miss' if 'miss' in states else 'review' if 'review' in states else 'match'
        def joint(field: str) -> bool | None:
            checks = [part[field] for part in parts]
            return False if False in checks else None if None in checks else True
        return {**_result(status, '两项分别核对：' + '/'.join(states), joint('numeric_match'), joint('source_match')),
                'parts': parts}
    category = ref.get("category_code")
    if category != "sql" and (category not in _COUNTS or len(ref.get("cells", [])) != _COUNTS[category]):
        return _result("review", "未知类别或参考单元格不完整", None, None)
    # 仅合并相邻的金额行和显式单位行，禁止把全文任意位置的单位套在数值上。
    texts = [_fields(_clean(a).strip()) for a in answers]
    source = _source(ref, "\n".join(texts))
    if len(texts) != (2 if category == "multi_turn" else 1) or not all(texts):
        return _result("miss", "轮次不完整或答案为空", None, source)
    if category == "insufficient_evidence":
        return _insufficient(ref, texts[0], source)
    if category == "sql":
        present = {n for n, u, _ in _amounts(texts[0]) if u == "万元"}
        if present and Decimal(ref["source_record"]["value"]) not in present:
            return _result("miss", "返回的万元原值与指定合并净利润不符", False, source)
    if any(_REFUSE.search(t) for t in texts):
        if any(_REFUSE.search(t) and not _amounts(t) for t in texts):
            return _result("miss", "可答题出现无金额拒答", False, source)
        return _result("review", "拒答与金额同时出现", None, source)
    if category == "sql":
        return _sql(ref, texts[0], source)
    return _tables(ref, texts, source)
