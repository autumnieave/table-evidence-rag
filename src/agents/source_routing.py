"""从用户明确指定的来源和任务边界构造多 Agent 计划。"""

from __future__ import annotations

import re
from typing import Any, Sequence


_TITLE = re.compile(r"《[^《》]+》")
_LABEL = re.compile(r"(?:^|[；;。\n])\s*(财务数据库|研报检索)\s*[:：]")
_SAME_TABLE = re.compile(r"同一?张?表|这张表|该表|原表|上(?:一轮|次|面)的?表")
_OTHER_SOURCE = re.compile(
    r"数据库|财务库|查库|SQL|(?:再|另行?|同时|然后|并)查(?:询)?(?:其|该公司|[^，。；？]*\d{4}年)"
    r"|(?:查|查询|计算|核实)[^《》，；。？]+[，；。]\s*(?:并|再|请|同时)?(?:结合|从|参考|依据|根据)\s*《》",
    re.I,
)
_EXCLUDED_SOURCE = re.compile(
    r"(?:禁止|不能|不要|不得|不允许|请勿|无需|不)(?:再|另)?(?:使用|引用|查(?:询)?|用|从|访问|调用)?"
    r"(?:财务)?(?:数据库|财务库|查库|SQL)", re.I,
)


def _independent_queries(question: str) -> list[dict[str, str]]:
    """按来源标签切分明确独立的两项查询，保留各自内部标点和展示约束。"""
    # 标题可能包含看似标签的符号，等长遮盖以便按原文位置截取。
    labels = list(_LABEL.finditer(_TITLE.sub(lambda m: " " * len(m[0]), question)))
    if len(labels) != 2 or labels[0][1] == labels[1][1]:
        return []
    first, second = labels
    if not re.search(r"独立的?(?:查询|任务|问题)", question[:first.start()]):
        return []
    queries = {
        first[1]: question[first.end():second.start()].strip(),
        second[1]: question[second.end():].strip(),
    }
    if not all(queries.values()):
        return []
    return [
        {"agent": "financial", "query": queries["财务数据库"]},
        {"agent": "research", "query": queries["研报检索"]},
    ]


def _report_only(question: str) -> bool:
    """书名号内的标题仅作来源，不用其中的财务词、年份或动作判断任务。"""
    body = _TITLE.sub("《》", question)
    if _OTHER_SOURCE.search(_EXCLUDED_SOURCE.sub("", body)):
        return False
    if re.search(r"(?:仅|只|完全)(?:以|依据|根据|凭|用|使用|参考|从|查阅)\s*(?:《》|(?:该|这份|指定)?研报)", body):
        return True
    if "《》" not in body:
        return False
    # 单纯提到报告不足以排除财务任务，例如“结合《…》查收入并解释原因”。
    return bool(re.search(
        r"从\s*《》|《》\s*(?:一文)?(?:中|内)|《》[^，。；？]*表(?:格|中|内|的|[，。；？])"
        r"|原表|列名|20\d{2}\s*[AE](?![A-Za-z])|(?:对比|比较)《》[与和、]《》"
        r"|(?:不能|不得|禁止|不引入|不要)(?:使用|引用)?其他来源",
        body, re.I,
    ))


def explicit_source_tasks(
    question: str, history: Sequence[dict[str, Any]],
) -> list[dict[str, str]]:
    """根据本轮原问与此前的可见消息返回确定任务；来源不明确时返回空列表交给模型。"""
    independent = _independent_queries(question)
    if independent:
        return independent
    # 明确合并口径的单期查数保留股票代码、单位与排除条件，避免规划摘要丢失会计口径。
    if (not _TITLE.search(question) and re.search(r"合并(?:口径|报表|利润表)?的?(?:累计)?净利润(?!率)", question)
            and re.search(r"(?<!\d)\d{6}(?!\d)", question) and re.search(r"20\d{2}年", question)
            and not re.search(r"研报|原因|分析|结合|对比|比较|预测|不(?:查|要|用)合并|非合并", question)):
        return [{"agent": "financial", "query": question}]
    if _report_only(question):
        return [{"agent": "research", "query": question}]
    if _TITLE.search(question) or not _SAME_TABLE.search(question) or _OTHER_SOURCE.search(question):
        return []
    # 只沿用相邻用户问题明确指定的唯一来源，不从助手答案、工具输出或更早的话题猜测。
    previous = next((str(msg.get("content") or "") for msg in reversed(history) if msg.get("role") == "user"), "")
    if len(_TITLE.findall(previous)) != 1 or not _report_only(previous):
        return []
    return [{"agent": "research", "query": previous + "\n" + question}]
