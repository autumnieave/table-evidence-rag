"""表结构检索的离线预检适配，不接入产品默认链路。"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import re
from typing import Any, Callable, Sequence

from core.interfaces import IRetriever
from core.retrievers import BM25Retriever
from core.source_tables import parse_source_tables, recover_period_parent, recover_weekly_parent
from core.period_percentage import is_period_question
from core.weekly_evidence import is_weekly_question
from data.splitter import parse_html_table, parse_markdown_table, split_documents
from data.table_struct import scan_tables


def text_sha256(text: str) -> str:
    """返回文本的UTF-8摘要。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def report_title_key(title: str) -> str:
    """规范报告名的空白、扩展名和冒号，不删除年份或副标题。"""
    return re.sub(r"\s+", "", re.sub(r"\.(?:md|pdf)$", "", title.strip(), flags=re.IGNORECASE)).replace("：", ":").casefold()


def question_body(question: str) -> str:
    """报告名仅用于来源约束，词面相关性使用剩余的原问内容。"""
    return re.sub(r"《[^《》]+》", " ", question).strip()


class ReportScopeResolver:
    """从共同完整语料生成精确名及唯一主标题别名，不接受题目或金标建表。"""

    def __init__(self, sources: Sequence[dict[str, Any]]) -> None:
        self.exact: dict[str, set[str]] = defaultdict(set)
        self.aliases: dict[str, set[str]] = defaultdict(set)
        for source in sources:
            identifier = source["document_id"]
            title = report_title_key(source["title"])
            self.exact[title].add(identifier)
            main, separator, _ = title.partition(":")
            if separator and main:
                self.aliases[main].add(identifier)

    def resolve(self, question: str) -> dict[str, Any]:
        """精确匹配优先；任一标题缺失或有歧义时拒绝放宽到其他来源。"""
        titles = list(dict.fromkeys(re.findall(r"《([^《》]+)》", question)))
        resolutions, documents = [], set()
        for title in titles:
            key = report_title_key(title)
            exact = self.exact.get(key, set())
            alias = self.aliases.get(key, set())
            matches = exact or alias
            method = "exact" if exact else "unique_main_title_alias"
            status = "resolved" if len(matches) == 1 else "ambiguous" if matches else "not_found"
            resolutions.append({
                "requested_title": title, "status": status,
                "method": method if status == "resolved" else None,
                "document_ids": sorted(matches),
            })
            documents.update(matches)
        complete = all(item["status"] == "resolved" for item in resolutions)
        return {
            "explicit": bool(titles), "complete": complete,
            "document_ids": sorted(documents) if complete else [],
            "resolutions": resolutions,
        }


def build_probe_records(
    sources: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """仅从公共语料构造旧行块和表级记录，不接收题目或评分参考。"""
    flat_records, table_records = [], []
    for source in sources:
        content, path = source["content"], source["source"]
        row_tables: dict[str, list[str]] = defaultdict(list)
        _, tables = scan_tables(content, source_file=path, title=source["title"])
        offsets: dict[str, int] = {}
        for table in tables:
            start = content.find(table.raw, offsets.get(table.raw, 0))
            if start < 0:
                raise ValueError("table_not_bound_to_original_source")
            end = start + len(table.raw)
            offsets[table.raw] = end
            identifier = f"{source['document_id']}:table:{start}"
            preceding = content[:start].splitlines()
            caption = next((line.strip() for line in reversed(preceding) if line.strip()), "")
            if not re.match(r"^[#*\s]*(?:图表|表|图)\s*\d+", caption):
                caption = ""
            body = table.to_text()
            prefix = "\n".join(part for part in (source["title"], caption) if part)
            payload = {
                "document_id": source["document_id"], "source": path, "title": source["title"],
                "content": prefix + "\n" + body,
                "table_id": identifier, "chunk_type": "table",
                "headers": table.headers, "rows": table.rows,
                "has_header": table.has_header, "is_key_value": table.is_key_value,
                "section_rows": table.section_rows, "sub_header_rows": table.sub_header_rows,
                "merged_cells": table.merged_cells,
                "source_text_sha256": text_sha256(content),
                "table_text_sha256": text_sha256(table.raw),
                "source_char_start": start, "source_char_end": end,
                "caption": prefix,
            }
            table_records.append({"id": identifier, "payload": payload})
            legacy_rows = (
                parse_html_table(table.raw) if table.table_format == "html"
                else parse_markdown_table(table.raw.splitlines())
            )
            for row in legacy_rows:
                row_tables[re.sub(r"\s+", "", row)].append(identifier)
        chunks = split_documents([{
            "content": content,
            "metadata": {"filename": path, "source": path, "title": source["title"]},
        }], table_mode="legacy", chunk_size=1024, chunk_overlap=100, min_chars=200)
        for index, chunk in enumerate(chunks):
            payload = {
                **chunk["metadata"], "content": chunk["content"],
                "document_id": source["document_id"], "source": path,
                "source_text_sha256": text_sha256(content),
            }
            if payload.get("is_table_row"):
                matches = set(row_tables.get(re.sub(r"\s+", "", chunk["content"]), []))
                if len(matches) == 1:
                    payload["bound_table_id"] = next(iter(matches))
            flat_records.append({"id": f"{source['document_id']}:chunk:{index}", "payload": payload})
    return flat_records, table_records


class ScopedLexicalRetriever(IRetriever):
    """复用现有BM25，并且只使用问题中显式的报告名进行来源约束。"""

    def __init__(
        self, records: list[dict[str, Any]], sources: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        self.index = BM25Retriever(records)
        if sources is None:
            catalog = {}
            for record in records:
                payload = record["payload"]
                catalog[payload["document_id"]] = {
                    "document_id": payload["document_id"],
                    "title": payload.get("title") or payload["source"].replace("\\", "/").rsplit("/", 1)[-1],
                }
            sources = list(catalog.values())
        self.scope = ReportScopeResolver(sources)

    def retrieve(
        self, query: str, query_filter: Any = None, top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """返回合法来源内的词面候选；不支持的过滤器显式拒绝。"""
        if query_filter is not None:
            raise ValueError("offline_probe_accepts_only_explicit_report_scope")
        limit = 50 if top_k is None else top_k
        if limit < 1:
            raise ValueError("positive_top_k_required")
        scope = self.scope.resolve(query)
        identifiers = set(scope["document_ids"])
        indices = [
            index for index, record in enumerate(self.index.docs)
            if record["payload"]["document_id"] in identifiers
        ] if scope["explicit"] else None
        return self.index.retrieve(question_body(query), top_k=limit, candidate_indices=indices)


def fuse_rankings(
    rankings: Sequence[Sequence[dict[str, Any]]], limit: int = 50,
) -> list[dict[str, Any]]:
    """对同预算各路候选按既有RRF公式去重，不直接比较异构BM25分值。"""
    merged: dict[str, dict[str, Any]] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            identifier = str(item["id"])
            entry = merged.setdefault(identifier, {**item, "score": 0.0})
            entry["score"] += 1.0 / (60 + rank)
    return sorted(merged.values(), key=lambda item: (-item["score"], str(item["id"])))[:limit]


def lexical_subqueries(question: str) -> list[str]:
    """仅按原问的标点和点名报告拆分，最多三条；不是模型拆解RQ。"""
    titles = re.findall(r"《([^《》]+)》", question)
    body = re.sub(r"《[^《》]+》", "", question)
    queries = [question]
    if len(titles) > 1:
        queries.extend(f"《{title}》 {body}" for title in titles[:2])
    else:
        prefix = f"《{titles[0]}》 " if titles else ""
        queries.extend(prefix + part.strip() for part in re.split(r"[，,；;？?。]", body) if part.strip())
    return list(dict.fromkeys(queries))[:3]


def project_table(payload: dict[str, Any], question: str, max_rows: int = 8) -> dict[str, Any]:
    """为各组共同选择相关原表行，保留表头、行号和分节，不补造单元格。"""
    if max_rows < 1:
        raise ValueError("positive_projection_rows_required")
    query = re.sub(r"《[^《》]+》", "", question)
    tokens = set(BM25Retriever.tokenize(query))
    rows = payload["rows"]
    scored = [
        (len(tokens.intersection(BM25Retriever.tokenize(" ".join(row)))), index)
        for index, row in enumerate(rows)
    ]
    selected = sorted(index for score, index in sorted(scored, reverse=True)[:max_rows] if score > 0)
    if not selected:
        selected = list(range(min(max_rows, len(rows))))
    sections = payload["section_rows"] + payload["sub_header_rows"]
    required = set(selected)
    for index in selected:
        before = [section for section in sections if section <= index]
        if before:
            required.add(max(before))
    selected = sorted(required)
    def render_row(cells: Sequence[str]) -> str:
        return "| " + " | ".join(
            cell.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")
            for cell in cells
        ) + " |"

    lines = [payload["caption"]]
    if payload["has_header"]:
        lines.append(render_row(payload["headers"]))
        lines.append("| " + " | ".join("---" for _ in payload["headers"]) + " |")
    lines.extend(render_row(rows[index]) for index in selected)
    return {
        **payload, "content": "\n".join(lines), "selected_row_indices": selected,
        "projection_shared_by_all_groups": True, "whole_table_returned": len(selected) == len(rows),
        "table_bindings": [payload["table_text_sha256"]],
    }


def shared_evidence(
    question: str, candidates: Sequence[dict[str, Any]],
    sources: Sequence[dict[str, Any]], tables: Sequence[dict[str, Any]],
    byte_budget: int = 6000, max_items: int = 10,
    token_counter: Callable[[str], int] | None = None, token_budget: int = 6000,
    scope_aware_quota: bool = False,
) -> dict[str, Any]:
    """共同选证据；可选为唯一指定报告保留检索顺序并放开配额，仍约束总预算。"""
    if byte_budget < 1 or max_items < 1 or token_budget < 1:
        raise ValueError("positive_evidence_budget_required")
    source_map = {source["document_id"]: source for source in sources}
    scope = ReportScopeResolver(sources).resolve(question)
    allowed = set(scope["document_ids"]) if scope["explicit"] else None
    single_source_scope = (
        scope_aware_quota and scope["explicit"]
        and scope["complete"] and len(scope["document_ids"]) == 1
    )
    source_quota = max_items if single_source_scope else 2
    table_map = {table["id"]: table["payload"] for table in tables}
    restored, attempted, consumed_sources = {}, set(), 0
    for candidate in candidates[:20]:
        payload = candidate["payload"]
        identifier = payload["document_id"]
        if identifier in attempted or allowed is None or identifier not in allowed:
            continue
        attempted.add(identifier)
        source = source_map[identifier]
        if consumed_sources + len(source["content"]) > 100000:
            break
        consumed_sources += len(source["content"])
        parsed = parse_source_tables(source["content"])
        result = None
        if is_weekly_question(question):
            result = recover_weekly_parent(question, parsed, source_text=source["content"])
        elif is_period_question(question):
            result = recover_period_parent(question, parsed, source_text=source["content"])
        if result:
            binding = result["binding"]
            selected = binding.get("selected_tables", [binding])
            restored[identifier] = {
                **payload, "content": result["content"],
                "table_bindings": [
                    item["table_text_sha256"] for item in selected if "table_text_sha256" in item
                ],
                "shared_original_recovery": binding["method"],
            }
    prepared, seen, skipped = [], set(), []
    for rank, candidate in enumerate(candidates, 1):
        payload = dict(candidate["payload"])
        identifier = payload["document_id"]
        if allowed is not None and identifier not in allowed:
            skipped.append({"candidate_id": candidate["id"], "reason": "outside_resolved_report_scope"})
            continue
        table_id = payload.get("table_id") or payload.get("bound_table_id")
        if identifier in restored:
            payload = restored[identifier]
        elif table_id in table_map:
            payload = project_table(table_map[table_id], question)
        content = payload["content"]
        identity = (identifier, text_sha256(content))
        if identity in seen:
            continue
        seen.add(identity)
        prepared.append({
            "id": candidate["id"], "payload": payload, "retrieval_rank": rank,
            "retrieval_score": candidate.get("rerank_score", candidate.get("score")),
        })
    reranked = BM25Retriever(prepared).retrieve(question_body(question), top_k=len(prepared))
    scores = {item["id"]: item["score"] for item in reranked}
    if not single_source_scope:
        prepared.sort(key=lambda item: (-scores.get(item["id"], 0.0), item["retrieval_rank"]))
    items, used = [], 0
    per_source: dict[str, int] = defaultdict(int)
    for candidate in prepared:
        payload = candidate["payload"]
        identifier, content = payload["document_id"], payload["content"]
        if per_source[identifier] >= source_quota:
            skipped.append({"candidate_id": candidate["id"], "reason": "source_quota_after_relevance_selection"})
            continue
        size = len(content.encode("utf-8"))
        context = render_evidence_context([*items, {"candidate_id": candidate["id"], "payload": payload}])
        token_exceeded = token_counter is not None and token_counter(context) > token_budget
        if token_exceeded or (token_counter is None and used + size > byte_budget):
            skipped.append({"candidate_id": candidate["id"], "bytes": size, "reason": "whole_item_exceeds_remaining_budget"})
            continue
        items.append({
            "candidate_id": candidate["id"], "payload": payload,
            "retrieval_rank": candidate["retrieval_rank"],
            "selection_score": (
                candidate["retrieval_score"] if single_source_scope
                else scores.get(candidate["id"], 0.0)
            ),
        })
        used += size
        per_source[identifier] += 1
        if len(items) == max_items:
            break
    result = {
        "items": items, "utf8_bytes_upper_bound": used, "byte_budget": byte_budget,
        "token_count": None, "skipped": skipped,
        "counter": "UTF-8字节上界，不是实际cl100k计数；无词表下载",
        "source_chars_read_for_shared_recovery": min(consumed_sources, 100000),
        "report_scope": scope,
        "selection_policy": (
            "retrieval_order_then_scope_aware_quota" if single_source_scope
            else "question_body_bm25_then_source_quota"
        ),
        "source_quota": source_quota,
    }
    if token_counter is not None:
        context = render_evidence_context(items)
        result.update({
            "context": context, "token_count": token_counter(context), "token_budget": token_budget,
            "byte_budget": None, "counter": "injected_counter_including_source_labels_and_separators",
        })
    return result


def render_evidence_context(items: Sequence[dict[str, Any]]) -> str:
    """统一证据序列化，Token预算包含来源标签、证据ID和分隔符。"""
    return "\n\n".join(
        f"[{item['candidate_id']}] 来源：{item['payload']['document_id']} "
        f"{item['payload'].get('title', '')}\n{item['payload']['content']}"
        for item in items
    )
