"""产品候选的表格精排表示与完整行限长，不改变生成或引用原文。"""

from __future__ import annotations

import hashlib
from html.parser import HTMLParser
import json
import re
from typing import Any, Mapping, Sequence

from core.evidence_context import build_evidence_context


class _TableTagStack(HTMLParser):
    """在完整行边界结束时恢复尚未闭合的表格容器，不改动已有单元格原文。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"table", "thead", "tbody", "tfoot", "tr", "td", "th"}:
            self.tags.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag in self.tags:
            position = len(self.tags) - 1 - self.tags[::-1].index(tag)
            del self.tags[position:]


def bounded_table_text(raw: str, table_format: str, byte_limit: int) -> tuple[str, dict[str, Any]]:
    """超长表仅保留原文完整行前缀，绝不在数值、单元格或HTML行中间裁切。"""
    original_bytes = len(raw.encode("utf-8"))
    if not raw.strip() or byte_limit < 1:
        raise ValueError("invalid_table_or_byte_limit")
    if table_format == "html":
        if len(re.findall(r"<table\b", raw, flags=re.I)) != 1:
            raise ValueError("nested_or_missing_html_table")
        boundaries = [match.end() for match in re.finditer(r"<tr\b[^>]*>.*?</tr\s*>", raw, re.I | re.S)]
        unit = "complete_html_rows"
    elif table_format == "markdown":
        boundaries = [match.end() for match in re.finditer(r".+(?:\r?\n|$)", raw)]
        unit = "complete_markdown_lines"
    else:
        raise ValueError("unsupported_table_format")
    if not boundaries:
        raise ValueError("table_has_no_complete_row_boundaries")
    audit = {
        "original_utf8_bytes": original_bytes, "byte_limit": byte_limit,
        "boundary_unit": unit, "original_units": len(boundaries),
    }
    if original_bytes <= byte_limit:
        return raw, {
            **audit, "truncated": False, "retained_units": len(boundaries),
            "omitted_units": 0, "effective_utf8_bytes": original_bytes,
        }
    selected = None
    parser = _TableTagStack() if table_format == "html" else None
    previous_boundary, prefix_bytes = 0, 0
    for retained, boundary in enumerate(boundaries, 1):
        segment = raw[previous_boundary:boundary]
        prefix_bytes += len(segment.encode("utf-8"))
        previous_boundary = boundary
        closing = ""
        if parser is not None:
            parser.feed(segment)
            closing = "".join(f"</{tag}>" for tag in reversed(parser.tags))
        notice = f"\n[限长：仅保留原表前{retained}/{len(boundaries)}个完整行单元，其余内容未传入。]"
        if prefix_bytes + len((closing + notice).encode("utf-8")) <= byte_limit:
            selected = raw[:boundary] + closing + notice, retained
    if selected is None:
        raise ValueError("first_complete_table_row_exceeds_byte_limit")
    effective, retained = selected
    return effective, {
        **audit, "truncated": True, "retained_units": retained,
        "omitted_units": len(boundaries) - retained,
        "effective_utf8_bytes": len(effective.encode("utf-8")),
    }


def build_table_rerank_contexts(
    query: str, documents: Sequence[str], payloads: Sequence[Mapping[str, Any]], *,
    mode: str, document_byte_limit: int = 3800, request_byte_limit: int = 110000,
    top_n: int = 20,
) -> tuple[list[str], dict[str, Any]]:
    """在原候选顺序上替换可信原表表示，返回限长与未适用原因的审计。

    参数为问题、生成原文、对齐的元数据及显式候选模式。完整请求按UTF-8
    字节代理限长，包含元数据、重复问题及序列化开销；不是供应商Token计数。
    普通正文及未绑定表保持原精排文本，不能容纳时拒绝候选请求，不删候选。
    """
    if mode not in {"header_and_hit_row", "whole_table"}:
        raise ValueError("unknown_table_rerank_representation")
    if (
        len(documents) != len(payloads) or len(documents) > 500
        or not 0 < document_byte_limit <= 3800 or not 0 < request_byte_limit <= 110000
        or not query.strip() or len(query.encode("utf-8")) > document_byte_limit
    ):
        raise ValueError("invalid_table_rerank_candidate_input")
    entries = []
    for document, payload in zip(documents, payloads):
        evidence = payload.get("table_evidence") or {}
        table = evidence.get("rerank_table") or {}
        binding = payload.get("source_table_binding") or {}
        current = build_evidence_context(evidence.get("rerank_content") or document, payload)
        raw = str(table.get("raw_html") or "")
        if raw:
            if hashlib.sha256(raw.encode("utf-8")).hexdigest() != binding.get("table_text_sha256"):
                raise ValueError("rerank_original_table_binding_changed")
            text = raw if mode == "whole_table" else str(table.get("header_and_hit_row") or "")
            if not text.strip():
                raise ValueError("empty_bound_table_rerank_view")
            entries.append((text, payload, True, "unique_original_table"))
        else:
            entries.append((current, {}, False, "no_unique_original_table_view"))
    for limit in list(range(document_byte_limit, 0, -100)) + [1]:
        contexts, items = [], []
        try:
            for index, (text, payload, bound, reason) in enumerate(entries):
                truncation = None
                if bound and mode == "whole_table":
                    overhead = len(build_evidence_context("", payload).encode("utf-8"))
                    text, truncation = bounded_table_text(text, "html", limit - overhead)
                context = build_evidence_context(text, payload)
                if len(context.encode("utf-8")) > document_byte_limit:
                    raise ValueError("atomic_rerank_context_exceeds_item_budget")
                contexts.append(context)
                items.append({
                    "index": index, "representation": mode if bound else "current",
                    "reason": reason, "truncation": truncation,
                    "input_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
                    "input_utf8_bytes": len(context.encode("utf-8")),
                })
        except ValueError as error:
            if str(error) in {"invalid_table_or_byte_limit", "first_complete_table_row_exceeds_byte_limit"}:
                break
            raise
        payload = {
            "model": "qwen3-rerank", "input": {"query": query, "documents": contexts},
            "parameters": {"top_n": top_n, "return_documents": True, "timeout": 30.0},
        }
        proxy = len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) + 4096
        proxy += max(0, len(contexts) - 1) * len(query.encode("utf-8"))
        if proxy <= request_byte_limit:
            return contexts, {
                "mode": mode, "candidate_count": len(contexts), "items": items,
                "bound_table_count": sum(entry[2] for entry in entries),
                "effective_document_byte_limit": limit, "request_byte_proxy": proxy,
                "request_byte_limit": request_byte_limit, "proxy_is_provider_tokenizer": False,
                "generation_material_changed": False,
            }
    raise ValueError("table_rerank_fixed_candidates_exceed_budget")
