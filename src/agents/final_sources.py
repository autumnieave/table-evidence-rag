"""单Agent终稿的来源保留与缺证据边界，不重跑检索或改写数值。"""

from copy import deepcopy
import json
import re
from typing import Any

from agents.tool_payload import model_tool_messages, parse_agent_result, restore_tool_artifacts
from prompts.agent import (
    AGENT_CITATION_SELECTION_PROMPT,
    AGENT_MISSING_REPORT_SOURCE,
    AGENT_PREDICTION_SOURCE_BOUNDARY,
    AGENT_UNBOUND_ANSWER_SOURCE,
)
from utils.observability import get_trace


def _record(status: str, attempts: int = 0) -> None:
    trace = get_trace()
    if trace is not None:
        trace.extra["single_agent_final_sources"] = {
            "status": status, "selection_attempts": attempts,
        }


def _title(path: str) -> str:
    filename = str(path).replace("\\", "/").rsplit("/", 1)[-1]
    return re.sub(r"\s+", "", re.sub(r"\.(?:md|pdf)$", "", filename, flags=re.IGNORECASE))


def _matches(selected: dict[str, Any], source: dict[str, Any]) -> bool:
    if selected.get("evidence_id"):
        return selected["evidence_id"] == source.get("evidence_id")
    return bool(
        selected.get("paper_path")
        and selected["paper_path"] == source.get("paper_path")
        and (
            selected.get("chunk_index") is None
            or selected["chunk_index"] == source.get("chunk_index")
        )
    )


def _resolve(selected: Any, sources: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    if not isinstance(selected, list) or not selected:
        return None
    resolved = []
    for item in selected:
        if not isinstance(item, dict):
            return None
        matches = {
            json.dumps(source, ensure_ascii=False, sort_keys=True): source
            for source in sources if _matches(item, source)
        }
        if len(matches) != 1:
            return None
        source = next(iter(matches.values()))
        if source not in resolved:
            resolved.append(source)
    return resolved


def _boundary(content: str, status: str, attempts: int = 0) -> dict[str, Any]:
    _record(status, attempts)
    return {"content": content, "image": [], "references": []}


def _certified_financial_answer(question: str, current: list[Any]) -> dict[str, Any] | None:
    """只复用本轮唯一财务工具已核验的单期结果；不采信模型草稿的金额或引用。"""
    from agents.source_routing import explicit_source_tasks

    if explicit_source_tasks(question, []) != [{"agent": "financial", "query": question}]:
        return None
    calls = [c for msg in current if isinstance(msg, dict) and msg.get("role") == "assistant"
             for c in msg.get("tool_calls") or []]
    tools = [msg for msg in current if isinstance(msg, dict) and msg.get("role") == "tool"]
    if len(calls) != 1 or len(tools) != 1 or not isinstance(calls[0], dict):
        return None
    call, tool = calls[0], tools[0]
    if (not call.get("id") or call["id"] != tool.get("tool_call_id")
            or (call.get("function") or {}).get("name") != "query_financial_and_visualize"):
        return None
    try:
        raw = json.loads(tool["content"])
        contract = raw["calculation_contract"]
        fact, = contract["facts"]
        proof = fact["source_verification"]
        body = raw["content"]
        if (contract["version"] != "money_facts_v1" or not isinstance(body, str)
                or raw.get("error_type") or raw.get("references") or raw.get("execution_error")
                or not contract["stock_code"] or contract["stock_code"] not in question
                or str(contract["year"]) not in question or fact["field"] != "net_profit"
                or not proof["source_file"] or proof["source_file"] not in body
                or not proof["physical_page_1based"] or f"第{proof['physical_page_1based']}页" not in body
                or fact["raw_value"] is None or str(fact["raw_value"]) not in body):
            return None
    except (KeyError, ValueError, TypeError, AttributeError):
        return None
    return {"content": body, "image": [], "references": [], "calculation_contract": contract}


def finalize_single_agent_result(
    content: str | None, messages: list[Any], client: Any, config: Any,
) -> dict[str, Any]:
    """按本轮实际入模来源收口答案；缺引用至多补一次选择，不修改草稿事实。

    Args:
        content: 本轮最终模型回复，可为正文或答案JSON。
        messages: 生成该回复时使用的原始历史，不含该最终回复。
        client: 原Agent客户端；仅缺引用时复用一次，不调用工具。
        config: 原配置，材料预算和模型参数继续受原约束。

    Returns:
        原答案及唯一绑定的实际来源，或明确的缺原文／绑定失败说明。
    """
    result = parse_agent_result(content)
    if not getattr(config, "AGENT_TOOL_PAYLOAD_COMPACT", False):
        return result
    projected = model_tool_messages(messages, config)
    start = next((
        index for index in range(len(messages) - 1, -1, -1)
        if isinstance(messages[index], dict) and messages[index].get("role") == "user"
    ), len(messages))
    question = str(messages[start].get("content") or "") if start < len(messages) else ""
    certified = _certified_financial_answer(question, messages[start + 1:])
    if certified is not None:
        _record("certified_financial_tool_result")
        return certified
    titles = {_title(value) for value in re.findall(r"《([^《》]+)》", question)}
    originals = []
    visible = []
    tools = []
    for original, outgoing in zip(messages[start + 1:], projected[start + 1:]):
        if not isinstance(original, dict) or original.get("role") != "tool":
            continue
        try:
            raw = json.loads(original.get("content") or "{}")
            material = json.loads(outgoing.get("content") or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(raw, dict) or not isinstance(material, dict):
            continue
        tools.append(original)
        originals.extend(source for source in raw.get("references") or [] if isinstance(source, dict))
        visible.extend(
            source for source in material.get("references") or []
            if isinstance(source, dict) and source.get("source_status") == "provided"
            and source.get("text")
        )
    sources = []
    provided = []
    for source in visible:
        if titles and _title(source.get("paper_path") or "") not in titles:
            continue
        resolved = _resolve([source], originals)
        if resolved is not None and resolved[0] not in sources:
            sources.append(resolved[0])
            provided.append(source)
    available_titles = {_title(source.get("paper_path") or "") for source in sources}
    if titles and not titles <= available_titles:
        boundary = AGENT_MISSING_REPORT_SOURCE
        if re.search(r"\d{4}\s*E(?![A-Za-z0-9_])", question, re.IGNORECASE) and any(
            word in question for word in ("实际", "审计")
        ):
            boundary += "\n\n" + AGENT_PREDICTION_SOURCE_BOUNDARY
        return _boundary(boundary, "requested_report_not_provided")
    known_ids = {source.get("evidence_id") for source in sources}
    if any(
        identifier not in known_ids
        for identifier in re.findall(r"\[(R[0-9a-f]+-E\d+)\]", result["content"])
    ):
        return _boundary(AGENT_UNBOUND_ANSWER_SOURCE, "unknown_evidence_marker")
    if not sources:
        if originals or result.get("references"):
            return _boundary(AGENT_UNBOUND_ANSWER_SOURCE, "report_material_not_provided")
        _record("no_report_sources_required")
        return restore_tool_artifacts(result, tools)
    selected = list(result.get("references") or [])
    for source in sources:
        identifier = source.get("evidence_id")
        if identifier and f"[{identifier}]" in result["content"]:
            selected.append({"evidence_id": identifier})
    resolved = _resolve(selected, sources)
    attempts = 0
    if resolved is None or titles and not titles <= {
        _title(source.get("paper_path") or "") for source in resolved
    }:
        payload = json.dumps({
            "question": question, "answer_draft": result["content"], "provided_sources": provided,
        }, ensure_ascii=False, separators=(",", ":"))
        if len(payload) > int(getattr(config, "AGENT_TOOL_CONTEXT_MAX_CHARS", 96000)):
            return _boundary(AGENT_UNBOUND_ANSWER_SOURCE, "selection_material_over_budget")
        attempts = 1
        response = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": AGENT_CITATION_SELECTION_PROMPT},
                {"role": "user", "content": payload},
            ],
            max_tokens=config.MAX_TOKENS,
            extra_body={"enable_thinking": config.AGENT_ENABLE_THINKING},
        )
        message = response.choices[0].message
        selection = parse_agent_result(message.content)
        resolved = _resolve(selection.get("references"), sources) if (
            selection.get("content") == "" and not getattr(message, "tool_calls", None)
        ) else None
    if resolved is None or titles and not titles <= {
        _title(source.get("paper_path") or "") for source in resolved
    }:
        return _boundary(AGENT_UNBOUND_ANSWER_SOURCE, "source_selection_failed", attempts)
    final = deepcopy(result)
    final["references"] = deepcopy(resolved)
    missing = [
        source["evidence_id"] for source in resolved
        if source.get("evidence_id") and f"[{source['evidence_id']}]" not in final["content"]
    ]
    if missing:
        final["content"] += "\n\n来源：" + " ".join(f"[{identifier}]" for identifier in missing)
    filtered_tools = []
    for tool in tools:
        raw = json.loads(tool["content"])
        original_references = raw.get("references") or []
        raw["references"] = [source for source in original_references if source in resolved]
        if original_references and not raw["references"]:
            continue
        filtered_tools.append({**tool, "content": json.dumps(raw, ensure_ascii=False)})
    _record("sources_bound", attempts)
    return restore_tool_artifacts(final, filtered_tools)
