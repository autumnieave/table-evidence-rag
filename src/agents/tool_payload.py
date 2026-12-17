"""模型侧工具材料投影；原始工具结果继续用于展示、图表和审计。"""

from copy import deepcopy
import json
import re
from typing import Any

from prompts.agent import COMPACT_TOOL_PAYLOAD_INSTRUCTION


PAYLOAD_VERSION = "agent_tool_payload_v1"


def parse_agent_result(content: str | None) -> dict[str, Any]:
    """解析完整答案对象及其外层JSON代码块，非答案或损坏文本保持原样。"""
    original = content or ""
    candidate = original.strip()
    fenced = re.fullmatch(
        r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```",
        candidate, flags=re.DOTALL | re.IGNORECASE,
    )
    if fenced is not None:
        candidate = fenced.group(1)
    try:
        parsed = json.loads(candidate)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("content"), str):
        return parsed
    return {"content": original, "image": [], "references": []}


def _decode(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            return parsed
    return {"content": str(raw or "")}


def _serialize(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _blocked(reason: str) -> dict[str, Any]:
    return {
        "content": "工具材料超出本次输入预算，未提供业务事实；请补查或明确说明材料不足。",
        "image": [], "references": [],
        "_model_tool_payload": {"version": PAYLOAD_VERSION, "status": reason},
    }


def project_tool_result(raw: Any, config: Any) -> dict[str, Any]:
    """保留完整业务字段与单份原文表达，整块控制字符数，不切断数字、JSON或表格。

    Args:
        raw: 原始工具字典或JSON字符串。
        config: 含单结果字符预算的配置；此函数不检查候选开关。

    Returns:
        独立的模型材料字典，超限及原文缺失均显式标记。
    """
    limit = int(getattr(config, "AGENT_TOOL_PAYLOAD_MAX_CHARS", 48000))
    if limit < 1024:
        raise ValueError("tool_payload_budget_too_small")
    original = _decode(raw)
    payload = deepcopy({
        key: value for key, value in original.items()
        if key not in {"references", "image", "chart_json", "_model_tool_payload"}
    })
    payload.setdefault("content", "")
    payload["image"] = []
    payload["references"] = []
    payload["_model_tool_payload"] = {
        "version": PAYLOAD_VERSION, "status": "partial_source_material",
        "display_artifacts": "server_side", "budget_chars": limit,
    }
    blocks = []
    for reference in original.get("references") or []:
        if not isinstance(reference, dict):
            continue
        projected = deepcopy({
            key: reference[key] for key in (
                "evidence_id", "paper_path", "chunk_index", "chunk_total", "chunk_type",
                "source_table_binding",
            ) if key in reference
        })
        field = "markdown" if reference.get("markdown") else "text"
        if reference.get("parent_markdown") and (
            field == "text" and reference.get("chunk_type") == "table"
            or reference.get("markdown_truncated")
        ):
            field = "parent_markdown"
        text = reference.get(field) or ""
        projected["source_field"] = field
        projected["source_status"] = "withheld_budget" if text else "not_provided"
        projected["source_is_excerpt"] = bool(
            reference.get("text_truncated") if field == "text"
            else reference.get("markdown_truncated") if field == "markdown" else False
        )
        payload["references"].append(projected)
        blocks.append((projected, text))
    if len(_serialize(payload)) > limit:
        return _blocked("required_fields_over_budget")
    for projected, text in blocks:
        if not text:
            continue
        projected["text"] = text
        projected["source_status"] = "provided"
        if len(_serialize(payload)) > limit:
            del projected["text"]
            projected["source_status"] = "withheld_budget"
    if all(ref["source_status"] == "provided" for ref in payload["references"]):
        payload["_model_tool_payload"]["status"] = "complete"
    return payload


def project_tool_results(results: list[Any], config: Any) -> list[dict[str, Any]]:
    """统一约束同次请求的工具及历史材料总字符数；超限先撤下较早的完整材料。"""
    limit = int(getattr(config, "AGENT_TOOL_CONTEXT_MAX_CHARS", 96000))
    if limit < 1024:
        raise ValueError("tool_context_budget_too_small")
    projected = [project_tool_result(raw, config) for raw in results]
    sizes = [len(_serialize(raw)) for raw in projected]
    total = sum(sizes)
    for index, size in enumerate(sizes):
        if total <= limit:
            break
        blocked = _blocked("request_material_budget_exceeded")
        blocked_size = len(_serialize(blocked))
        if size > blocked_size:
            projected[index] = blocked
            total += blocked_size - size
    if total > limit:
        raise ValueError("tool_context_notices_over_budget")
    return projected


def model_tool_messages(messages: list[Any], config: Any) -> list[Any]:
    """在最终请求边界投影工具和结构化历史回答，保留调用ID、消息顺序及原始状态。"""
    if not getattr(config, "AGENT_TOOL_PAYLOAD_COMPACT", False):
        return messages
    outgoing = []
    indices, results = [], []
    for message in messages:
        if not isinstance(message, dict):
            outgoing.append(message)
            continue
        copied = dict(message)
        outgoing.append(copied)
        role = copied.get("role")
        content = copied.get("content")
        if role == "tool":
            indices.append(len(outgoing) - 1)
            results.append(content)
        elif role == "assistant" and not copied.get("tool_calls") and isinstance(content, str):
            parsed = _decode(content)
            if "references" in parsed or "calculation_contract" in parsed:
                indices.append(len(outgoing) - 1)
                results.append(parsed)
    for index, result in zip(indices, project_tool_results(results, config)):
        outgoing[index]["content"] = _serialize(result)
    for message in outgoing:
        if isinstance(message, dict) and message.get("role") == "system":
            message["content"] = str(message.get("content") or "") + "\n" + COMPACT_TOOL_PAYLOAD_INSTRUCTION
            break
    return outgoing


def restore_tool_artifacts(result: Any, messages: list[Any]) -> Any:
    """按模型实际选择的唯一来源恢复完整引用，旁路合并图片与图表，不添加未选引用。"""
    if not isinstance(result, dict):
        return result
    restored = deepcopy(result)
    sources = []
    images = list(restored.get("image") or [])
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        raw = _decode(message.get("content"))
        sources.extend(ref for ref in raw.get("references") or [] if isinstance(ref, dict))
        for image in raw.get("image") or []:
            if image not in images:
                images.append(image)
        if not restored.get("chart_json") and raw.get("chart_json"):
            restored["chart_json"] = deepcopy(raw["chart_json"])
    references = []
    for selected in restored.get("references") or []:
        if not isinstance(selected, dict):
            continue
        if selected.get("evidence_id"):
            matches = [ref for ref in sources if ref.get("evidence_id") == selected["evidence_id"]]
        else:
            matches = [ref for ref in sources if ref.get("paper_path") == selected.get("paper_path")]
            if selected.get("chunk_index") is not None:
                matches = [ref for ref in matches if ref.get("chunk_index") == selected["chunk_index"]]
        unique = {_serialize(ref): ref for ref in matches}
        if len(unique) == 1:
            reference = deepcopy(next(iter(unique.values())))
            if reference not in references:
                references.append(reference)
    restored["image"] = images
    restored["references"] = references
    return restored
