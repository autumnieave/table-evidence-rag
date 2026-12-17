"""基础验收的既有Agent证据链盘点，不重新检索、生成或评分。"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo


TASK_IDS = ("HOLD01", "HOLD13", "HOLD14", "HOLD25", "HOLD26", "HOLD30")
CAPTURE_STAGES = {"rag_generation", "_run_research", "_run_financial", "_call_llm"}


def file_hash(path: Path) -> str:
    """返回原件字节指纹，不对内容重新格式化。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_record(path: Path) -> Any:
    """读取UTF-8记录，记录中的文本只作为数据处理。"""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_record(path: Path, value: Any) -> None:
    """排他写入新原件，禁止覆盖历史记录。"""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def collect_trace_evidence(
    run_dir: Path, capture_dir: Path, annotations: dict[str, Any],
    task_ids: Sequence[str] = TASK_IDS,
) -> dict[str, Any]:
    """按请求trace关联工具和生成输入，拒绝跨请求引用或缺失配对。

    参数为既有任务目录、采集目录、助手标注和固定题号。返回原件绑定与
    分层材料；生成器参数不冒称供应商HTTP正文，工具结果不冒称入模。
    """
    identifiers = list(task_ids)
    if not identifiers or len(set(identifiers)) != len(identifiers) or any(
        Path(identifier).name != identifier or "/" in identifier or "\\" in identifier
        for identifier in identifiers
    ):
        raise ValueError("invalid_trace_task_ids")
    manifest_path = run_dir / "run_manifest.json"
    manifest = read_record(manifest_path)
    if manifest.get("arm") != "B0" or not set(identifiers) <= set(manifest.get("tasks", [])):
        raise ValueError("trace_requires_existing_B0_tasks")
    if (
        annotations.get("review_kind") != "assistant_semantic_audit_not_human_signoff"
        or annotations.get("run_manifest_sha256") != file_hash(manifest_path)
        or set(annotations.get("tasks", {})) != set(identifiers)
    ):
        raise ValueError("trace_annotation_binding_mismatch")
    source_hashes = {str(manifest_path.resolve()): file_hash(manifest_path)}
    captures: dict[str, list[tuple[Path, dict[str, Any]]]] = {}
    for path in sorted(capture_dir.glob("*_input.json")):
        record = read_record(path)
        if record.get("stage") in CAPTURE_STAGES:
            captures.setdefault(record.get("trace_id"), []).append((path, record))
    rows = []
    used_traces: set[str] = set()
    for identifier in identifiers:
        task_path = run_dir / f"{identifier}.json"
        task = read_record(task_path)
        if task.get("task_id") != identifier or task.get("arm") != "B0" or len(task.get("turns", [])) != 1:
            raise ValueError("trace_single_turn_task_mismatch")
        turn = task["turns"][0]
        trace = turn.get("trace_id")
        if not trace or trace in used_traces or turn["request"].get("mode") != "agent":
            raise ValueError("trace_agent_identity_mismatch")
        used_traces.add(trace)
        source_hashes[str(task_path.resolve())] = file_hash(task_path)
        layers: dict[str, list[dict[str, Any]]] = {
            "generator_input": [], "research_tool_result": [],
            "financial_tool_result": [], "planner_or_aggregator_messages": [],
            "answer": [{"text": turn["response"].get("content", "")}],
        }
        stages: Counter[str] = Counter()
        for path, record in captures.get(trace, []):
            output_path = path.with_name(path.name.replace("_input.json", "_output.json"))
            output = read_record(output_path)
            if output.get("call_id") != record.get("call_id") or output.get("stage") != record["stage"]:
                raise ValueError("trace_capture_pair_mismatch")
            for source in (path, output_path):
                source_hashes[str(source.resolve())] = file_hash(source)
            stages[record["stage"]] += 1
            item = {"input_path": str(path.resolve()), "output_path": str(output_path.resolve())}
            if "error_type" in output:
                item["capture_error_type"] = output["error_type"]
            if record["stage"] == "rag_generation":
                args, kwargs = record.get("args", []), record.get("kwargs", {})
                contexts = kwargs.get("contexts", args[1] if len(args) > 1 else [])
                if not isinstance(contexts, list) or any(not isinstance(text, str) for text in contexts):
                    raise ValueError("trace_invalid_contexts")
                item.update({"query": kwargs.get("query", args[0] if args else None), "contexts": contexts})
                item["text"] = "\n\n".join(contexts)
                layers["generator_input"].append(item)
            elif record["stage"] == "_call_llm":
                messages = (record.get("args") or [None])[0] or record.get("kwargs", {}).get("messages", [])
                item["messages"] = messages
                item["text"] = json.dumps(messages, ensure_ascii=False)
                layers["planner_or_aggregator_messages"].append(item)
            else:
                result = output.get("result")
                item["result"] = result
                item["query"] = (record.get("args") or [None])[0] or record.get("kwargs", {}).get("query")
                item["text"] = json.dumps(result, ensure_ascii=False)
                layer = "research_tool_result" if record["stage"] == "_run_research" else "financial_tool_result"
                layers[layer].append(item)
        annotation = annotations["tasks"][identifier]
        if not annotation.get("finding") or not annotation.get("current_runtime_limit"):
            raise ValueError("trace_annotation_reason_required")
        bound_quotes = []
        for quote in annotation.get("quotes", []):
            layer, text = quote.get("layer"), quote.get("text")
            if layer not in layers or not isinstance(text, str) or not text:
                raise ValueError("trace_invalid_quote")
            matches = [index for index, item in enumerate(layers[layer]) if text in item["text"]]
            if not matches:
                raise ValueError(f"trace_quote_not_in_layer:{identifier}:{layer}")
            bound_quotes.append({**quote, "matching_item_indexes": matches})
        if not bound_quotes:
            raise ValueError("trace_annotation_quotes_required")
        rows.append({
            "task_id": identifier, "question": turn["request"]["question"], "trace_id": trace,
            "stage_counts": dict(stages), "layers": layers,
            "raw_provider_request_captured": False,
            "rag_generator_called": bool(stages["rag_generation"]),
            "annotation": {**annotation, "quotes": bound_quotes},
        })
    return {
        "version": "foundation_existing_agent_trace_audit_v1",
        "recorded_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "review_kind": annotations["review_kind"], "task_count": len(rows),
        "historical_run_only": True, "current_runtime_certified": False,
        "semantic_labels_automatically_proven": False, "source_files_sha256": source_hashes,
        "rows": rows, "model_calls": 0, "database_calls": 0, "index_writes": 0,
    }


def cmd_foundation_trace(args: argparse.Namespace) -> int:
    """统一eval入口，保存新审计原件，不改旧答案及评分。"""
    output = Path(args.out_dir).resolve()
    sources = [Path(args.run_dir).resolve(), Path(args.capture_dir).resolve()]
    if output.exists() or any(output.is_relative_to(source) or source.is_relative_to(output) for source in sources):
        raise ValueError("trace_output_must_be_new_and_separate")
    annotations_path = Path(args.annotations)
    report = collect_trace_evidence(sources[0], sources[1], read_record(annotations_path))
    report["source_files_sha256"][str(annotations_path.resolve())] = file_hash(annotations_path)
    output.mkdir(parents=True)
    write_record(output / "audit.json", report)
    write_record(output / "manifest.json", {"files": [{"file": "audit.json", "sha256": file_hash(output / "audit.json")}]})
    print(json.dumps({"task_count": report["task_count"], "model_calls": 0, "current_runtime_certified": False}, ensure_ascii=False))
    return 0
