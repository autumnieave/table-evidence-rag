"""离线补齐既有复核页的实际执行依据，不修改回答、金标、评分或运行原件。"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
from typing import Any

from eval.benchmark_assets import file_sha256
from eval.evidence.evidence_review_view import EXECUTION_MATERIALS_JS, build_presentation, harden_review_html
from eval.pipeline.pipeline_benchmark import read_json


ROOT = Path(__file__).resolve().parents[2]
DIRECT_RESEARCH_CONTRACTS = {
    "weekly_report_facts_v1", "original_period_percentage_v1",
    "original_period_percentage_v2", "table_point_facts_v1",
}


def _bound_path(value: str, parent: Path, root: Path) -> Path:
    candidate = (root / value.replace("\\", "/")).resolve()
    if not candidate.is_relative_to(parent.resolve()) or not candidate.is_file():
        raise ValueError("review_materials_source_outside_run_or_missing")
    return candidate


def _object(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def _provenance(path: Path, root: Path) -> dict[str, str]:
    return {"path": str(path.relative_to(root)), "sha256": file_sha256(path)}


def _request_label(messages: list[dict[str, Any]], rag_messages: list[list[dict[str, Any]]]) -> str:
    if messages in rag_messages:
        return "研报RAG回答生成"
    system = "\n".join(
        message.get("content", "") for message in messages
        if message.get("role") == "system" and isinstance(message.get("content"), str)
    )
    if not system and messages and isinstance(messages[0].get("content"), str):
        system = messages[0]["content"]
    if system.startswith("你是一个金融问答任务规划器"):
        return "Agent任务规划（不是回答生成）"
    if system.startswith("你是金融分析报告汇总助手"):
        return "Agent回答汇总"
    for prefix, label in (
        ("你是一个金融指标标准化器（Text-to-SQL 第 1 步）", "SQL指标标准化"),
        ("你是一个 MySQL 查询语句拼装器（Text-to-SQL 第 2 步）", "SQL语句拼装"),
        ("你是一个金融查询解析助手", "查询条件解析"),
        ("判断以下金融研报文本块中是否包含图片", "图片标题检测"),
        ("你是一位专业的财务数据助手", "SQL结果回答生成"),
        ("你是一个金融图表生成器", "金融图表生成"),
    ):
        if system.startswith(prefix):
            return label
    return "模型调用（具体阶段未认证）"


def collect_execution_materials(
    run: Path, data: dict[str, Any], mapping: dict[str, Any], root: Path = ROOT,
) -> dict[str, Any]:
    """按已绑定的题号、组别、轮次和Trace采集依据；拒绝跨题推断或用引用补造输入。"""
    run, root = run.resolve(), root.resolve()
    if mapping["run_sha256"] != data["run_sha256"] or file_sha256(run / "protocol.json") != data["run_sha256"]:
        raise ValueError("review_materials_run_binding_changed")
    bindings = {(item["task_id"], item["label"]): item for item in mapping["items"]}
    expected = {(task["task_id"], answer["label"]) for task in data["tasks"] for answer in task["answers"]}
    if len(bindings) != len(mapping["items"]) or set(bindings) != expected:
        raise ValueError("review_materials_answer_binding_invalid")
    indices: dict[str, dict[str, list[tuple[Path, dict[str, Any]]]]] = {}
    unbound_requests = Counter()
    unbound_index = []
    sources: dict[str, str] = {}

    def remember(path: Path) -> dict[str, str]:
        record = _provenance(path, root)
        sources[record["path"]] = record["sha256"]
        return record

    remember(run / "protocol.json")
    for arm in sorted({item["arm"] for item in bindings.values()}):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", arm):
            raise ValueError("review_materials_invalid_arm")
        capture = run / arm / "capture"
        index: dict[str, list[tuple[Path, dict[str, Any]]]] = {}
        for path in sorted([*capture.glob("*_input.json"), *capture.glob("provider_requests/*.json")]):
            record = read_json(path)
            remember(path)
            trace = record.get("trace_id")
            if trace:
                index.setdefault(trace, []).append((path, record))
            elif path.parent.name == "provider_requests":
                unbound_requests[arm] += 1
                unbound_index.append({
                    "label": _request_label(record.get("request_json", {}).get("messages", []), []),
                    "model": record.get("model", ""), "provenance": remember(path),
                })
        indices[arm] = index

    tasks: dict[str, Any] = {}
    for task in data["tasks"]:
        answers = {}
        for answer in task["answers"]:
            binding = bindings[(task["task_id"], answer["label"])]
            path = _bound_path(binding["task_record_path"], run / "tasks", root)
            if remember(path)["sha256"] != binding["task_record_sha256"]:
                raise ValueError("review_materials_task_record_changed")
            record = read_json(path)
            if (
                record["task_id"] != task["task_id"] or record["arm"] != binding["arm"]
                or [turn["trace_id"] for turn in record["turns"]] != binding["trace_ids"]
            ):
                raise ValueError("review_materials_task_identity_changed")
            turns = []
            for turn in record["turns"]:
                calls = indices[binding["arm"]].get(turn["trace_id"], [])
                tools, requests, notes, rag_messages, model_outputs = [], [], [], [], []
                rag_count = 0
                for input_path, capture in calls:
                    stage = capture.get("stage")
                    if stage == "rag_generation":
                        from prompts.rag import build_prompt

                        rag_count += 1
                        args, kwargs = capture.get("args", []), capture.get("kwargs", {})
                        query = kwargs.get("query", args[0] if args else "")
                        contexts = kwargs.get("contexts", args[1] if len(args) > 1 else [])
                        history = kwargs.get("history", args[2] if len(args) > 2 else None)
                        rag_messages.append([{"role": "user", "content": build_prompt(query, contexts, history)}])
                    if stage not in {"_run_research", "_run_financial", "_call_llm"}:
                        continue
                    output_path = input_path.with_name(input_path.name.replace("_input.json", "_output.json"))
                    if not output_path.exists():
                        notes.append(f"{stage}有调用输入，但未捕获返回；不能补造工具结果。")
                        continue
                    output = read_json(output_path)
                    if output.get("call_id") != capture["call_id"] or output.get("stage") != stage:
                        raise ValueError("review_materials_tool_output_binding_invalid")
                    result = _object(output.get("result"))
                    if stage == "_call_llm":
                        if result.get("tasks") == [] and isinstance(result.get("direct_answer"), str):
                            model_outputs.append({
                                "label": "规划模型直接返回的回答候选（是否采用见实际路径；不作证据认证）",
                                "direct_answer": result["direct_answer"],
                                "provenance": {"input": remember(input_path), "output": remember(output_path)},
                            })
                        continue
                    args, kwargs = capture.get("args", []), capture.get("kwargs", {})
                    tools.append({
                        "label": "研报工具" if stage == "_run_research" else "财务SQL工具",
                        "kind": stage, "query": kwargs.get("query", args[0] if args else ""),
                        "content": result.get("content", ""), "contract": result.get("calculation_contract"),
                        "sql": result.get("sql"), "error_type": output.get("error_type"),
                        "execution_error": result.get("execution_error"),
                        "provenance": {"input": remember(input_path), "output": remember(output_path)},
                    })
                for request_path, request in calls:
                    if request_path.parent.name != "provider_requests":
                        continue
                    messages = request.get("request_json", {}).get("messages")
                    if not messages:
                        continue
                    requests.append({
                        "label": _request_label(messages, rag_messages), "model": request.get("model", ""),
                        "messages": messages, "redacted": request.get("redacted", False),
                        "provenance": remember(request_path),
                    })
                if model_outputs:
                    for request in requests:
                        if request["label"] == "Agent任务规划（不是回答生成）":
                            request["label"] = "Agent任务规划与直接回答候选生成（是否采用见实际路径）"
                direct = any(
                    tool["kind"] == "_run_research"
                    and (tool["contract"] or {}).get("version") in DIRECT_RESEARCH_CONTRACTS
                    for tool in tools
                )
                financial = any(tool["kind"] == "_run_financial" for tool in tools)
                routes = []
                if direct:
                    routes.append("研报程序作答")
                if rag_count:
                    routes.append("RAG模型生成")
                if financial:
                    routes.append("财务SQL工具")
                if any(request["label"] == "Agent回答汇总" for request in requests):
                    routes.append("Agent模型汇总")
                if model_outputs and not tools and not rag_count:
                    routes.append("规划模型直接回答（未捕获检索调用）")
                    notes.append("直接回答不等于已核验报告内容；模型对报告缺失内容的断言仍需人评，不能自动记证据合规。")
                failures = [tool for tool in tools if tool["error_type"]]
                if failures and len(failures) == len(tools):
                    routes.append("工具失败；接口返回兜底")
                elif failures:
                    routes.append("部分工具失败（" + "、".join(tool["label"] for tool in failures) + "）")
                explanation = (
                    "存在程序直接作答记录：下面的事实、期间与计算契约是程序作答依据；不冒充生成模型输入。"
                    if direct else "以下区分工具返回与实际模型请求；工具结果不自动等于最终模型全部读取。"
                )
                if not rag_count:
                    notes.append(
                        "本轮有程序直接作答记录，未捕获RAG生成调用；规划模型调用单独列出。"
                        if direct else "本轮未捕获RAG生成调用；不能仅据此判断没有模型调用或没有作答依据。"
                    )
                elif not any(request["label"] == "研报RAG回答生成" for request in requests):
                    notes.append("已捕获RAG生成器入参，但未与最终HTTP messages逐字匹配；不把入参称为最终请求。")
                if financial:
                    notes.append("SQL与工具返回来自本轮采集；未捕获的SQL生成/分析请求或执行行不补造。")
                notes.append("不按时间或模型名猜测无Trace请求的归属；调用原件索引仍可追溯。")
                turns.append({
                    "turn": turn["turn"], "trace_id": turn["trace_id"],
                    "route": " + ".join(routes) or "路径记录不足",
                    "explanation": explanation, "tools": tools, "model_requests": requests, "notes": notes,
                    "model_outputs": model_outputs,
                    "rag_generation_calls": rag_count,
                })
            answers[answer["label"]] = {"turns": turns}
        tasks[task["task_id"]] = answers
    return {
        "version": "review_execution_materials_v2", "run_sha256": data["run_sha256"],
        "tasks": tasks, "sources_sha256": sources, "unbound_provider_requests": dict(unbound_requests),
        "unbound_request_index": unbound_index,
        "scope": "exact_arm_task_turn_trace_only_no_gold_or_expanded_reference_as_model_input",
        "model_calls": 0,
    }


def _embed(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c").replace("&", "\\u0026")


def _replace_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def refresh_execution_materials(run: Path, directory: Path, root: Path = ROOT) -> dict[str, Any]:
    """保留当前HTML的导航、评分与导出代码，仅补充只读执行材料及准确标签。"""
    directory = directory.resolve()
    template_path, html_path = directory / "人工复核模板.json", directory / "集中人工复核.html"
    mapping_path = directory / "解盲映射_评分后查看.json"
    protected = {path: file_sha256(path) for path in (template_path, mapping_path)}
    data, html = read_json(template_path), html_path.read_text(encoding="utf-8")
    payload = re.search(r'(<script id="payload" type="application/json">)(.*?)(</script>)', html, re.S)
    if not payload or json.loads(payload[2]) != data:
        raise ValueError("review_materials_html_payload_changed")
    execution = collect_execution_materials(run, data, read_json(mapping_path), root)
    old_sha = file_sha256(html_path)
    history = directory / "展示历史" / old_sha[:16]
    history.mkdir(parents=True, exist_ok=True)
    for path in (
        html_path, directory / "页面接线与导入导出核验.json",
        directory / "实际作答材料索引.json", directory / "作答材料展示修复记录.json",
        directory / "复核内容修订验收.json", directory / "复核内容修订说明_20261208.md",
        directory / "复核表结构与问题检查_20261208.md",
        directory.parent / "复核内容修订manifest.json",
        directory.parent / "集中复核说明.md", directory.parent / "展示修复manifest.json",
    ):
        target = history / path.name
        if path.exists() and not target.exists():
            shutil.copy2(path, target)
    html, count = re.subn(
        r'(<script id="presentation" type="application/json">).*?(</script>)',
        lambda match: match[1] + _embed(build_presentation(data, execution)) + match[2], html, count=1, flags=re.S,
    )
    if count != 1:
        raise ValueError("review_materials_presentation_missing")
    html = html.replace(
        "实际生成材料是模型收到的文字",
        "RAG生成器上下文是提示词处理前的入参；最终模型输入以实际HTTP messages为准",
    ).replace(
        "也不影响下方实际生成材料", "未捕获输入不代表没有作答依据",
    )
    if "function executionMaterials(" in html:
        html, count = re.subn(
            r"function (?:unboundRequests\(parent,requests\)|executionMaterials\(parent,execution(?:,answer)?\))\{.*?(?=\n(?:const initial=|function render\(\)))",
            lambda _: EXECUTION_MATERIALS_JS.strip() + "\n", html, count=1, flags=re.S,
        )
        if count != 1:
            raise ValueError("review_materials_existing_renderer_invalid")
    else:
        html = html.replace("function render(){", EXECUTION_MATERIALS_JS + "\nfunction render(){", 1)
    if "executionMaterials(panel," not in html:
        html = html.replace(
            "sources(panel,answer,view.answers[answer.label]);",
            "sources(panel,answer,view.answers[answer.label]);\nexecutionMaterials(panel,view.answers[answer.label].execution);", 1,
        )
    html = html.replace("实际生成材料（", "RAG生成器上下文（提示词处理前；").replace(
        "未捕获RAG生成调用；结合SQL工具及完整请求，不把缺失记作零。",
        "未捕获RAG生成器上下文；请查看上方实际作答路径，不据此判断没有证据。",
    )
    html = harden_review_html(html)
    if "reviewAnswer(panel," not in html or "function executionMaterials(" not in html:
        raise ValueError("review_materials_html_renderer_missing")
    if any(file_sha256(root / path) != digest for path, digest in execution["sources_sha256"].items()):
        raise ValueError("review_materials_original_capture_changed")
    if any(file_sha256(path) != digest for path, digest in protected.items()):
        raise ValueError("review_materials_protected_review_changed")
    temporary = html_path.with_suffix(".html.tmp")
    temporary.write_text(html, encoding="utf-8")
    temporary.replace(html_path)
    _replace_json(directory / "实际作答材料索引.json", execution)
    turns = [turn for answers in execution["tasks"].values() for answer in answers.values() for turn in answer["turns"]]
    result = {
        "version": execution["version"], "model_calls": 0, "task_count": len(data["tasks"]),
        "answer_count": sum(len(task["answers"]) for task in data["tasks"]), "turn_count": len(turns),
        "route_counts": dict(Counter(turn["route"] for turn in turns)),
        "final_http_message_requests": sum(len(turn["model_requests"]) for turn in turns),
        "unbound_provider_requests_not_guessed": execution["unbound_provider_requests"],
        "previous_presentation": str(history.relative_to(directory)),
        "previous_html_sha256": old_sha, "html_sha256": file_sha256(html_path),
        "scoring_payload_and_mapping_unchanged": True, "captured_sources_unchanged": True,
        "scoring_storage_key_and_export_schema_unchanged": True,
        "strict_score_validation": True,
        "tool_errors_exposed": sum(bool(tool["error_type"]) for turn in turns for tool in turn["tools"]),
        "structured_tool_statuses_exposed": dict(Counter(
            tool["execution_error"].get("stage", "unknown")
            for turn in turns for tool in turn["tools"] if tool.get("execution_error")
        )),
        "unbound_model_stage_counts": dict(Counter(item["label"] for item in execution["unbound_request_index"])),
    }
    _replace_json(directory / "作答材料展示修复记录.json", result)
    return result


def cmd_review_execution_materials(args: argparse.Namespace) -> int:
    """统一eval入口离线补齐现有复核页的执行依据。"""
    print(json.dumps(refresh_execution_materials(Path(args.run_dir), Path(args.review_dir)), ensure_ascii=False))
    return 0
