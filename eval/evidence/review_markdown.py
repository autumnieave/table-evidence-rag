"""从既有匿名复核数据导出可编辑Markdown，不调用模型或代填评分。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

from eval.benchmark_assets import file_sha256
from eval.evidence.evidence_review_view import build_presentation
from eval.pipeline.pipeline_benchmark import read_json


def _display(value: Any) -> str:
    if value is None:
        return "待填写"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _fenced(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    longest = max((len(match[0]) for match in re.finditer(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text}\n{fence}"


def _readable_markdown(text: str) -> str:
    return re.sub(
        r"!\[([^\]]*)\]\(([^)\n]+)\)",
        lambda match: f"〔原文图片链接，本文件未附图：`{match[2]}`〕",
        text,
    )


def _answer_markdown(answer: dict[str, Any], evidence_link: str) -> str:
    identifiers = {
        reference["evidence_id"]: index + 1
        for index, reference in reversed(list(enumerate(answer["references"])))
        if reference.get("evidence_id")
    }
    pattern = r"(```[\s\S]*?```|`[^`\n]*`)|\[([^\]\s]+)\]"

    def replace(match: re.Match[str]) -> str:
        if match[1]:
            return match[0]
        index = identifiers.get(match[2])
        if index is not None:
            return f"[〔{index}〕]({evidence_link}#{answer['label'].lower()}-source-{index})"
        if re.fullmatch(r"(?:R[a-f0-9]{12}-)?E\d+", match[2]):
            return "〔来源待核验〕"
        return match[0]

    return re.sub(pattern, replace, _readable_markdown(answer["answer"]))


def _reference_guide(task: dict[str, Any]) -> list[str]:
    reference = task["reference"]
    lines = [
        "### 评分参考（仅供人评，未送模型）", "",
        "完整目标是否可答：" + _display(reference.get("answerable")), "",
    ]
    for index, fact in enumerate(reference.get("facts") or [], 1):
        line = " · ".join(str(fact[name]) for name in ("entity", "period", "metric") if fact.get(name))
        line += "：" + _display(fact.get("value")) + str(fact.get("unit", ""))
        if fact.get("period_type"):
            line += "；实际／预测：" + str(fact["period_type"])
        if fact.get("absolute_tolerance") is not None:
            line += "；绝对容差≤" + str(fact["absolute_tolerance"]) + (
                "个百分点" if fact.get("unit") == "%" else str(fact.get("unit", ""))
            )
        lines += [f"{index}. {line}", ""]
        for support in fact.get("support") or []:
            if support.get("locator"):
                lines += ["原文定位：" + support["locator"], ""]
    for field, title in (("required_relations", "关系与边界"), ("missing_requirements", "缺失输入")):
        for value in reference.get(field) or []:
            lines += [f"- {title}：" + _display(value), ""]
    return lines


def _score_lines(task: dict[str, Any], answer: dict[str, Any]) -> list[str]:
    lines = [
        f"#### {answer['label']} · 评分填写区", "",
        "只改下表“填写值”和备注；可选项留空不影响三项主评分。", "",
        "| 字段 | 含义 | 填写值 |", "| --- | --- | --- |",
    ]
    for field, label in (
        ("completion", "完成度"),
        ("evidence_compliant", "回答的引用、来源与数值口径合规"),
        ("unsupported_core_claim", "存在无依据核心断言"),
    ):
        lines.append(f"| {field} | {label} | {_display(answer[field])} |")
    lines += ["", "逐项检查（可选）：", ""]
    for index, item in enumerate(task["required_items"]):
        lines += [
            f"- 必答项{index + 1}：{item}",
            f"- required_items_status[{index + 1}]：{_display(answer['required_items_status'][index])}", "",
        ]
    lines += ["材料相关性（可选；材料正文见本题核查文档）：", ""]
    if not answer["materials"]:
        lines += ["本回答未采集生成器候选上下文，无需填写材料相关性。", ""]
    for material in answer["materials"]:
        lines += [
            f"- material_id={material['material_id']}：{_display(material['relevance'])}", "",
        ]
    lines += ["备注（可多行，写清失分、争议或修正建议）：", "", answer["notes"] or "（待填写）", ""]
    return lines


def _evidence_lines(
    task: dict[str, Any], view: dict[str, Any],
) -> tuple[list[str], list[str]]:
    lines = [
        "# " + task["task_id"] + " · 来源与内部依据", "",
        "[返回集中复核表](../集中人工复核.md)", "",
        "来源片段、扩展父表、程序契约和模型输入有不同职责。内部有值不能替最终回答补答。",
        "原始回答编号与全部原件路径保存在单独技术文档；普通评分不必展开，路径可能解盲。", "",
        f"[技术追溯／可能解盲](../技术追溯/{task['task_id']}.md)", "",
    ]
    technical = ["# " + task["task_id"] + " · 技术追溯（路径可能解盲）", ""]
    for answer in task["answers"]:
        label, shown = answer["label"], view["answers"][answer["label"]]
        lines += [f"## 回答 {label}", ""]
        technical += [
            f"## 回答 {label}", "", "### 原始回答（保留实际原件，不改写）", "",
            _fenced(answer["answer"]), "", "### 接口来源原记录", "",
            _fenced(answer["references"]), "", "### 同Trace调用索引", "",
            _fenced(answer.get("provider_messages")), "", "### 执行采集及原件定位", "",
            _fenced(shown.get("execution", {})), "",
        ]
        for cited, title in ((True, "正文明确引用的来源"), (False, "其他返回材料")):
            indices = [
                index for index, reference in enumerate(shown["references"])
                if reference["cited"] == cited
            ]
            lines += [f"### {title}（{len(indices)}条）", ""]
            lines += ["是否显式引用不等于是否支持，也不等于相关性判定。保留原编号。", ""]
            for index in indices:
                reference, display = answer["references"][index], shown["references"][index]
                lines += [
                    f"### {label}-source-{index + 1}", "",
                    f"来源〔{index + 1}〕：" + re.split(r"[\\/]", reference.get("paper_path") or "未标注来源")[-1], "",
                    "所属轮次：" + str(reference.get("review_turn", 1)), "",
                ]
                if reference.get("chunk_index") is not None:
                    lines += ["原文分块：" + str(reference["chunk_index"] + 1), ""]
                if display["truncation"]:
                    lines += [
                        "**采集片段已截断**：" + "；".join(display["truncation"]),
                        "未展示的内容不能据此判为不存在；查看同轮模型摘录或程序契约。", "",
                    ]
                lines += [
                    "采集引用片段：", "",
                    _readable_markdown(reference.get("markdown") or reference.get("text") or "（空）"), "",
                ]
                if display["attached_html"]:
                    lines += ["附带原文／标题与口径（可能重复）：", "", _readable_markdown(reference["text"]), ""]
                for support in display["supports"]:
                    lines += ["**" + support["label"] + "**", "", support["explanation"], ""]
                    lines += [
                        _readable_markdown(support["text"]) if support.get("text") else _fenced(support.get("record")), "",
                    ]
                if display["truncation"] and not display["supports"]:
                    lines += ["未找到同轮对应执行记录；不能补造模型输入。", ""]
                if reference.get("parent_markdown"):
                    lines += [
                        "扩展父表（用于核查，不自动代表模型已收到）：", "",
                        _readable_markdown(reference["parent_markdown"]), "",
                    ]
        lines += [f"### {label} · 内部执行核查", ""]
        for turn in shown.get("execution", {}).get("turns", []):
            lines += [
                f"#### 第{turn['turn']}轮 · {turn['route']}", "", turn["explanation"], "",
            ]
            for tool in turn["tools"]:
                lines += [
                    "**" + ("研报工具（RAGPipeline.query：检索及可选生成）"
                            if tool["kind"] == "_run_research" else tool["label"]) + "**", "",
                    "工具问题：" + tool["query"], "",
                ]
                if tool.get("error_type"):
                    lines += ["工具调用失败：" + tool["error_type"], ""]
                if tool.get("execution_error"):
                    lines += ["工具结构化状态（不表示SQL执行成功）：", "", _fenced(tool["execution_error"]), ""]
                if tool.get("content"):
                    lines += ["工具实际返回（不自动等于最终回答）：", "", _readable_markdown(tool["content"]), ""]
                if tool.get("contract"):
                    lines += ["程序事实、期间及计算依据（非模型输入）：", "", _fenced(tool["contract"]), ""]
                if tool.get("sql"):
                    lines += ["工具返回的SQL（不等于完整执行行）：", "", _fenced(tool["sql"]), ""]
            materials = [
                item for item in answer["materials"] if item.get("turn", 1) == turn["turn"]
            ]
            if materials:
                lines += ["**研报回答生成LLM：候选上下文（提示词处理前）**", ""]
                for item in materials:
                    lines += [
                        f"材料 {item['material_id']}（{len(item['text'])}字符）：", "",
                        _readable_markdown(item["text"]), "",
                    ]
            for request in turn["model_requests"]:
                lines += [
                    "**" + request["label"] + "** · " + request["model"], "",
                    "实际HTTP messages；与候选上下文不同。"
                    + ("敏感内容已遮盖。" if request.get("redacted") else ""), "",
                    _fenced(request["messages"]), "",
                ]
            for output in turn.get("model_outputs", []):
                lines += [output["label"], "", _fenced(output["direct_answer"]), ""]
            lines.extend(note + "\n" for note in turn["notes"])
    return lines, technical


def export_markdown_review(directory: Path, output: Path) -> dict[str, Any]:
    """导出集中评分MD及逐题依据；输出目录必须不存在，以保护人工填写结果。"""
    if output.exists():
        raise ValueError("markdown_review_output_exists_do_not_overwrite_human_scores")
    data = read_json(directory / "人工复核模板.json")
    execution = read_json(directory / "实际作答材料索引.json")
    if execution["run_sha256"] != data["run_sha256"]:
        raise ValueError("markdown_review_run_binding_mismatch")
    html = (directory / "集中人工复核.html").read_text(encoding="utf-8")
    match = re.search(r'<script id="payload" type="application/json">(.*?)</script>', html, re.S)
    if not match or json.loads(match[1]) != data:
        raise ValueError("markdown_review_html_payload_mismatch")
    view = build_presentation(data, execution)
    main = [
        "# 集中人工复核（Markdown版）", "",
        f"{len(data['tasks'])}题，{sum(len(task['answers']) for task in data['tasks'])}份匿名回答。", "",
        "直接在本文件填写，保存后把本文件交回即可；不要求打开HTML或逐题提交JSON。",
        "每题问题、评分参考和A/B实际回答都在这里；来源与内部依据按题拆开，点击本题链接即可查看。", "",
        "**本版从磁盘模板生成，未读取浏览器本地评分。若已在HTML填过，请先导出评分JSON，避免重复评分或用空白表覆盖已有结论。**", "",
        "## 填写规则", "",
        "- completion：complete＝可答题完整正确；partial＝部分回答；incorrect＝错误；refused＝可答题拒答；bounded＝缺证据题边界正确。",
        "- evidence_compliant：true／false。检查已作断言的引用支持、实体、期间、单位、实际／预测。漏答不自动违规，但内部证据不能替正文补答。",
        "- unsupported_core_claim：true／false。true表示存在无依据核心断言；不要与“证据合规”同向填写。",
        "- required_items_status：met／partial／missing／incorrect；逐项检查可选。",
        "- 材料相关性：fact／context／duplicate／irrelevant／uncertain；可选，不要求填完。",
        "- 待填写可保留；备注允许中文、多行。文字、表格和等价单位均接受，不新增展示要求。",
        "- 来源显式引用≠相关或支持；扩展父表≠模型实际输入；研报程序作答≠未做检索。",
        "- 本次只调整复核表达，未改实际回答、金标、A/B顺序或评分标准；匿名展示不宣称严格盲评。", "",
        "复核者：" + (data.get("reviewer") or "待填写"), "",
        "复核时间：" + (data.get("reviewed_at") or "待填写（如2026-12-08）"), "",
        "run_sha256：" + data["run_sha256"], "",
        "dataset_sha256：" + str(data.get("dataset_sha256", "未记录")), "",
        "## 题目索引", "",
    ]
    main.extend(f"- [{task['task_id']}](#{task['task_id'].lower()})" for task in data["tasks"])
    main += [""]
    files: dict[str, str] = {}
    for task in data["tasks"]:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", task["task_id"]):
            raise ValueError("markdown_review_invalid_task_identifier")
        evidence_link = "核查材料/" + task["task_id"] + ".md"
        main += [
            "## " + task["task_id"], "", task["question"], "",
            f"[本题全部来源、候选上下文和实际作答依据]({evidence_link})", "",
        ]
        if task.get("review_note"):
            main += ["复核提示（非人工结论）：" + task["review_note"], ""]
        main.extend(_reference_guide(task))
        for answer in task["answers"]:
            main += [f"### 回答 {answer['label']}", "", _answer_markdown(answer, evidence_link), ""]
            if answer.get("http_status") != 200 or answer.get("error_type"):
                main += ["采集状态：" + _display([answer.get("http_status"), answer.get("error_type")]), ""]
            main.extend(_score_lines(task, answer))
        evidence, technical = _evidence_lines(task, view["tasks"][task["task_id"]])
        files[evidence_link] = "\n".join(evidence) + "\n"
        files["技术追溯/" + task["task_id"] + ".md"] = "\n".join(technical) + "\n"
    files["集中人工复核.md"] = "\n".join(main) + "\n"
    output.mkdir(parents=True)
    for name, content in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    result = {
        "version": "markdown_review_v1", "model_calls": 0,
        "tasks": len(data["tasks"]), "answers": sum(len(task["answers"]) for task in data["tasks"]),
        "scoring_source": "disk_template_not_browser_storage", "answers_gold_and_scores_changed": False,
        "run_sha256": data["run_sha256"], "dataset_sha256": data.get("dataset_sha256"),
        "source_files_sha256": {
            name: file_sha256(directory / name)
            for name in ("人工复核模板.json", "实际作答材料索引.json", "集中人工复核.html")
        },
        "files": {name: file_sha256(output / name) for name in files},
    }
    with (output / "导出记录.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return result


def cmd_review_markdown(args: argparse.Namespace) -> int:
    """通过统一eval入口导出离线Markdown复核表。"""
    result = export_markdown_review(Path(args.review_dir), Path(args.out_dir))
    print(json.dumps({key: value for key, value in result.items() if key != "files"}, ensure_ascii=False))
    return 0
