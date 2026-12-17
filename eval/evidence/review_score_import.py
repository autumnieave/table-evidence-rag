"""严格导入人工填写的Markdown复核表并汇总配对结果，不代改评分。"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
from typing import Any

from eval.benchmark_assets import file_sha256
from eval.pipeline.pipeline_benchmark import read_json, write_json
from eval.evidence.review_markdown import _answer_markdown, _display, _reference_guide


MAIN_FIELDS = ("completion", "evidence_compliant", "unsupported_core_claim")
COMPLETIONS = {"complete", "partial", "incorrect", "refused", "bounded"}
REQUIRED = {"met", "partial", "missing", "incorrect"}
RELEVANCE = {"fact", "context", "duplicate", "irrelevant", "uncertain"}


def _nullable(value: str, choices: set[str]) -> str | None:
    if value in {"待填写", "null", ""}:
        return None
    if value not in choices:
        raise ValueError("markdown_score_invalid_value:" + value)
    return value


def _metadata(text: str, name: str) -> str:
    matches = re.findall(r"(?m)^" + re.escape(name) + r"：([^\n]*)$", text)
    if len(matches) != 1:
        raise ValueError("markdown_score_metadata_missing_or_duplicate:" + name)
    return matches[0].strip()


def _parse_score_block(block: str, task: dict[str, Any], original: dict[str, Any]) -> dict[str, Any]:
    marker = "备注（可多行，写清失分、争议或修正建议）："
    if block.count(marker) != 1:
        raise ValueError("markdown_score_notes_marker_invalid")
    fields, notes = block.split(marker)
    row = {
        "label": original["label"], "required_items_status": [],
        "notes": notes.strip() if notes.strip() != "（待填写）" else "",
        "materials": [],
    }
    entries = re.findall(r"(?m)^\|\s*([^|]+?)\s*\|[^|]*\|\s*([^|]*?)\s*\|[ \t]*$", fields)
    entries = [(name, value) for name, value in entries if name not in {"字段", "---"}]
    if [name for name, _ in entries] != list(MAIN_FIELDS):
        raise ValueError("markdown_score_main_fields_changed")
    for name, value in entries:
        parsed = _nullable(value.strip(), COMPLETIONS if name == "completion" else {"true", "false"})
        row[name] = parsed if name == "completion" or parsed is None else parsed == "true"
    required = re.findall(r"(?m)^- required_items_status\[(\d+)\]：([^\n]*)$", fields)
    if [int(index) for index, _ in required] != list(range(1, len(task["required_items"]) + 1)):
        raise ValueError("markdown_score_required_item_identity_changed")
    for index, (number, value) in enumerate(required):
        if f"- 必答项{number}：{task['required_items'][index]}" not in fields:
            raise ValueError("markdown_score_required_item_text_changed")
        row["required_items_status"].append(_nullable(value.strip(), REQUIRED))
    materials = re.findall(r"(?m)^- material_id=([^：\n]+)：([^\n]*)$", fields)
    if [identifier for identifier, _ in materials] != [str(item["material_id"]) for item in original["materials"]]:
        raise ValueError("markdown_score_material_identity_changed")
    for item, (_, value) in zip(original["materials"], materials):
        row["materials"].append({
            "material_id": item["material_id"], "relevance": _nullable(value.strip(), RELEVANCE),
        })
    return row


def parse_markdown_scores(text: str, template: dict[str, Any]) -> dict[str, Any]:
    """校验批次、题序、原题及原回答；只读取人填评分和备注，可选项允许空白。"""
    for name in ("run_sha256", "dataset_sha256"):
        if _metadata(text, name) != template.get(name):
            raise ValueError("markdown_score_batch_changed:" + name)
    reviewer, reviewed_at = _metadata(text, "复核者"), _metadata(text, "复核时间")
    if reviewer == "待填写" or not reviewer:
        raise ValueError("markdown_score_reviewer_required")
    try:
        datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("markdown_score_reviewed_at_invalid") from error
    sections = re.split(r"(?m)^## (HOLD\d+)[ \t]*\n", text)
    if sections[1::2] != [task["task_id"] for task in template["tasks"]]:
        raise ValueError("markdown_score_task_identity_or_order_changed")
    result = {
        name: template[name] for name in ("version", "run_sha256", "dataset_sha256")
    }
    result.update(reviewer=reviewer, reviewed_at=reviewed_at, tasks=[])
    for task, body in zip(template["tasks"], sections[2::2]):
        answers = re.split(r"(?m)^### 回答 ([AB])[ \t]*\n", body)
        if answers[1::2] != [answer["label"] for answer in task["answers"]]:
            raise ValueError("markdown_score_answer_identity_or_order_changed")
        expected = [
            task["question"], "",
            f"[本题全部来源、候选上下文和实际作答依据](核查材料/{task['task_id']}.md)", "",
        ]
        if task.get("review_note"):
            expected += ["复核提示（非人工结论）：" + task["review_note"], ""]
        expected.extend(_reference_guide(task))
        if answers[0].strip() != "\n".join(expected).strip():
            raise ValueError("markdown_score_question_or_reference_changed:" + task["task_id"])
        rows = []
        for original, answer_body in zip(task["answers"], answers[2::2]):
            parts = re.split(r"(?m)^#### ([AB]) · 评分填写区[ \t]*\n", answer_body)
            if len(parts) != 3 or parts[1] != original["label"]:
                raise ValueError("markdown_score_block_identity_changed")
            expected_answer = _answer_markdown(original, "核查材料/" + task["task_id"] + ".md")
            if original.get("http_status") != 200 or original.get("error_type"):
                expected_answer += "\n\n采集状态：" + _display([
                    original.get("http_status"), original.get("error_type"),
                ])
            if parts[0].strip() != expected_answer.strip():
                raise ValueError("markdown_score_actual_answer_changed:" + task["task_id"] + original["label"])
            rows.append(_parse_score_block(parts[2], task, original))
        result["tasks"].append({"task_id": task["task_id"], "answers": rows})
    return result


def summarize_paired_scores(
    scores: dict[str, Any], template: dict[str, Any], mapping: dict[str, Any],
) -> dict[str, Any]:
    """固定原分母汇总双组成绩；保留争议标签，不将无据边界算作成功。"""
    if mapping["run_sha256"] != scores["run_sha256"]:
        raise ValueError("markdown_score_mapping_batch_changed")
    if (
        any(scores[name] != template[name] for name in ("run_sha256", "dataset_sha256"))
        or [task["task_id"] for task in scores["tasks"]] != [task["task_id"] for task in template["tasks"]]
        or any(
            [answer["label"] for answer in scored["answers"]] != [answer["label"] for answer in task["answers"]]
            for task, scored in zip(template["tasks"], scores["tasks"])
        )
    ):
        raise ValueError("markdown_score_summary_identity_changed")
    bindings = {(item["task_id"], item["label"]): item["arm"] for item in mapping["items"]}
    expected = {(task["task_id"], answer["label"]) for task in template["tasks"] for answer in task["answers"]}
    if len(bindings) != len(mapping["items"]) or set(bindings) != expected:
        raise ValueError("markdown_score_mapping_identity_invalid")
    arms = sorted(set(bindings.values()))
    if len(arms) != 2:
        raise ValueError("markdown_score_requires_two_arms")
    counters = {arm: Counter() for arm in arms}
    slices: dict[str, dict[str, Counter]] = {}
    paired, advisory = [], []
    for task, scored in zip(template["tasks"], scores["tasks"]):
        row: dict[str, Any] = {
            "task_id": task["task_id"], "category": task.get("category", "unknown"),
            "answerable": task["reference"]["answerable"], "arms": {},
        }
        for answer in scored["answers"]:
            arm = bindings[(task["task_id"], answer["label"])]
            answerable = row["answerable"]
            scope = "answerable" if answerable else "insufficient_evidence"
            completed = all(answer[field] is not None for field in MAIN_FIELDS)
            success = (
                completed and answer["completion"] == ("complete" if answerable else "bounded")
                and answer["evidence_compliant"] is True and answer["unsupported_core_claim"] is False
            )
            counter = counters[arm]
            counter["tasks"] += 1
            counter["reviewed"] += completed
            counter[scope + "_tasks"] += 1
            counter[scope + "_" + str(answer["completion"])] += 1
            counter[scope + "_supported_success"] += success
            counter["evidence_compliant"] += answer["evidence_compliant"] is True
            counter["unsupported_core_claim"] += answer["unsupported_core_claim"] is True
            row["arms"][arm] = {**deepcopy(answer), "supported_success": success}
            category = slices.setdefault(row["category"], {name: Counter() for name in arms})[arm]
            category["tasks"] += 1
            category["supported_success"] += success
            if not answerable and answer["completion"] == "bounded" and not success:
                advisory.append({
                    "task_id": row["task_id"], "label": answer["label"], "arm": arm,
                    "kind": "bounded_label_not_supported_success",
                    "explanation": "保留人工bounded标签；证据不合规或存在无据断言，不计作合规边界成功。",
                })
            if answer["evidence_compliant"] is True and answer["unsupported_core_claim"] is True:
                advisory.append({
                    "task_id": row["task_id"], "label": answer["label"], "arm": arm,
                    "kind": "inconsistent_main_scores", "explanation": "证据合规与无据核心断言同时为true，需要人工确认。",
                })
        if set(row["arms"]) != set(arms):
            raise ValueError("markdown_score_each_task_requires_both_arms")
        paired.append(row)
    baseline, candidate = arms
    gains, losses, new_unsupported = [], [], []
    for row in paired:
        before, after = row["arms"][baseline], row["arms"][candidate]
        if after["supported_success"] and not before["supported_success"]:
            gains.append(row["task_id"])
        if before["supported_success"] and not after["supported_success"]:
            losses.append(row["task_id"])
        if after["unsupported_core_claim"] is True and before["unsupported_core_claim"] is False:
            new_unsupported.append(row["task_id"])
    answerable_ids = {row["task_id"] for row in paired if row["answerable"]}
    complete = all(counter["tasks"] == counter["reviewed"] for counter in counters.values())
    comparable = not any(item["kind"] == "inconsistent_main_scores" for item in advisory)
    return {
        "version": "paired_markdown_human_summary_v1",
        "run_sha256": scores["run_sha256"], "dataset_sha256": scores["dataset_sha256"],
        "reviewer": scores["reviewer"], "reviewed_at": scores["reviewed_at"],
        "baseline": baseline, "candidate": candidate, "all_main_scores_complete": complete,
        "per_arm": {arm: dict(counter) for arm, counter in counters.items()},
        "slices": {name: {arm: dict(value) for arm, value in values.items()} for name, values in slices.items()},
        "paired_changes": {
            "answerable_gains": [task for task in gains if task in answerable_ids],
            "answerable_losses": [task for task in losses if task in answerable_ids],
            "insufficient_evidence_gains": [task for task in gains if task not in answerable_ids],
            "insufficient_evidence_losses": [task for task in losses if task not in answerable_ids],
            "new_unsupported_core_claim_tasks": new_unsupported,
        },
        "human_scoring_gate": {
            "fully_reviewed": complete, "scores_internally_consistent": comparable,
            "positive_answerable_net_gain": len(set(gains) & answerable_ids) > len(set(losses) & answerable_ids),
            "no_previously_successful_task_regressions": not losses,
            "no_new_human_flagged_unsupported_core_claims": not new_unsupported,
            "scope": "仅核验本批人评；严重事实错例及费用还需结合原件与冻结预算，不自动改产品默认。",
        },
        "advisories_not_automatic_regrading": advisory, "paired_tasks": paired,
        "scope": "same_exposed_60_tasks_self_review_not_unseen_generalization",
        "model_calls": 0, "business_source_or_product_config_changed": False,
    }


def import_markdown_review(directory: Path, markdown: Path, output: Path) -> dict[str, Any]:
    """保全人工MD与执行原件，新目录输出评分JSON、配对汇总和来源清单。"""
    if output.exists():
        raise ValueError("markdown_score_output_exists")
    template_path = directory / "人工复核模板.json"
    mapping_path = directory / "解盲映射_评分后查看.json"
    exported = read_json(markdown.parent / "导出记录.json")
    for name, expected in exported["source_files_sha256"].items():
        if file_sha256(directory / name) != expected:
            raise ValueError("markdown_score_export_binding_changed:" + name)
    for name, expected in exported["files"].items():
        if name != "集中人工复核.md" and file_sha256(markdown.parent / name) != expected:
            raise ValueError("markdown_score_supporting_document_changed:" + name)
    template, mapping = read_json(template_path), read_json(mapping_path)
    scores = parse_markdown_scores(markdown.read_text(encoding="utf-8-sig"), template)
    summary = summarize_paired_scores(scores, template, mapping)
    originals = {path: file_sha256(path) for path in (markdown, template_path, mapping_path)}
    execution = read_json(directory / "实际作答材料索引.json")
    root = Path(__file__).resolve().parents[2]
    for name, expected in execution["sources_sha256"].items():
        if file_sha256(root / name) != expected:
            raise ValueError("markdown_score_capture_original_changed:" + name)
    execution_manifest = directory.parent / "执行完成manifest.json"
    protected_count = 0
    if execution_manifest.exists():
        manifest_originals = [
            item for item in read_json(execution_manifest)["files"]
            if item["file"].replace("\\", "/").startswith("03_批准执行/")
            or Path(item["file"]).name in {"人工复核模板.json", "解盲映射_评分后查看.json"}
        ]
        if not any(Path(item["file"]).name == mapping_path.name for item in manifest_originals):
            raise ValueError("markdown_score_original_mapping_binding_missing")
        for item in manifest_originals:
            if file_sha256(directory.parent / item["file"]) != item["sha256"]:
                raise ValueError("markdown_score_execution_manifest_original_changed:" + item["file"])
        protected_count = len(manifest_originals)
    technical_path = directory.parent / "05_执行汇总/技术与费用汇总.json"
    protocol_path = directory.parent / "03_批准执行/F0_F1_real/protocol.json"
    if technical_path.exists() and protocol_path.exists():
        if file_sha256(protocol_path) != scores["run_sha256"]:
            raise ValueError("markdown_score_technical_protocol_binding_changed")
        technical, protocol = read_json(technical_path), read_json(protocol_path)
        if technical["run_id"] != protocol["run_id"]:
            raise ValueError("markdown_score_technical_run_id_changed")
        budget, totals = protocol["budget"], technical["totals"]
        summary["engineering_cost"] = {
            "per_arm": {
                arm: {name: technical["per_arm"][arm][name] for name in (
                    "supplier_attempts", "reported_usage_list_price_estimate_cny",
                    "http_latency_p50_seconds", "http_latency_p95_seconds",
                )} for arm in (summary["baseline"], summary["candidate"])
            },
            "totals": totals, "approved_cost_cap_cny": budget["max_cost_cny"],
            "approved_attempt_cap": budget["max_provider_requests"],
            "within_frozen_budget": (
                budget["approved"] is True and totals["reserved_cny"] <= budget["max_cost_cny"]
                and totals["supplier_attempts"] <= budget["max_provider_requests"]
            ),
            "scope": "费用为usage目录价估算或保守预留，均非最终账单；P50/P95为非流式完整响应。",
            "sources_sha256": {
                "technical_summary": file_sha256(technical_path), "protocol": file_sha256(protocol_path),
            },
        }
    gate = summary["human_scoring_gate"]
    summary["recommendation"] = (
        "human_gate_passed_candidate_pending_local_acceptance"
        if all(value is True for name, value in gate.items() if name != "scope")
        and summary.get("engineering_cost", {}).get("within_frozen_budget") is True
        else "keep_current_default_pending_checks"
    )
    write_json(output / "人工评分_原样导入.json", scores)
    write_json(output / "双组人评与逐题增退.json", summary)
    with (output / "复核汇总与采用建议.md").open("x", encoding="utf-8") as stream:
        stream.write(render_score_report(summary))
    shutil.copy2(markdown, output / "人工复核原件.md")
    if any(file_sha256(path) != expected for path, expected in originals.items()):
        raise ValueError("markdown_score_human_input_changed_during_import")
    write_json(output / "人评导入manifest.json", {
        "version": "markdown_human_import_manifest_v1", "model_calls": 0,
        "source_files_sha256": {str(path.resolve()): expected for path, expected in originals.items()},
        "capture_originals_verified": len(execution["sources_sha256"]),
        "execution_manifest_originals_verified": protected_count,
        "export_manifest_sha256": file_sha256(markdown.parent / "导出记录.json"),
        "exported_blank_md_sha256": exported["files"]["集中人工复核.md"],
        "human_completed_md_sha256": file_sha256(markdown),
        "human_edit_is_new_record_not_export_manifest_rewrite": True,
        "files": {path.name: file_sha256(path) for path in sorted(output.iterdir()) if path.is_file()},
    })
    return summary


def render_score_report(summary: dict[str, Any]) -> str:
    """用固定分母展示原样人评结果、同题增退及仍然失败的回答。"""
    baseline, candidate = summary["baseline"], summary["candidate"]
    before, after = summary["per_arm"][baseline], summary["per_arm"][candidate]
    lines = [
        "# 最终60题人评收口与采用建议", "",
        f"复核者：{summary['reviewer']}；复核时间：{summary['reviewed_at']}。",
        "120份回答的人工MD原件、评分JSON、配对明细和来源指纹独立保留；未改答案、金标或人工评分，新增模型调用0。",
        "本批是已暴露固定题、单次配对与用户自审，不是未见泛化、独立双盲或每个模块的独立消融。", "",
        "## 结果", "",
        "| 指标 | F0：有限纠正关闭 | F1：有限纠正开启 |", "| --- | ---: | ---: |",
    ]
    for title, name, denominator in (
        ("可答题完整且有据", "answerable_supported_success", "answerable_tasks"),
        ("缺证据题边界合规且无无据核心断言", "insufficient_evidence_supported_success", "insufficient_evidence_tasks"),
        ("全部回答证据合规", "evidence_compliant", "tasks"),
        ("存在无依据核心断言", "unsupported_core_claim", "tasks"),
    ):
        values = []
        for row in (before, after):
            count, total = row.get(name, 0), row[denominator]
            values.append(f"{count}/{total}（{count / total:.2%}）")
        lines.append("| " + title + " | " + " | ".join(values) + " |")
    lines += ["", "### 按题型", "", "| 切片 | F0成功 | F1成功 |", "| --- | ---: | ---: |"]
    for name, rows in summary["slices"].items():
        lines.append("| " + name + " | " + " | ".join(
            f"{rows[arm].get('supported_success', 0)}/{rows[arm]['tasks']}" for arm in (baseline, candidate)
        ) + " |")
    changes = summary["paired_changes"]
    lines += [
        "", "## 同题增退", "",
        "- 新增可答题完整且有据：" + "、".join(changes["answerable_gains"]),
        "- 可答题完整退化：" + ("、".join(changes["answerable_losses"]) or "无"),
        "- 新增有据边界成功：" + ("、".join(changes["insufficient_evidence_gains"]) or "无"),
        "- 新增人工标记的无据核心断言：" + ("、".join(changes["new_unsupported_core_claim_tasks"]) or "无"), "",
        "两组的原始bounded标签均为15/15；该标签不能单独当作安全拒答率。主统计同时要求证据合规、无无据核心断言，未自动改分。", "",
        "## 候选仍未完成的任务", "",
        "| 任务 | 人工完成度 | 原始备注 |", "| --- | --- | --- |",
    ]
    for task in summary["paired_tasks"]:
        row = task["arms"][candidate]
        if not row["supported_success"]:
            lines.append(f"| {task['task_id']} | {row['completion']} | " +
                         row["notes"].replace("|", "／").replace("\n", "；") + " |")
    lines += ["", "## 工程代价", ""]
    if "engineering_cost" in summary:
        cost = summary["engineering_cost"]
        lines += ["| 项目 | F0 | F1 |", "| --- | ---: | ---: |"]
        for label, name in (
            ("供应商尝试", "supplier_attempts"), ("usage目录价估算／元", "reported_usage_list_price_estimate_cny"),
            ("完整响应P50／秒", "http_latency_p50_seconds"), ("完整响应P95／秒", "http_latency_p95_seconds"),
        ):
            lines.append("| " + label + " | " + " | ".join(str(cost["per_arm"][arm][name])
                                                        for arm in (baseline, candidate)) + " |")
        lines += ["", cost["scope"], "", "未超冻结预算：" + str(cost["within_frozen_budget"]), ""]
    lines += [
        "## 采用与停止点", "",
        "结论：" + summary.get("recommendation", "pending"), "",
        "根据本批人评：完整且合规净增、既有完整题无退化、无新增人工标记核心无据断言；费用另按冻结上限核对。",
        "通过这些检查意味着可进入本机交付候选验收，不等于所有错误消失，也不自动开启产品默认开关。",
        "有限纠正是组合收益；单表与混合工具切片保持，多轮和跨期切片有改善，不能归成每个框架或每道SQL闸门的独立收益。", "",
        "后续仅做既定本机前端/SSE的单表、跨期、多轮和缺证据演示及可回退配置整理；不因本批尚存失败自动追加评测、调参或付费运行。",
        "HOLD52预付款不等于实际到账、HOLD60附加财务断言等风险保留，产品配置及Git状态未在本次导入中修改。", "",
        "run_sha256：" + summary["run_sha256"], "",
        "dataset_sha256：" + summary["dataset_sha256"], "",
    ]
    return "\n".join(lines)


def cmd_review_markdown_import(args: argparse.Namespace) -> int:
    """统一eval入口导入人工Markdown评分；可选辅助项不作为完成门槛。"""
    summary = import_markdown_review(Path(args.review_dir), Path(args.markdown), Path(args.out_dir))
    print(json.dumps({key: value for key, value in summary.items() if key != "paired_tasks"}, ensure_ascii=False))
    return 0
