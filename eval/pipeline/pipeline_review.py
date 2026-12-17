"""离线汇总人工评分，保留原标签并显式列出参考绑定与填写缺口。"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo


def file_digest(path: Path) -> str:
    """返回文件SHA256，用于绑定评分输入和运行原件。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_review(review: dict[str, Any]) -> dict[str, Any]:
    """统计人工标签；不改判、不推断未填写结论或未闭合的数值金标。"""
    items = review["items"]
    identifiers = [item["task_id"] for item in items]
    if len(identifiers) != len(set(identifiers)) or len(items) != review["n_tasks"]:
        raise ValueError("review_task_count_or_id_mismatch")
    labels: Counter[str] = Counter()
    slices: dict[str, Counter[str]] = {}
    evidence: Counter[str] = Counter()
    details = []
    for item in items:
        score = item["human_score"]
        label = score.get("quality_label")
        if label is not None and label not in item["allowed_quality_labels"]:
            raise ValueError(f"invalid_quality_label:{item['task_id']}")
        labels[label or "unfilled"] += 1
        slices.setdefault(item["category"], Counter())[label or "unfilled"] += 1
        compliant = score.get("evidence_compliant")
        if compliant is not None and not isinstance(compliant, bool):
            raise ValueError(f"invalid_evidence_label:{item['task_id']}")
        evidence[str(compliant).lower() if compliant is not None else "unknown"] += 1
        facts = score.get("required_fact_results") or []
        fact_ids = [fact["fact_id"] for fact in facts]
        if len(fact_ids) != len(set(fact_ids)):
            raise ValueError(f"duplicate_fact_score:{item['task_id']}")
        empty = []
        unresolved = []
        nonpassing = []
        for fact in facts:
            status = fact.get("status", fact.get("result"))
            if status not in {None, "pass", "omitted", "incorrect", "unverified"}:
                raise ValueError(f"invalid_fact_status:{item['task_id']}")
            if status is None:
                empty.append(fact["fact_id"])
            elif status == "unverified":
                unresolved.append(fact["fact_id"])
            elif status != "pass":
                nonpassing.append(fact["fact_id"])
        issues = []
        if label == "complete" and compliant is not True:
            issues.append("complete_without_confirmed_evidence")
        if label == "complete" and (empty or unresolved or nonpassing):
            issues.append("complete_with_unfilled_unverified_or_failed_facts")
        historical = item.get("original_dynamic_values_are_historical_only", False)
        if historical and score.get("new_reference_verified") is not True:
            issues.append("historical_numeric_reference_not_explicitly_rebound")
        if item.get("remaining_reference_gap"):
            issues.append("recorded_reference_gap_requires_disposition")
        details.append({
            "task_id": item["task_id"], "category": item["category"],
            "answerability": item["answerability"], "human_label": label,
            "evidence_compliant": compliant,
            "available_subtasks_completed": score.get("available_subtasks_completed"),
            "fact_status_counts": dict(Counter(
                fact.get("status", fact.get("result")) or "unfilled" for fact in facts
            )),
            "unfilled_fact_ids": empty, "unverified_fact_ids": unresolved,
            "nonpassing_fact_ids": nonpassing, "validation_issues": issues,
            "reference_gap": item.get("remaining_reference_gap"),
            "historical_numeric_reference": historical,
            "reviewer_missing": not bool(score.get("reviewer")),
            "reviewed_at_missing": not bool(score.get("reviewed_at")),
            "error_dimensions": score.get("error_dimensions") or [],
            "notes": score.get("notes", ""),
        })
    complete = [item for item in details if item["human_label"] == "complete"]
    return {
        "status": "labels_received_reference_validation_pending"
        if any(item["validation_issues"] for item in details) else "labels_received",
        "n_tasks": len(items), "labels_filled": len(items) - labels["unfilled"],
        "human_label_counts": dict(labels), "evidence_label_counts": dict(evidence),
        "category_label_counts": {key: dict(value) for key, value in slices.items()},
        "declared_complete_task_ids": [item["task_id"] for item in complete],
        "complete_with_validation_issues": [
            item["task_id"] for item in complete if item["validation_issues"]
        ],
        "formal_task_success_rate": None,
        "fact_level_accuracy": None,
        "rate_note": "人工整题标签与正式协议确认分开；历史数值不能混入当前逐事实准确率，缺口不删分母。",
        "metadata_note": "评分文件顶层pending与计数可能为旧模板值；按逐题字段统计，不覆盖原件或补造复核时间。",
        "items": details,
    }


def verify_inputs(review: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    """核对评分文件绑定的所有输入以及嵌入回答与原始运行的一致性。"""
    checked = {}
    for name, record in review["input_files"].items():
        path = Path(record["path"])
        checked[name] = path.is_file() and file_digest(path) == record["sha256"]
    manifest = run_dir / "run_manifest.json"
    checked["run_manifest"] = (
        manifest.is_file() and file_digest(manifest) == review["run_manifest_sha256"]
    )
    for item in review["items"]:
        path = run_dir / f"{item['task_id']}.json"
        original = json.loads(path.read_text(encoding="utf-8-sig"))
        checked[item["task_id"]] = (
            original["task_id"] == item["task_id"] and original["turns"] == item["turns"]
        )
    if not all(checked.values()):
        raise ValueError("review_provenance_mismatch:" + ",".join(
            key for key, valid in checked.items() if not valid
        ))
    return {"verified": True, "checks": checked}


def render_summary(summary: dict[str, Any]) -> str:
    """生成带固定分母和未决项的报告，不把局部标签改写成最终成功率。"""
    counts = summary["human_label_counts"]
    lines = [
        "# 开发20题人工评分汇总", "",
        f"收到{summary['labels_filled']}/{summary['n_tasks']}题整题评分；保留人工原标签，不自动改判。", "",
        "| 人工标签 | 题数 |", "| --- | ---: |",
        *[f"| {label} | {number} |" for label, number in counts.items()], "",
        "complete、partial和correct_insufficient分开，不将有边界拒答当成完整答题。当前是开发集诊断，不能写为留出泛化成绩。", "",
        "## 参考绑定与填写待确认", "",
        "原评分材料同时展示旧事实与新快照候选，容易误按旧事实ID逐项打勾。此处保留评分原件，单独指出冲突；不为此重跑模型或修业务。", "",
    ]
    for item in summary["items"]:
        if item["validation_issues"] or item["unfilled_fact_ids"]:
            lines.extend([
                f"- **{item['task_id']}**：人工标签={item['human_label']}；"
                f"校验提示={', '.join(item['validation_issues']) or '无'}；"
                f"未填事实={', '.join(item['unfilled_fact_ids']) or '无'}。"
            ])
    lines.extend([
        "", "DEV10：旧参考是65家公司中的10家，新回答是73家公司中的14家。请区分核对新结果与给旧名单打勾，不要求这一步补抽全库。",
        "DEV11：旧分组8/42/15与当前候选9/48/16不能混用；当前跨期合并范围认证仍未闭合。人工complete原样保留，但正式完整成功待裁定，可作为未决或失败随版本冻结。",
        "DEV13：新旧毛利率有细小精度差，按既定0.01个百分点分别比较数值及变化，不因末位不同判错；同时确认H1背景、展望与Q3原因边界。新参考确认字段仍为空。",
        "DEV19：旧65/64及均值是历史参考，不要求新73家回答复现它们；保留人工partial与目标66家名单未知的边界。四条旧事实不应直接当当前遗漏或错误。", "",
        "DEV14缺reviewer，20题reviewed_at均为空，属于追溯信息待补，不自动改变答案质量标签。", "",
        "## 已观察到的失败", "",
    ])
    for item in summary["items"]:
        if item["human_label"] == "partial":
            lines.append(f"- {item['task_id']}：{'；'.join(item['error_dimensions']) or item['notes']}")
    lines.extend([
        "", "## 下一步", "",
        "DEV01–DEV06当前方案均人工评为complete，可以复用这6份原评分。A0/A1/A2共18份新答案尚待评分；未评分前不计算过滤、精排或总体增益。",
        "集中裁定以上参考绑定，不重新审核全部20题，不启动逐题业务修复；随后汇总配对差值，保留已知失败冻结版本，再执行既定留出评测。", "",
    ])
    return "\n".join(lines)


def cmd_pipeline_review(args: argparse.Namespace) -> int:
    """通过统一eval入口离线生成新汇总目录，原人工评分文件保持不变。"""
    review_path = Path(args.review).resolve()
    source = review_path.read_bytes()
    review = json.loads(source.decode("utf-8-sig"))
    run_dir = Path(args.run_dir).resolve()
    provenance = verify_inputs(review, run_dir)
    summary = summarize_review(review)
    output = Path(args.out_dir).resolve()
    if output.exists():
        raise FileExistsError("review_output_already_exists")
    output.mkdir(parents=True)
    summary.update({
        "aggregated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "source_review": str(review_path),
        "source_review_sha256": hashlib.sha256(source).hexdigest(),
        "provenance": provenance, "source_review_edited": False,
    })
    (output / "人工评分原件快照.json").write_bytes(source)
    (output / "人工评分核验汇总.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    (output / "开发20题人评汇总.md").write_text(render_summary(summary), encoding="utf-8")
    carryover = []
    for item in review["items"]:
        if item["task_id"] in {f"DEV{number:02}" for number in range(1, 7)}:
            raw = run_dir / f"{item['task_id']}.json"
            carryover.append({
                "task_id": item["task_id"], "arm": "A3", "raw_file": str(raw),
                "raw_file_sha256": file_digest(raw), "human_score": item["human_score"],
            })
    (output / "A3开发6题已评分_复用记录.json").write_text(json.dumps({
        "source_review_sha256": summary["source_review_sha256"],
        "items": carryover, "paired_review_modified": False,
        "note": "原回答哈希与配对映射一致时复用；不覆盖盲化评分表或提前揭示候选组名。",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if review_path.read_bytes() != source:
        raise ValueError("review_changed_during_aggregation")
    print(json.dumps({
        "labels_filled": summary["labels_filled"],
        "human_label_counts": summary["human_label_counts"],
        "complete_with_validation_issues": summary["complete_with_validation_issues"],
        "formal_task_success_rate": None, "output": str(output),
    }, ensure_ascii=False, indent=2))
    return 0
