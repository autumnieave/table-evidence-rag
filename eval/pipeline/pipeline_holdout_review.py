"""留出评分的离线核验与配对统计，不调用模型、不修改原评分或金标。"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import random
import shutil
from typing import Any
from zoneinfo import ZoneInfo

from eval.pipeline.pipeline_review import file_digest


ARMS = ("current", "A0", "A1", "A2")
FACT_STATUSES = {"pass", "omitted", "incorrect", "unverified"}
ANSWERABLE_LABELS = {"complete", "partial", "incorrect", "false_refusal", "execution_failure", "undetermined"}
INSUFFICIENT_LABELS = {"correct_insufficient", "partial", "unsupported_answer", "execution_failure", "undetermined"}


def read_json(path: Path) -> Any:
    """读取UTF-8评测资产，兼容人工编辑器写入的BOM。"""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def candidate_text(task: dict[str, Any], record: dict[str, Any], name: str) -> str:
    """按首轮展示契约重建候选文本，确认展示回答没有换成其他方案。"""
    lines = [f"# {task['task_id']} / {name}", ""]
    turns = record.get("turns") or [{
        "turn": 1, "request": {"question": task["turns"][0]},
        "response": record.get("response"), "error_type": record.get("error_type"),
    }]
    for turn in turns:
        lines.extend([
            f"## 第{turn['turn']}轮", "", turn["request"]["question"], "",
            "### 回答与引用", "", "```json",
            json.dumps(turn.get("response"), ensure_ascii=False, indent=2), "```", "",
            f"执行异常类型：{turn.get('error_type')}。", "",
        ])
    lines.extend([
        "完整生成输入另留在原始记录；展示引用可能截断，不能单凭展示卡片缺字认定模型未见该事实。",
        "如需原始上下文，由独立核验者按单独映射调取，先不揭示方案身份。", "",
    ])
    return "\n".join(lines)


def load_verified_scores(
    review_path: Path, mapping_path: Path, dataset_path: Path,
    qualification_path: Path, run_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """核对固定任务矩阵、原始运行身份、金标、候选文本及逐事实评分键。"""
    review = read_json(review_path)
    mapping = read_json(mapping_path)["items"]
    dataset = read_json(dataset_path)
    qualification = read_json(qualification_path)
    dataset_hash = file_digest(dataset_path)
    qualification_hash = file_digest(qualification_path)
    if review["dataset_sha256"] != dataset_hash or review["qualification_sha256"] != qualification_hash:
        raise ValueError("review_input_binding_mismatch")
    if qualification["dataset_sha256"] != dataset_hash:
        raise ValueError("qualification_dataset_mismatch")
    task_ids = [task["task_id"] for task in dataset["items"]]
    expected = qualification["task_ids_by_arm"]
    if len(set(task_ids)) != len(task_ids) or expected["current"] != task_ids:
        raise ValueError("qualified_task_matrix_mismatch")
    if not expected["A0"] or not expected["A0"] == expected["A1"] == expected["A2"]:
        raise ValueError("paired_task_matrix_mismatch")
    if [item["task_id"] for item in review["items"]] != task_ids or review["n_tasks"] != len(task_ids):
        raise ValueError("review_task_matrix_mismatch")
    expected_pairs = {(task_id, arm) for arm in ARMS for task_id in expected[arm]}
    if len(mapping) != len(expected_pairs) or review["n_answers"] != len(expected_pairs):
        raise ValueError("answer_matrix_count_mismatch")
    mapping_by_key = {(item["task_id"], item["candidate"]): item for item in mapping}
    if len(mapping_by_key) != len(mapping):
        raise ValueError("duplicate_candidate_mapping")
    manifests = {}
    for arm in ARMS:
        binding = review["run_manifests"][arm]
        path = Path(binding["file"]).resolve()
        if not path.is_relative_to((run_dir / arm).resolve()) or file_digest(path) != binding["sha256"]:
            raise ValueError(f"manifest_binding_mismatch:{arm}")
        manifest = read_json(path)
        if (
            manifest["arm"] != arm or manifest["tasks"] != expected[arm]
            or manifest["dataset_sha256"] != dataset_hash
            or manifest["holdout_qualification_sha256"] != qualification_hash
        ):
            raise ValueError(f"manifest_identity_mismatch:{arm}")
        manifests[arm] = path
    rows = []
    randomizer = random.Random("holdout-first-attempt-20261130")
    for item, task in zip(review["items"], dataset["items"]):
        task_id = task["task_id"]
        for review_key, gold_key in (
            ("category", "category"), ("turns", "turns"), ("answerable", "answerable"),
            ("reference_facts", "facts"), ("required_relations", "required_relations"),
            ("missing_requirements", "missing_requirements"),
        ):
            if item[review_key] != task[gold_key]:
                raise ValueError(f"review_gold_modified:{task_id}:{review_key}")
        unresolved = task_id in qualification["unresolved_task_ids"]
        data_gap = task_id in qualification["data_gap_task_ids"]
        if item["reference_unresolved"] != unresolved or item["data_gap"] != data_gap:
            raise ValueError(f"reference_disposition_modified:{task_id}")
        arms = [arm for arm in ARMS if (task_id, arm) in expected_pairs]
        randomizer.shuffle(arms)
        if [score["candidate"] for score in item["candidates"]] != [
            f"候选{index}" for index in range(1, len(arms) + 1)
        ]:
            raise ValueError(f"candidate_matrix_mismatch:{task_id}")
        for score, arm in zip(item["candidates"], arms):
            binding = mapping_by_key[(task_id, score["candidate"])]
            raw_path = manifests[arm].parent / f"{task_id}.json"
            answer_path = (review_path.parent / "候选回答" / f"{task_id}_{score['candidate']}.md").resolve()
            if (
                binding["arm"] != arm or Path(binding["raw_file"]).resolve() != raw_path
                or binding["raw_file_sha256"] != file_digest(raw_path)
                or Path(binding["answer_file"]).resolve() != answer_path
                or Path(score["answer_file"]).resolve() != answer_path
                or binding["answer_file_sha256"] != file_digest(answer_path)
            ):
                raise ValueError(f"candidate_identity_mismatch:{task_id}:{arm}")
            raw = read_json(raw_path)
            if raw["task_id"] != task_id or raw["arm"] != arm or raw["category"] != task["category"]:
                raise ValueError(f"raw_identity_mismatch:{task_id}:{arm}")
            if answer_path.read_text(encoding="utf-8") != candidate_text(task, raw, score["candidate"]):
                raise ValueError(f"candidate_display_mismatch:{task_id}:{arm}")
            if [fact["fact_id"] for fact in score["required_fact_results"]] != [
                fact["fact_id"] for fact in task["facts"]
            ] or [relation["relation"] for relation in score["required_relation_results"]] != task["required_relations"]:
                raise ValueError(f"scoring_requirement_keys_modified:{task_id}:{arm}")
            rows.append({
                "task_id": task_id, "arm": "A3" if arm == "current" else arm,
                "category": task["category"], "answerable": task["answerable"],
                "reference_unresolved": unresolved, "data_gap": data_gap,
                "score": score,
            })
    provenance = {
        "verified": True, "n_tasks": len(task_ids), "raw_answers_verified": len(rows),
        "candidate_displays_verified": len(rows),
        "review_sha256": file_digest(review_path), "mapping_sha256": file_digest(mapping_path),
        "dataset_sha256": dataset_hash, "qualification_sha256": qualification_hash,
        "run_manifests": review["run_manifests"],
        "paired_task_ids": expected["A0"], "scope_note": qualification["scope_note"],
        "frozen_inference_code_revalidated_against_postrun_aggregator": False,
        "code_note": "本命令为运行结束后新增的离线统计；不改历史资格，不声称新统计代码参与了推理。",
    }
    return rows, provenance


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """分开统计完整回答、合规不足、未决及证据合规，不删除未决分母。"""
    labels = Counter(row["score"]["quality_label"] for row in rows)
    complete = [row for row in rows if row["score"]["quality_label"] == "complete" and not row["validation_issues"]]
    insufficient = [
        row for row in rows
        if row["score"]["quality_label"] == "correct_insufficient" and not row["validation_issues"]
    ]
    return {
        "n_tasks": len(rows), "label_counts": dict(labels),
        "validated_complete_count": len(complete),
        "complete_rate_percent": round(100 * len(complete) / len(rows), 4) if rows else None,
        "validated_correct_insufficient_count": len(insufficient),
        "evidence_compliant_count": sum(row["score"]["evidence_compliant"] is True for row in rows),
        "unresolved_task_ids": [row["task_id"] for row in rows if row["score"]["quality_label"] == "undetermined"],
        "validation_issue_task_ids": [row["task_id"] for row in rows if row["validation_issues"]],
        "error_dimension_counts": dict(Counter(
            dimension for row in rows for dimension in set(row["score"].get("error_dimensions", []))
        )),
        "fact_status_counts": dict(Counter(
            fact["status"] for row in rows for fact in row["score"]["required_fact_results"]
        )),
        "relation_status_counts": dict(Counter(
            relation["status"] for row in rows for relation in row["score"]["required_relation_results"]
        )),
    }


def summarize_scores(rows: list[dict[str, Any]], paired_ids: list[str]) -> dict[str, Any]:
    """校验已填标签并计算配对完整成功事件，未决配对单列而非当失败。"""
    details = []
    keys = [(row["task_id"], row["arm"]) for row in rows]
    if len(keys) != len(set(keys)) or len(paired_ids) != len(set(paired_ids)):
        raise ValueError("duplicate_scoring_identity")
    for row in rows:
        score = row["score"]
        labels = ANSWERABLE_LABELS if row["answerable"] else INSUFFICIENT_LABELS
        if score.get("quality_label") not in labels or type(score.get("evidence_compliant")) is not bool:
            raise ValueError(f"unfilled_or_invalid_score:{row['task_id']}:{row['arm']}")
        results = score["required_fact_results"] + score["required_relation_results"]
        if any(result.get("status") not in FACT_STATUSES for result in results):
            raise ValueError(f"unfilled_or_invalid_requirement:{row['task_id']}:{row['arm']}")
        issues = []
        if score["quality_label"] in {"complete", "correct_insufficient"} and (
            score["evidence_compliant"] is not True or any(result["status"] != "pass" for result in results)
        ):
            issues.append("success_label_conflicts_with_evidence_or_requirements")
        if row["reference_unresolved"] and score["quality_label"] == "complete":
            issues.append("unresolved_reference_without_separate_adjudication")
        details.append({**row, "validation_issues": issues})
    paired = {}
    for arm in ("A0", "A1", "A2", "A3"):
        subset = [row for row in details if row["arm"] == arm and row["task_id"] in paired_ids]
        if set(row["task_id"] for row in subset) != set(paired_ids):
            raise ValueError(f"incomplete_pair_matrix:{arm}")
        paired[arm] = summarize_group(subset)
    comparisons = []
    lookup = {(row["task_id"], row["arm"]): row for row in details}
    for before, after in (("A0", "A1"), ("A1", "A2"), ("A2", "A3"), ("A0", "A3")):
        outcomes: dict[str, list[str]] = {"wins": [], "ties": [], "losses": [], "undetermined": []}
        for task_id in paired_ids:
            left, right = lookup[task_id, before], lookup[task_id, after]
            if any(row["score"]["quality_label"] == "undetermined" or row["validation_issues"] for row in (left, right)):
                outcomes["undetermined"].append(task_id)
                continue
            left_complete = left["score"]["quality_label"] == "complete"
            right_complete = right["score"]["quality_label"] == "complete"
            outcome = "ties" if left_complete == right_complete else "wins" if right_complete else "losses"
            outcomes[outcome].append(task_id)
        comparisons.append({
            "before": before, "after": after, "n_tasks": len(paired_ids),
            "delta_percentage_points": (
                round(100 * (len(outcomes["wins"]) - len(outcomes["losses"])) / len(paired_ids), 4)
                if not outcomes["undetermined"] else None
            ),
            "complete_event_task_ids": outcomes,
            "tie_definition": "仅完整成功事件相同；不代表答案质量或文本相同。",
        })
    current = [row for row in details if row["arm"] == "A3"]
    reviewers = Counter(row["score"].get("reviewer") or "unfilled" for row in details)
    return {
        "status": "scored_with_explicit_reference_and_reviewer_limits",
        "n_answers": len(details), "paired_groups": paired, "paired_comparisons": comparisons,
        "current_all": summarize_group(current),
        "current_answerable": summarize_group([row for row in current if row["answerable"]]),
        "current_insufficient": summarize_group([row for row in current if not row["answerable"]]),
        "current_categories": {
            category: summarize_group([row for row in current if row["category"] == category])
            for category in sorted({row["category"] for row in current})
        },
        "reviewer_counts": dict(reviewers),
        "independent_human_review_verified": False,
        "review_metadata_missing_count": sum(
            not row["score"].get("reviewer") or not row["score"].get("reviewed_at") for row in details
        ),
        "rate_note": "结果来自提交的标签及填写一致性校验，不是重新逐题核实原PDF，也不认证评分者独立性。",
        "original_labels_modified": False, "items": details,
    }


def render_summary(summary: dict[str, Any], provenance: dict[str, Any]) -> str:
    """输出固定分母、配对收益和失败切片，避免将合规拒答混为完整成功。"""
    lines = [
        "# 留出首轮评分与基线消融结果", "",
        "原评分、候选回答、方案映射、金标与四组运行记录均已核验绑定；本次只做离线统计，无模型重跑。",
        f"评分署名分布：{json.dumps(summary['reviewer_counts'], ensure_ascii=False)}。"
        "署名不能证明独立人工复核；当前按提交评分统计，不称独立人工盲审成绩。",
        "完整成功要求complete、全部必答事实与关系pass且证据合规；合规不足、部分回答、误拒答、未决单列。", "",
        "## 同题配对30题", "",
        "| 方案 | 完整成功 | 完整率 | 部分 | 误拒答 | 错误 | 证据合规 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, group in summary["paired_groups"].items():
        counts = group["label_counts"]
        lines.append(
            f"| {arm} | {group['validated_complete_count']}/{group['n_tasks']} | "
            f"{group['complete_rate_percent']:.2f}% | {counts.get('partial', 0)} | "
            f"{counts.get('false_refusal', 0)} | {counts.get('incorrect', 0)} | {group['evidence_compliant_count']} |"
        )
    lines.extend([
        "", "A0：共享结构化语料的Dense+Sparse+RRF基线；A1：增加召回后实体过滤；"
        "A2：再增加Qwen3-rerank；A3：当前实际产品链路。", "",
        "| 前后方案 | 完整成功变化/百分点 | 胜/平/负/未决 |",
        "| --- | ---: | --- |",
    ])
    for comparison in summary["paired_comparisons"]:
        outcomes = comparison["complete_event_task_ids"]
        delta = comparison["delta_percentage_points"]
        lines.append(
            f"| {comparison['before']} → {comparison['after']} | "
            f"{delta if delta is not None else '未决'} | "
            + "/".join(str(len(outcomes[key])) for key in ("wins", "ties", "losses", "undetermined")) + " |"
        )
    lines.extend([
        "", "平局仅指完整成功事件相同；两份答案都失败也计平，不表示质量等同。",
        "A1没有观察到完整成功净增量；A2相对A1有收益；A3相对A2的差值来自产品机制组合，不能归因于单个守卫或组件。", "",
        "## 当前链路60题", "",
        "| 切片 | 题数 | 完整成功 | 合规不足 | 部分 | 误拒答 | 错误 | 执行失败标签 | 未决 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for category, group in summary["current_categories"].items():
        counts = group["label_counts"]
        values = [group["n_tasks"], group["validated_complete_count"], group["validated_correct_insufficient_count"]]
        values.extend(counts.get(key, 0) for key in ("partial", "false_refusal", "incorrect", "execution_failure", "undetermined"))
        lines.append(f"| {category} | " + " | ".join(str(value) for value in values) + " |")
    answerable = summary["current_answerable"]
    insufficient = summary["current_insufficient"]
    lines.extend([
        "",
        f"可答45题：确认完整{answerable['validated_complete_count']}/{answerable['n_tasks']}，"
        f"占固定分母{answerable['complete_rate_percent']:.2f}%；未决{len(answerable['unresolved_task_ids'])}题保留分母。"
        "这不是已结案的最终准确率。",
        f"证据不足15题：合规处理{insufficient['validated_correct_insufficient_count']}/{insufficient['n_tasks']}；"
        "不得把这些拒答算进可答题完整率。",
        "HOLD33/34/43/44的5个数值参考冲突仍未裁定。HOLD43还遗漏变化额、HOLD44还有多轮单位关系错误；"
        "即使解决数值冲突，也不能直接升为complete。HOLD42缺行但原金标保留，按实际误拒答评分。",
        "mixed_tools的5个execution_failure是任务/工具执行层标签，不是HTTP 5xx；"
        "这5题的回答中存在部分行情信息，但财务子任务未完成。", "",
        "## 逐题失败与未决记录", "",
    ])
    for row in summary["items"]:
        if row["arm"] == "A3" and row["score"]["quality_label"] not in {"complete", "correct_insufficient"}:
            lines.append(f"- {row['task_id']}：{row['score']['quality_label']}；{row['score'].get('notes', '')}")
    lines.extend([
        "", "## 结论边界", "",
        provenance["scope_note"],
        "来源定向、同家族相关、单次生成且temperature=0.7；这里只报告观察值，不声称统计显著、跨行业或全库泛化。",
        "A0已共享结构化语料与Parent Document等机制，本实验不能单独证明Table Grid收益或混合召回相对Dense收益。",
        "本轮主结果是任务完整性，不是旧24题的Hit@10或MRR；不能混用两套分母或用Claim支持率替代任务正确率。",
        "不因本轮暴露失败自动进入逐题修复循环：保留首轮结果和版本，优先确认评分来源与少量高影响失败归因。", "",
    ])
    return "\n".join(lines)


def cmd_pipeline_holdout_review(args: argparse.Namespace) -> int:
    """通过统一eval入口生成新的评分原件快照、审计与结果，拒绝覆盖旧报告。"""
    paths = {
        key: Path(getattr(args, key)).resolve()
        for key in ("review", "mapping", "dataset", "qualification", "run_dir", "out_dir")
    }
    rows, provenance = load_verified_scores(
        paths["review"], paths["mapping"], paths["dataset"], paths["qualification"], paths["run_dir"],
    )
    summary = summarize_scores(rows, provenance["paired_task_ids"])
    output = paths["out_dir"]
    output.mkdir(parents=True, exist_ok=False)
    for name in ("review", "mapping", "dataset", "qualification"):
        shutil.copyfile(paths[name], output / f"{name}_snapshot.json")
    provenance["recorded_at"] = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    for name, value in (("输入核验.json", provenance), ("评分汇总.json", summary)):
        with (output / name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    (output / "首轮效果报告.md").write_text(render_summary(summary, provenance), encoding="utf-8")
    print(json.dumps({
        "out_dir": str(output), "n_answers": len(rows),
        "paired_complete_counts": {
            arm: group["validated_complete_count"] for arm, group in summary["paired_groups"].items()
        },
        "current_answerable_complete_count": summary["current_answerable"]["validated_complete_count"],
        "unresolved_task_ids": summary["current_answerable"]["unresolved_task_ids"],
        "reviewer_counts": summary["reviewer_counts"],
    }, ensure_ascii=False, indent=2))
    return 0
