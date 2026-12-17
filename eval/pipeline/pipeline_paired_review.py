"""开发配对人评汇总：验证候选身份，原标签与来源争议分开记录。"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from eval.pipeline.pipeline_review import file_digest


ARMS = ("A0", "A1", "A2", "A3")
TASK_IDS = tuple(f"DEV{number:02}" for number in range(1, 7))


def read_json(path: Path) -> Any:
    """读取本地评分或运行记录，无网络调用。"""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def summarize_pairs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """按固定六题分母汇总原标签；胜平负仅比较完整且证据合规这一事件。"""
    expected = {(task_id, arm) for task_id in TASK_IDS for arm in ARMS}
    actual = [(row["task_id"], row["arm"]) for row in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("paired_task_arm_matrix_incomplete_or_duplicate")
    allowed = {"complete", "partial", "incorrect", "false_refusal", "execution_failure", "undetermined"}
    for row in rows:
        score = row["score"]
        if score.get("quality_label") not in allowed:
            raise ValueError("paired_quality_label_invalid_or_unfilled")
        if score.get("evidence_compliant") is not None and not isinstance(score["evidence_compliant"], bool):
            raise ValueError("paired_evidence_label_invalid")
        facts = score["required_fact_results"]
        if any(fact.get("status", fact.get("result")) not in {
            "pass", "omitted", "incorrect", "unverified",
        } for fact in facts):
            raise ValueError("paired_fact_result_invalid_or_unfilled")
        if score["quality_label"] == "complete" and (
            score.get("evidence_compliant") is not True or any(
                fact.get("status", fact.get("result")) != "pass" for fact in facts
            )
        ):
            raise ValueError("paired_complete_inconsistent_with_evidence_or_facts")
    lookup = {(row["task_id"], row["arm"]): row for row in rows}

    def complete(row: dict[str, Any]) -> bool:
        return row["score"]["quality_label"] == "complete" and row["score"]["evidence_compliant"] is True

    arms = []
    for arm in ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        count = sum(complete(row) for row in selected)
        arms.append({
            "arm": arm, "n_tasks": len(TASK_IDS), "complete_count": count,
            "recorded_complete_rate_pct": round(100 * count / len(TASK_IDS), 4),
            "label_counts": dict(Counter(row["score"]["quality_label"] for row in selected)),
            "evidence_confirmed_count": sum(row["score"].get("evidence_compliant") is True for row in selected),
            "reviewer_missing_count": sum(not row["score"].get("reviewer") for row in selected),
            "reviewed_at_missing_count": sum(not row["score"].get("reviewed_at") for row in selected),
        })
    comparisons = []
    for baseline, treatment in (("A0", "A1"), ("A1", "A2"), ("A2", "A3"), ("A0", "A3")):
        delta = [
            int(complete(lookup[(task_id, treatment)])) - int(complete(lookup[(task_id, baseline)]))
            for task_id in TASK_IDS
        ]
        comparisons.append({
            "baseline": baseline, "treatment": treatment,
            "complete_event_wins": delta.count(1), "complete_event_ties": delta.count(0),
            "complete_event_losses": delta.count(-1),
            "recorded_delta_percentage_points": round(sum(delta) * 100 / len(TASK_IDS), 4),
            "undetermined_task_ids": [
                task_id for task_id in TASK_IDS if any(
                    lookup[(task_id, arm)]["score"]["quality_label"] == "undetermined"
                    for arm in (baseline, treatment)
                )
            ],
        })
    return {
        "scope": "six_development_single_table_tasks_only",
        "n_tasks": len(TASK_IDS), "n_answers": len(rows),
        "arms": arms, "comparisons": comparisons, "items": rows,
        "tie_definition": "same_complete_event_only_not_equal_answer_quality",
        "formal_generalization_rate": None,
        "independent_component_causal_gain": None,
    }


def load_verified_pairs(
    review_path: Path, run_dir: Path, carryover_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """绑定新增评分、原24份候选模板、映射及A3原评分和回答哈希。"""
    review = read_json(review_path)
    original_path = run_dir / "配对人工评分" / "配对人工评分表.json"
    if file_digest(original_path) != review["source_paired_review_sha256"]:
        raise ValueError("paired_original_template_changed")
    original = read_json(original_path)
    originals = {item["task_id"]: item for item in original["items"]}
    if (
        len(review["items"]) != len(TASK_IDS)
        or {item["task_id"] for item in review["items"]} != set(TASK_IDS)
    ):
        raise ValueError("paired_review_task_set_changed")
    mapping_path = run_dir / "评分完成后再看_候选组名映射.json"
    mapping = read_json(mapping_path)["items"]
    identity = {(item["task_id"], item["candidate"]): item for item in mapping}
    if len(identity) != 24 or {
        (item["task_id"], item["arm"]) for item in mapping
    } != {(task_id, arm) for task_id in TASK_IDS for arm in ARMS}:
        raise ValueError("paired_mapping_invalid")
    for item in mapping:
        raw_path = Path(item["raw_file"])
        if file_digest(raw_path) != item["raw_file_sha256"]:
            raise ValueError("paired_raw_answer_changed")
        raw = read_json(raw_path)
        expected_arm = "current" if item["arm"] == "A3" else item["arm"]
        if raw["task_id"] != item["task_id"] or raw["arm"] != expected_arm:
            raise ValueError("paired_raw_identity_mismatch")
    carryover = read_json(carryover_path)
    original_scores_path = carryover_path.parent / "人工评分原件快照.json"
    if file_digest(original_scores_path) != carryover["source_review_sha256"]:
        raise ValueError("a3_original_score_snapshot_changed")
    original_scores = {
        item["task_id"]: item["human_score"] for item in read_json(original_scores_path)["items"]
    }
    rows = []
    for item in review["items"]:
        template = originals[item["task_id"]]
        for field in ("question", "required_elements", "reference_facts"):
            if item[field] != template[field]:
                raise ValueError("paired_review_question_or_gold_changed")
        expected_candidates = {
            candidate["candidate"] for candidate in template["candidates"]
            if identity[(item["task_id"], candidate["candidate"])]["arm"] != "A3"
        }
        candidates = [candidate["candidate"] for candidate in item["candidates"]]
        if len(candidates) != 3 or set(candidates) != expected_candidates:
            raise ValueError("paired_review_candidate_set_changed")
        fact_ids = {fact["fact_id"] for fact in item["reference_facts"]}
        for candidate in item["candidates"]:
            name = candidate["candidate"]
            template_candidate = next(
                entry for entry in template["candidates"] if entry["candidate"] == name
            )
            answer = (original_path.parent / template_candidate["answer_file"]).resolve()
            if Path(candidate["answer_file"]).resolve() != answer:
                raise ValueError("paired_review_candidate_answer_path_changed")
            scored_ids = [fact["fact_id"] for fact in candidate["required_fact_results"]]
            if len(scored_ids) != len(set(scored_ids)) or set(scored_ids) != fact_ids:
                raise ValueError("paired_review_fact_set_changed")
            binding = identity[(item["task_id"], name)]
            rows.append({
                "task_id": item["task_id"], "arm": binding["arm"], "candidate": name,
                "raw_file": binding["raw_file"], "raw_file_sha256": binding["raw_file_sha256"],
                "score": deepcopy(candidate),
            })
    if len(carryover["items"]) != 6:
        raise ValueError("a3_carryover_count_changed")
    for item in carryover["items"]:
        binding = next(
            entry for entry in mapping
            if entry["task_id"] == item["task_id"] and entry["arm"] == "A3"
        )
        if (
            item["raw_file_sha256"] != binding["raw_file_sha256"]
            or item["human_score"] != original_scores[item["task_id"]]
        ):
            raise ValueError("a3_carryover_score_or_answer_changed")
        rows.append({
            "task_id": item["task_id"], "arm": "A3", "candidate": binding["candidate"],
            "raw_file": binding["raw_file"], "raw_file_sha256": binding["raw_file_sha256"],
            "score": deepcopy(item["human_score"]),
        })
    return rows, {
        "new_scores_sha256": file_digest(review_path),
        "original_template_sha256": file_digest(original_path),
        "mapping_sha256": file_digest(mapping_path),
        "a3_carryover_sha256": file_digest(carryover_path),
        "raw_answers_verified": len(mapping), "question_and_gold_unchanged": True,
    }


def collect_forecast_dispute(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """保存DEV05各组实际生成输入中的预测原文，标注固定单来源评分争议。"""
    excerpts = []
    for row in rows:
        if row["task_id"] != "DEV05" or row["arm"] == "A3":
            continue
        result = read_json(Path(row["raw_file"]))
        contexts = result.get("generation_contexts") or []
        matches = [
            context for context in contexts if "307/338/373" in context and "11" in context
        ]
        excerpts.append({
            "arm": row["arm"], "raw_file_sha256": row["raw_file_sha256"],
            "matching_generation_contexts": matches,
            "source_proof": "actual_model_input_not_only_truncated_display_card",
            "original_human_label": row["score"]["quality_label"],
        })
    return {
        "task_id": "DEV05", "status": "human_adjudication_pending",
        "question_scope": "问题未点名唯一报告；原规则允许核实其他合法来源。",
        "issue": "引用展示在307处截断，但真实生成上下文包含307/338/373亿元及同比11/10/10%。不能仅按展示截断或不同于另一报告预测判错。",
        "independent_pdf_verification": "not_newly_performed_in_this_aggregation",
        "evidence": excerpts,
        "human_labels_overwritten": False,
        "counterfactual_not_score": {
            "assumption": "仅当人工确认DEV05三份回答在既定规则下均完整且证据合规",
            "complete_counts": {"A0": 1, "A1": 1, "A2": 3, "A3": 6},
            "denominator_per_arm": 6,
        },
    }


def apply_source_adjudication(
    rows: list[dict[str, Any]], decision: dict[str, Any], provenance: dict[str, Any],
) -> list[dict[str, Any]]:
    """应用绑定原件的DEV05来源裁定，保留录入评分且不扩展到其他题。"""
    if (
        decision.get("decision") != "accept_actual_cited_forecast"
        or decision.get("user_statement") != "接受，然后做什么"
        or decision.get("bound_provenance") != provenance
    ):
        raise ValueError("adjudication_decision_or_provenance_mismatch")
    entries = decision.get("items", [])
    identities = [(item["task_id"], item["arm"]) for item in entries]
    expected = {("DEV05", arm) for arm in ARMS[:-1]}
    if len(identities) != 3 or set(identities) != expected:
        raise ValueError("adjudication_scope_must_be_dev05_three_arms")
    revised = deepcopy(rows)
    for item in entries:
        row = next(
            row for row in revised
            if (row["task_id"], row["arm"]) == (item["task_id"], item["arm"])
        )
        if (
            row["score"] != item["original_score"]
            or row["raw_file_sha256"] != item["raw_file_sha256"]
            or file_digest(Path(row["raw_file"])) != item["raw_file_sha256"]
        ):
            raise ValueError("adjudication_original_score_or_answer_mismatch")
        contexts = read_json(Path(row["raw_file"])).get("generation_contexts", [])
        evidence = item.get("verified_generation_context")
        if (
            not evidence or evidence not in contexts
            or not all(token in evidence for token in (
                "华润三九", "中医药健康引领者", "2025-2027",
                "307/338/373", "亿元", "同比", "11",
            ))
        ):
            raise ValueError("adjudication_actual_context_not_verified")
        facts = row["score"]["required_fact_results"]
        if len(facts) != 2 or {fact["fact_id"] for fact in facts} != set(item["accepted_fact_ids"]):
            raise ValueError("adjudication_fact_scope_mismatch")
        row["recorded_score"] = deepcopy(row["score"])
        row["score"]["quality_label"] = "complete"
        row["score"]["evidence_compliant"] = True
        row["score"]["error_dimensions"] = []
        row["score"]["notes"] = "按实际引用研报及预测版本裁定；307亿元=30700百万元、同比11%，原评分与理由保留在recorded_score。"
        for fact in facts:
            fact["status" if "status" in fact else "result"] = "pass"
            fact["notes"] = "来源裁定：实际生成输入包含该预测事实，不要求匹配另一研报预测。"
        row["adjudication"] = {
            "decision": decision["decision"],
            "basis": "user_accepted_source_rule_and_assistant_checked_actual_generation_input",
            "independent_pdf_verification": False,
            "original_notes_preserved_in_recorded_score": True,
        }
    summarize_pairs(revised)
    return revised


def render_pairs(summary: dict[str, Any], dispute: dict[str, Any]) -> str:
    """报告原标签口径、配对差值及未决来源，不发布最终或泛化结论。"""
    adjudicated = dispute["status"] == "source_rule_accepted_context_checked"
    lines = [
        "# 开发6题配对人评结果", "",
        "18份新增回答均已填写，A3复用6份原20题评分；共24份回答原件哈希核对通过。",
        (
            "下表为追加来源裁定后的有效开发评分。原标签另存，用户接受按实际引用来源评分；两项事实由助手核对真实生成输入，本轮未新增PDF人工核验。"
            if adjudicated else
            "下表是录入标签口径的暂定统计。DEV05存在合法来源与单一金标冲突，未改判；不能直接作为对外报告的正式增益。"
        ), "",
        "| 方案 | 完整且证据合规 | 误拒答 | 错误 | 部分 | 开发完整率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in summary["arms"]:
        counts = arm["label_counts"]
        lines.append(
            f"| {arm['arm']} | {arm['complete_count']}/6 | {counts.get('false_refusal', 0)} | "
            f"{counts.get('incorrect', 0)} | {counts.get('partial', 0)} | "
            f"{arm['recorded_complete_rate_pct']:.2f}% |"
        )
    lines.extend([
        "", "A0=基本混合RAG；A1=加召回后实体过滤；A2=再加Qwen精排；A3=当前产品全部机制。", "",
        "## 逐题标签", "", "| 题目 | A0 | A1 | A2 | A3 |", "| --- | --- | --- | --- | --- |",
    ])
    lookup = {(row["task_id"], row["arm"]): row for row in summary["items"]}
    for task_id in TASK_IDS:
        lines.append("| " + task_id + " | " + " | ".join(
            lookup[(task_id, arm)]["score"]["quality_label"] for arm in ARMS
        ) + " |")
    lines.extend([
        "", "## 配对差值" + ("（追加来源裁定）" if adjudicated else "（录入标签口径）"), "",
        "| 比较 | 完整成功率差/百分点 | 胜 | 平 | 负 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for comparison in summary["comparisons"]:
        lines.append(
            f"| {comparison['treatment']}−{comparison['baseline']} | "
            f"{comparison['recorded_delta_percentage_points']:+.2f} | "
            f"{comparison['complete_event_wins']} | {comparison['complete_event_ties']} | "
            f"{comparison['complete_event_losses']} |"
        )
    lines.extend([
        "", "平局只表示两组完整成功事件相同，不能说明答案质量、错误严重程度或证据合规完全相同。",
        "本批A1没有新增完整成功，不能把移除异公司候选的数量说成答题提升；A2新增DEV01、DEV04两题完整回答。A3−A2包含补召回、点查直出、问题解析等组合差异，不拆成某一个组件的独立贡献。", "",
        "## DEV05评分争议", "", dispute["issue"], "",
        "原问题询问华润三九2025年收入预测与同比，未指定唯一报告。另一来源的307亿元、11%不能仅因不同于30828.99百万元、11.63%而自动判错。需核对该来源的主体、年份对应、单位与预测标记；原人工标签保留。",
        (
            "用户已接受来源规则，依据实际生成上下文追加裁定DEV05三份回答为完整且证据合规；有效完整数为1/1/3/6。原录入标签0/0/2/6与原评分均保留，不将接受规则描述成重新逐项核过PDF。"
            if adjudicated else
            "如果仅此题三份新答案经人工确认均完整，则A0/A1/A2/A3完整数为1/1/3/6；这是假设敏感性分析，不是新的评分。"
        ), "",
        "## 解释边界与收尾", "",
        "只覆盖6道单表开发题，且生成temperature=0.7、每组每题一次。A3的6/6不能外推60题留出，更不能证明每个模块普遍提升。无新网络调用、不重跑模型、不改业务或原评分。",
        "候选在各组初始输入一致、A1/A2过滤后也一致的既有核验仍保留；过滤错误剔除率没有独立相关性标签，保持未知。",
        "18份新评分的reviewer与reviewed_at未填，按用户本轮明确告知记录接收时间，不能补造实际复核时间。",
        "原20题DEV10/11/13参考绑定尚未修改，DEV11-F137仍为空；本轮“填好了”不能推断这些具体裁定已完成。DEV19继续保留部分回答和66家名单未知。",
        (
            "下一步冻结业务候选版本，保留原20题未决参考；只读核对留出评分绑定与显式运行资格，随后执行既定60题与30题配对。不再重跑开发或因普通失败修改业务。"
            if adjudicated else
            "下一步集中裁定DEV05来源争议及原20题少量参考绑定；可把未决计入冻结时的已知缺口，不因此启动新一轮开发题修复。"
        ), "",
    ])
    return "\n".join(lines)


def cmd_pipeline_paired_review(args: argparse.Namespace) -> int:
    """在统一eval入口只读核验评分，写新输出并保留全部评分原件。"""
    review_path = Path(args.review).resolve()
    carryover_path = Path(args.a3_scores).resolve()
    run_dir = Path(args.run_dir).resolve()
    source = review_path.read_bytes()
    rows, provenance = load_verified_pairs(review_path, run_dir, carryover_path)
    recorded_summary = summarize_pairs(rows)
    dispute = collect_forecast_dispute(rows)
    decision_path = getattr(args, "adjudication", "")
    if decision_path:
        decision = read_json(Path(decision_path))
        rows = apply_source_adjudication(rows, decision, provenance)
        dispute["status"] = "source_rule_accepted_context_checked"
        dispute.pop("counterfactual_not_score")
    summary = summarize_pairs(rows)
    summary.update({
        "aggregated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "provenance": provenance, "human_scores_modified": False,
        "status": "development_scores_adjudicated" if decision_path else "recorded_labels_complete_source_adjudication_pending",
        "effective_labels_adjudicated": bool(decision_path),
        "recorded_label_arms": recorded_summary["arms"],
        "publishable_final_gain": None, "source_disputes": [] if decision_path else ["DEV05"],
    })
    output = Path(args.out_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "新增18份评分原件快照.json").write_bytes(source)
    (output / "A3评分复用原件快照.json").write_bytes(carryover_path.read_bytes())
    if decision_path:
        (output / "DEV05来源追加裁定.json").write_bytes(Path(decision_path).read_bytes())
        summary["provenance"]["adjudication_sha256"] = file_digest(Path(decision_path))
    for name, value in (
        ("配对人评汇总.json", summary), ("DEV05来源争议证据.json", dispute),
    ):
        (output / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
    (output / "开发6题配对人评结果.md").write_text(render_pairs(summary, dispute), encoding="utf-8")
    if review_path.read_bytes() != source:
        raise ValueError("paired_review_changed_during_aggregation")
    print(json.dumps({
        "arms": summary["arms"], "comparisons": summary["comparisons"],
        "source_disputes": summary["source_disputes"], "output": str(output),
    }, ensure_ascii=False, indent=2))
    return 0
