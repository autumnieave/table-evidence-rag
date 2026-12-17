"""求职专项第一阶段：只读整理旧证据与开发题，不调用模型或改写历史原件。"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
from typing import Any, Sequence
from zoneinfo import ZoneInfo

from eval.agent.agent_protocol import agent_public_tasks
from eval.benchmark_assets import file_sha256, table_blocks
from eval.pipeline.pipeline_benchmark import read_json, write_json


ROOT = Path(__file__).resolve().parents[2]
OLD_DATA = Path("训练结果数据/评测计划_20261126")
FINAL_RUN = Path("训练结果数据/最终整合比较_20261208")
RETRIEVAL_DATA = Path("训练结果数据/evidence_20261103")
DEVELOPMENT_IDS = (
    "HOLD01", "HOLD04", "HOLD08", "HOLD12",
    "HOLD16", "HOLD20", "HOLD24", "HOLD29", "HOLD30",
    "HOLD31", "HOLD33", "HOLD35", "HOLD36", "HOLD38", "HOLD40",
    "HOLD41", "HOLD44", "HOLD46", "HOLD52", "HOLD60",
)
PLANNER_CLASSES = {
    "A0": "AgentPlanner", "A1": "LangGraphPlanner",
    "A2": "LangGraphMultiAgentPlanner", "A3": "LangGraphMultiAgentPlanner",
    "A4": "LangGraphMultiAgentPlanner",
}


def table_ranking_metrics(
    ranked_ids: Sequence[str], gold_ids: Sequence[str], k: int = 10,
) -> dict[str, Any]:
    """按单张原表去重计分；分母为全部金标表，而不是已召回表数。"""
    if k <= 0 or not gold_ids or any(not isinstance(item, str) or not item for item in (*ranked_ids, *gold_ids)):
        raise ValueError("invalid_table_ranking")
    gold = set(gold_ids)
    ordered = list(dict.fromkeys(ranked_ids))[:k]
    hits = sum(identifier in gold for identifier in ordered)
    first = next((rank for rank, identifier in enumerate(ordered, 1) if identifier in gold), None)
    return {
        "gold_tables": len(gold), "hit_tables": hits, "recall": hits / len(gold),
        "hit": int(hits > 0), "all_tables_hit": hits == len(gold),
        "first_gold_rank": first, "reciprocal_rank": 1 / first if first else 0.0,
    }


def validate_execution_records(
    schedule: Sequence[dict[str, Any]], records: Sequence[dict[str, Any]],
) -> list[str]:
    """检查任务完整性与实际路径；错误任务保留分母，不以配置声明代替执行类。"""
    expected = {(item["task_id"], item["arm"]) for item in schedule}
    errors = []
    if len(expected) != len(schedule):
        errors.append("duplicate_schedule")
    seen = set()
    for record in records:
        key = (record["task_id"], record["arm"])
        if key in seen:
            errors.append("duplicate_record")
        seen.add(key)
        if key not in expected:
            errors.append("unexpected_record")
        if record.get("cache_hit") is not False:
            errors.append("cache_not_verified_off")
        if record.get("status") not in {"completed", "failed", "budget_not_started"}:
            errors.append("missing_terminal_status")
        if record.get("status") == "completed":
            allowed = PLANNER_CLASSES.get(record["arm"])
            if not allowed or record.get("actual_planner_class") != allowed or record.get("fallback_reason"):
                errors.append("backend_fallback_or_unverified")
    if expected - seen:
        errors.append("missing_record")
    return sorted(set(errors))


def check_next_task_budget(
    budget: dict[str, Any], spent: str, attempts: int, reserve: str, reserved_attempts: int,
) -> None:
    """只检验本批批准的双上限；剩余预算不足以覆盖整题时拒绝启动。"""
    try:
        cap = Decimal(str(budget.get("max_cost_cny")))
        amounts = [cap, Decimal(spent), Decimal(reserve)]
        limit = budget.get("max_provider_attempts")
        if (
            budget.get("approved") is not True
            or budget.get("batch_id") != "optimization_20261215"
            or not all(amount.is_finite() for amount in amounts)
            or cap <= 0 or amounts[1] < 0 or amounts[2] <= 0
            or any(type(value) is not int for value in (limit, attempts, reserved_attempts))
            or limit <= 0 or attempts < 0 or reserved_attempts <= 0
        ):
            raise ValueError("new_batch_budget_not_approved")
    except (ArithmeticError, TypeError, ValueError) as exc:
        raise ValueError("new_batch_budget_not_approved") from exc
    if amounts[1] + amounts[2] > cap or attempts + reserved_attempts > limit:
        raise ValueError("insufficient_budget_for_next_task")


def verify_public_tasks(tasks: Sequence[dict[str, Any]]) -> None:
    """拒绝公开任务携带金标、来源或额外字段，公开输入只保留请求与主切片。"""
    allowed = {"task_id", "category", "turns", "mode", "endpoint"}
    seen = set()
    for task in tasks:
        if set(task) - allowed:
            raise ValueError("gold_or_metadata_leakage")
        if (
            not isinstance(task.get("task_id"), str) or not task["task_id"]
            or task["task_id"] in seen or task.get("mode") != "agent"
            or task.get("endpoint") != "/chat" or not isinstance(task.get("turns"), list)
            or not task["turns"] or any(not isinstance(turn, str) or not turn.strip() for turn in task["turns"])
        ):
            raise ValueError("invalid_public_task")
        seen.add(task["task_id"])


def _name(path: str) -> str:
    return re.sub(r"\s+", "", Path(path.replace("\\", "/")).stem).casefold()


def source_shortlist(
    exposure: dict[str, Any], later_sources: dict[str, Any], root: Path,
) -> dict[str, Any]:
    """扣除已进入旧留出集的来源；未找到暴露记录仍不认证为独立未见。"""
    later = {_name(item["markdown_path"]) for item in later_sources["sources"]}
    candidates = []
    previously_low = []
    for group in exposure["exact_byte_groups"]:
        if group["status"] != "scan_catalog_or_repository_only_requires_review":
            continue
        previously_low.append(group)
        path = group["paths"][0]
        if _name(path) in later:
            continue
        current = root / path
        matching_pdf = sorted((root / "data_corpus").rglob(current.stem + ".pdf"))
        candidates.append({
            "markdown_path": path, "exists": current.is_file(),
            "historical_sha256": group["sha256"],
            "current_sha256": file_sha256(current) if current.is_file() else None,
            "pdf_paths": [str(item.relative_to(root)) for item in matching_pdf],
            "source_isolation_status": "requires_post_20261126_exposure_and_family_review",
            "human_confirmation": None,
        })
    return {
        "historical_cutoff": "2026-11-26", "historically_low_exposure": len(previously_low),
        "subsequently_used_in_old_60": len(previously_low) - len(candidates),
        "remaining_candidates": candidates, "certified_unseen_documents": 0,
        "limits": [
            "只完成旧暴露登记与旧60题来源清单的交叉扣除，不等于重新扫描全部后续调用。",
            "候选须继续核查后续真实输入、报告家族、相似问法及PDF；未找到记录不能证明从未使用。",
            "不把全库索引或结构体检自动等同于问题答案曝光，也不把候选召回当独立金标曝光。",
        ],
    }


def _retrieval_development(root: Path) -> dict[str, Any]:
    blind = read_json(root / RETRIEVAL_DATA / "blind_set_v1.json")
    selected = random.Random(20261215).sample(blind["items"], 20)
    documents: dict[str, list[Path]] = {}
    for path in (root / "data_corpus").rglob("*.md"):
        documents.setdefault(path.name, []).append(path)
    items = []
    for old in sorted(selected, key=lambda item: item["qid"]):
        mappings = []
        for identifier in old["gt_tables"]:
            filename, ordinal = identifier.rsplit("#t", 1)
            paths = documents.get(filename, [])
            mapping: dict[str, Any] = {
                "historical_table_id": identifier,
                "status": "source_missing_or_ambiguous", "human_confirmation": None,
            }
            if len(paths) == 1:
                path = paths[0]
                digest = file_sha256(path)
                blocks = table_blocks(path.read_text(encoding="utf-8"), digest)
                if 0 < int(ordinal) <= len(blocks):
                    block = blocks[int(ordinal) - 1]
                    mapping.update({
                        "status": "ordinal_candidate_pending_cell_and_index_mapping",
                        "source_path": str(path.relative_to(root)), "source_sha256": digest,
                        "candidate_current_table_id": block["table_id"],
                        "table_raw_sha256": block["raw_sha256"], "ordinal": block["ordinal"],
                        "caption": block["caption"], "rows": block["rows"],
                    })
            mappings.append(mapping)
        items.append({**deepcopy(old), "split": "development_exposed", "current_mapping": mappings})
    return {
        "selection_seed": 20261215, "task_count": 20,
        "selection": "旧24题按固定种子抽20题，未依据本次模型成绩选题；全部已曝光。",
        "historical_collection": blind["collection"],
        "target_collection": "research_reports_v3_full", "items": items,
        "ready": False, "reason": "旧集合表编号不可直接当当前主索引表级真值；需原表单元格和行点映射核验。",
    }


def _historical_retrieval_counts(optimization: dict[str, Any]) -> dict[str, Any]:
    ground_truth = {item["qid"]: item for item in optimization["per_question"]}
    sections = {
        "baseline": [(item["qid"], item["baseline_ids"]) for item in ground_truth.values()],
        "rerank": [(item["qid"], item["ranked_ids"]) for item in optimization["rerank"]["per_question"]],
        "entity_period_filter": [(item["qid"], item["ids"]) for item in optimization["entity_period_filter"]["per_question"]],
        "rerank_entity_period": [(item["qid"], item["ranked_ids"]) for item in optimization["rerank_entity_period"]["per_question"]],
    }
    results = {}
    for name, rankings in sections.items():
        if len(rankings) != len(ground_truth) or {qid for qid, _ in rankings} != set(ground_truth):
            raise ValueError("incomplete_historical_retrieval_records")
        rows = [table_ranking_metrics(ids, ground_truth[qid]["gt_tables"]) for qid, ids in rankings]
        results[name] = {
            "tasks": len(rows), "hit_at_10": sum(item["hit"] for item in rows),
            "gold_tables": sum(item["gold_tables"] for item in rows),
            "hit_tables_at_10": sum(item["hit_tables"] for item in rows),
            "mrr_at_10": sum(item["reciprocal_rank"] for item in rows) / len(rows),
        }
    example = ground_truth["BLIND|01"]
    results["case_BLIND01"] = {
        "question": example["question"], "gold_tables": example["gt_tables"],
        "baseline_rank": next((rank for rank, identifier in enumerate(example["baseline_ids"], 1)
                               if identifier in example["gt_tables"]), None),
        "filtered_rank": next(rank for rank, identifier in enumerate(
            next(item for item in optimization["entity_period_filter"]["per_question"] if item["qid"] == "BLIND|01")["ids"], 1)
            if identifier in example["gt_tables"]),
        "filtered_rerank_rank": next(rank for rank, identifier in enumerate(
            next(item for item in optimization["rerank_entity_period"]["per_question"] if item["qid"] == "BLIND|01")["ranked_ids"], 1)
            if identifier in example["gt_tables"]),
    }
    return results


def prepare_optimization(root: Path, output: Path) -> dict[str, Any]:
    """核对历史原件并输出独立工作包；准备结果无运行资格，不读取环境密钥。"""
    if output.exists():
        raise ValueError("output_already_exists")
    sources = [
        OLD_DATA / "留出60题_人工审核金标_v1_20261128.json",
        OLD_DATA / "留出60题_人工审核来源清单_v1_20261128.json",
        OLD_DATA / "历史来源暴露清单_20261126.json",
        RETRIEVAL_DATA / "blind_set_v1.json", RETRIEVAL_DATA / "retrieval_optimization.json",
        FINAL_RUN / "06_人评收口/双组人评与逐题增退.json",
        FINAL_RUN / "17_续答复验收口/manifest.json",
        Path("src/config/local_profiles.json"),
        Path("docs/项目归档/评测输入/金融智能问数项目优化实施方案_20261215.md"),
    ]
    turn_paths = sorted((root / FINAL_RUN / "03_批准执行/F0_F1_real/turns").glob("*.json"))
    selected_turns = [
        path for path in turn_paths if any(identifier in path.name for identifier in ("HOLD30_", "HOLD52_", "HOLD60_"))
    ]
    if len(selected_turns) != 6:
        raise ValueError("missing_case_originals")
    sources.extend(path.relative_to(root) for path in selected_turns)
    hashes = {str(path).replace("\\", "/"): file_sha256(root / path) for path in sources}
    dataset = read_json(root / sources[0])
    by_id = {task["task_id"]: task for task in dataset["items"]}
    selected = [deepcopy(by_id[identifier]) for identifier in DEVELOPMENT_IDS]
    public = agent_public_tasks({"items": selected})
    public = [{key: task[key] for key in ("task_id", "category", "turns", "mode", "endpoint")} for task in public]
    verify_public_tasks(public)
    counts = _historical_retrieval_counts(read_json(root / RETRIEVAL_DATA / "retrieval_optimization.json"))
    shortlist = source_shortlist(
        read_json(root / OLD_DATA / "历史来源暴露清单_20261126.json"),
        read_json(root / OLD_DATA / "留出60题_人工审核来源清单_v1_20261128.json"), root,
    )
    retrieval = _retrieval_development(root)
    profile = read_json(root / "src/config/local_profiles.json")
    shared = profile["shared"]
    arm_flags = ("AGENT_PLANNER_BACKEND", "AGENT_LANGGRAPH_MULTI_AGENT", "AGENT_PARALLEL_TOOLS", "AGENT_RELIABILITY_ENABLED")
    configurations = [
        ("handwritten", False, False, False), ("langgraph", False, False, False),
        ("langgraph", True, False, False), ("langgraph", True, True, False),
        ("langgraph", True, True, True),
    ]
    protocol = {
        "batch_id": "optimization_20261215", "status": "draft_not_frozen",
        "agent_arms": {
            f"A{number}": dict(zip(arm_flags, values)) for number, values in enumerate(configurations)
        },
        "agent_holdout_arms_proposed": ["A1", "A2"],
        "holdout_quotas": {"single_table": 8, "cross_period_or_table": 10, "sql": 6,
                          "mixed_tools": 6, "multi_turn": 4, "insufficient_evidence": 6},
        "holdout_tasks_authored": 0, "holdout_tasks_frozen": 0,
        "retrieval_holdout_count": 18,
        "retrieval_arms": {
            "R0": "vector_only", "R1": "bm25_only", "R2": "vector_bm25_rrf",
            "R3": "R2_with_query_derived_company_period_constraints",
            "R4": "R3_with_same_pool_current_reranker",
            "R_current": "unchanged_reliable_profile",
        },
        "current_not_identical_to_R4": {
            "vector_floor_ratio": shared["HYBRID_VECTOR_FLOOR_RATIO"],
            "other_behaviors": [
                "HybridRetriever仅向向量路透传query_filter，BM25通用query_filter不消费。",
                "书名号来源约束、精确公司指标年份表行、周度锚点优先均影响候选次序。",
                "实体硬闸门在召回后执行，不能称作两路统一前置约束。",
                "父表恢复和规则证据选择影响最终上下文，不属于纯精排。",
            ],
        },
        "shared_runtime": {"QUERY_CACHE_ENABLED": False, "SEMANTIC_CACHE_ENABLED": False,
                           "mode": "agent", "profile_version": profile["version"]},
        "adoption_limits": {"retrieval_p95_relative_increase_max": 0.2,
                            "agent_p95_relative_increase_max": 0.2, "agent_cost_relative_increase_max": 0.2},
        "budget": {"batch_id": "optimization_20261215", "approved": False,
                   "max_cost_cny": None, "max_provider_attempts": None},
        "adapters_ready": False,
    }
    preflight = {
        "ready_for_paid_run": False, "model_calls": 0, "index_mutations": 0,
        "completed": {
            "case_originals_present": True, "historical_retrieval_recomputed": True,
            "agent_development_public_projection": len(public) == 20,
            "retrieval_development_selected": retrieval["task_count"] == 20,
        },
        "blockers": [
            "40道新封存题尚未编制及人工核验；不能把已曝光旧题重新命名为独立留出。",
            "来源隔离仅初审：剩余候选未做后续输入及报告家族复查，需明确同源切片范围或补充新来源。",
            "20道检索开发题的旧表ID需核验原表单元格并映射当前行点，不能按文件级parent_id计表命中。",
            "R0至R4与A0至A4仍需独立适配、接线回放和实际规划器类记录。",
            "真实调用金额、次数双上限尚未批准；历史授权不得沿用。",
        ],
    }
    implementation = {
        str(path.relative_to(root)).replace("\\", "/"): file_sha256(path)
        for directory in ("src", "eval", "scripts", "tests")
        for path in sorted((root / directory).rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix in {".py", ".json"}
        and (not path.name.startswith("_") or path.name in {"__init__.py", "__main__.py"})
    }
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    git_status = subprocess.check_output(["git", "status", "--porcelain=v1", "-z"], cwd=root)
    git_diff = subprocess.check_output(["git", "diff", "HEAD", "--numstat"], cwd=root)
    manifest = {
        "batch_id": protocol["batch_id"], "prepared_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "git_head": git_head, "dirty_worktree": bool(git_status),
        "worktree_status_sha256": hashlib.sha256(git_status).hexdigest(),
        "tracked_diff_summary_sha256": hashlib.sha256(git_diff).hexdigest(),
        "source_files_sha256": hashes, "implementation_sha256": implementation,
        "status": "preparation_only_not_frozen", "model_calls": 0, "paid_execution_authorized": False,
        "personal_contribution": "个人项目代码及修复轨迹可核查；独立设计、AI协助和本人核验范围仍需本人确认。",
    }
    output.mkdir(parents=True)
    for name, payload in {
        "manifest.json": manifest, "historical_retrieval_recomputed.json": counts,
        "agent_development_public.json": {"items": public},
        "agent_development_private.json": {"items": selected, "historical_gold_unchanged": True,
                                           "category_counts": dict(Counter(task["category"] for task in selected))},
        "retrieval_development_private.json": retrieval,
        "source_isolation_initial.json": shortlist, "protocol_draft.json": protocol,
        "preflight.json": preflight,
    }.items():
        write_json(output / name, payload)
    write_json(output / "output_hashes.json", {
        path.name: file_sha256(path) for path in sorted(output.glob("*.json"))
    })
    return preflight


def cmd_optimization_prepare(args: argparse.Namespace) -> int:
    """统一CLI准备入口；始终保持离线，不提供--run或继承历史预算。"""
    print(json.dumps(prepare_optimization(ROOT, Path(args.out_dir)), ensure_ascii=False, indent=2))
    return 0
