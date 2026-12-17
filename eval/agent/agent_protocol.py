"""统一Agent回归协议：保留原题与金标，仅投影公开请求入口。"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

from eval.benchmark_assets import file_sha256
from eval.pipeline.pipeline_benchmark import public_tasks, read_json, write_json


VERSION = "unified_agent_regression_qualification_v1"
RUN_VERSION = "unified_agent_regression_qualification_v2"
SCOPE = "unified_agent_exposed_regression_not_unseen"
PILOT_GROUPS = {
    "multi_turn": ["HOLD41", "HOLD42", "HOLD43", "HOLD44", "HOLD45"],
    "calculation_or_period": ["HOLD16", "HOLD17", "HOLD30"],
    "precision_or_source_boundary": ["HOLD29", "HOLD36"],
    "insufficient_evidence": ["HOLD46", "HOLD54"],
}


def agent_public_tasks(
    dataset: dict[str, Any], only: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """保持问题、轮次和切片不变，统一/chat的agent模式；不返回金标或来源。"""
    return [{**task, "mode": "agent"} for task in public_tasks(dataset, only)]


def build_agent_protocol(dataset: dict[str, Any]) -> dict[str, Any]:
    """校验既有60题配额并固定12题试点，不读取任何新实验成绩。"""
    from eval.pipeline.pipeline_holdout import comparison_task_matrix

    identifiers = comparison_task_matrix(dataset)["current"]
    pilot = [task_id for group in PILOT_GROUPS.values() for task_id in group]
    if len(pilot) != 12 or len(set(pilot)) != 12 or not set(pilot) <= set(identifiers):
        raise ValueError("agent_pilot_requires_12_distinct_existing_tasks")
    tasks = agent_public_tasks(dataset)
    selected = agent_public_tasks(dataset, pilot)
    categories = {task["task_id"]: task["category"] for task in tasks}
    if (
        any(categories[task_id] != "multi_turn" for task_id in PILOT_GROUPS["multi_turn"])
        or any(categories[task_id] != "cross_period_or_table" for task_id in PILOT_GROUPS["calculation_or_period"])
        or any(categories[task_id] != "insufficient_evidence" for task_id in PILOT_GROUPS["insufficient_evidence"])
    ):
        raise ValueError("agent_pilot_category_changed")
    return {
        "version": "unified_agent_protocol_v1", "evaluation_scope": SCOPE,
        "endpoint": "/chat", "mode": "agent",
        "task_ids_by_arm": {"B0": identifiers},
        "planned_comparison_arm": "B2_not_implemented",
        "category_counts": dict(Counter(task["category"] for task in tasks)),
        "task_count": len(tasks), "http_turn_count": sum(len(task["turns"]) for task in tasks),
        "pilot_groups": deepcopy(PILOT_GROUPS),
        "pilot_task_ids": [task["task_id"] for task in selected],
        "pilot_http_turn_count": sum(len(task["turns"]) for task in selected),
        "pilot_selection_basis": "固定覆盖5多轮、3计算跨期、2精度来源边界、2缺证据；未依据B2结果选择。",
        "gold_unchanged": True, "shared_correctness_repairs": True,
        "automatic_business_scoring": False, "first_attempt_only": True,
        "limits": {
            "max_inflight": 1, "client_retries": 0, "http_timeout_seconds": 900,
            "repeat_failed_tasks": False,
        },
        "budget": {
            "paid_model_calls_in_P0": 0, "max_cost_cny": None,
            "price_and_token_estimate": "P1运行前按实际模型计价和预算补齐",
            "authorization": "P0_only_no_paid_run",
        },
    }


def prepare_agent_qualification(
    baseline_path: Path, root: Path, dataset: Path, snapshot: Path, config: Any,
) -> dict[str, Any]:
    """验证旧来源与快照，绑定公共修复后的源码；仅准备，不授权模型执行。"""
    from eval.benchmark_runtime import AGENT_CONFIG_FIELDS
    from eval.pipeline.pipeline_benchmark import CONFIG_FIELDS
    from eval.pipeline.pipeline_holdout import verify_files

    baseline = read_json(baseline_path)
    if baseline.get("version") != "exposed_task_comparison_qualification_v1":
        raise ValueError("agent_protocol_requires_previous_comparison_qualification")
    for key in ("bound_files_sha256", "source_material_sha256", "dependency_sha256"):
        verify_files(baseline[key], root)
    if file_sha256(dataset) != baseline["dataset_sha256"] or file_sha256(snapshot) != baseline["snapshot_sha256"]:
        raise ValueError("agent_protocol_original_dataset_or_snapshot_changed")
    protocol = build_agent_protocol(read_json(dataset))
    selected = {field: getattr(config, field, None) for field in CONFIG_FIELDS}
    selected.update({"QUERY_CACHE_ENABLED": False, "SEMANTIC_CACHE_ENABLED": False})
    agent_config = {field: getattr(config, field, None) for field in AGENT_CONFIG_FIELDS}
    if agent_config.get("AGENT_PLANNER_BACKEND") != "langgraph" or agent_config.get("AGENT_LANGGRAPH_MULTI_AGENT") is not True:
        raise ValueError("agent_protocol_requires_langgraph_multi_agent")
    record = {
        **deepcopy(baseline),
        "version": VERSION, "evaluation_scope": SCOPE,
        "recorded_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "task_ids_by_arm": protocol["task_ids_by_arm"], "fixed_denominator": 60,
        "protocol": protocol, "selected_config": selected, "agent_config": agent_config,
        "business_and_prompt_sha256": {
            str(path.relative_to(root)): file_sha256(path)
            for path in sorted((root / "src").rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts and (
                path.suffix == ".py" or (
                    path.suffix in {".json", ".jsonl"} and (root / "src" / "prompts") in path.parents
                )
            )
        },
        "adapter_sha256": {
            str(path.relative_to(root)): file_sha256(path) for path in sorted((root / "eval").rglob("*.py"))
        },
        "verification_tests_sha256": {
            str(path.relative_to(root)): file_sha256(path) for path in sorted((root / "tests").rglob("*.py"))
        },
        "execution_gate": "P0_preparation_only_P1_budget_and_runtime_freeze_pending",
        "first_attempt_policy": "独立B0首次采集；保留失败、慢请求及旧结果，不称新独立留出。",
    }
    record["bound_files_sha256"][str(baseline_path.relative_to(root))] = file_sha256(baseline_path)
    record.pop("comparison_protocol_sha256", None)
    return record


def finalize_agent_qualification(
    record: dict[str, Any], budget: dict[str, Any],
) -> dict[str, Any]:
    """将P0草案转为有费用和调用上限的P1资格，不修改题集或业务指纹。"""
    from eval.benchmark_budget import validate_budget

    if record.get("version") != VERSION:
        raise ValueError("agent_finalize_requires_P0_draft")
    validate_budget(budget)
    result = deepcopy(record)
    result["version"] = RUN_VERSION
    result["protocol"]["budget"] = deepcopy(budget)
    result["execution_gate"] = None
    result["recorded_at"] = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    return result


def cmd_agent_protocol_prepare(args: argparse.Namespace) -> int:
    """统一eval入口准备全Agent协议、固定试点和资格草案，无网络或模型调用。"""
    from config.rag_config import RAGConfig
    from dotenv import load_dotenv

    root = Path(__file__).resolve().parents[2]
    load_dotenv(root / ".env", override=False)
    output = Path(args.out_dir)
    if output.exists():
        raise ValueError("agent_protocol_output_already_exists")
    dataset = Path(args.dataset).resolve()
    record = prepare_agent_qualification(
        Path(args.baseline_qualification).resolve(), root, dataset,
        Path(args.sql_snapshot).resolve(), RAGConfig(),
    )
    budget_path = getattr(args, "budget", "")
    if budget_path:
        record = finalize_agent_qualification(record, read_json(Path(budget_path)))
    value = read_json(dataset)
    write_json(output / ("运行资格.json" if budget_path else "运行资格草案.json"), record)
    write_json(output / "统一Agent公开输入60题.json", {
        "version": "unified_agent_public_inputs_v1", "items": agent_public_tasks(value),
    })
    write_json(output / "固定12题试点公开输入.json", {
        "version": "unified_agent_public_inputs_v1",
        "items": agent_public_tasks(value, record["protocol"]["pilot_task_ids"]),
    })
    write_json(output / "协议与预算.json", record["protocol"])
    print(json.dumps({
        "output": str(output.resolve()), "tasks": 60,
        "http_turns": record["protocol"]["http_turn_count"], "pilot_tasks": 12,
        "model_calls": 0, "execution_gate": record["execution_gate"],
    }, ensure_ascii=False, indent=2))
    return 0
