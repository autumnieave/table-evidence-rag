"""新快照上的双组Agent比较准备；不复用旧执行资格或付费授权。"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

from eval.agent.agent_protocol import agent_public_tasks, build_agent_protocol
from eval.benchmark_assets import file_sha256
from eval.benchmark_runtime import ADAPTIVE_CONFIG_FIELDS, AGENT_CONFIG_FIELDS, EVIDENCE_CONFIG_FIELDS
from eval.pipeline.pipeline_benchmark import CONFIG_FIELDS, read_json, write_json
from eval.pipeline.pipeline_holdout import compare_sql_reference, verify_files


ARMS = ("C0_current", "C1_reliability")
VERSION = "current_snapshot_agent_pair_preparation_v1"
FINAL_ARMS = ("F0_current", "F1_reliability")
FINAL_VERSION = "final_agent_pair_preparation_v1"


def paired_schedule(
    tasks: list[dict[str, Any]], arms: tuple[str, str] = ARMS,
) -> list[dict[str, Any]]:
    """按任务交替先后组；多轮在本任务本组内连续，身份跨组隔离。"""
    schedule = []
    for number, task in enumerate(tasks):
        ordered_arms = arms if number % 2 == 0 else tuple(reversed(arms))
        for arm in ordered_arms:
            schedule.append({
                "sequence": len(schedule) + 1, "arm": arm,
                "task_id": task["task_id"], "turns": task["turns"],
                "category": task["category"], "mode": "agent", "endpoint": "/chat",
                "session_suffix": f"{arm}-{task['task_id']}",
            })
    return schedule


def replay_schedule(
    schedule: list[dict[str, Any]], invoke: Callable[[str, dict[str, Any]], dict[str, Any]],
    run_id: str,
) -> list[dict[str, Any]]:
    """离线Mock或后续适配器共用调度；首次失败保留、停止同任务剩余轮。"""
    records = []
    for item in schedule:
        user_id = f"bench-{run_id}-{item['session_suffix']}"
        turns = []
        for number, question in enumerate(item["turns"], 1):
            request = {"mode": "agent", "question": question, "user_id": user_id}
            result = invoke(item["arm"], request)
            turns.append({"turn": number, "request": request, "result": result})
            if result.get("error_type") or result.get("http_status") != 200:
                break
        records.append({
            "sequence": item["sequence"], "task_id": item["task_id"], "arm": item["arm"],
            "turns": turns, "remaining_turns_not_attempted": len(item["turns"]) - len(turns),
            "business_success": None,
        })
    return records


def prepare_comparison(
    root: Path, baseline_path: Path, dataset_path: Path, snapshot_path: Path,
    manifest_path: Path, reference_path: Path, config: Any,
    final_candidate: bool = False,
) -> dict[str, Any]:
    """核验原题及原件、显式绑定新快照；只生成待预算审批的新准备资格。"""
    baseline = read_json(baseline_path)
    if baseline.get("version") != "unified_agent_regression_qualification_v2":
        raise ValueError("comparison_requires_historical_full_agent_qualification")
    if file_sha256(dataset_path) != baseline["dataset_sha256"]:
        raise ValueError("comparison_original_dataset_changed")
    for key in ("bound_files_sha256", "source_material_sha256"):
        verify_files(baseline[key], root)
    dependencies = {name: file_sha256(root / name) for name in baseline["dependency_sha256"]}
    dependency_changes = {
        name: {"historical_sha256": digest, "current_sha256": dependencies[name]}
        for name, digest in baseline["dependency_sha256"].items() if digest != dependencies[name]
    }
    allowed_dependency_changes = {"requirements.txt", "requirements.lock.txt"}
    if final_candidate:
        allowed_dependency_changes.add("requirements-dev.txt")
    if set(dependency_changes) - allowed_dependency_changes:
        raise ValueError("comparison_unexplained_dependency_file_change")
    reference_name = str(reference_path.resolve().relative_to(root.resolve()))
    if baseline["bound_files_sha256"].get(reference_name) != file_sha256(reference_path):
        raise ValueError("comparison_original_sql_reference_not_bound")
    snapshot_hash = file_sha256(snapshot_path)
    manifest = read_json(manifest_path)
    if (
        manifest.get("snapshot_sha256") != snapshot_hash
        or (root / manifest["snapshot_path"]).resolve() != snapshot_path.resolve()
    ):
        raise ValueError("comparison_new_manifest_snapshot_mismatch")
    for item in manifest["records"]:
        source = (root / item["source_path"]).resolve()
        if not source.is_relative_to(root.resolve()) or file_sha256(source) != item["source_sha256"]:
            raise ValueError("comparison_certified_source_changed")
    dataset = read_json(dataset_path)
    protocol = build_agent_protocol(dataset)
    tasks = agent_public_tasks(dataset)
    if protocol["task_count"] != 60 or protocol["http_turn_count"] != 65:
        raise ValueError("comparison_requires_existing_60_tasks_65_turns")
    shared = {name: getattr(config, name, None) for name in (*CONFIG_FIELDS, *AGENT_CONFIG_FIELDS)}
    if final_candidate:
        for name in (*EVIDENCE_CONFIG_FIELDS, *ADAPTIVE_CONFIG_FIELDS):
            if not hasattr(config, name):
                raise ValueError("comparison_final_configuration_missing_" + name)
            shared[name] = getattr(config, name)
        shared.update(
            TABLE_EVIDENCE_REPAIR_ENABLED=True, EVIDENCE_SELECTION_ENABLED=True,
            ADAPTIVE_EVIDENCE_ENABLED=False,
        )
    if shared["AGENT_PLANNER_BACKEND"] != "langgraph" or shared["AGENT_LANGGRAPH_MULTI_AGENT"] is not True:
        raise ValueError("comparison_requires_current_multi_agent_entry")
    if (
        Path(shared["FINANCIAL_SOURCE_MANIFEST_PATH"]).resolve() != manifest_path.resolve()
        or shared["FINANCIAL_SOURCE_MANIFEST_SHA256"] != file_sha256(manifest_path)
    ):
        raise ValueError("comparison_product_source_binding_mismatch")
    shared.update(QUERY_CACHE_ENABLED=False, SEMANTIC_CACHE_ENABLED=False, AGENT_CONTRACT_SHADOW=False)
    shared.pop("AGENT_RELIABILITY_ENABLED")
    arm_names = FINAL_ARMS if final_candidate else ARMS
    arms = {
        arm: {**shared, "AGENT_RELIABILITY_ENABLED": arm == arm_names[1]}
        for arm in arm_names
    }
    differences = [name for name in arms[arm_names[0]] if arms[arm_names[0]][name] != arms[arm_names[1]][name]]
    if differences != ["AGENT_RELIABILITY_ENABLED"]:
        raise ValueError("comparison_more_than_one_treatment_switch")
    bindings = {
        str(path.resolve().relative_to(root.resolve())): file_sha256(path)
        for path in (baseline_path, dataset_path, snapshot_path, manifest_path, reference_path)
    }
    files = [
        path for directory in ("src", "eval", "tests") for path in (root / directory).rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
        and (path.suffix == ".py" or directory == "src" and "prompts" in path.parts and path.suffix in {".json", ".jsonl"})
    ]
    return {
        "version": FINAL_VERSION if final_candidate else VERSION,
        "recorded_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "status": "offline_prepared_not_execution_authorized",
        "historical_qualification_sha256": file_sha256(baseline_path),
        "historical_snapshot_sha256": baseline["snapshot_sha256"],
        "sql_snapshot_path": str(snapshot_path.resolve().relative_to(root.resolve())),
        "snapshot_sha256": snapshot_hash, "source_manifest_sha256": file_sha256(manifest_path),
        "dataset_sha256": file_sha256(dataset_path), "bound_files_sha256": bindings,
        "implementation_sha256": {str(path.relative_to(root)): file_sha256(path) for path in sorted(files)},
        "source_material_sha256": baseline["source_material_sha256"],
        "dependency_sha256": dependencies, "historical_dependency_changes": dependency_changes,
        "public_tasks": tasks, "schedule": paired_schedule(tasks, arm_names),
        "arms": arms, "configuration_differences": differences,
        "sql_reference_check": compare_sql_reference(read_json(snapshot_path), read_json(reference_path), dataset),
        "task_count_per_arm": 60, "http_turns_per_arm": 65, "http_turns_total": 130,
        "category_counts_per_arm": dict(Counter(task["category"] for task in tasks)),
        "evaluation_scope": "same_exposed_tasks_current_snapshot_agent_bundle_comparison",
        "attribution": "有限纠正组合整体作用，不分别声称状态、父表或计算模块的独立增益。",
        "common_correctness_repairs": True, "candidate_product_default_changed": False,
        "session_policy": "任务内多轮共享身份；任务间和组间隔离；两个评测进程分别冻结配置。",
        "required_live_preflight": [
            "两进程同源、同Prompt、同模型、同语料索引、仅可靠性开关不同",
            "新快照与业务只读连接逐表一致，来源清单匹配；索引前后机械一致",
            "独立缓存关闭、健康响应和运行身份匹配；实际供应商消息正文与Trace记录",
            "人工批准新范围预算，按真实HTTP尝试累计；不重试任务、不挑选好答案",
        ],
        "paid_execution_authorized": False, "execution_gate": "new_scoped_budget_and_live_preflight_required",
        "model_calls": 0, "database_calls": 0, "index_writes": 0,
    }


def cmd_agent_comparison_prepare(args: argparse.Namespace) -> int:
    """统一eval入口生成公开调度、评分侧资格和离线Mock接线结果。"""
    from config.rag_config import RAGConfig
    from dotenv import load_dotenv

    root = Path(__file__).resolve().parents[2]
    output = Path(args.out_dir).resolve()
    inputs = [Path(getattr(args, name)).resolve() for name in (
        "baseline_qualification", "dataset", "sql_snapshot", "source_manifest", "reference",
    )]
    if output.exists() or any(path.is_relative_to(output) for path in inputs):
        raise ValueError("comparison_output_must_be_new_and_separate")
    load_dotenv(root / ".env", override=False)
    result = prepare_comparison(
        root, *inputs, RAGConfig(), final_candidate=getattr(args, "final_candidate", False),
    )
    write_json(output / "运行资格草案.json", result)
    write_json(output / "公开任务与调度.json", {
        "version": result["version"], "items": result["public_tasks"], "schedule": result["schedule"],
        "gold_or_reference_not_in_requests": True,
    })
    mock = replay_schedule(result["schedule"], lambda arm, request: {
        "http_status": 200, "error_type": None, "synthetic_mock_only": True,
    }, "offline-mock")
    write_json(output / "离线Mock接线.json", {
        "records": mock, "synthetic_mock_only": True, "not_task_accuracy": True,
        "model_calls": 0, "http_calls": 0,
    })
    write_json(output / "manifest.json", {"files": [
        {"file": str(path.relative_to(output)), "sha256": file_sha256(path)}
        for path in sorted(output.iterdir()) if path.is_file()
    ]})
    print({
        "status": result["status"], "tasks_per_arm": 60, "http_turns_total": 130,
        "configuration_differences": result["configuration_differences"], "model_calls": 0,
        "sql_reference_status_counts": result["sql_reference_check"]["status_counts"],
    })
    return 0
