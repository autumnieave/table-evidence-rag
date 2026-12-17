"""两轮澄清闭环的离线准备；保存新范围，不继承历史付费授权。"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from eval.benchmark_assets import file_sha256
from eval.delivery.local_delivery import load_replay
from eval.pipeline.pipeline_benchmark import read_json, write_json


ROOT = Path(__file__).resolve().parents[2]
AUTHORIZATION = "local_clarification_sse_20261208"
SUPPLEMENT = "公司是仁和药业，指标是营业总收入，比较基期2023年；请保留数据库原值并换算为元。"


def implementation_fingerprints(root: Path) -> dict[str, str]:
    """完整登记本次Python及前端实现，新增或移除文件同样构成版本变化。"""
    return {
        str(path.relative_to(root)): file_sha256(path)
        for directory in ("src", "eval", "qa-frontend/src")
        for path in sorted((root / directory).rglob("*"))
        if path.is_file() and path.suffix in {".py", ".json", ".jsonl", ".jsx", ".js", ".cjs", ".css"}
        and "__pycache__" not in path.parts
    }


def load_clarification(prepared: Path) -> dict[str, Any]:
    """核验准备材料及其外部输入的指纹，返回只含问题的两轮调度。"""
    manifest = read_json(prepared / "manifest.json")
    for name, digest in manifest["files"].items():
        path = (prepared / name).resolve()
        if not path.is_relative_to(prepared.resolve()) or file_sha256(path) != digest:
            raise ValueError("clarification_prepared_file_changed")
    summary = read_json(prepared / "准备汇总.json")
    for name, digest in summary["original_input_sha256"].items():
        if file_sha256(Path(name)) != digest:
            raise ValueError("clarification_original_input_changed")
    return read_json(prepared / "两轮公开请求.json")


def prepare_clarification(
    prepared: Path, output: Path, root: Path = ROOT, current_config: Any = None,
) -> dict[str, Any]:
    """冻结新源码、候选配置、两轮公开请求及未批准预算；只读本地文件。"""
    if output.exists():
        raise ValueError("clarification_output_must_be_new")
    fixture = load_replay(prepared)
    case = next(item for item in fixture["cases"] if item["category"] == "multi_turn")
    if case["task_id"] != "HOLD41" or len(case["questions"]) != 2:
        raise ValueError("clarification_original_scope_changed")
    question = case["questions"][1]
    from tools.financial_context import resolve_financial_context

    _, context, clarification = resolve_financial_context(question, {}, ["仁和药业"])
    effective, completed, remaining = resolve_financial_context(
        SUPPLEMENT, context, ["仁和药业"], pending_question=question,
    )
    if (
        not clarification or context.get("company") or context.get("metrics")
        or context.get("comparison_year") or context.get("year") != "2024"
        or completed.get("company") != "仁和药业" or completed.get("comparison_year") != "2023"
        or remaining is not None or question not in effective
    ):
        raise ValueError("clarification_offline_probe_failed")
    configuration = read_json(prepared / "F1候选配置.json")
    candidate = configuration["comparison_candidate"]
    required = {
        "AGENT_PLANNER_BACKEND": "langgraph", "AGENT_LANGGRAPH_MULTI_AGENT": True,
        "AGENT_RELIABILITY_ENABLED": True, "AGENT_CONTRACT_SHADOW": False,
        "ADAPTIVE_EVIDENCE_ENABLED": False, "QUERY_CACHE_ENABLED": False,
        "SEMANTIC_CACHE_ENABLED": False,
    }
    if any(candidate.get(name) != value for name, value in required.items()):
        raise ValueError("clarification_candidate_configuration_changed")
    qualification_path = prepared.parent / "01_冻结准备/运行资格草案.json"
    qualification = read_json(qualification_path)
    snapshot = root / qualification["sql_snapshot_path"]
    if file_sha256(snapshot) != qualification["snapshot_sha256"]:
        raise ValueError("clarification_sql_snapshot_changed")
    source = root / candidate["FINANCIAL_SOURCE_MANIFEST_PATH"]
    if file_sha256(source) != candidate["FINANCIAL_SOURCE_MANIFEST_SHA256"]:
        raise ValueError("clarification_financial_source_changed")
    pricing_path = prepared.parent / "03_批准执行/comparison_budget.json"
    pricing = read_json(pricing_path)
    execution = output.parent / "11_澄清真实验收"
    if execution.exists():
        raise ValueError("clarification_execution_output_must_be_new")
    if current_config is None:
        from config.rag_config import RAGConfig

        current_config = RAGConfig()
    overrides = {
        **configuration["local_process_overrides"],
        "MEMORY_DB_PATH": str(execution / "state/chat_memory.db"),
        "AGENT_LANGGRAPH_CHECKPOINT_PATH": str(execution / "state/checkpoints.sqlite"),
        "OBSERVABILITY_LOG_DIR": str(execution / "logs"),
    }
    implementation = implementation_fingerprints(root)
    bindings = {str(path.resolve()): file_sha256(path) for path in (
        prepared / "manifest.json", qualification_path, pricing_path, snapshot, source,
        root / ".env", root / "qa-frontend/.env",
    )}
    schedule = [{
        "task_id": "HOLD41_clarification", "turn": number, "question": text,
        "session_group": "fresh-clarification", "reset_followup": False,
    } for number, text in enumerate((question, SUPPLEMENT), 1)]
    proposal = {
        "authorization": AUTHORIZATION, "approved": False,
        "max_cost_cny": 1, "max_provider_requests": 30, "api_turns": 2,
        "endpoint": "/chat/stream", "mode": "agent",
        "automatic_task_retries": 0, "additional_judge_calls": 0,
        "old_budgets_reused": False, "first_turn_provider_calls_allowed": False,
        "execution_output": str(execution), "answers_or_gold_in_schedule": False,
        "pricing_source_file": str(pricing_path), "pricing_source_sha256": file_sha256(pricing_path),
        "pricing_checked_at": pricing["checked_at"], "price_recheck_required_at_execution": True,
        "stop_at": "两轮完成、验收失败或任一预算上限即停；保留失败，不自动重跑",
    }
    summary = {
        "status": "offline_prepared_pending_new_approval",
        "prepared_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "model_calls": 0, "services_started": False, "original_input_sha256": bindings,
        "implementation_sha256": implementation, "default_env_changed": False,
        "business_accuracy_not_remeasured": True,
        "configuration_difference": {
            name: {"ordinary_start": getattr(current_config, name, None), "candidate": candidate[name]}
            for name in (
                "AGENT_PLANNER_BACKEND", "AGENT_LANGGRAPH_MULTI_AGENT", "AGENT_RELIABILITY_ENABLED",
                "QUERY_CACHE_ENABLED", "SEMANTIC_CACHE_ENABLED", "ADAPTIVE_EVIDENCE_ENABLED",
            )
        },
    }
    write_json(output / "两轮公开请求.json", {"schedule": schedule})
    write_json(output / "F1候选配置.json", {
        **configuration, "local_process_overrides": overrides,
        "live_launch_gate": "本两轮新预算获批、零调用首轮门禁及新源码指纹通过后才执行",
    })
    write_json(output / "真实SSE演示预算草案.json", proposal)
    write_json(output / "离线预检.json", {
        "first_clarification": clarification, "current_period": context,
        "supplement_resolved": remaining is None, "effective_question": effective,
        "model_calls": 0, "http_sse_regression": "另见已通过的真实API／离线规划器测试",
        "live_sql_and_index_preflight": "待获批启动时只读检查，不将本地指纹当实时服务验收",
    })
    write_json(output / "准备汇总.json", summary)
    write_json(output / "manifest.json", {"files": {
        path.name: file_sha256(path) for path in sorted(output.iterdir()) if path.is_file()
    }})
    return {**summary, "proposal": proposal}


def cmd_local_clarification_prepare(args: argparse.Namespace) -> int:
    """统一eval准备入口，仅输出离线准备结果，不授权或启动真实生成。"""
    result = prepare_clarification(Path(args.prepared_dir).resolve(), Path(args.out_dir).resolve())
    print(json.dumps({
        "status": result["status"], "model_calls": 0, "proposal": result["proposal"],
    }, ensure_ascii=False))
    return 0
