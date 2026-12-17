"""只用已曝光开发记录核算留出预算，不读取留出题文、参考或实际账单。"""

from __future__ import annotations

import argparse
from collections import defaultdict
from decimal import Decimal, ROUND_CEILING
import json
from pathlib import Path
from typing import Any

from eval.benchmark_assets import dump_json, file_sha256


def build_holdout_budget_scenario(
    agent_estimate: dict[str, Any], retrieval_records: list[dict[str, Any]],
    retrieval_usage: list[dict[str, Any]],
) -> dict[str, Any]:
    """按历史逐轮／逐任务最大预留估计既定范围，额外25%作为重试及初始化余量。"""
    arms = {row["arm"]: row for row in agent_estimate["agent_by_arm"]}
    tasks, turns = 40, 44
    agent = []
    for arm in ("A1", "A2"):
        row = arms[arm]
        agent.append({
            "arm": arm, "planned_tasks": tasks, "scenario_turns": turns,
            "historical_reserved_cny_per_turn": row["max_observed_reserved_cny_per_turn"],
            "historical_attempts_per_turn": row["max_observed_attempts_per_turn_ceiling"],
            "reserved_cny": str(Decimal(row["max_observed_reserved_cny_per_turn"]) * turns),
            "attempts": row["max_observed_attempts_per_turn_ceiling"] * turns,
        })
    identities = {row["case_id"]: row for row in retrieval_records if row["arm"] in {"J0", "J2"}}
    totals: dict[str, Decimal] = defaultdict(Decimal)
    counts: dict[str, int] = defaultdict(int)
    if len(identities) != 40 or any(row["status"] != "completed" for row in identities.values()):
        raise ValueError("historical_retrieval_runs_incomplete")
    for usage in retrieval_usage:
        trace = usage.get("trace_id")
        if trace in identities:
            totals[trace] += Decimal(str(usage["reserved_cny"]))
            counts[trace] += 1
    if set(totals) != set(identities) or any(counts[identity] < 3 for identity in identities):
        raise ValueError("historical_retrieval_attribution_incomplete")
    max_cost, max_attempts = max(totals.values()), max(counts.values())
    retrieval = {
        "planned_tasks": 18, "planned_runs": 36, "arms": ["J0", "J2"],
        "historical_runs_observed": len(identities),
        "historical_max_reserved_cny_per_run": str(max_cost),
        "historical_max_attempts_per_run": max_attempts,
        "reserved_cny": str(max_cost * 36), "attempts": max_attempts * 36,
        "answer_generation_intercepted": True,
    }
    connectivity = Decimal(agent_estimate["connectivity_reserved_cny"])
    subtotal = sum((Decimal(row["reserved_cny"]) for row in agent), Decimal(0)) + max_cost * 36 + connectivity
    attempts = sum(row["attempts"] for row in agent) + max_attempts * 36 + 4
    buffered = subtotal * Decimal("1.25")
    proposed = int((buffered / 10).to_integral_value(rounding=ROUND_CEILING)) * 10
    proposed_attempts = int((Decimal(attempts) * Decimal("1.25") / 100).to_integral_value(
        rounding=ROUND_CEILING,
    )) * 100
    reserved = Decimal("9.9227090")
    remaining = Decimal(30) - reserved
    return {
        "status": "budget_gap_no_live_approval", "approved": False,
        "required_next_execution_guard": {"require_request_scope": True},
        "authorized_total_cny": "30.0000000", "prior_reserved_cny": str(reserved),
        "remaining_cny": str(remaining), "agent": agent, "retrieval": retrieval,
        "turn_assumption": "固定配额36个单轮任务＋4个至少两轮任务，按44轮估计；未打开留出数实际轮次。",
        "connectivity_reserved_cny": str(connectivity), "connectivity_attempts": 4,
        "real_wiring_smoke_runs": 0,
        "smoke_decision": "本轮未改变模型API或Prompt；合成接线覆盖原定两组的生成、直返、混合及多轮路径，不另开付费小样。",
        "base_scenario_reserved_cny": str(subtotal), "base_scenario_attempts": attempts,
        "buffer_multiplier": "1.25", "buffered_scenario_reserved_cny": str(buffered),
        "proposed_new_batch_max_cost_cny_not_approved": proposed,
        "proposed_new_batch_max_attempts_not_approved": proposed_attempts,
        "buffered_scenario_gap_cny": str(buffered - remaining),
        "total_authorization_needed_for_proposed_cap_cny": str(reserved + Decimal(proposed)),
        "additional_authorization_needed_for_proposed_cap_cny": str(Decimal(proposed) - remaining),
        "fits_existing_authorization": buffered <= remaining,
        "not_invoice_or_guaranteed_upper_bound": True,
        "heldout_content_read": False, "new_provider_attempts": 0,
        "limitations": [
            "Agent预算来自旧共同材料协议的每组3个开发小样，真实J2材料及新题可能不同。",
            "逐轮最大观察值不是数学上界；多于44轮、重试及初始化超出余量时仍可能提前停止。",
            "25%仅作预算情景余量，不伪装成已测得的重试率或成功完成保证。",
            "完整留出执行器及其新预算／绑定尚未冻结，不复用development授权开跑holdout。",
            "没有读取留出题文、参考或质量分数，没有根据预算暗中缩减40题或更换A1/A2。",
        ],
    }


def write_holdout_budget(agent_path: Path, retrieval_run: Path, output: Path) -> dict[str, Any]:
    """生成可审阅预算草案和新实现哈希；不签发授权或触碰历史账本。"""
    if output.exists():
        raise ValueError("output_already_exists")
    estimate = json.loads(agent_path.read_text(encoding="utf-8"))
    record_path = retrieval_run / "records.json"
    usage_paths = sorted((retrieval_run / "provider_usage").glob("*.json"))
    summary = build_holdout_budget_scenario(
        estimate, json.loads(record_path.read_text(encoding="utf-8"))["items"],
        [json.loads(path.read_text(encoding="utf-8")) for path in usage_paths],
    )
    output.mkdir(parents=True)
    dump_json(output / "budget_scenario_not_approval.json", summary)
    inputs = [agent_path, record_path, *usage_paths]
    dump_json(output / "manifest.json", {
        "input_sha256": {str(path): file_sha256(path) for path in inputs},
        "implementation_sha256": {
            str(path): file_sha256(path) for path in (
                Path(__file__), Path("eval/optimization/optimization_joint_replay.py"), Path("eval/optimization/optimization_replay.py"),
                Path("eval/optimization/optimization_schedule.py"), Path("eval/benchmark_budget.py"),
                Path("eval/optimization/optimization_budget.py"),
                Path("eval/provider_capture.py"), Path("src/pipelines/rag_pipeline.py"),
                Path("src/tools/native_financial.py"),
            )
        },
        "output_sha256": file_sha256(output / "budget_scenario_not_approval.json"),
        "final_execution_binding": False, "heldout_content_read": False, "new_provider_attempts": 0,
    })
    return summary


def cmd_optimization_holdout_budget(args: argparse.Namespace) -> int:
    """统一eval预算入口，只读历史开发记录；没有执行或批准选项。"""
    summary = write_holdout_budget(Path(args.agent_estimate), Path(args.retrieval_run), Path(args.out_dir))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0
