"""基于完整小样准备开发比较预算；独立批准后才采集固定开发集，不开留出。"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
from decimal import Decimal, ROUND_CEILING
import json
import os
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch
from zoneinfo import ZoneInfo

from eval.benchmark_assets import dump_json, file_sha256
from eval.optimization.optimization_binding import (
    ROOT, _verified_manifest_inputs, dependency_versions, implementation_hashes,
    prepare_execution_binding, public_config, verify_execution_binding,
)
from eval.optimization.optimization_budget import validate_optimization_budget
from eval.optimization.optimization_factory import create_product_pipeline
from eval.optimization.optimization_pilot import run_approved_comparison
from eval.optimization.optimization_replay import AGENT_ARMS
from eval.optimization.optimization_schedule import validate_independent_records
from eval.provider_capture import sanitize_request


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _update_preparation(path: Path, value: dict[str, Any]) -> None:
    """只更新本次新建且尚未发布的准备文件，不用于历史运行原件。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _pilot_inputs(directory: Path, config: Any) -> dict[str, str]:
    binding = _read(directory / "binding.json")
    current = implementation_hashes()
    product = lambda values: {name: digest for name, digest in values.items() if not name.startswith("eval/")}
    if product(binding["implementation_sha256"]) != product(current):
        raise ValueError("pilot_product_implementation_changed")
    if (
        binding.get("stage") != "pilot_only"
        or public_config(config) != _read(directory / "public_config.json")
        or dependency_versions() != _read(directory / "dependencies.json")
    ):
        raise ValueError("pilot_configuration_or_dependencies_changed")
    inputs = {str((directory / "binding.json").resolve()): file_sha256(directory / "binding.json")}
    for key in ("data_inputs_sha256", "sealed_reference_sha256"):
        for name, expected in binding[key].items():
            if file_sha256(Path(name)) != expected:
                raise ValueError("pilot_bound_input_changed")
    for name, expected in binding["prepared_files_sha256"].items():
        path = directory / name
        if file_sha256(path) != expected:
            raise ValueError("pilot_prepared_input_changed")
        inputs[str(path.resolve())] = expected
    inputs.update(_verified_manifest_inputs(directory / "approved_pilot"))
    summary = _read(directory / "approved_pilot/summary.json")
    if (
        summary.get("status") != "pilot_collected_review_required" or summary.get("errors")
        or summary.get("holdout_opened") is not False or summary["ledger"].get("stopped")
    ):
        raise ValueError("complete_pilot_required")
    return inputs


def estimate_development_budget(directory: Path) -> dict[str, Any]:
    """从已核验小样推算开发预算场景，未覆盖题型按同组最大逐轮负载估计，不当作硬上界。"""
    pilot = directory / "approved_pilot"
    protocol = _read(directory / "protocol.json")
    agents = _records(pilot / "agent/traces.jsonl")
    retrieval = _records(pilot / "retrieval/traces.jsonl")
    if (
        validate_independent_records(protocol["pilot_agent_schedule"], agents)
        or validate_independent_records(protocol["pilot_retrieval_schedule"], retrieval)
        or any(row["status"] != "completed" for row in agents + retrieval)
        or len(agents) != 15 or len(retrieval) != 6
        or protocol.get("tool_material_protocol", {}).get("enabled") is not True
    ):
        raise ValueError("complete_compact_pilot_required")
    usage = [_read(path) for path in (pilot / "provider_usage").glob("*.json")]
    requests = {_read(path)["call_id"] for path in (pilot / "provider_requests").glob("*.json")}
    if (
        len(usage) != len(requests) or {item["call_id"] for item in usage} != requests
        or any(item.get("http_status") != 200 or item.get("usage_status") != "reported" for item in usage)
    ):
        raise ValueError("pilot_usage_pairs_required")
    prices = _read(directory / "prices.json")["models"]

    def usage_cost(item: dict[str, Any]) -> Decimal:
        actual = item["usage"]
        output = int(actual.get("completion_tokens", actual.get("output_tokens", 0)))
        inputs = int(actual.get("prompt_tokens", actual.get("input_tokens", actual.get("total_tokens", 0) - output)))
        rates = prices[item["model"]]["conservative_per_million"]
        return (Decimal(inputs) * Decimal(str(rates["input"])) + Decimal(output) * Decimal(str(rates["output"]))) / 1000000

    agent_trace_ids = set()
    arm_rows = []
    for arm in AGENT_ARMS:
        observed = []
        for row in agents:
            if row["arm"] != arm:
                continue
            turns = row["result"]["turns"]
            capture = row["result"]["runtime_capture"]
            if (
                not turns or any(turn["status"] != "completed" for turn in turns)
                or capture.get("caches_explicitly_off") is not True
                or capture["configuration"].get("AGENT_TOOL_PAYLOAD_COMPACT") is not True
            ):
                raise ValueError("pilot_runtime_candidate_not_verified")
            identifiers = {turn["trace_id"] for turn in turns}
            if agent_trace_ids & identifiers:
                raise ValueError("pilot_trace_identity_reused")
            agent_trace_ids.update(identifiers)
            items = [item for item in usage if item.get("trace_id") in identifiers]
            observed.append({
                "task_id": row["task_id"], "turns": len(turns), "attempts": len(items),
                "reserved_cny": sum((Decimal(str(item["reserved_cny"])) for item in items), Decimal(0)),
                "usage_cny": sum((usage_cost(item) for item in items), Decimal(0)),
            })
        if len(observed) != 3 or any(not item["attempts"] for item in observed):
            raise ValueError("three_pilot_tasks_per_arm_required")
        turns = sum(len(item["turns"]) for item in protocol["agent_development_schedule"] if item["arm"] == arm)
        per_turn_cost = max(item["reserved_cny"] / item["turns"] for item in observed)
        per_turn_usage = max(item["usage_cny"] / item["turns"] for item in observed)
        per_turn_attempts = max(
            int((Decimal(item["attempts"]) / item["turns"]).to_integral_value(rounding=ROUND_CEILING))
            for item in observed
        )
        arm_rows.append({
            "arm": arm, "planned_runs": sum(item["arm"] == arm for item in protocol["agent_development_schedule"]),
            "planned_turns": turns, "observed_tasks": len(observed),
            "max_observed_reserved_cny_per_turn": str(per_turn_cost),
            "max_observed_attempts_per_turn_ceiling": per_turn_attempts,
            "scenario_reserved_cny": str(per_turn_cost * turns),
            "scenario_attempts": per_turn_attempts * turns,
            "scenario_usage_estimate_cny": str(per_turn_usage * turns),
        })
    other = sorted(
        [item for item in usage if item.get("trace_id") not in agent_trace_ids],
        key=lambda item: item["cumulative_reserved_cny"],
    )
    if len(other) < 5 or {item["model"] for item in other[:4]} != set(prices):
        raise ValueError("four_model_connectivity_usage_required")
    connectivity, retrieval_usage = other[:4], other[4:]
    task_count = len({item["task_id"] for item in protocol["retrieval_development_schedule"]})
    retrieval_reserved = sum((Decimal(str(item["reserved_cny"])) for item in retrieval_usage), Decimal(0))
    connectivity_reserved = sum((Decimal(str(item["reserved_cny"])) for item in connectivity), Decimal(0))
    reserved = sum((Decimal(item["scenario_reserved_cny"]) for item in arm_rows), Decimal(0))
    reserved += retrieval_reserved * task_count + connectivity_reserved
    attempts = sum(item["scenario_attempts"] for item in arm_rows) + len(retrieval_usage) * task_count + 4
    usage_estimate = sum((Decimal(item["scenario_usage_estimate_cny"]) for item in arm_rows), Decimal(0))
    usage_estimate += sum((usage_cost(item) for item in retrieval_usage), Decimal(0)) * task_count
    usage_estimate += sum((usage_cost(item) for item in connectivity), Decimal(0))
    factor = Decimal("1.25")
    cap = int((reserved * factor / 10).to_integral_value(rounding=ROUND_CEILING)) * 10
    attempt_cap = int((Decimal(attempts) * factor / 100).to_integral_value(rounding=ROUND_CEILING)) * 100
    return {
        "method": "同组3任务中最大逐轮预留与向上取整尝试数×正式轮数；检索按完整6组批次×20；另计一次四模型连通。",
        "agent_by_arm": arm_rows,
        "retrieval": {
            "planned_tasks": task_count, "planned_runs": len(protocol["retrieval_development_schedule"]),
            "observed_full_six_arm_batches": 1, "observed_batch_attempts": len(retrieval_usage),
            "observed_batch_reserved_cny": str(retrieval_reserved),
        },
        "connectivity_reserved_cny": str(connectivity_reserved),
        "scenario_reserved_cny": str(reserved), "scenario_attempts": attempts,
        "scenario_highest_tier_usage_estimate_cny": str(usage_estimate),
        "buffer_multiplier": str(factor),
        "proposed_max_cost_cny": cap, "proposed_max_provider_attempts": attempt_cap,
        "uncovered_pilot_categories": ["single_table", "cross_period_or_table", "insufficient_evidence"],
        "not_a_guarantee_or_invoice": True,
        "limitations": [
            "3道Agent任务和1道检索题仅支持预算场景，不保证其最大值覆盖其余题型。",
            "逐HTTP硬上限保留；费用或尝试先到即停，不追加额度或补跑失败组。",
            "预留与返回usage估算分开，差额不退回授权额度；不包含留出或额外Judge调用。",
        ],
    }


def prepare_development_binding(config: Any, prior: Path, output: Path) -> dict[str, Any]:
    """验证原完整小样与产品不变，绑定正式开发入口和未批准预算，不调用模型。"""
    if output.exists():
        raise ValueError("output_already_exists")
    inputs = _pilot_inputs(prior, config)
    estimate = estimate_development_budget(prior)
    old = _read(prior / "binding.json")
    locations = old["locations"]
    public_inputs = {Path(name).name: Path(name) for name in old["data_inputs_sha256"]}
    sealed = {Path(name).name: Path(name) for name in old["sealed_reference_sha256"]}
    prepare_execution_binding(
        config, public_inputs["agent_development_public.json"].parent,
        public_inputs["retrieval_development_public.json"].parent,
        sealed["holdout_reviewed_public.json"].parent, Path(locations["sidecar"]),
        Path(locations["online"]), Path(locations["factory"]), output,
        (prior / "official_pricing.html").read_bytes(), pricing_snapshot=prior,
    )
    protocol = _read(output / "protocol.json")
    previous_protocol = _read(prior / "protocol.json")
    for family in ("retrieval", "agent"):
        key = f"{family}_development_schedule"
        if protocol[key] != previous_protocol[key]:
            raise ValueError("development_schedule_changed")
    protocol["execution_stage"] = "full_development"
    protocol["development_start_headroom"] = deepcopy(protocol["pilot_start_headroom"])
    protocol["development_scope"] = {
        "retrieval_runs": len(protocol["retrieval_development_schedule"]),
        "agent_runs": len(protocol["agent_development_schedule"]),
        "agent_turns": sum(len(item["turns"]) for item in protocol["agent_development_schedule"]),
        "holdout_opened": False, "extra_judge_calls": 0,
    }
    _update_preparation(output / "protocol.json", protocol)
    dump_json(output / "budget_estimate.json", estimate)
    binding = _read(output / "binding.json")
    binding["stage"] = "full_development"
    spec = binding.pop("pilot_budget_spec")
    spec.update(
        max_cost_cny=estimate["proposed_max_cost_cny"],
        max_provider_attempts=estimate["proposed_max_provider_attempts"],
        shared_ledger=str((output / "approved_development/provider_budget.sqlite3").resolve()),
    )
    binding["development_budget_spec"] = spec
    binding["completed_pilot"] = {
        "binding_sha256": file_sha256(prior / "binding.json"),
        "manifest_sha256": file_sha256(prior / "approved_pilot/manifest.json"),
        "product_implementation_unchanged": True,
        "evaluation_implementation_rebound": True,
    }
    binding["data_inputs_sha256"].update(inputs)
    for name in ("protocol.json", "budget_estimate.json"):
        binding["prepared_files_sha256"][name] = file_sha256(output / name)
    _update_preparation(output / "binding.json", binding)
    proposal = _read(output / "budget_proposal_not_approval.json")
    proposal.update(
        **spec, stage="full_development",
        execution_binding_sha256=file_sha256(output / "binding.json"),
        protocol_sha256=file_sha256(output / "protocol.json"),
        scope=(
            "一次四模型连通、20题×6组检索、20题×5组Agent"
            f"（{protocol['development_scope']['agent_turns']}轮）；不含留出或额外评分调用。"
        ),
    )
    _update_preparation(output / "budget_proposal_not_approval.json", proposal)
    verify_development_binding(output, config)
    summary = {
        "status": "full_development_prepared_approval_required",
        "scope": protocol["development_scope"], "budget_estimate": estimate,
        "real_provider_attempts": 0, "business_success_rate": None,
        "holdout_body_read": False, "product_implementation_changed": False,
        "ready_for_paid_run": False, "errors": [],
    }
    _update_preparation(output / "summary.json", summary)
    return summary


def verify_development_binding(directory: Path, config: Any) -> dict[str, Any]:
    """检查完整开发绑定、固定组数及共同材料开关；不接受小样绑定。"""
    binding = verify_execution_binding(directory, config, stage="full_development")
    protocol = _read(directory / "protocol.json")
    if (
        protocol.get("execution_stage") != "full_development"
        or len(protocol["retrieval_development_schedule"]) != 120
        or len(protocol["agent_development_schedule"]) != 100
        or protocol.get("tool_material_protocol", {}).get("enabled") is not True
        or not config.AGENT_TOOL_PAYLOAD_COMPACT
    ):
        raise ValueError("full_development_scope_changed")
    return binding


def validate_development_approval(
    directory: Path, approval: dict[str, Any], config: Any,
) -> dict[str, Any]:
    """新批准必须与完整开发申请逐项一致；旧小样授权、改价和改范围均拒绝。"""
    validate_optimization_budget(approval, "live")
    proposal = _read(directory / "budget_proposal_not_approval.json")
    excluded = {"approved", "approval_text", "approval_date"}
    if (
        {key: value for key, value in approval.items() if key not in excluded}
        != {key: value for key, value in proposal.items() if key not in excluded}
        or approval.get("stage") != "full_development"
        or approval["approval_date"] != datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
        or approval["execution_binding_sha256"] != file_sha256(directory / "binding.json")
        or approval["protocol_sha256"] != file_sha256(directory / "protocol.json")
    ):
        raise ValueError("development_approval_not_bound_to_current_proposal")
    binding = verify_development_binding(directory, config)
    if any(approval.get(key) != value for key, value in binding["development_budget_spec"].items()):
        raise ValueError("development_budget_spec_changed")
    age = datetime.now(ZoneInfo("Asia/Shanghai")) - datetime.fromisoformat(_read(directory / "prices.json")["checked_at"])
    if not 0 <= age.total_seconds() <= 7 * 86400:
        raise ValueError("development_price_check_expired")
    return binding


def run_approved_development(
    directory: Path, approval_path: Path, config: Any, *,
    factory: Callable[[Any], Any] = create_product_pipeline,
) -> dict[str, Any]:
    """获批后共用已验收采集引擎运行正式开发，保留全部失败分母，结束后暂停。"""
    return run_approved_comparison(
        directory, approval_path, config, factory=factory, family="development",
        validate=validate_development_approval, verify=verify_development_binding,
    )


def cmd_optimization_development(args: argparse.Namespace) -> int:
    """统一入口区分离线准备与已批准执行，准备操作不会创建供应商账本。"""
    from config.local_profile import build_local_launch
    from config.rag_config import RAGConfig

    launch = build_local_launch(ROOT, "reliable")
    with patch.dict(os.environ, launch.environment):
        config = RAGConfig()
        config.AGENT_TOOL_PAYLOAD_COMPACT = True
        if args.action == "prepare":
            summary = prepare_development_binding(config, Path(args.pilot_binding_dir), Path(args.out_dir))
        else:
            summary = run_approved_development(config=config, directory=Path(args.binding_dir), approval_path=Path(args.approval_file))
    print(json.dumps(sanitize_request(summary), ensure_ascii=False, indent=2))
    return int(bool(summary.get("errors")))
