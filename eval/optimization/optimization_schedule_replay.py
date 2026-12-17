"""独立调度的合成离线验收，覆盖原产品入口、真实规划器和失败停止记录。"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from eval.benchmark_assets import dump_json, file_sha256
from eval.benchmark_budget import ProviderBudgetExceeded
from eval.optimization.optimization_replay import AGENT_ARMS, SCENARIOS, replay_agent_case
from eval.optimization.optimization_retrieval import execute_retrieval_arm
from eval.optimization.optimization_runtime_replay import mock_pipeline
from eval.optimization.optimization_schedule import (
    RETRIEVAL_ARMS, build_independent_schedule, execute_isolated_pipeline_task,
    execute_pipeline_task, run_independent_schedule,
)
from eval.retrieval.retrieval_routes import deny_network


def run_schedule_replay(output: Path) -> dict[str, Any]:
    """不读语料或答案，不调用供应商；独立执行检索30组及Agent25组，并校验保护分支。"""
    if output.exists():
        raise ValueError("output_already_exists")
    output.mkdir(parents=True)
    documents = [
        {"id": identifier, "score": score, "payload": {"content": f"合成行材料{identifier}"}}
        for identifier, score in (("other", 2.0), ("target", 1.0))
    ]
    metadata = {
        hit["id"]: {
            "table_id": f"synthetic#{hit['id']}",
            "entities": ["乙公司" if hit["id"] == "other" else "甲公司"],
            "fiscal_periods": ["2024"],
            "payload_content_sha256": hashlib.sha256(hit["payload"]["content"].encode("utf-8")).hexdigest(),
        } for hit in documents
    }
    provider_calls = []

    def search(query: str, allowed: frozenset[str] | None, depth: int) -> list[dict[str, Any]]:
        provider_calls.append({"query": query, "filter": sorted(allowed) if allowed is not None else None})
        return [
            deepcopy(hit) for hit in documents if allowed is None or hit["id"] in allowed
        ][:depth]

    retrieval_tasks = [
        {"task_id": f"SYNTH_R_{index}", "query": f"甲公司2024年合成指标{index}是什么？"}
        for index in range(5)
    ]
    retrieval_schedule = build_independent_schedule(
        retrieval_tasks, RETRIEVAL_ARMS, family="retrieval", run_id="schedule-retrieval-offline",
    )

    def retrieval_execute(item: dict[str, Any], state_directory: Path) -> dict[str, Any]:
        if item["arm"] == "R_current":
            ranker = SimpleNamespace(rerank=lambda **kwargs: [
                {"index": index, "relevance_score": 0.9 - index * 0.1}
                for index in range(len(kwargs["documents"]))
            ])
            pipeline, current_metadata = mock_pipeline(ranker)

            def factory(config: Any) -> Any:
                pipeline.config = config
                return pipeline

            return execute_isolated_pipeline_task(
                pipeline.config, factory, item, state_directory, current_metadata,
            )
        return execute_retrieval_arm(
            item["arm"], item["turns"][0], metadata, search, search,
            lambda query, pool: [entry["table_id"] for entry in reversed(pool)],
        )

    agent_tasks = [{
        "task_id": scenario["task_id"], "category": "synthetic", "turns": scenario["turns"],
        "mode": "agent", "endpoint": "/chat",
    } for scenario in SCENARIOS]
    agent_schedule = build_independent_schedule(
        agent_tasks, tuple(AGENT_ARMS), family="agent", run_id="schedule-agent-offline",
    )
    scenarios = {scenario["task_id"]: scenario for scenario in SCENARIOS}

    def agent_execute(item: dict[str, Any], state_directory: Path) -> dict[str, Any]:
        observed = {}

        def turns(pipeline: Any, identity: str, questions: list[str]) -> list[dict[str, Any]]:
            if identity != item["user_id"] or questions != item["turns"]:
                raise ValueError("scheduler_identity_or_turns_changed")
            observed.update(execute_pipeline_task(pipeline, item, {}))
            return [turn.get("result", {}) for turn in observed["turns"]]

        wiring = replay_agent_case(
            item["arm"], scenarios[item["task_id"]], user_id=item["user_id"], turn_runner=turns,
        )
        if not observed:
            return {"status": "failed", "scripted_wiring": wiring}
        if wiring["status"] != "completed":
            observed["status"] = "failed"
        observed["scripted_wiring"] = wiring
        return observed

    stop_schedule = build_independent_schedule(
        [{"task_id": f"STOP{index}", "query": "合成保护分支"} for index in range(4)],
        ("R0",), family="retrieval", run_id="schedule-stop-offline",
    )
    started_tasks = []

    def stop_execute(item: dict[str, Any], state_directory: Path) -> dict[str, Any]:
        started_tasks.append(item["task_id"])
        if len(started_tasks) == 1:
            raise TimeoutError("synthetic_timeout")
        return {"status": "completed"}

    def headroom(item: dict[str, Any]) -> None:
        if len(started_tasks) == 2:
            raise ProviderBudgetExceeded("synthetic_budget_exhausted")

    with deny_network() as network:
        retrieval = run_independent_schedule(retrieval_schedule, retrieval_execute, output / "retrieval")
        agent = run_independent_schedule(agent_schedule, agent_execute, output / "agent")
        stopping = run_independent_schedule(
            stop_schedule, stop_execute, output / "failure_and_budget", check_headroom=headroom,
        )
    errors = retrieval["errors"] + agent["errors"] + stopping["errors"]
    if retrieval["completed"] != 30 or agent["completed"] != 25 or len(provider_calls) != 40:
        errors.append("independent_execution_count_mismatch")
    if (stopping["failed"], stopping["completed"], stopping["budget_not_started"]) != (1, 1, 2):
        errors.append("failed_or_not_started_denominator_lost")
    if network:
        errors.append("unexpected_network_attempt")
    summary = {
        "execution": "offline_independent_schedule_not_business_evaluation",
        "errors": sorted(set(errors)), "retrieval_task_runs": retrieval["planned_task_runs"],
        "agent_task_runs": agent["planned_task_runs"], "retrieval_provider_calls": len(provider_calls),
        "failure_and_budget": stopping, "network_attempts": len(network),
        "real_provider_attempts": 0, "index_business_database_mutations": 0,
        "business_success_rate": None, "latency_p95_seconds": None, "ready_for_paid_run": False,
        "scope": "R0–R4每组独立调用；R_current走原query；A0–A4走原规划器及agent_query。模型与工具为合成替身。",
    }
    dump_json(output / "summary.json", summary)
    dump_json(output / "manifest.json", {
        "gold_dataset_read": False, "real_provider_attempts": 0,
        "implementation_sha256": {
            str(path): file_sha256(path) for path in (
                Path(__file__), Path("eval/optimization/optimization_schedule.py"),
                Path("eval/optimization/optimization_retrieval.py"), Path("eval/optimization/optimization_replay.py"),
                Path("eval/optimization/optimization_runtime.py"), Path("eval/optimization/optimization_runtime_replay.py"),
                Path("eval/runner.py"),
            )
        },
        "files_sha256": {
            str(path.relative_to(output)): file_sha256(path)
            for path in output.rglob("*") if path.is_file()
        },
    })
    return summary


def cmd_optimization_schedule_replay(args: argparse.Namespace) -> int:
    """统一eval入口，只运行离线调度验收，不接受真实执行开关。"""
    summary = run_schedule_replay(Path(args.out_dir))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(bool(summary["errors"]))
