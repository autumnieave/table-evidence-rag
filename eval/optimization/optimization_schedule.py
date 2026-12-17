"""独立组别调度、整题与逐轮计时；只接受公开输入，不加载金标或启动供应商。"""

from __future__ import annotations

from copy import copy, deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Sequence

from eval.benchmark_assets import dump_json, file_sha256
from eval.benchmark_budget import ProviderBudgetExceeded
from eval.optimization.optimization_prepare import PLANNER_CLASSES, verify_public_tasks
from eval.optimization.optimization_replay import AGENT_ARMS
from eval.optimization.optimization_runtime import PipelineCapture
from eval.provider_capture import sanitize_request
from utils.observability import RequestTrace, reset_trace, set_trace


RETRIEVAL_ARMS = ("R0", "R1", "R2", "R3", "R4", "R_current")


def isolated_pipeline_config(base: Any, arm: str, state_directory: Path) -> Any:
    """复制评测配置并隔离本地记忆文件；不修改原配置，不改变既有持久化后端选择。"""
    if arm not in {*AGENT_ARMS, "R_current"}:
        raise ValueError("invalid_pipeline_arm")
    config = copy(base)
    for name in ("QUERY_CACHE_ENABLED", "SEMANTIC_CACHE_ENABLED"):
        setattr(config, name, False)
    for name, filename in (
        ("MEMORY_DB_PATH", "memory.sqlite3"),
        ("AGENT_LANGGRAPH_CHECKPOINT_PATH", "checkpoints.sqlite3"),
        ("QUERY_CACHE_DB", "disabled_query_cache.sqlite3"),
    ):
        setattr(config, name, str((state_directory / filename).resolve()))
    if arm in AGENT_ARMS:
        for name, value in zip((
            "AGENT_PLANNER_BACKEND", "AGENT_LANGGRAPH_MULTI_AGENT",
            "AGENT_PARALLEL_TOOLS", "AGENT_RELIABILITY_ENABLED",
        ), AGENT_ARMS[arm]):
            setattr(config, name, value)
    return config


def execute_isolated_pipeline_task(
    base_config: Any, factory: Callable[[Any], Any], item: dict[str, Any],
    state_directory: Path, metadata: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """每任务创建专用产品实例，执行后关闭实际Planner和记忆连接；工厂不得共享可变组件。"""
    config = isolated_pipeline_config(base_config, item["arm"], state_directory)
    task_trace = RequestTrace(
        f"{item['user_id']}-setup", mode="agent" if item["arm"] in AGENT_ARMS else "rag",
        extra={"task_id": item["task_id"], "arm": item["arm"], "phase": "setup_cleanup"},
    )
    token = set_trace(task_trace)
    pipeline = None
    result = None
    try:
        pipeline = factory(config)
        result = execute_pipeline_task(pipeline, item, metadata)
        result["task_trace_id"] = task_trace.trace_id
    finally:
        try:
            errors = close_pipeline_resources(pipeline) if pipeline is not None else []
            if result is not None and errors:
                result.update(status="failed", cleanup_errors=errors)
        finally:
            reset_trace(token)
    return result


def close_pipeline_resources(pipeline: Any) -> list[dict[str, str]]:
    """关闭专用实例持有的规划器、存储及HTTP客户端；逐项释放，错误只记类型，不泄露凭据。"""
    resources = [
        (name, getattr(pipeline, name, None))
        for name in (
            "agent_planner", "_langgraph_planner", "_langgraph_multi_planner",
            "memory_store", "query_cache",
        )
    ]
    for owner in ("llm_generator", "qdrant_client"):
        resources.append((f"{owner}.client", getattr(getattr(pipeline, owner, None), "client", None)))
    closed = set()
    errors = []
    for name, resource in resources:
        if resource is not None and id(resource) not in closed and callable(getattr(resource, "close", None)):
            closed.add(id(resource))
            try:
                resource.close()
            except Exception as exc:
                errors.append({"resource": name, "error_type": type(exc).__name__})
    return errors


def build_independent_schedule(
    tasks: Sequence[dict[str, Any]], arms: Sequence[str], *, family: str,
    run_id: str, seed: int = 20261215,
) -> list[dict[str, Any]]:
    """按固定种子轮换首组；同任务同组多轮连续，跨任务、组别及批次身份隔离。"""
    allowed = RETRIEVAL_ARMS if family == "retrieval" else tuple(AGENT_ARMS)
    if (
        family not in {"retrieval", "agent"} or not tasks or not arms
        or len(set(arms)) != len(arms) or not set(arms) <= set(allowed)
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id) or type(seed) is not int
    ):
        raise ValueError("invalid_independent_schedule")
    public = []
    if family == "agent":
        verify_public_tasks(tasks)
        public = deepcopy(list(tasks))
    else:
        identifiers = set()
        for task in tasks:
            if (
                set(task) != {"task_id", "query"}
                or not isinstance(task["task_id"], str) or not task["task_id"].strip()
                or task["task_id"] in identifiers or not isinstance(task["query"], str)
                or not task["query"].strip()
            ):
                raise ValueError("invalid_public_retrieval_task")
            identifiers.add(task["task_id"])
            public.append({
                "task_id": task["task_id"], "turns": [task["query"]], "mode": "retrieval",
            })
    order = list(arms)
    random.Random(seed).shuffle(order)
    schedule = []
    for index, task in enumerate(public):
        offset = index % len(order)
        for arm in order[offset:] + order[:offset]:
            suffix = hashlib.sha256(json.dumps(
                [run_id, family, arm, task["task_id"]], ensure_ascii=False,
            ).encode("utf-8")).hexdigest()[:32]
            schedule.append({
                **deepcopy(task), "sequence": len(schedule) + 1, "arm": arm,
                "run_id": run_id, "family": family, "user_id": f"optimization-{run_id}-{suffix}",
                "state_namespace": suffix,
            })
    return schedule


def execute_pipeline_task(
    pipeline: Any, item: dict[str, Any], metadata: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """在一个专用实例上连续执行本任务，记录实际后端、逐轮输入、终态及完整组件轨迹。"""
    arm = item["arm"]
    if arm not in {*AGENT_ARMS, "R_current"} or any(
        getattr(pipeline.config, name, None) is not False
        for name in ("QUERY_CACHE_ENABLED", "SEMANTIC_CACHE_ENABLED")
    ):
        raise ValueError("pipeline_arm_or_cache_not_verified")
    if arm == "R_current" and len(item["turns"]) != 1:
        raise ValueError("component_r_current_requires_single_turn")
    expected = AGENT_ARMS.get(arm)
    if expected is not None and tuple(getattr(pipeline.config, name, None) for name in (
        "AGENT_PLANNER_BACKEND", "AGENT_LANGGRAPH_MULTI_AGENT",
        "AGENT_PARALLEL_TOOLS", "AGENT_RELIABILITY_ENABLED",
    )) != expected:
        raise ValueError("pipeline_arm_configuration_mismatch")
    turns = []
    outcome: dict[str, Any] = {
        "status": "completed", "actual_planner_class": None, "cache_hit": False,
        "turns": turns, "business_success": None,
        "timing_kind": "agent_task_e2e" if expected is not None else "product_query_e2e",
    }
    started = time.perf_counter()
    with PipelineCapture(pipeline, metadata, arm=arm) as capture:
        if expected is not None:
            actual = type(pipeline._get_agent_planner()).__name__
            outcome["actual_planner_class"] = actual
            if actual != PLANNER_CLASSES[arm]:
                outcome.update(status="failed", error_type="backend_fallback_or_unverified")
        for number, question in enumerate(item["turns"], 1):
            if outcome["status"] != "completed":
                break
            trace_id = f"{item['user_id']}-turn{number}"
            request = {"question": question, "user_id": item["user_id"], "mode": "agent" if expected else "rag"}
            turn: dict[str, Any] = {"turn": number, "trace_id": trace_id, "request": request}
            turns.append(turn)
            token = set_trace(RequestTrace(
                trace_id, mode=request["mode"],
                extra={"task_id": item["task_id"], "arm": arm, "turn": number, "phase": "turn"},
            ))
            turn_started = time.perf_counter()
            try:
                answer = (
                    pipeline.agent_query(question, user_id=item["user_id"], verbose=False)
                    if expected is not None else pipeline.query(question, verbose=False)
                )
                turn["result"] = answer
                if not isinstance(answer, dict):
                    raise ValueError("invalid_pipeline_answer")
                if answer.get("cache_hit") or answer.get("semantic_cache_hit"):
                    outcome["cache_hit"] = True
                    raise ValueError("unexpected_cache_hit")
                if answer.get("error_type") or answer.get("execution_error"):
                    raise ValueError("pipeline_returned_execution_error")
                turn["status"] = "completed"
            except ProviderBudgetExceeded:
                turn.update(status="failed", error_type="ProviderBudgetExceeded")
                outcome.update(status="failed", error_type="ProviderBudgetExceeded", budget_exhausted=True)
                break
            except Exception as exc:
                turn.update(status="failed", error_type=type(exc).__name__)
                outcome.update(status="failed", error_type=type(exc).__name__)
                break
            finally:
                turn["elapsed_seconds"] = time.perf_counter() - turn_started
                reset_trace(token)
    outcome.update(
        request_elapsed_seconds=time.perf_counter() - started,
        remaining_turns_not_attempted=len(item["turns"]) - len(turns),
        runtime_capture=capture.snapshot(),
    )
    if outcome["runtime_capture"]["caches_explicitly_off"] is not True:
        outcome.update(status="failed", error_type="cache_configuration_changed")
    return sanitize_request(outcome)


def validate_independent_records(
    schedule: Sequence[dict[str, Any]], records: Sequence[dict[str, Any]],
) -> list[str]:
    """检查漏采、重复、身份串用及R3/R4同池漂移；不把合成完成当业务成功。"""
    errors = []
    expected = {(item["task_id"], item["arm"]): item for item in schedule}
    seen = set()
    by_task: dict[str, dict[str, dict[str, Any]]] = {}
    for record in records:
        key = (record["task_id"], record["arm"])
        item = expected.get(key)
        if key in seen:
            errors.append("duplicate_record")
        seen.add(key)
        if item is None:
            errors.append("unexpected_record")
            continue
        if any(record.get(name) != item[name] for name in ("sequence", "user_id", "state_namespace")):
            errors.append("record_identity_or_order_mismatch")
        if record.get("status") not in {"completed", "failed", "budget_not_started"}:
            errors.append("missing_terminal_status")
        result = record.get("result") or {}
        if record.get("status") == "completed" and record["arm"] in AGENT_ARMS:
            if (
                result.get("actual_planner_class") != PLANNER_CLASSES[record["arm"]]
                or result.get("cache_hit") is not False
                or result.get("remaining_turns_not_attempted") != 0
                or len(result.get("turns", [])) != len(item["turns"])
            ):
                errors.append("pipeline_execution_not_verified")
        by_task.setdefault(record["task_id"], {})[record["arm"]] = record
    if expected.keys() - seen:
        errors.append("missing_record")
    for group in by_task.values():
        if not {"R3", "R4"} <= group.keys() or any(
            group[arm]["status"] != "completed" for arm in ("R3", "R4")
        ):
            continue
        fingerprints = [group[arm]["result"].get("input_pool_sha256") for arm in ("R3", "R4")]
        if not fingerprints[0] or fingerprints[0] != fingerprints[1]:
            errors.append("independent_r3_r4_candidate_pool_drift")
    return sorted(set(errors))


def run_independent_schedule(
    schedule: list[dict[str, Any]],
    execute: Callable[[dict[str, Any], Path], dict[str, Any]], output: Path, *,
    check_headroom: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """逐任务落盘并独立计时，失败不补跑；预算停止后保留全部未启动记录及分母。"""
    if output.exists():
        raise ValueError("output_already_exists")
    if (
        not schedule
        or [item["sequence"] for item in schedule] != list(range(1, len(schedule) + 1))
        or len({(item["task_id"], item["arm"]) for item in schedule}) != len(schedule)
        or len({item["user_id"] for item in schedule}) != len(schedule)
        or len({item["state_namespace"] for item in schedule}) != len(schedule)
        or any(not re.fullmatch(r"[0-9a-f]{32}", item["state_namespace"]) for item in schedule)
    ):
        raise ValueError("invalid_or_duplicate_schedule")
    output.mkdir(parents=True)
    dump_json(output / "schedule.json", schedule)
    records = []
    stopped = False
    with (output / "traces.jsonl").open("x", encoding="utf-8") as stream, (
        output / "events.jsonl"
    ).open("x", encoding="utf-8") as events:
        for item in schedule:
            record = {
                name: item[name] for name in ("sequence", "task_id", "arm", "user_id", "state_namespace")
            }
            record.update(status="budget_not_started", result=None, elapsed_seconds=None, business_success=None)
            if not stopped:
                try:
                    if check_headroom is not None:
                        check_headroom(deepcopy(item))
                except ProviderBudgetExceeded:
                    stopped = True
                except ValueError as exc:
                    if str(exc) != "insufficient_budget_for_next_task":
                        raise
                    stopped = True
            if not stopped:
                state_directory = output / "state" / item["state_namespace"]
                state_directory.mkdir(parents=True)
                events.write(json.dumps({**record, "status": "started"}, ensure_ascii=False) + "\n")
                events.flush()
                os.fsync(events.fileno())
                started = time.perf_counter()
                try:
                    result = execute(deepcopy(item), state_directory)
                    record["result"] = result
                    if not isinstance(result, dict) or result.get("status") not in {"completed", "failed"}:
                        raise ValueError("invalid_task_execution_result")
                    record["status"] = result["status"]
                    if result.get("budget_exhausted"):
                        stopped = True
                except Exception as exc:
                    record.update(status="failed", error_type=type(exc).__name__)
                    if isinstance(exc, ProviderBudgetExceeded):
                        stopped = True
                finally:
                    record["elapsed_seconds"] = time.perf_counter() - started
            record = sanitize_request(record)
            records.append(record)
            line = json.dumps(record, ensure_ascii=False) + "\n"
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
            events.write(json.dumps({
                name: record[name] for name in ("sequence", "task_id", "arm", "status")
            }, ensure_ascii=False) + "\n")
            events.flush()
            os.fsync(events.fileno())
    errors = validate_independent_records(schedule, records)
    summary = {
        "planned_task_runs": len(schedule),
        "completed": sum(record["status"] == "completed" for record in records),
        "failed": sum(record["status"] == "failed" for record in records),
        "budget_not_started": sum(record["status"] == "budget_not_started" for record in records),
        "errors": errors, "budget_stopped": stopped,
        "timing": "one_wall_clock_per_task_including_executor_setup_and_cleanup_excluding_headroom",
        "latency_p95_seconds": None, "business_success_rate": None,
        "ready_for_paid_run": False,
    }
    dump_json(output / "summary.json", summary)
    dump_json(output / "manifest.json", {
        "implementation_sha256": {
            str(Path(__file__)): file_sha256(Path(__file__)),
            "eval/optimization/optimization_retrieval.py": file_sha256(Path("eval/optimization/optimization_retrieval.py")),
            "eval/optimization/optimization_runtime.py": file_sha256(Path("eval/optimization/optimization_runtime.py")),
        },
        "files_sha256": {
            str(path.relative_to(output)): file_sha256(path)
            for path in output.rglob("*") if path.is_file()
        },
        "business_success_rate": None, "ready_for_paid_run": False,
    })
    return summary
