"""执行已批准的六题引用修复比较；共享预算、一次采集，不重复请求。"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from typing import Any
import uuid

from eval.benchmark_assets import file_sha256
from eval.benchmark_budget import SharedReservationLedger, validate_foundation_budget
from eval.benchmark_runtime import verify_live_snapshot
from eval.evidence.evidence_comparison import ARMS, ROOT, TASK_IDS, TREATMENTS, verify_preflight_runtimes
from eval.foundation.foundation_execute import implementation_files, now
from eval.pipeline.pipeline_benchmark import read_json, write_json
from eval.pipeline.pipeline_holdout import verify_files


def verify_execution_scope(prepared: dict[str, Any], current: dict[str, str]) -> None:
    """校验固定调度及业务冻结，允许本轮新增离线执行适配器与测试。"""
    adaptive = prepared.get("version") == "adaptive_evidence_pair_preparation_v1"
    if adaptive:
        from eval.evidence.adaptive_comparison import ARMS as adaptive_arms
    arms = adaptive_arms if adaptive else ARMS
    treatments = ("ADAPTIVE_EVIDENCE_ENABLED",) if adaptive else TREATMENTS
    if (
        prepared.get("version") not in {"evidence_selection_pair_preparation_v1", "adaptive_evidence_pair_preparation_v1"}
        or prepared.get("task_ids") != list(TASK_IDS)
        or prepared.get("http_turns_total") != 12
        or prepared.get("configuration_differences") != list(treatments)
        or adaptive and prepared.get("arm_order") != list(arms)
    ):
        raise ValueError("evidence_execution_scope_changed")
    expected = []
    for index, task in enumerate(prepared["public_tasks"]):
        if task["task_id"] != TASK_IDS[index] or len(task["turns"]) != 1:
            raise ValueError("evidence_execution_public_tasks_changed")
        for arm in (arms if index % 2 == 0 else tuple(reversed(arms))):
            expected.append({
                "sequence": len(expected) + 1, "arm": arm, **task,
                "session_suffix": arm + "-" + task["task_id"],
            })
    if prepared["schedule"] != expected or len(expected) != 12:
        raise ValueError("evidence_execution_schedule_changed")
    original = prepared["implementation_sha256"]
    business = lambda mapping: {name: digest for name, digest in mapping.items() if Path(name).parts[0] == "src"}
    if business(original) != business(current):
        raise ValueError("evidence_business_or_prompt_changed_since_prepare")
    first, second = [prepared["arms"][arm] for arm in arms]
    if (
        set(first) != set(second)
        or {name for name in first if first[name] != second[name]} != set(treatments)
        or any(first[name] is not False or second[name] is not True for name in treatments)
        or any(first[name] is not False for name in (
            "QUERY_CACHE_ENABLED", "SEMANTIC_CACHE_ENABLED",
            "AGENT_RELIABILITY_ENABLED", "AGENT_CONTRACT_SHADOW",
        ))
        or first["EVIDENCE_MIN_RERANK_SCORE"] is not None
    ):
        raise ValueError("evidence_execution_treatments_changed")
    if adaptive and any(first.get(name) != value for name, value in {
        "TABLE_EVIDENCE_REPAIR_ENABLED": True, "EVIDENCE_SELECTION_ENABLED": True,
        "ADAPTIVE_EVIDENCE_MODEL": "qwen-flash", "ADAPTIVE_EVIDENCE_MAX_ROUNDS": 1,
        "ADAPTIVE_EVIDENCE_MAX_CANDIDATES": 100, "ADAPTIVE_EVIDENCE_MAX_INPUT_CHARS": 48000,
        "ADAPTIVE_EVIDENCE_MAX_CANDIDATE_CHARS": 4000, "ADAPTIVE_EVIDENCE_MAX_CONTEXT_CHARS": 20000,
        "ADAPTIVE_EVIDENCE_MAX_SECONDS": 90, "ADAPTIVE_EVIDENCE_MAX_OUTPUT_TOKENS": 1536,
    }.items()):
        raise ValueError("adaptive_execution_common_settings_changed")


def authorize_execution(
    prepared_dir: Path, output: Path, expected_version: str = "evidence_selection_pair_preparation_v1",
) -> dict[str, Any]:
    """另存用户批准与新共享账本绑定，不修改原始未批准提案。"""
    for item in read_json(prepared_dir / "manifest.json")["files"]:
        verify_files({item["file"]: item["sha256"]}, prepared_dir)
    prepared_path = prepared_dir / "运行资格与比较协议.json"
    prepared = read_json(prepared_path)
    if prepared.get("version") != expected_version:
        raise ValueError("evidence_execution_wrong_protocol")
    adaptive = expected_version == "adaptive_evidence_pair_preparation_v1"
    current = implementation_files()
    verify_execution_scope(prepared, current)
    for field in ("bound_files_sha256", "source_material_sha256", "dependency_sha256"):
        verify_files(prepared[field], ROOT)
    proposal_path = prepared_dir / "新预算提案.json"
    proposal = read_json(proposal_path)
    if proposal != prepared["budget_proposal"] or proposal["max_cost_cny"] != 5 or proposal["max_provider_requests"] != 200:
        raise ValueError("evidence_execution_budget_proposal_changed")
    output.mkdir(parents=True, exist_ok=False)
    approval = {
        "approved": True, "approval_text": "批准", "approval_date": now()[:10],
        "recorded_at": now(), "preparation_sha256": file_sha256(prepared_path),
        "proposal_sha256": file_sha256(proposal_path),
        "scope": "固定六题×两组一次真实/chat，5元及200次供应商HTTP尝试共享上限；不重试任务、不另调judge",
        "implementation_sha256": current,
        "adapter_changes_since_prepare": [
            name for name in sorted(set(current) | set(prepared["implementation_sha256"]))
            if current.get(name) != prepared["implementation_sha256"].get(name)
        ],
        "business_code_or_prompt_changes": [], "product_env_changed": False,
        "database_writes_allowed": False, "index_writes_allowed": False,
        "old_authorizations_reused": False, "additional_judge_calls": 0,
    }
    if adaptive:
        approval.update(
            scope="固定六题×两组一次真实/chat，5元及200次尝试共享；证据判定与补查计入，不重试任务、不另调评分judge",
            selection_judge_budget=prepared["selection_judge_budget"],
        )
    write_json(output / "批准与执行冻结.json", approval)
    budget = {
        "authorization": "A0_A1_adaptive_evidence_20261208" if adaptive else "E0_E1_evidence_20261208", "approved": True,
        "approval_text": "批准", "approval_date": approval["approval_date"],
        "proposal_sha256": file_sha256(proposal_path),
        "execution_binding_sha256": file_sha256(output / "批准与执行冻结.json"),
        **{key: proposal[key] for key in (
            "max_cost_cny", "max_provider_requests", "prices_per_million",
            "provider_host", "region", "price_source", "checked_at",
        )},
        "shared_ledger": str((output / "shared_budget.sqlite3").resolve()),
        "capture_provider_body": True,
    }
    validate_foundation_budget(budget)
    write_json(output / "budget.json", budget)
    return prepared


def execute_pair(prepared: dict[str, Any], output: Path, config: Any) -> dict[str, Any]:
    """实时只读预检后采集十二份回答，任何失败保留，预算耗尽停止。"""
    import httpx
    from eval.index_health import run_health
    from utils.api_security import parse_api_keys

    arms = tuple(prepared.get("arm_order", ARMS))
    approval = read_json(output / "批准与执行冻结.json")
    if implementation_files() != approval["implementation_sha256"]:
        raise ValueError("evidence_execution_frozen_code_changed")
    snapshots = [ROOT / name for name, digest in prepared["bound_files_sha256"].items() if digest == prepared["snapshot_sha256"]]
    if len(snapshots) != 1:
        raise ValueError("evidence_execution_snapshot_not_unique")
    snapshot = snapshots[0]
    sql_before = verify_live_snapshot(config, snapshot)
    write_json(output / "sql_before.json", sql_before)
    index_before = run_health(config, output / "index_before", ROOT)
    if sql_before["verified"] is not True or index_before["cache_comparison"]["all_ids_and_payloads_match"] is not True:
        raise ValueError("evidence_execution_live_data_changed")
    budget = read_json(output / "budget.json")
    ledger = SharedReservationLedger(budget)
    if ledger.snapshot()["attempts"]:
        raise ValueError("evidence_execution_budget_already_used")
    run_id = uuid.uuid4().hex[:12]
    write_json(output / "protocol.json", {
        "run_id": run_id, "schedule": prepared["schedule"], "arms": prepared["arms"],
        "budget_sha256": file_sha256(output / "budget.json"),
        "approval_sha256": file_sha256(output / "批准与执行冻结.json"),
        "no_task_retry": True, "reference_sent_to_inference": False, "arm_order": list(arms),
    })
    processes, logs, runtimes, records = {}, [], {}, []
    stop_reason = None
    try:
        for index, arm in enumerate(arms):
            port = 18020 + index
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", port))
            directory = output / arm
            directory.mkdir()
            env = os.environ.copy()
            env.update({
                name: str(value).lower() if isinstance(value, bool) else "" if value is None else str(value)
                for name, value in prepared["arms"][arm].items()
            })
            env.update(
                PYTHONPATH=".;src", PYTHONIOENCODING="utf-8",
                MEMORY_DB_PATH=str(directory / "memory.db"),
                OBSERVABILITY_LOG_DIR=str(directory / "trace"),
            )
            log = (directory / "runtime.log").open("x", encoding="utf-8")
            logs.append(log)
            processes[arm] = subprocess.Popen([
                str(ROOT / ".venv/Scripts/python.exe"), "-m", "eval", "pipeline-runtime",
                "--run", "--host", "127.0.0.1", "--port", str(port),
                "--sql-snapshot", str(snapshot), "--runtime-record", str(directory / "runtime.json"),
                "--capture-dir", str(directory / "capture"), "--budget", str(output / "budget.json"),
            ], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            print(json.dumps({"stage": "startup", "arm": arm, "provider_calls": ledger.snapshot()["attempts"]}), flush=True)
        with httpx.Client(timeout=900, trust_env=False) as client:
            for index, arm in enumerate(arms):
                deadline = time.monotonic() + 180
                while True:
                    if processes[arm].poll() is not None:
                        raise RuntimeError("evidence_execution_startup_failed_" + arm)
                    try:
                        response = client.get(f"http://127.0.0.1:{18020 + index}/health", timeout=3)
                        runtime = read_json(output / arm / "runtime.json")
                        if response.status_code == 200 and response.headers.get("X-Benchmark-Runtime") == runtime["runtime_id"]:
                            runtimes[arm] = runtime
                            break
                    except (httpx.HTTPError, OSError, ValueError):
                        pass
                    if time.monotonic() > deadline:
                        raise TimeoutError("evidence_execution_startup_timeout")
                    time.sleep(1)
            verify_preflight_runtimes(runtimes, prepared, provider_access="budgeted")
            for runtime in runtimes.values():
                if runtime["budget"] != budget:
                    raise ValueError("evidence_execution_runtime_budget_mismatch")
                verify_files(runtime["business_source_sha256"], ROOT)
                verify_files(runtime["prompt_sha256"], ROOT)
            write_json(output / "live_preflight.json", {
                "verified": True, "configuration_differences": prepared["configuration_differences"],
                "runtime_ids": {arm: runtime["runtime_id"] for arm, runtime in runtimes.items()},
                "provider_calls_before_tasks": ledger.snapshot(),
            })
            keys = parse_api_keys(config.API_KEYS)
            headers = {"Authorization": "Bearer " + sorted(keys)[0]} if keys else {}
            last_post = 0.0
            for item in prepared["schedule"]:
                wait = 6.2 - (time.monotonic() - last_post)
                if wait > 0:
                    time.sleep(wait)
                last_post = time.monotonic()
                arm = item["arm"]
                result = {
                    "sequence": item["sequence"], "task_id": item["task_id"], "arm": arm,
                    "category": item["category"], "started_at": now(), "error_type": None,
                    "request": {"question": item["turns"][0], "mode": "agent",
                                "user_id": f"bench-{run_id}-{item['session_suffix']}"},
                    "business_success": None,
                }
                started = time.perf_counter()
                try:
                    response = client.post(runtimes[arm]["url"] + "/chat", json=result["request"], headers=headers)
                    result.update(
                        http_status=response.status_code, raw_response=response.text,
                        runtime_id=response.headers.get("X-Benchmark-Runtime"),
                        trace_id=response.headers.get("X-Trace-ID"), response=response.json(),
                    )
                    if result["runtime_id"] != runtimes[arm]["runtime_id"]:
                        raise ValueError("evidence_execution_response_runtime_mismatch")
                except Exception as error:
                    result["error_type"] = type(error).__name__
                result["elapsed_seconds"] = time.perf_counter() - started
                write_json(output / "turns" / f"{item['sequence']:03d}_{item['task_id']}_{arm}.json", result)
                records.append(result)
                state = ledger.snapshot()
                print(json.dumps({
                    "sequence": item["sequence"], "task_id": item["task_id"], "arm": arm,
                    "http_status": result.get("http_status"), "error_type": result["error_type"],
                    "elapsed_seconds": round(result["elapsed_seconds"], 2), "shared_budget": state,
                }), flush=True)
                if state["stopped"] or state["attempts"] >= budget["max_provider_requests"] or state["reserved_cny"] >= budget["max_cost_cny"]:
                    stop_reason = "shared_provider_budget_exhausted"
                    break
    except Exception as error:
        stop_reason = type(error).__name__
        write_json(output / "execution_error.json", {"error_type": stop_reason, "recorded_at": now()})
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
        for process in processes.values():
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        for log in logs:
            log.close()
    sql_after = verify_live_snapshot(config, snapshot)
    write_json(output / "sql_after.json", sql_after)
    index_after = run_health(config, output / "index_after", ROOT)
    for field in ("bound_files_sha256", "source_material_sha256", "dependency_sha256"):
        verify_files(prepared[field], ROOT)
    unchanged = (
        sql_after["verified"] is True and index_before["cache_sha256"] == index_after["cache_sha256"]
        and index_before["cache_comparison"] == index_after["cache_comparison"]
        and implementation_files() == approval["implementation_sha256"]
    )
    summary = {
        "status": "collected_pending_human_review" if len(records) == 12 and stop_reason is None else "stopped_preserving_failure",
        "stop_reason": stop_reason, "http_turns": len(records),
        "http_status_counts": dict(Counter(str(row.get("http_status")) for row in records)),
        "shared_budget": ledger.snapshot(), "source_index_snapshot_implementation_unchanged": unchanged,
        "business_scores_pending": True, "reference_sent_to_inference": False,
        "additional_judge_calls": 0, "task_retries": 0,
        "all_spawned_processes_stopped": all(process.poll() is not None for process in processes.values()),
        "per_arm": {arm: {"http_turns": sum(row["arm"] == arm for row in records)} for arm in arms},
    }
    write_json(output / "summary.json", summary)
    return summary


def cmd_evidence_comparison_execute(args: argparse.Namespace) -> int:
    """执行已批准范围，默认预览；输出目录必须全新，禁止重复执行。"""
    if not args.run:
        print(json.dumps({"executed": False, "http_turns": 0, "provider_calls": 0}))
        return 0
    from dotenv import load_dotenv
    from config.rag_config import RAGConfig

    load_dotenv(ROOT / ".env", override=False)
    output = Path(args.out_dir).resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        raise ValueError("evidence_execution_requires_new_workspace_output")
    prepared = authorize_execution(
        Path(args.prepared_dir).resolve(), output,
        getattr(args, "preparation_version", "evidence_selection_pair_preparation_v1"),
    )
    config = RAGConfig()
    config.QDRANT_HOST = "127.0.0.1"
    print(json.dumps(execute_pair(prepared, output, config), ensure_ascii=False))
    return 0
