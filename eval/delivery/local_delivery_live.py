"""本机真实SSE交付验收；按独立六轮或两轮范围复用预算及原API装配。"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
from threading import Lock
import time
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from eval.benchmark_assets import file_sha256
from eval.benchmark_budget import PROVIDER_DISPATCH_ALLOWED, SharedReservationLedger, validate_foundation_budget
from eval.benchmark_runtime import verify_live_snapshot
from eval.index_health import run_health
from eval.delivery.local_delivery import CASES, load_replay
from eval.pipeline.pipeline_benchmark import read_json, write_json


ROOT = Path(__file__).resolve().parents[2]
AUTHORIZATION = "local_delivery_sse_20261208"


def delivery_schedule(fixture: dict[str, Any]) -> list[dict[str, Any]]:
    """仅从原题构建六轮公开请求，不把历史回答传入推理。"""
    schedule = []
    if [(item["category"], item["task_id"]) for item in fixture["cases"]] != list(CASES):
        raise ValueError("delivery_case_scope_changed")
    for case in fixture["cases"]:
        for number, question in enumerate(case["questions"], 1):
            schedule.append({"task_id": case["task_id"], "turn": number, "question": question,
                             "session_group": case["task_id"], "reset_followup": False})
        if case["category"] == "multi_turn":
            schedule.append({
                "task_id": case["task_id"], "turn": 2, "question": case["questions"][1],
                "session_group": "reset-followup", "reset_followup": True,
            })
    if len(schedule) != 6:
        raise ValueError("delivery_requires_six_turns")
    return schedule


class DeliveryRequestGate:
    """限定公开问题顺序及身份关系，重复或额外请求在模型调用前拒绝。"""

    def __init__(self, schedule: list[dict[str, Any]]) -> None:
        """使用获批公开调度初始化进程内计数。"""
        self.schedule = schedule
        self.index = 0
        self.identities: dict[str, str] = {}
        self.lock = Lock()

    def accept(self, payload: dict[str, Any]) -> dict[str, Any]:
        """验证原题、Agent模式、任务间隔离、多轮继承及重置换身份。"""
        with self.lock:
            if self.index >= len(self.schedule):
                raise ValueError(f"delivery_{len(self.schedule)}_turn_limit")
            item = self.schedule[self.index]
            identity = payload.get("user_id")
            if (
                payload.get("mode") != "agent" or payload.get("question") != item["question"]
                or not isinstance(identity, str) or not identity.strip()
            ):
                raise ValueError("delivery_request_outside_scope")
            group = item["session_group"]
            if group in self.identities:
                if self.identities[group] != identity:
                    raise ValueError("delivery_multiturn_identity_changed")
            elif identity in self.identities.values():
                raise ValueError("delivery_new_session_reused_identity")
            self.identities[group] = identity
            self.index += 1
            return {"sequence": self.index, **item, "user_id": identity}


def install_delivery_guard(app: Any, output: Path) -> None:
    """给验收进程加限定轮数门禁，不修改产品API或推理逻辑。"""
    from fastapi.responses import JSONResponse

    budget = read_json(output / "budget.json")
    approval_path = output / "批准与执行冻结.json"
    if budget["execution_binding_sha256"] != file_sha256(approval_path):
        raise ValueError("delivery_approval_binding_changed")
    approval = read_json(approval_path)
    gate = DeliveryRequestGate(approval["schedule"])
    clarification_scope = budget["authorization"] == "local_clarification_sse_20261208"
    candidate_scope = budget["authorization"] in {
        "local_candidate_a1_j2_20261216", "local_candidate_source_recheck_20261216",
    }
    delivery_mode = f"live-budgeted-{len(approval['schedule'])}-turns"

    @app.middleware("http")
    async def scope_guard(request: Any, call_next: Any) -> Any:
        """只放行获批新SSE；普通chat、旧澄清接口及续传均拒绝。"""
        record = None
        if request.url.path in {"/chat", "/chat/clarify", "/chat/stream"} and request.method == "POST":
            try:
                if request.url.path != "/chat/stream" or request.headers.get("Last-Event-ID"):
                    raise ValueError("delivery_only_fresh_sse_allowed")
                record = gate.accept(await request.json())
            except (ValueError, TypeError):
                return JSONResponse(status_code=409, content={"detail": "delivery_request_outside_approved_scope"})
            with (output / "实际请求范围.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        token = PROVIDER_DISPATCH_ALLOWED.set(
            not (clarification_scope and record is not None and record["sequence"] == 1),
        )
        try:
            response = await call_next(request)
            response.headers["X-Delivery-Mode"] = delivery_mode
            return response
        finally:
            PROVIDER_DISPATCH_ALLOWED.reset(token)


def authorize_delivery(prepared: Path, output: Path) -> dict[str, Any]:
    """根据本次用户批准冻结新范围和账本，不借用旧额度或覆盖历史文件。"""
    proposal_path = prepared / "真实SSE演示预算草案.json"
    proposal = read_json(proposal_path)
    clarification_scope = proposal.get("authorization") == "local_clarification_sse_20261208"
    maximum, attempts, turns = (1, 30, 2) if clarification_scope else (3, 100, 6)
    if (
        proposal.get("authorization") not in {AUTHORIZATION, "local_clarification_sse_20261208"}
        or proposal.get("approved") is not False
        or proposal.get("max_cost_cny") != maximum or proposal.get("max_provider_requests") != attempts
        or proposal.get("api_turns") != turns or proposal.get("old_budgets_reused") is not False
        or proposal.get("automatic_task_retries") != 0 or proposal.get("additional_judge_calls") != 0
    ):
        raise ValueError("delivery_budget_proposal_changed")
    if clarification_scope:
        from eval.delivery.local_clarification import implementation_fingerprints, load_clarification

        fixture = load_clarification(prepared)
        frozen = read_json(prepared / "准备汇总.json")
        if (
            len(fixture["schedule"]) != 2 or proposal.get("first_turn_provider_calls_allowed") is not False
            or output != Path(proposal["execution_output"]).resolve()
        ):
            raise ValueError("clarification_execution_scope_changed")
        if implementation_fingerprints(ROOT) != frozen["implementation_sha256"]:
            raise ValueError("clarification_prepared_implementation_changed")
    else:
        fixture = load_replay(prepared)
    qualification = read_json(prepared.parent / "01_冻结准备/运行资格草案.json")
    for name, digest in qualification["implementation_sha256"].items():
        if not clarification_scope and Path(name).parts[0] == "src" and file_sha256(ROOT / name) != digest:
            raise ValueError("delivery_business_source_changed_since_comparison")
    configuration = read_json(prepared / "F1候选配置.json")
    if configuration["comparison_candidate"] != qualification["arms"]["F1_reliability"]:
        raise ValueError("delivery_candidate_configuration_changed")
    rates_path = prepared.parent / "03_批准执行/comparison_budget.json"
    rates = read_json(rates_path)
    today = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    if rates["checked_at"] != today:
        raise ValueError("delivery_requires_current_dated_pricing")
    config = {
        **configuration["comparison_candidate"], **configuration["local_process_overrides"],
        "MEMORY_DB_PATH": str(output / "state/chat_memory.db"),
        "AGENT_LANGGRAPH_CHECKPOINT_PATH": str(output / "state/checkpoints.sqlite"),
        "OBSERVABILITY_LOG_DIR": str(output / "logs"),
    }
    implementation = {
        str(path.relative_to(ROOT)): file_sha256(path)
        for directory in ("src", "eval", "qa-frontend/src")
        for path in sorted((ROOT / directory).rglob("*"))
        if path.is_file() and path.suffix in {".py", ".json", ".jsonl", ".jsx", ".js", ".cjs", ".css"}
        and "__pycache__" not in path.parts
    }
    approval = {
        "version": "local_clarification_two_sse_approval_v1" if clarification_scope else "local_delivery_six_sse_approval_v1",
        "authorization": proposal["authorization"], "approved": True,
        "approval_text": "批准", "approval_date": today,
        "proposal_sha256": file_sha256(proposal_path),
        "pricing_source_file_sha256": file_sha256(rates_path),
        "prepared_manifest_sha256": file_sha256(prepared / "manifest.json"),
        "schedule": fixture["schedule"] if clarification_scope else delivery_schedule(fixture), "configuration": config,
        "implementation_sha256": implementation,
        "sql_snapshot": str(ROOT / qualification["sql_snapshot_path"]),
        "snapshot_sha256": qualification["snapshot_sha256"],
        "default_env_sha256": file_sha256(ROOT / ".env"),
        "frontend_env_sha256": file_sha256(ROOT / "qa-frontend/.env"),
        "old_budget_reused": False, "answers_or_gold_in_schedule": False,
        "database_writes_allowed": False, "index_writes_allowed": False,
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "批准与执行冻结.json", approval)
    budget = {
        **{name: rates[name] for name in (
            "prices_per_million", "region", "provider_host", "price_source", "checked_at",
        )},
        "authorization": proposal["authorization"], "approved": True, "approval_text": "批准",
        "approval_date": today, "max_cost_cny": maximum, "max_provider_requests": attempts,
        "proposal_sha256": file_sha256(proposal_path),
        "execution_binding_sha256": file_sha256(output / "批准与执行冻结.json"),
        "shared_ledger": str(output / "shared_budget.sqlite3"), "capture_provider_body": True,
    }
    validate_foundation_budget(budget)
    write_json(output / "budget.json", budget)
    return approval


def execute_delivery(
    prepared: Path, output: Path, *, approval_text: str = "",
) -> dict[str, Any]:
    """启动预算受控API和前端，执行本次限定轮数后关闭临时进程并保全原件。"""
    from config.rag_config import RAGConfig

    for port in (18000, 5173):
        with socket.socket() as connection:
            if connection.connect_ex(("127.0.0.1", port)) == 0:
                raise ValueError("delivery_port_already_in_use")
    candidate_scope = read_json(prepared / "真实SSE演示预算草案.json").get(
        "authorization",
    ) in {"local_candidate_a1_j2_20261216", "local_candidate_source_recheck_20261216"}
    if candidate_scope:
        from eval.delivery.local_candidate import authorize_candidate, candidate_launch

        approval = authorize_candidate(prepared, output, approval_text)
    else:
        approval = authorize_delivery(prepared, output)
    config = RAGConfig()
    config.QDRANT_HOST = "127.0.0.1"
    before = verify_live_snapshot(config, Path(approval["sql_snapshot"]))
    write_json(output / "sql_before.json", before)
    if not before["verified"] or before["snapshot_sha256"] != approval["snapshot_sha256"]:
        raise ValueError("delivery_readonly_snapshot_changed")
    index_before = run_health(config, output / "index_before", ROOT)
    budget = read_json(output / "budget.json")
    ledger = SharedReservationLedger(budget)
    processes = []
    logs = []
    failure = None
    try:
        env = os.environ.copy()
        env.update({name: str(value).lower() if isinstance(value, bool) else "" if value is None else str(value)
                    for name, value in approval["configuration"].items()})
        env.update(PYTHONIOENCODING="utf-8", PYTHONPATH=".;src")
        if candidate_scope:
            env.update(candidate_launch(output).environment)
        commands = [
            ([str(ROOT / ".venv/Scripts/python.exe"), "-X", "utf8", "-m", "eval", "pipeline-runtime",
              "--run", "--host", "127.0.0.1", "--port", "18000",
              "--sql-snapshot", approval["sql_snapshot"], "--runtime-record", str(output / "runtime.json"),
              "--capture-dir", str(output / "capture"), "--budget", str(output / "budget.json")], ROOT),
            (["node", "node_modules/vite/bin/vite.js", "--host", "localhost", "--port", "5173",
              "--strictPort"], ROOT / "qa-frontend"),
        ]
        if candidate_scope:
            commands[0] = (
                [str(ROOT / ".venv/Scripts/python.exe"), "-X", "utf8", "-m", "eval",
                 "local-candidate", "serve-candidate", "--out-dir", str(output)], ROOT,
            )
        for number, (command, cwd) in enumerate(commands):
            log = (output / f"service_{number}.log").open("x", encoding="utf-8")
            logs.append(log)
            processes.append(subprocess.Popen(
                command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ))
        deadline = time.monotonic() + 180
        with httpx.Client(timeout=3, trust_env=False) as client:
            while True:
                if any(process.poll() is not None for process in processes):
                    raise RuntimeError("delivery_service_startup_failed")
                try:
                    response = client.get("http://127.0.0.1:18000/health")
                    runtime = read_json(output / "runtime.json")
                    frontend = client.get("http://localhost:5173")
                    if response.status_code == 200 and frontend.status_code == 200:
                        if response.headers.get("X-Benchmark-Runtime") != runtime["runtime_id"]:
                            raise ValueError("delivery_runtime_identity_mismatch")
                        combined = {**runtime["selected_config"], **runtime["agent_config"],
                                    **runtime["evidence_config"], **runtime["adaptive_config"]}
                        if any(combined[name] != value for name, value in
                               approval["configuration"].items() if name in combined):
                            raise ValueError("delivery_runtime_configuration_mismatch")
                        if ledger.snapshot()["attempts"] != 0:
                            raise ValueError("delivery_unexpected_provider_calls_before_demo")
                        if candidate_scope and (
                            response.headers.get("X-Local-Profile") != "a1_j2"
                            or response.headers.get("X-Local-Planner") != "LangGraphPlanner"
                        ):
                            raise ValueError("candidate_actual_runtime_identity_mismatch")
                        break
                except (httpx.HTTPError, OSError):
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("delivery_startup_timeout")
                time.sleep(1)
        write_json(output / "live_preflight.json", {
            "verified": True, "runtime_id": runtime["runtime_id"], "provider_attempts_before_demo": 0,
            "candidate_config_verified": True, "readonly_snapshot_verified": True,
        })
        browser = subprocess.run(
            ["node", str(ROOT / "eval/templates/local_delivery_live_browser.cjs"),
             str(output), "http://localhost:5173"], cwd=ROOT, env=env, timeout=2400,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        (output / "browser.log").write_text(browser.stdout, encoding="utf-8")
        if browser.returncode:
            failure = "delivery_browser_acceptance_incomplete"
    except Exception as error:
        failure = type(error).__name__ + ":" + str(error)
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                else:
                    process.terminate()
                process.wait(timeout=15)
        for log in logs:
            log.close()
    after = verify_live_snapshot(config, Path(approval["sql_snapshot"]))
    write_json(output / "sql_after.json", after)
    index_after = run_health(config, output / "index_after", ROOT)
    result = {
        "status": "completed_pending_answer_audit" if failure is None else "stopped_preserved_not_retried",
        "failure": failure, "budget": ledger.snapshot(),
        "sql_before_after_verified": before["verified"] and after["verified"],
        "index_cache_unchanged": index_before["cache_sha256"] == index_after["cache_sha256"],
        "index_points_before": index_before["cache_comparison"]["live_points"],
        "index_points_after": index_after["cache_comparison"]["live_points"],
        "default_env_unchanged": file_sha256(ROOT / ".env") == approval["default_env_sha256"],
        "frontend_env_unchanged": file_sha256(ROOT / "qa-frontend/.env") == approval["frontend_env_sha256"],
        "implementation_unchanged": all(file_sha256(ROOT / name) == digest
                                        for name, digest in approval["implementation_sha256"].items()),
        "temporary_services_closed": True, "not_a_new_accuracy_experiment": True,
    }
    write_json(output / "执行汇总.json", result)
    write_json(output / "manifest.json", {"files": {
        str(path.relative_to(output)): file_sha256(path)
        for path in sorted(output.rglob("*")) if path.is_file()
    }})
    return result


def cmd_local_delivery_execute(args: argparse.Namespace) -> int:
    """统一eval入口；只有显式run才消耗本次已批准预算。"""
    if not args.run:
        proposal = read_json(Path(args.prepared_dir) / "真实SSE演示预算草案.json")
        print(json.dumps({"executed": False, "model_calls": 0, "proposed_scope_turns": proposal["api_turns"]}))
        return 0
    result = execute_delivery(Path(args.prepared_dir).resolve(), Path(args.out_dir).resolve())
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["failure"] is None else 2
