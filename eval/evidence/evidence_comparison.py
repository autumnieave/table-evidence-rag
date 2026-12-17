"""固定六题的引用修复配对准备与零模型调用预检，不形成付费授权。"""

from __future__ import annotations

import argparse
from datetime import date, datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from typing import Any
from zoneinfo import ZoneInfo

from eval.agent.agent_protocol import agent_public_tasks
from eval.benchmark_assets import file_sha256
from eval.benchmark_runtime import AGENT_CONFIG_FIELDS, EVIDENCE_CONFIG_FIELDS, verify_live_snapshot
from eval.foundation.foundation_execute import implementation_files
from eval.pipeline.pipeline_benchmark import CONFIG_FIELDS, read_json, write_json
from eval.pipeline.pipeline_holdout import verify_files


ROOT = Path(__file__).resolve().parents[2]
TASK_IDS = ("HOLD01", "HOLD07", "HOLD12", "HOLD13", "HOLD52", "HOLD60")
ARMS = ("E0_original", "E1_repaired")
TREATMENTS = ("TABLE_EVIDENCE_REPAIR_ENABLED", "EVIDENCE_SELECTION_ENABLED")
PRICE_SOURCE = "https://help.aliyun.com/zh/model-studio/model-pricing"


def validate_pricing_snapshot(prices: dict[str, Any], today: date | None = None) -> None:
    """要求预算使用当天官方价目快照，并校验其内容哈希格式。"""
    checked_at = prices.get("checked_at")
    try:
        checked_date = date.fromisoformat(checked_at)
    except (TypeError, ValueError):
        raise ValueError("evidence_comparison_current_pricing_required") from None
    digest = prices.get("pricing_file_sha256")
    if (
        checked_date != (today or date.today())
        or prices.get("price_source") != PRICE_SOURCE
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(char not in "0123456789abcdef" for char in digest)
    ):
        raise ValueError("evidence_comparison_current_pricing_required")


def build_preparation(
    root: Path, historical_path: Path, pricing_path: Path, config: Any,
    *, refresh_dependencies: bool = False,
) -> dict[str, Any]:
    """验证原题与来源并冻结两组设置；只将公开问题投影为十二次Agent请求。"""
    historical = read_json(historical_path)
    if historical.get("version") != "current_snapshot_agent_pair_preparation_v1":
        raise ValueError("evidence_comparison_requires_original_preparation")
    for key in ("bound_files_sha256", "source_material_sha256"):
        verify_files(historical[key], root)
    dependencies = historical["dependency_sha256"]
    if refresh_dependencies:
        dependencies = {name: file_sha256(root / name) for name in dependencies}
    else:
        verify_files(dependencies, root)
    dataset_paths = [
        root / name for name, digest in historical["bound_files_sha256"].items()
        if digest == historical["dataset_sha256"]
    ]
    if len(dataset_paths) != 1:
        raise ValueError("evidence_comparison_dataset_not_unique")
    public = agent_public_tasks(read_json(dataset_paths[0]), TASK_IDS)
    by_id = {task["task_id"]: task for task in public}
    if set(by_id) != set(TASK_IDS) or any(len(task["turns"]) != 1 for task in public):
        raise ValueError("evidence_comparison_requires_fixed_six_single_turn_tasks")
    tasks = [by_id[task_id] for task_id in TASK_IDS]
    fields = (*CONFIG_FIELDS, *AGENT_CONFIG_FIELDS, *EVIDENCE_CONFIG_FIELDS)
    shared = {name: getattr(config, name, None) for name in fields}
    shared.update(
        AGENT_RELIABILITY_ENABLED=False, AGENT_CONTRACT_SHADOW=False,
        QUERY_CACHE_ENABLED=False, SEMANTIC_CACHE_ENABLED=False,
        EVIDENCE_MIN_RERANK_SCORE=None,
    )
    if shared["AGENT_PLANNER_BACKEND"] != "langgraph" or shared["AGENT_LANGGRAPH_MULTI_AGENT"] is not True:
        raise ValueError("evidence_comparison_requires_current_agent_entry")
    historical_shared = historical["arms"]["C0_current"]
    if any(shared[name] != historical_shared[name] for name in historical_shared):
        raise ValueError("evidence_comparison_shared_runtime_changed")
    prices = read_json(pricing_path)
    validate_pricing_snapshot(prices)
    arms = {
        arm: {**shared, **{name: arm == ARMS[1] for name in TREATMENTS}}
        for arm in ARMS
    }
    schedule = []
    for number, task in enumerate(tasks):
        for arm in (ARMS if number % 2 == 0 else tuple(reversed(ARMS))):
            schedule.append({
                "sequence": len(schedule) + 1, "arm": arm, **task,
                "session_suffix": arm + "-" + task["task_id"],
            })
    bindings = {
        **historical["bound_files_sha256"],
        str(historical_path.relative_to(root)): file_sha256(historical_path),
        str(pricing_path.relative_to(root)): file_sha256(pricing_path),
    }
    return {
        "version": "evidence_selection_pair_preparation_v1",
        "recorded_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "status": "prepared_not_paid_execution_authorized",
        "task_ids": list(TASK_IDS), "tasks_per_arm": 6, "http_turns_total": 12,
        "public_tasks": tasks, "schedule": schedule,
        "arms": arms, "configuration_differences": list(TREATMENTS),
        "bound_files_sha256": bindings, "source_material_sha256": historical["source_material_sha256"],
        "dependency_sha256": dependencies,
        "dependency_changes_since_historical": [
            {"file": name, "historical_sha256": historical["dependency_sha256"][name], "current_sha256": digest}
            for name, digest in dependencies.items() if digest != historical["dependency_sha256"][name]
        ],
        "snapshot_sha256": historical["snapshot_sha256"],
        "evaluation_scope": "six_exposed_tasks_same_version_engineering_bundle_regression",
        "reference_sent_to_inference": False, "paid_execution_authorized": False,
        "common_reliability_setting": False, "task_retry_allowed": False,
        "additional_judge_calls": 0, "product_env_changed": False,
        "budget_proposal": {
            "approved": False, "max_cost_cny": 5, "max_provider_requests": 200,
            "shared_across_both_arms": True, "old_authorizations_reused": False,
            "prices_per_million": prices["comparison"]["prices_per_million"],
            "region": prices["region"], "provider_host": prices["provider_host"],
            "price_source": prices["price_source"], "checked_at": prices["checked_at"],
            "pricing_evidence_sha256": prices["pricing_file_sha256"],
            "scope": "6题×2组，各一次真实/chat；底层HTTP尝试及自动重试累计，不重试任务或另调judge",
            "stop_policy": "累计预留达5元或200次尝试前阻断新请求；失败保留，停止后不加预算",
            "billing_limit": "UTF-8字节上界预留是停止门槛，不是实际账单或预期花费",
        },
        "capture_requirements": [
            "真实重排输入及完整返回分数，包括异常；实际生成上下文及供应商最终HTTP正文",
            "候选选择Trace、原表绑定、最终引用标识、实际usage和HTTP端到端延迟",
        ],
        "scoring_protocol": {
            "answerable": "4道可答题分别评必答事实、完整性与证据支持；不以减少引用数当成功",
            "insufficient": "2道缺证据题评边界与无据断言；HOLD52合同预付款不得当已到账",
            "material_relevance": "逐条标必要事实／必要口径或背景／重复／无关／无法判断；统计所需事实是否被丢弃",
            "blind_review": "真实采集后集中匿名12份；引用使用次数不替代语义支持人工核验",
            "cost_latency": "实际usage与保守预留分列，失败和缺失不记零；小样本不发布稳定P95",
            "attribution": "只检验两项工程修复组合，不拆称单模块增益或全60题新准确率",
        },
    }


def verify_preflight_runtimes(
    runtimes: dict[str, Any], prepared: dict[str, Any],
    provider_access: str = "denied_external_http",
) -> None:
    """核对真实进程与登记配置；按需候选另核全部判定预算，不复用旧组别。"""
    arms = tuple(prepared.get("arm_order", ARMS))
    if set(runtimes) != set(arms):
        raise ValueError("evidence_preflight_missing_arm")
    first = runtimes[arms[0]]
    for arm, runtime in runtimes.items():
        actual = {**runtime["selected_config"], **runtime["agent_config"], **runtime["evidence_config"]}
        if prepared.get("version") == "adaptive_evidence_pair_preparation_v1":
            actual.update(runtime.get("adaptive_config", {}))
        if (
            runtime.get("startup_verified") is not True
            or runtime.get("provider_access") != provider_access
            or runtime["sql_runtime"].get("verified") is not True
            or runtime["sql_runtime"]["snapshot_sha256"] != prepared["snapshot_sha256"]
            or actual != prepared["arms"][arm]
            or runtime["business_source_sha256"] != first["business_source_sha256"]
            or runtime["prompt_sha256"] != first["prompt_sha256"]
        ):
            raise ValueError("evidence_preflight_runtime_mismatch")


def run_live_preflight(prepared: dict[str, Any], output: Path, config: Any) -> dict[str, Any]:
    """只读核四表和主索引，启动两组外部HTTP禁用的本地API，健康核验后关闭。"""
    import httpx
    from eval.index_health import run_health

    arms = tuple(prepared.get("arm_order", ARMS))
    snapshot_paths = [
        ROOT / name for name, digest in prepared["bound_files_sha256"].items()
        if digest == prepared["snapshot_sha256"]
    ]
    if len(snapshot_paths) != 1:
        raise ValueError("evidence_preflight_snapshot_not_unique")
    snapshot = snapshot_paths[0]
    sql = verify_live_snapshot(config, snapshot)
    write_json(output / "sql_live.json", sql)
    if sql["verified"] is not True:
        raise ValueError("evidence_preflight_live_snapshot_mismatch")
    index = run_health(config, output / "index_live", ROOT)
    if index["cache_comparison"]["all_ids_and_payloads_match"] is not True:
        raise ValueError("evidence_preflight_index_cache_mismatch")
    processes, logs, runtimes = {}, [], {}
    health_checks = {}
    try:
        for number, arm in enumerate(arms):
            port = 18020 + number
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", port))
            directory = output / arm
            directory.mkdir()
            env = os.environ.copy()
            env.update(
                {name: str(value).lower() if isinstance(value, bool) else "" if value is None else str(value)
                 for name, value in prepared["arms"][arm].items()}
            )
            env.update(
                PYTHONPATH=".;src", PYTHONIOENCODING="utf-8",
                MEMORY_DB_PATH=str(directory / "memory.db"),
                OBSERVABILITY_LOG_DIR=str(directory / "trace"),
            )
            log = (directory / "runtime.log").open("x", encoding="utf-8")
            logs.append(log)
            command = [
                str(ROOT / ".venv/Scripts/python.exe"), "-m", "eval", "pipeline-runtime",
                "--run", "--deny-provider", "--host", "127.0.0.1", "--port", str(port),
                "--sql-snapshot", str(snapshot), "--runtime-record", str(directory / "runtime.json"),
                "--capture-dir", str(directory / "capture"),
            ]
            processes[arm] = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            print(json.dumps({"stage": "preflight_startup", "arm": arm, "port": port}), flush=True)
        with httpx.Client(timeout=3, trust_env=False) as client:
            for number, arm in enumerate(arms):
                deadline = time.monotonic() + 180
                while True:
                    if processes[arm].poll() is not None:
                        raise RuntimeError("evidence_preflight_startup_failed_" + arm)
                    try:
                        response = client.get(f"http://127.0.0.1:{18020 + number}/health")
                        runtime = read_json(output / arm / "runtime.json")
                        if response.status_code == 200 and response.headers.get("X-Benchmark-Runtime") == runtime["runtime_id"]:
                            runtimes[arm] = runtime
                            health_checks[arm] = response.json()
                            break
                    except (httpx.HTTPError, OSError, ValueError):
                        pass
                    if time.monotonic() >= deadline:
                        raise TimeoutError("evidence_preflight_startup_timeout")
                    time.sleep(1)
        verify_preflight_runtimes(runtimes, prepared)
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
    return {
        "status": "live_preflight_passed_not_paid_execution_authorized",
        "snapshot_sha256": sql["snapshot_sha256"],
        "index_cache_sha256": index["cache_sha256"], "index_comparison": index["cache_comparison"],
        "runtime_ids": {arm: runtime["runtime_id"] for arm, runtime in runtimes.items()},
        "health_checks": health_checks, "configuration_differences": prepared["configuration_differences"],
        "provider_access": "denied_external_http", "model_calls": 0, "chat_calls": 0,
        "all_spawned_processes_stopped": all(process.poll() is not None for process in processes.values()),
    }


def cmd_evidence_comparison_prepare(args: argparse.Namespace) -> int:
    """统一入口准备固定比较、做离线调度及可选只读预检，拒绝覆盖旧目录。"""
    from config.rag_config import RAGConfig
    from dotenv import load_dotenv

    output = Path(args.out_dir).resolve()
    if output.exists() or not output.is_relative_to(ROOT):
        raise ValueError("evidence_comparison_requires_new_workspace_output")
    load_dotenv(ROOT / ".env", override=False)
    config = RAGConfig()
    config.QDRANT_HOST = "127.0.0.1"
    prepared = build_preparation(
        ROOT, Path(args.historical_preparation).resolve(), Path(args.pricing_proposal).resolve(), config,
    )
    output.mkdir(parents=True)
    mock = [
        {"sequence": item["sequence"], "arm": item["arm"],
         "request": {"question": item["turns"][0], "mode": "agent",
                     "user_id": "bench-offline-" + item["session_suffix"]},
         "synthetic_mock_only": True, "business_success": None}
        for item in prepared["schedule"]
    ]
    write_json(output / "离线公开调度核对.json", {"items": mock, "model_calls": 0, "http_calls": 0})
    write_json(output / "新预算提案.json", prepared["budget_proposal"])
    if args.preflight:
        try:
            preflight = run_live_preflight(prepared, output / "preflight", config)
        except Exception as error:
            preflight = {"status": "blocked_before_paid_execution", "error_type": type(error).__name__}
        write_json(output / "运行预检.json", preflight)
    prepared["implementation_sha256"] = implementation_files()
    verify_files(prepared["bound_files_sha256"], ROOT)
    verify_files(prepared["source_material_sha256"], ROOT)
    write_json(output / "运行资格与比较协议.json", prepared)
    write_json(output / "manifest.json", {"files": [
        {"file": str(path.relative_to(output)), "sha256": file_sha256(path)}
        for path in sorted(output.rglob("*")) if path.is_file() and path.suffix not in {".db", ".sqlite3"}
    ]})
    print(json.dumps({
        "status": prepared["status"], "tasks_per_arm": 6, "http_turns_total": 12,
        "model_calls": 0, "preflight": preflight["status"] if args.preflight else "not_requested",
        "paid_execution_authorized": False,
    }, ensure_ascii=False))
    return 0
