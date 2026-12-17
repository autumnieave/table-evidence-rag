"""执行本次明确批准的两份抽取与一次双组比较，保留失败及原件。"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any
import uuid
from zoneinfo import ZoneInfo

from eval.agent.agent_comparison import ARMS, FINAL_ARMS, FINAL_VERSION
from eval.benchmark_assets import file_sha256
from eval.benchmark_budget import ProviderBudgetExceeded, ProviderMeter, SharedReservationLedger
from eval.benchmark_runtime import verify_live_snapshot
from eval.pipeline.pipeline_benchmark import read_json, write_json
from eval.pipeline.pipeline_holdout import verify_files


ROOT = Path(__file__).resolve().parents[2]
PREPARED = ROOT / "训练结果数据/基础验收收口_20261207"


def now() -> str:
    """返回客户端所在时区的记录时间。"""
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def implementation_files() -> dict[str, str]:
    """冻结当前执行适配器及业务实现，不采集凭据。"""
    return {
        str(path.relative_to(ROOT)): file_sha256(path)
        for directory in ("src", "eval", "tests")
        for path in sorted((ROOT / directory).rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
        and (path.suffix == ".py" or directory == "src" and "prompts" in path.parts and path.suffix in {".json", ".jsonl"})
    }


def authorize(output: Path) -> dict[str, Any]:
    """把本次用户批准另存为不可覆盖记录，保留原提案的未批准状态。"""
    proposal_path = PREPARED / "阶段收口与预算提案/新预算与执行配置提案.json"
    extraction_path = PREPARED / "A2_受限执行配置提案/执行请求提案.json"
    comparison_path = PREPARED / "C0_C1_比较准备/运行资格草案.json"
    proposal, extraction, comparison = map(read_json, (proposal_path, extraction_path, comparison_path))
    current = implementation_files()
    historical_business = {name: digest for name, digest in comparison["implementation_sha256"].items() if Path(name).parts[0] == "src"}
    if historical_business != {name: digest for name, digest in current.items() if Path(name).parts[0] == "src"}:
        raise ValueError("business_code_changed_since_approved_proposal")
    verify_files(comparison["bound_files_sha256"], ROOT)
    verify_files(comparison["source_material_sha256"], ROOT)
    verify_files(comparison["dependency_sha256"], ROOT)
    preview = read_json(PREPARED / "A2_两份财报请求准备/summary.json")
    verify_files(preview["source_files_sha256"], ROOT)
    if file_sha256(PREPARED / "A2_两份财报请求准备/summary.json") != extraction["prepared_summary_sha256"]:
        raise ValueError("extraction_preparation_changed")
    if len(extraction["requests"]) != 14 or proposal["total_max_provider_attempts"] != 1514:
        raise ValueError("approved_scope_changed")
    output.mkdir(parents=True, exist_ok=False)
    approval = {
        "version": "foundation_user_approval_execution_v1", "approved": True,
        "approval_text": "批准", "approval_date": "2026-12-07", "recorded_at": now(),
        "scope": "两份PDF固定14请求及60题双组130轮一次比较；52元1514次，分项不互借",
        "proposal_sha256": file_sha256(proposal_path),
        "extraction_proposal_sha256": file_sha256(extraction_path),
        "comparison_preparation_sha256": file_sha256(comparison_path),
        "reference_sha256": file_sha256(ROOT / "eval/plans/foundation_extraction_reference_20261207.json"),
        "implementation_sha256": current,
        "adapter_changes_since_prepare": [
            name for name, digest in current.items()
            if Path(name).parts[0] != "src" and comparison["implementation_sha256"].get(name) != digest
        ],
        "business_code_or_prompt_changes": [], "product_env_changed": False,
        "database_writes_allowed": False, "index_writes_allowed": False,
        "old_budgets_reused": False, "additional_diagnostic_or_judge_calls": 0,
    }
    write_json(output / "批准与执行冻结.json", approval)
    for key, authorization in (("extraction", "A2_two_reports_20261207"), ("comparison", "C0_C1_shared_20261207")):
        scope = proposal[key]
        budget = {
            "authorization": authorization, "approved": True,
            "approval_text": "批准", "approval_date": "2026-12-07",
            "proposal_sha256": file_sha256(proposal_path),
            "execution_binding_sha256": file_sha256(output / "批准与执行冻结.json"),
            "max_cost_cny": scope["max_cost_cny"],
            "max_provider_requests": scope.get("request_limit", scope.get("max_provider_requests")),
            "prices_per_million": scope["prices_per_million"],
            "shared_ledger": str((output / f"{key}_shared_budget.sqlite3").resolve()),
            "capture_provider_body": True,
            **{name: proposal[name] for name in ("region", "provider_host", "price_source", "checked_at")},
        }
        write_json(output / f"{key}_budget.json", budget)
    return approval


def verify_approval(output: Path) -> dict[str, Any]:
    """每阶段重新校验已批准实现，不能改完代码后无声继续同一运行。"""
    approval = read_json(output / "批准与执行冻结.json")
    if approval.get("approved") is not True or approval["implementation_sha256"] != implementation_files():
        raise ValueError("approved_execution_implementation_changed")
    return approval


def authorize_final_comparison(
    preparation_path: Path, proposal_path: Path, output: Path,
) -> dict[str, Any]:
    """在用户新批准后绑定最终双组范围；不继承旧抽取或比较授权。"""
    from eval.benchmark_budget import validate_foundation_budget

    prepared, proposal = read_json(preparation_path), read_json(proposal_path)
    if (
        prepared.get("version") != FINAL_VERSION
        or tuple(prepared.get("arms", {})) != FINAL_ARMS
        or prepared.get("http_turns_total") != 130
        or prepared.get("configuration_differences") != ["AGENT_RELIABILITY_ENABLED"]
        or proposal.get("version") != "final_agent_pair_budget_proposal_v1"
        or proposal.get("approved") is not False
        or proposal.get("authorization") != "F0_F1_final_20261208"
        or proposal.get("preparation_sha256") != file_sha256(preparation_path)
        or proposal.get("http_turns_total") != 130
        or proposal.get("additional_diagnostic_or_judge_calls") != 0
        or proposal.get("old_budgets_reused") is not False
    ):
        raise ValueError("final_comparison_scope_or_proposal_changed")
    for arm in FINAL_ARMS:
        config = prepared["arms"][arm]
        if (
            config.get("ADAPTIVE_EVIDENCE_ENABLED") is not False
            or config.get("AGENT_RELIABILITY_ENABLED") is not (arm == FINAL_ARMS[1])
            or any(config.get(name) is not False for name in (
                "QUERY_CACHE_ENABLED", "SEMANTIC_CACHE_ENABLED", "AGENT_CONTRACT_SHADOW",
            ))
        ):
            raise ValueError("final_comparison_treatment_changed")
    current = implementation_files()
    if prepared["implementation_sha256"] != current:
        raise ValueError("final_comparison_implementation_changed")
    for key in ("bound_files_sha256", "source_material_sha256", "dependency_sha256"):
        verify_files(prepared[key], ROOT)
    verify_files(proposal["pricing_files_sha256"], ROOT)
    approval = {
        "version": "final_agent_pair_user_approval_v1", "approved": True,
        "approval_text": "批准", "approval_date": now()[:10], "recorded_at": now(),
        "scope": "最终60任务双组130轮一次比较；不包含抽取、视觉、按需证据或新增评审调用",
        "proposal_sha256": file_sha256(proposal_path),
        "comparison_preparation_sha256": file_sha256(preparation_path),
        "comparison_preparation_path": str(preparation_path.resolve()),
        "implementation_sha256": current, "old_budgets_reused": False,
        "product_env_changed": False, "database_writes_allowed": False, "index_writes_allowed": False,
    }
    budget = {
        **{name: proposal[name] for name in (
            "authorization", "max_cost_cny", "max_provider_requests", "prices_per_million",
            "region", "provider_host", "price_source", "checked_at",
        )},
        "approved": True, "approval_text": "批准", "approval_date": now()[:10],
        "proposal_sha256": file_sha256(proposal_path),
        "execution_binding_sha256": "0" * 64,
        "shared_ledger": str((output / "comparison_shared_budget.sqlite3").resolve()),
        "capture_provider_body": True,
    }
    validate_foundation_budget(budget)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "批准与执行冻结.json", approval)
    budget["execution_binding_sha256"] = file_sha256(output / "批准与执行冻结.json")
    write_json(output / "comparison_budget.json", budget)
    return approval


def compare_selected_fields(records: dict[str, Any], reference: dict[str, Any]) -> list[dict[str, Any]]:
    """评分侧按原文单位比较选定字段，净现金流保持元，其余按万元两位。"""
    results = []
    for report in reference["reports"]:
        for field in report["fields"]:
            raw = records.get(report["report_id"], {}).get(field["sheet"], {}).get(field["field"])
            original = Decimal(field["original_yuan"])
            expected = original if field["field"] == "net_cash_flow" else (original / 10000).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            actual = Decimal(str(raw)) if raw is not None and not isinstance(raw, bool) else None
            matched = actual is not None and actual.is_finite() and abs(actual - expected) <= Decimal("0.005")
            results.append({
                "report_id": report["report_id"], **field,
                "expected_target_value": str(expected),
                "target_unit": "元" if field["field"] == "net_cash_flow" else "万元",
                "actual": str(actual) if actual is not None else None,
                "status": "matched" if matched else "missing" if actual is None else "mismatched",
            })
    return results


def execute_extraction(output: Path) -> dict[str, Any]:
    """发送固定首候选请求，零客户端重试，抽取不接触业务数据库。"""
    import httpx
    import pandas as pd
    from tools.financial_extraction import FinancialRecordValidator, parse_extraction_record

    approval = verify_approval(output)
    proposal_path = PREPARED / "A2_受限执行配置提案/执行请求提案.json"
    if file_sha256(proposal_path) != approval["extraction_proposal_sha256"]:
        raise ValueError("approved_extraction_payload_changed")
    proposal = read_json(proposal_path)
    destination = output / "A2_real"
    destination.mkdir(exist_ok=False)
    budget = read_json(output / "extraction_budget.json")
    meter = ProviderMeter(budget, destination / "capture/provider_usage")
    meter.install()
    schema = ROOT / "data_corpus/全部数据/正式数据/附件3：数据库-表名及字段说明.xlsx"
    sheets = ("资产负债表", "利润表", "现金流量表", "核心业绩指标表")
    fields = {sheet: pd.read_excel(schema, sheet_name=sheet)["字段名称"].dropna().tolist() for sheet in sheets}
    records: dict[str, Any] = {}
    attempts = []
    with httpx.Client(timeout=180, trust_env=False) as client:
        for request in proposal["requests"]:
            payload = deepcopy(request["payload"])
            payload.update(payload.pop("extra_body", {}))
            started = time.perf_counter()
            result = {name: request[name] for name in ("request_id", "report_id", "stage", "sheet")}
            result.update(started_at=now(), error_type=None)
            try:
                response = client.post(
                    "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
                    headers={"Authorization": "Bearer " + os.environ["DASHSCOPE_API_KEY"]},
                    json=payload,
                )
                result.update(http_status=response.status_code, raw_response=response.text)
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                result["content"] = content
                if request["stage"] == "title_candidate":
                    title = json.loads(content.strip().removeprefix("```json").removesuffix("```").strip())
                    if title.get("is_title") is not True:
                        raise ValueError("PreparedTitleBranchRejected")
                else:
                    parsed = parse_extraction_record(content, fields[request["sheet"]])
                    code, year, period = request["report_id"].split("_")
                    if str(parsed.get("stock_code")) != code or str(parsed.get("report_year")) != year or parsed.get("report_period") != period:
                        raise ValueError("ExtractedReportIdentityMismatch")
                    records.setdefault(request["report_id"], {})[request["sheet"]] = parsed
                    result["parsed"] = parsed
            except Exception as error:
                result["error_type"] = type(error).__name__
                if str(error) in {"PreparedTitleBranchRejected", "ExtractedReportIdentityMismatch"}:
                    result["validation_reason"] = str(error)
            result["elapsed_seconds"] = time.perf_counter() - started
            write_json(destination / "responses" / f"{request['request_id']}.json", json.loads(json.dumps(result, default=str)))
            attempts.append(result)
            print(json.dumps({name: result.get(name) for name in ("request_id", "http_status", "error_type", "elapsed_seconds")}), flush=True)
            if result["error_type"]:
                break
    reference_path = ROOT / "eval/plans/foundation_extraction_reference_20261207.json"
    if file_sha256(reference_path) != approval["reference_sha256"]:
        raise ValueError("approved_extraction_reference_changed")
    selected = compare_selected_fields(records, read_json(reference_path))
    validations = []
    for report_id, tables in records.items():
        if set(tables) == set(sheets):
            validator = FinancialRecordValidator()
            passed, errors = validator.validate_all(tables[sheets[3]], tables[sheets[1]], tables[sheets[0]], tables[sheets[2]])
            validations.append({"report_id": report_id, "passed": passed, "errors": errors, "checks": validator.checks})
    summary = {
        "status": "completed" if len(attempts) == 14 and not any(item["error_type"] for item in attempts) else "stopped_preserving_failure",
        "request_count": len(attempts), "reference_fields": len(selected),
        "selected_field_status": dict(Counter(item["status"] for item in selected)),
        "field_checks": selected, "four_table_validations": validations,
        "budget": meter.shared.snapshot(), "database_calls": 0, "database_writes": 0,
        "reference_not_in_inference": True, "product_env_or_source_changed": False,
        "scope": proposal["scope"], "extraction_records": json.loads(json.dumps(records, default=str)),
        "not_full_corpus_accuracy": True,
    }
    write_json(destination / "summary.json", summary)
    return summary


def verify_pair_runtimes(runtimes: dict[str, Any], prepared: dict[str, Any]) -> None:
    """核验两进程同源同配置，候选仅可靠性开关不同，且缓存关闭。"""
    arm_names = tuple(prepared["arms"])
    if set(runtimes) != set(arm_names):
        raise ValueError("comparison_runtime_arms_changed")
    combined = {}
    for arm, runtime in runtimes.items():
        if runtime.get("startup_verified") is not True or runtime["sql_runtime"].get("verified") is not True:
            raise ValueError("comparison_runtime_not_verified")
        if runtime["sql_runtime"]["snapshot_sha256"] != prepared["snapshot_sha256"]:
            raise ValueError("comparison_runtime_snapshot_changed")
        combined[arm] = {**runtime["selected_config"], **runtime["agent_config"]}
        if prepared.get("version") == FINAL_VERSION:
            combined[arm].update(runtime["evidence_config"])
            combined[arm].update(runtime["adaptive_config"])
        if combined[arm] != prepared["arms"][arm]:
            raise ValueError("comparison_runtime_configuration_changed")
        if runtime["business_source_sha256"] != runtimes[arm_names[0]]["business_source_sha256"] or runtime["prompt_sha256"] != runtimes[arm_names[0]]["prompt_sha256"]:
            raise ValueError("comparison_runtime_sources_differ")
    differences = [name for name in combined[arm_names[0]] if combined[arm_names[0]][name] != combined[arm_names[1]][name]]
    if differences != ["AGENT_RELIABILITY_ENABLED"]:
        raise ValueError("comparison_unexpected_config_difference")


def execute_comparison(output: Path) -> dict[str, Any]:
    """固定调度一次双组比较，预算跨进程共享；失败不重跑，进程退出收尾。"""
    import httpx
    from config.rag_config import RAGConfig
    from eval.index_health import run_health

    approval = verify_approval(output)
    is_final = approval.get("version") == "final_agent_pair_user_approval_v1"
    prepared_path = (
        Path(approval["comparison_preparation_path"]) if is_final
        else PREPARED / "C0_C1_比较准备/运行资格草案.json"
    )
    if file_sha256(prepared_path) != approval["comparison_preparation_sha256"]:
        raise ValueError("approved_comparison_schedule_changed")
    prepared = read_json(prepared_path)
    arm_names = tuple(prepared["arms"])
    if arm_names != (FINAL_ARMS if is_final else ARMS):
        raise ValueError("comparison_approved_arms_changed")
    verify_files(prepared["bound_files_sha256"], ROOT)
    verify_files(prepared["source_material_sha256"], ROOT)
    destination = output / ("F0_F1_real" if is_final else "C0_C1_real")
    destination.mkdir(exist_ok=False)
    snapshot = (
        ROOT / prepared["sql_snapshot_path"] if is_final
        else ROOT / "训练结果数据/三处资产金额实际应用_20261207/after_four_tables.json"
    )
    config = RAGConfig()
    config.QDRANT_HOST = "127.0.0.1"
    proof = verify_live_snapshot(config, snapshot)
    if proof["verified"] is not True:
        raise ValueError("comparison_live_sql_snapshot_mismatch")
    write_json(destination / "sql_before.json", proof)
    index_before = run_health(config, destination / "index_before", ROOT)
    if index_before["cache_comparison"]["all_ids_and_payloads_match"] is not True:
        raise ValueError("comparison_index_cache_payload_mismatch")
    budget_path = output / "comparison_budget.json"
    budget = read_json(budget_path)
    ledger = SharedReservationLedger(budget)
    if ledger.snapshot()["attempts"]:
        raise ValueError("comparison_scope_already_used")
    write_json(destination / "protocol.json", {
        "approval_sha256": file_sha256(output / "批准与执行冻结.json"),
        "preparation_sha256": file_sha256(prepared_path), "budget": budget,
        "schedule": prepared["schedule"], "created_at": now(),
        "no_task_retry": True, "run_id": uuid.uuid4().hex[:12],
    })
    run_id = read_json(destination / "protocol.json")["run_id"]
    processes = {}
    logs = []
    records = []
    stop_reason = None
    runtimes = {}
    last_post = 0.0
    try:
        for number, arm in enumerate(arm_names):
            arm_dir = destination / arm
            arm_dir.mkdir()
            env = os.environ.copy()
            env.update(
                AGENT_RELIABILITY_ENABLED="true" if arm == arm_names[1] else "false",
                AGENT_CONTRACT_SHADOW="false", QUERY_CACHE_ENABLED="false",
                SEMANTIC_CACHE_ENABLED="false", PYTHONIOENCODING="utf-8", PYTHONPATH=".;src",
            )
            if is_final:
                for name, value in prepared["arms"][arm].items():
                    env[name] = (
                        str(value).lower() if isinstance(value, bool)
                        else "" if value is None else str(value)
                    )
            log = (arm_dir / "runtime.log").open("x", encoding="utf-8")
            logs.append(log)
            command = [
                str(ROOT / ".venv/Scripts/python.exe"), "-m", "eval", "pipeline-runtime",
                "--run", "--host", "127.0.0.1", "--port", str(18010 + number),
                "--sql-snapshot", str(snapshot), "--runtime-record", str(arm_dir / "runtime.json"),
                "--capture-dir", str(arm_dir / "capture"), "--budget", str(budget_path),
            ]
            processes[arm] = subprocess.Popen(
                command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        with httpx.Client(timeout=900, trust_env=False) as client:
            for number, arm in enumerate(arm_names):
                address = f"http://127.0.0.1:{18010 + number}"
                deadline = time.monotonic() + 180
                while True:
                    if processes[arm].poll() is not None:
                        raise RuntimeError("comparison_runtime_startup_failed_" + arm)
                    try:
                        response = client.get(address + "/health", timeout=3)
                        runtime = read_json(destination / arm / "runtime.json")
                        if response.status_code == 200 and response.headers.get("X-Benchmark-Runtime") == runtime["runtime_id"]:
                            runtimes[arm] = runtime
                            break
                    except (httpx.HTTPError, OSError, ValueError):
                        pass
                    if time.monotonic() > deadline:
                        raise TimeoutError("comparison_runtime_startup_timeout")
                    time.sleep(1)
            verify_pair_runtimes(runtimes, prepared)
            write_json(destination / "live_preflight.json", {
                "verified": True, "configuration_differences": ["AGENT_RELIABILITY_ENABLED"],
                "runtime_ids": {arm: runtime["runtime_id"] for arm, runtime in runtimes.items()},
                "sql_snapshot_sha256": proof["snapshot_sha256"], "index_cache_sha256": index_before["cache_sha256"],
                "provider_calls_before_tasks": ledger.snapshot(),
            })
            from utils.api_security import parse_api_keys

            keys = parse_api_keys(config.API_KEYS)
            auth = sorted(keys)[0] if keys else ""
            headers = {"Authorization": "Bearer " + auth} if auth else {}
            for item in prepared["schedule"]:
                turn_results = []
                arm = item["arm"]
                for turn, question in enumerate(item["turns"], 1):
                    wait = 6.2 - (time.monotonic() - last_post)
                    if wait > 0:
                        time.sleep(wait)
                    last_post = time.monotonic()
                    request = {"question": question, "mode": "agent", "user_id": f"bench-{run_id}-{item['session_suffix']}"}
                    result = {"turn": turn, "request": request, "started_at": now(), "error_type": None}
                    started = time.perf_counter()
                    try:
                        response = client.post(runtimes[arm]["url"] + "/chat", json=request, headers=headers)
                        result.update(
                            http_status=response.status_code, raw_response=response.text,
                            runtime_id=response.headers.get("X-Benchmark-Runtime"),
                            trace_id=response.headers.get("X-Trace-ID"),
                        )
                        if result["runtime_id"] != runtimes[arm]["runtime_id"]:
                            raise ValueError("comparison_response_runtime_mismatch")
                        result["response"] = response.json()
                    except Exception as error:
                        result["error_type"] = type(error).__name__
                    result["elapsed_seconds"] = time.perf_counter() - started
                    write_json(destination / "turns" / f"{item['sequence']:03d}_{item['task_id']}_{arm}_{turn}.json", result)
                    turn_results.append(result)
                    state = ledger.snapshot()
                    print(json.dumps({
                        "sequence": item["sequence"], "task_id": item["task_id"], "arm": arm, "turn": turn,
                        "http_status": result.get("http_status"), "error_type": result["error_type"],
                        "elapsed_seconds": round(result["elapsed_seconds"], 2), "shared_budget": state,
                    }), flush=True)
                    usage = [read_json(path) for path in (destination / arm / "capture/provider_usage").glob("*.json")]
                    if state.get("stopped") or any(row.get("error_type") == "ProviderBudgetExceeded" for row in usage) or state["attempts"] >= budget["max_provider_requests"] or state["reserved_cny"] >= budget["max_cost_cny"]:
                        stop_reason = "shared_provider_budget_exhausted"
                    if result["error_type"] or result.get("http_status") != 200 or stop_reason:
                        break
                record = {
                    "sequence": item["sequence"], "task_id": item["task_id"], "arm": arm,
                    "category": item["category"], "turns": turn_results,
                    "remaining_turns_not_attempted": len(item["turns"]) - len(turn_results),
                    "business_success": None,
                }
                write_json(destination / "tasks" / f"{item['sequence']:03d}_{item['task_id']}_{arm}.json", record)
                records.append(record)
                if stop_reason:
                    break
    except Exception as error:
        stop_reason = type(error).__name__
        write_json(destination / "execution_error.json", {"error_type": stop_reason, "recorded_at": now()})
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
    index_after = run_health(config, destination / "index_after", ROOT)
    sql_after = verify_live_snapshot(config, snapshot)
    write_json(destination / "sql_after.json", sql_after)
    verify_approval(output)
    unchanged = (
        sql_after["verified"] is True
        and index_before["cache_sha256"] == index_after["cache_sha256"]
        and index_before["cache_comparison"] == index_after["cache_comparison"]
    )
    summary = {
        "status": "completed" if len(records) == 120 and stop_reason is None else "stopped_preserving_failure",
        "stop_reason": stop_reason, "task_executions": len(records),
        "http_turns": sum(len(row["turns"]) for row in records),
        "http_status_counts": dict(Counter(str(turn.get("http_status")) for row in records for turn in row["turns"])),
        "shared_budget": ledger.snapshot(), "source_index_snapshot_unchanged": unchanged,
        "per_arm": {
            arm: {"tasks": sum(row["arm"] == arm for row in records),
                  "turns": sum(len(row["turns"]) for row in records if row["arm"] == arm)}
            for arm in arm_names
        },
        "business_scores_pending": True, "no_gold_sent_to_inference": True,
        "product_default_changed": False, "database_writes": 0, "index_writes": 0,
    }
    write_json(destination / "summary.json", summary)
    return summary


def cmd_final_comparison_execute(args: argparse.Namespace) -> int:
    """最终比较独立入口；默认只预览，真实运行需本轮新确认与冻结。"""
    from dotenv import load_dotenv

    if not args.run:
        print({"executed": False, "stage": args.stage, "provider_calls": 0})
        return 0
    load_dotenv(ROOT / ".env", override=False)
    output = Path(args.out_dir).resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("execution_output_must_be_in_workspace")
    if args.stage == "authorize":
        result = authorize_final_comparison(
            Path(args.preparation).resolve(), Path(args.budget_proposal).resolve(), output,
        )
        print({"approved": result["approved"], "provider_calls": 0})
    else:
        approval = verify_approval(output)
        if approval.get("version") != "final_agent_pair_user_approval_v1":
            raise ValueError("final_comparison_requires_new_scoped_approval")
        print(json.dumps(execute_comparison(output), ensure_ascii=False))
    return 0


def cmd_foundation_execute(args: argparse.Namespace) -> int:
    """统一入口执行已批准范围；默认预览，实际阶段均拒绝覆盖和重复运行。"""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    if not args.run:
        print({"executed": False, "stage": args.stage, "provider_calls": 0})
        return 0
    output = Path(args.out_dir).resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("execution_output_must_be_in_workspace")
    if args.stage == "authorize":
        result = authorize(output)
        print(json.dumps({"approved": result["approved"], "frozen_files": len(result["implementation_sha256"])}))
    else:
        result = execute_extraction(output) if args.stage == "extraction" else execute_comparison(output)
        print(json.dumps({key: value for key, value in result.items() if key not in {"field_checks", "extraction_records", "four_table_validations"}}, ensure_ascii=False))
    return 0
