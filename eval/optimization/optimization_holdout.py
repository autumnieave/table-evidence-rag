"""J0/J2与A1/A2共同冻结、共享预算及留出采集；采集过程不读取参考答案。"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
from threading import Lock, Thread, local
import time
from typing import Any, Callable, Iterator
from unittest.mock import patch
from zoneinfo import ZoneInfo

from eval.benchmark_assets import dump_json, file_sha256, verify_corpus_sidecar
from eval.benchmark_budget import ProviderBudgetExceeded, input_token_upper_estimate
from eval.optimization.optimization_binding import (
    ROOT, dependency_versions, implementation_hashes, parse_official_prices, public_config,
)
from eval.optimization.optimization_budget import BATCH_ID, OptimizationProviderMeter, validate_optimization_budget
from eval.optimization.optimization_factory import create_product_pipeline, verify_factory_instance
from eval.optimization.optimization_pilot import run_model_connectivity
from eval.optimization.optimization_preflight import run_optimization_preflight
from eval.optimization.optimization_prepare import verify_public_tasks
from eval.optimization.optimization_results import verify_files
from eval.optimization.optimization_schedule import (
    build_independent_schedule, close_pipeline_resources, execute_pipeline_task,
    isolated_pipeline_config,
)
from eval.provider_capture import sanitize_request
from eval.retrieval.retrieval_product_comparison import (
    legacy_exact_metric_row_indices, runtime_config, validate_configuration, verify_instance,
)
from eval.retrieval.retrieval_product_runtime import ProductQueryCapture, ROLE_MODELS, sanitize_product_material
from utils.observability import RequestTrace, get_trace, reset_trace, set_trace


SCOPE = "joint_holdout_j0_j2_a1_a2_20261216"
QUOTAS = {
    "single_table": 8, "cross_period_or_table": 10, "sql": 6,
    "mixed_tools": 6, "multi_turn": 4, "insufficient_evidence": 6,
}
LIMITS = {"max_cost_cny": 80, "max_provider_attempts": 1100}


def read_json(path: Path) -> Any:
    """读取明确指定的JSON；采集阶段只允许调用方传入公开或运行文件。"""
    return json.loads(path.read_text(encoding="utf-8"))


def build_protocol(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """严格保留40任务、44轮和18题子集；轮换首组，不按结果筛题。"""
    verify_public_tasks(tasks)
    if (
        len(tasks) != 40 or Counter(task["category"] for task in tasks) != Counter(QUOTAS)
        or sum(len(task["turns"]) for task in tasks) != 44
        or any(len(task["turns"]) != (2 if task["category"] == "multi_turn" else 1) for task in tasks)
    ):
        raise ValueError("fixed_holdout_quotas_or_turns_changed")
    retrieval = [
        {"task_id": task["task_id"], "query": task["turns"][0]}
        for task in tasks if task["category"] in {"single_table", "cross_period_or_table"}
    ]
    schedule = [
        {"sequence": index * 2 + offset + 1,
         "task_id": task["task_id"], "arm": ("J0", "J2")[(index + offset) % 2]}
        for index, task in enumerate(retrieval) for offset in range(2)
    ]
    return {
        "scope": SCOPE, "phase": "holdout", "tasks": deepcopy(tasks),
        "retrieval_tasks": retrieval, "retrieval_schedule": schedule,
        "agent_schedule": build_independent_schedule(
            tasks, ("A1", "A2"), family="agent", run_id="joint-holdout-20261216",
        ),
        "planned_runs": {"retrieval": 36, "agent": 80, "agent_turns": 88},
        "agent_retrieval": "J2",
        "comparison_boundary": "A1/A2整套实现含提示词及规划汇总模型差异，不归因为仅Agent数量。",
        "source_scope": "医药行业限定、同源新问法；未认证未见来源，分切片和来源簇报告。",
        "known_limitations": ["开发HOLD52合同约定预付款被当成到账尚未修复，保留为已知限制。"],
        "collection_policy": [
            "先完整采集两项实验并共同封存，再另进程打开参考、计分和导出人工复核。",
            "不按题号补答案、不调参、不选择性补跑；失败与未启动保留计划分母。",
            "检索截获答案生成，只测生成前材料；Agent执行真实回答与全部工具。",
            "各任务组独立SQLite记忆及Checkpoint；多轮同组连续，缓存共同关闭。",
        ],
        "start_headroom": {
            "retrieval": {"cny": "0.10", "attempts": 10},
            "A1_per_turn": {"cny": "1.23", "attempts": 8},
            "A2_per_turn": {"cny": "0.15", "attempts": 4},
        },
        "headroom_is_not_task_upper_bound": True,
        "cost_and_latency_screen": "同口径P95及分组成本增幅不超过20%，小样本仅作采用初筛。",
    }


def candidate_config(config: Any) -> Any:
    """只复制本次候选开关；原环境文件和产品默认不变。"""
    result = runtime_config(config, "J2", ROOT / "tmp/holdout-state-placeholder")
    result.TABLE_EVIDENCE_REPAIR_ENABLED = True
    result.AGENT_TOOL_PAYLOAD_COMPACT = True
    result.ADAPTIVE_EVIDENCE_ENABLED = False
    validate_configuration(result)
    if (
        result.LLM_MODEL != "qwen3.5-plus"
        or result.AGENT_LANGGRAPH_CHECKPOINT_BACKEND != "sqlite"
        or result.AGENT_LANGGRAPH_CHECKPOINT is not True
    ):
        raise ValueError("holdout_model_or_persistence_changed")
    return result


def fresh_prices(prices: dict[str, Any]) -> None:
    """复用七天内官方目录价快照，明确保留原核验时间，不冒称重新抓取。"""
    age = datetime.now(ZoneInfo("Asia/Shanghai")) - datetime.fromisoformat(prices["checked_at"])
    if not 0 <= age.total_seconds() <= 7 * 86400:
        raise ValueError("holdout_price_snapshot_expired")


def prepare_holdout(
    output: Path, config: Any, public_tasks: Path, sidecar: Path, sql_snapshot: Path,
    prices_directory: Path, sealed_paths: list[Path], acceptance: Path,
    approval_text: str, approval_date: str,
) -> dict[str, Any]:
    """按已获得的明确新授权冻结范围；参考只算文件哈希，不解析其内容。"""
    if output.exists() or not output.resolve().is_relative_to(ROOT):
        raise ValueError("new_workspace_holdout_directory_required")
    if not approval_text.strip() or approval_date != datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat():
        raise ValueError("explicit_current_holdout_authorization_required")
    base = candidate_config(config)
    protocol = build_protocol(read_json(public_tasks)["items"])
    mapping = verify_corpus_sidecar(sidecar)
    if file_sha256(Path(mapping["cache_path"])) != mapping["cache_sha256"]:
        raise ValueError("holdout_bm25_changed")
    accepted = read_json(acceptance)
    if accepted.get("cases") != 8 or accepted.get("errors") or accepted.get("real_provider_attempts") != 0:
        raise ValueError("joint_wiring_acceptance_required")
    prices = read_json(prices_directory / "prices.json")
    html = prices_directory / "official_pricing.html"
    parsed = parse_official_prices(html.read_bytes())
    if any(parsed[key] != prices[key] for key in parsed):
        raise ValueError("holdout_official_price_snapshot_changed")
    fresh_prices(prices)
    paths = [
        public_tasks, sidecar / "manifest.json", Path(mapping["cache_path"]), sql_snapshot,
        Path(base.FINANCIAL_SOURCE_MANIFEST_PATH), prices_directory / "prices.json", html, acceptance,
        *sealed_paths,
    ]
    paths.extend(sidecar / name for name in mapping["files_sha256"])
    paths.extend(Path(source["path"]) for source in mapping["sources"])
    output.mkdir(parents=True)
    dump_json(output / "protocol.json", protocol)
    dump_json(output / "prices.json", prices)
    dump_json(output / "binding.json", {
        "scope": SCOPE, "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "implementation_sha256": implementation_hashes(), "dependencies": dependency_versions(),
        "configuration": public_config(base),
        "locations": {
            "public_tasks": str(public_tasks.resolve()), "sidecar": str(sidecar.resolve()),
            "sql_snapshot": str(sql_snapshot.resolve()),
        },
        "inputs_sha256": {str(path.resolve()): file_sha256(path) for path in paths},
        "sealed_reference_sha256": {str(path.resolve()): file_sha256(path) for path in sealed_paths},
        "reference_contents_read": False,
        "configuration_by_agent_arm": {
            arm: public_config(isolated_pipeline_config(base, arm, ROOT / "tmp/holdout-state-placeholder"))
            for arm in ("A1", "A2")
        },
        "configuration_by_retrieval_arm": {
            arm: public_config(runtime_config(base, arm, ROOT / "tmp/holdout-state-placeholder"))
            for arm in ("J0", "J2")
        },
    })
    proposal = {
        "authorization": BATCH_ID, "batch_id": BATCH_ID, "phase": "holdout", "scope": SCOPE,
        "stage": "joint_sealed_holdout", "approved": False, "authorized_total_cny": 90,
        "prior_reserved_cny": "9.9227090", **LIMITS, "planned_runs": protocol["planned_runs"],
        "require_request_scope": True, "max_input_proxy_per_attempt": 200000,
        "execution_binding_sha256": file_sha256(output / "binding.json"),
        "protocol_sha256": file_sha256(output / "protocol.json"),
        "shared_ledger": str((output / "collection/budget.sqlite3").resolve()),
        "provider_host": "dashscope.aliyuncs.com", "region": "cn-beijing",
        "capture_provider_body": True, "qdrant_collection": base.QDRANT_COLLECTION_NAME,
        "price_source": prices["source"], "checked_at": prices["checked_at"],
        "prices_per_million": {
            name: item["conservative_per_million"] for name, item in prices["models"].items()
        },
    }
    dump_json(output / "budget_proposal.json", proposal)
    approved = {
        **proposal, "approved": True, "approval_text": approval_text, "approval_date": approval_date,
    }
    validate_optimization_budget(approved, "live")
    dump_json(output / "approved_budget.json", approved)
    dump_json(output / "manifest.json", {"files_sha256": {
        path.name: file_sha256(path) for path in output.iterdir() if path.is_file()
    }})
    return {"status": "joint_holdout_frozen_approved", **LIMITS, **protocol["planned_runs"],
            "provider_attempts": 0, "reference_contents_read": False}


def verify_holdout(directory: Path, config: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """代码、依赖、配置、公开题、封存参考及数据任一漂移即阻断，不解析参考。"""
    verify_files(directory, read_json(directory / "manifest.json"))
    binding, protocol = read_json(directory / "binding.json"), read_json(directory / "protocol.json")
    approval = read_json(directory / "approved_budget.json")
    base = candidate_config(config)
    validate_optimization_budget(approval, "live")
    proposal = read_json(directory / "budget_proposal.json")
    excluded = {"approved", "approval_text", "approval_date"}
    if (
        binding["scope"] != SCOPE or approval.get("scope") != SCOPE
        or approval.get("phase") != "holdout" or protocol != build_protocol(protocol["tasks"])
        or binding["implementation_sha256"] != implementation_hashes()
        or binding["dependencies"] != dependency_versions()
        or binding["configuration"] != public_config(base)
        or {key: value for key, value in proposal.items() if key not in excluded}
        != {key: value for key, value in approval.items() if key not in excluded}
        or approval["execution_binding_sha256"] != file_sha256(directory / "binding.json")
        or approval["protocol_sha256"] != file_sha256(directory / "protocol.json")
        or Path(approval["shared_ledger"]).resolve() != (directory / "collection/budget.sqlite3").resolve()
    ):
        raise ValueError("joint_holdout_binding_changed")
    for filename, digest in binding["inputs_sha256"].items():
        if file_sha256(Path(filename)) != digest:
            raise ValueError("joint_holdout_input_changed")
    fresh_prices(read_json(directory / "prices.json"))
    return binding, approval


class HoldoutProviderMeter(OptimizationProviderMeter):
    """两实验共用真实HTTP账本；所有线程必须有任务或共享身份，原始响应脱敏保留。"""

    def __init__(self, budget: dict[str, Any], directory: Path, *, execution: str) -> None:
        if budget.get("phase") != "holdout" or budget.get("scope") != SCOPE:
            raise ValueError("holdout_meter_requires_new_joint_authorization")
        super().__init__(budget, directory, execution=execution)
        self.identity = local()
        self.faults: list[dict[str, Any]] = []
        self.fault_lock = Lock()

    @contextmanager
    def role(self, case_id: str, role: str) -> Iterator[None]:
        """兼容真实产品检索观察器的用途绑定，退出恢复线程局部身份。"""
        if role not in ROLE_MODELS or getattr(self.identity, "role", None):
            raise ValueError("invalid_holdout_provider_role")
        self.identity.case_id, self.identity.role = case_id, role
        try:
            yield
        finally:
            self.identity.case_id, self.identity.role = None, None

    def reserve(self, payload: dict[str, Any]) -> dict[str, Any]:
        """限制请求大小及检索模型用途；所有异常留痕，防止产品兜底掩盖守卫拒绝。"""
        try:
            role = getattr(self.identity, "role", None)
            trace = get_trace()
            scope = trace.extra if trace else {}
            if scope.get("phase") != "shared" and scope.get("arm") not in {"J0", "J2", "A1", "A2"}:
                raise ProviderBudgetExceeded("holdout_unplanned_arm")
            if scope.get("arm") in {"J0", "J2"} and scope.get("phase") == "turn" and role not in ROLE_MODELS:
                raise ProviderBudgetExceeded("holdout_unscoped_retrieval_role")
            if role and payload.get("model") != ROLE_MODELS[role]:
                raise ProviderBudgetExceeded("holdout_retrieval_role_model_mismatch")
            if role in {"filter", "image_title"} and (
                payload.get("max_tokens") != (256 if role == "filter" else 128) or payload.get("tools")
            ):
                raise ProviderBudgetExceeded("holdout_retrieval_chat_contract_changed")
            if input_token_upper_estimate(payload, True) > self.budget["max_input_proxy_per_attempt"]:
                raise ProviderBudgetExceeded("holdout_input_proxy_exceeded")
            record = super().reserve(payload)
            self.identity.call_id = record["call_id"]
            return record
        except Exception as exc:
            trace = get_trace()
            with self.fault_lock:
                self.faults.append({
                    "case_id": getattr(self.identity, "case_id", None),
                    "trace_id": trace.trace_id if trace else None, "reason": type(exc).__name__,
                    "guard": str(exc) if isinstance(exc, ProviderBudgetExceeded) else "reservation_error",
                })
            raise

    @contextmanager
    def capture_http(self) -> Iterator[dict[str, Any]]:
        """在同一被计量的同步HTTP响应上留存脱敏JSON，网络重试继续逐次计量。"""
        import httpx
        import requests

        with super().capture_http() as audit:
            send_httpx, send_requests = httpx.Client.send, requests.Session.send

            def observe(send: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
                self.identity.call_id = None
                response = send(*args, **kwargs)
                call_id = self.identity.call_id
                if call_id:
                    try:
                        value = response.json()
                    except ValueError:
                        value = {"non_json_body": response.text}
                    trace = get_trace()
                    dump_json(self.directory.parent / "provider_responses" / f"{call_id}.json", {
                        "call_id": call_id, "response_json": sanitize_request(value),
                        "http_status": response.status_code, "trace_id": trace.trace_id if trace else None,
                        "headers_recorded": False,
                    })
                return response

            with (
                patch.object(httpx.Client, "send", lambda *args, **kwargs: observe(send_httpx, *args, **kwargs)),
                patch.object(requests.Session, "send", lambda *args, **kwargs: observe(send_requests, *args, **kwargs)),
            ):
                yield audit


@contextmanager
def drain_child_threads() -> Iterator[None]:
    """任务结束及清理客户端前等待后台过滤线程，所有请求始终处于预算守卫之内。"""
    threads: list[Thread] = []
    lock = Lock()
    original = Thread.start

    def start(thread: Thread) -> None:
        with lock:
            threads.append(thread)
        original(thread)

    with patch.object(Thread, "start", start):
        try:
            yield
        finally:
            position = 0
            while position < len(threads):
                thread = threads[position]
                position += 1
                checkpoint = time.monotonic()
                while thread.is_alive():
                    thread.join(1)
                    if time.monotonic() - checkpoint >= 15:
                        print('{"status":"joining_metered_background_thread"}', flush=True)
                        checkpoint = time.monotonic()


def execute_retrieval(
    config: Any, item: dict[str, Any], state: Path, meter: HoldoutProviderMeter,
) -> dict[str, Any]:
    """执行真实产品J0或J2，唯一替换是旧匹配器与生成截获；SQL不参与检索实验。"""
    pipeline = None
    arm_config = runtime_config(config, item["arm"], state)
    try:
        pipeline = create_product_pipeline(arm_config)
        verify_instance(pipeline, arm_config)
        matcher = (
            patch("core.retrievers.exact_metric_row_indices", legacy_exact_metric_row_indices)
            if item["arm"] == "J0" else nullcontext()
        )
        with matcher:
            return ProductQueryCapture(pipeline, meter, item["case_id"]).run(
                item["query"], request_scope={
                    "task_id": item["task_id"], "arm": item["arm"], "turn": 1, "phase": "turn",
                },
            )
    finally:
        if pipeline is not None and close_pipeline_resources(pipeline):
            raise ValueError("holdout_retrieval_cleanup_failed")


def execute_agent(
    config: Any, item: dict[str, Any], state: Path, metadata: dict[str, Any],
) -> dict[str, Any]:
    """实际单／多Agent共用J2与独立SQLite，连续执行同题多轮，不读取金标。"""
    pipeline = None
    try:
        with drain_child_threads():
            arm_config = isolated_pipeline_config(config, item["arm"], state)
            pipeline = create_product_pipeline(arm_config)
            verify_instance(pipeline, arm_config)
            verify_factory_instance(pipeline, item["arm"], state)
            return execute_pipeline_task(pipeline, item, metadata)
    finally:
        if pipeline is not None and close_pipeline_resources(pipeline):
            raise ValueError("holdout_agent_cleanup_failed")


def collect_family(
    family: str, schedule: list[dict[str, Any]], output: Path, meter: HoldoutProviderMeter,
    execute: Callable[[dict[str, Any], Path], dict[str, Any]], headroom: dict[str, Any],
    *, initially_stopped: bool = False,
) -> dict[str, Any]:
    """每题即时落盘；发生异常保留原件并停止后续，不选择性补跑或缩小分母。"""
    output.mkdir(parents=True)
    dump_json(output / "schedule.json", schedule)
    rows = []
    stopped = initially_stopped
    for item in schedule:
        folder = output / f"case-{item['sequence']:03d}"
        record = {key: value for key, value in item.items() if key not in {"query", "turns"}}
        record.update(status="budget_not_started" if stopped else "failed", elapsed_seconds=None)
        started = time.perf_counter()
        fault_count = len(meter.faults)
        initial_attempts = meter.shared.snapshot()["attempts"]
        token = None
        try:
            if not stopped:
                spec = headroom["retrieval" if family == "retrieval" else item["arm"] + "_per_turn"]
                turns = 1 if family == "retrieval" else len(item["turns"])
                meter.check_task_headroom(str(float(spec["cny"]) * turns), spec["attempts"] * turns)
                folder.mkdir(parents=True)
                token = set_trace(RequestTrace(item["case_id"] + "-setup", extra={
                    "task_id": item["task_id"], "arm": item["arm"], "phase": "setup_cleanup",
                }))
                result = execute(item, folder / "state")
                dump_json(folder / "capture.json", sanitize_product_material(result))
                record.update(status=result["status"], folder=folder.name)
                if record["status"] != "completed" or len(meter.faults) != fault_count:
                    record["status"], stopped = "failed", True
        except Exception as exc:
            record.update(status="failed", error_type=type(exc).__name__)
            if (
                meter.shared.snapshot()["attempts"] == initial_attempts
                and (isinstance(exc, ProviderBudgetExceeded) or str(exc) == "insufficient_budget_for_next_task")
            ):
                record.update(status="budget_not_started", reason="budget_headroom_or_guard")
            stopped = True
        finally:
            if token is not None:
                reset_trace(token)
        if record["status"] != "budget_not_started":
            record["elapsed_seconds"] = time.perf_counter() - started
        rows.append(record)
        dump_json(output / f"record-{item['sequence']:03d}.json", record)
        print(json.dumps({"family": family, **record}, ensure_ascii=False), flush=True)
    dump_json(output / "records.json", {"items": rows})
    summary = {
        "planned": len(schedule), **{
            status: sum(row["status"] == status for row in rows)
            for status in ("completed", "failed", "budget_not_started")
        }, "stopped": stopped, "business_success_rate": None,
    }
    dump_json(output / "summary.json", summary)
    return summary


def run_holdout(directory: Path, config: Any) -> dict[str, Any]:
    """只运行冻结联合批次，两批封存后才允许另进程计分；重启不自动重跑。"""
    binding, approval = verify_holdout(directory, config)
    output = directory / "collection"
    if output.exists():
        raise ValueError("joint_holdout_exists_no_automatic_resume")
    output.mkdir()
    base = candidate_config(config)
    protocol = read_json(directory / "protocol.json")
    locations = binding["locations"]
    sidecar, snapshot = Path(locations["sidecar"]), Path(locations["sql_snapshot"])
    preflight = run_optimization_preflight(base, sidecar, snapshot, output / "data_preflight")
    if preflight["errors"]:
        dump_json(output / "summary.json", {"status": "holdout_preflight_failed", "errors": preflight["errors"]})
        return {"status": "holdout_preflight_failed", "errors": preflight["errors"], "provider_attempts": 0}
    metadata = {
        str(item["id"]): item for item in (
            json.loads(line) for line in (sidecar / "points.jsonl").read_text(encoding="utf-8").splitlines()
        )
    }
    meter = HoldoutProviderMeter(approval, output / "provider_usage", execution="live")
    errors = []
    connectivity_pipeline = None
    families = {}
    try:
        with meter.capture_http():
            token = set_trace(RequestTrace("joint-holdout-connectivity", extra={"phase": "shared"}))
            try:
                with drain_child_threads():
                    connectivity_pipeline = create_product_pipeline(isolated_pipeline_config(
                        base, "A1", output / "connectivity_state",
                    ))
                    connectivity = run_model_connectivity(connectivity_pipeline, output / "connectivity")
                if not connectivity["verified"] or meter.faults:
                    raise ValueError("holdout_connectivity_failed")
            finally:
                if connectivity_pipeline is not None:
                    if close_pipeline_resources(connectivity_pipeline):
                        errors.append("holdout_connectivity_cleanup_failed")
                reset_trace(token)
            queries = {row["task_id"]: row["query"] for row in protocol["retrieval_tasks"]}
            for family in ("retrieval", "agent"):
                schedule = [
                    {**row, "case_id": f"holdout-{family}-{row['sequence']:03d}-{row['arm']}",
                     **({"query": queries[row["task_id"]]} if family == "retrieval" else {})}
                    for row in protocol[family + "_schedule"]
                ]
                families[family] = collect_family(
                    family, schedule, output / family, meter,
                    (lambda item, state: execute_retrieval(base, item, state, meter))
                    if family == "retrieval" else
                    (lambda item, state: execute_agent(base, item, state, metadata)),
                    protocol["start_headroom"], initially_stopped=bool(errors),
                )
                if families[family]["stopped"]:
                    errors.append(family + "_collection_incomplete")
    except Exception as exc:
        errors.append(type(exc).__name__)
    try:
        verify_holdout(directory, config)
        postflight = run_optimization_preflight(base, sidecar, snapshot, output / "data_postflight")
        if postflight["errors"]:
            errors.append("holdout_postflight_failed")
    except Exception as exc:
        errors.append("postflight_" + type(exc).__name__)
    ledger = meter.shared.snapshot()
    scopes = [read_json(path).get("request_scope") for path in (output / "provider_usage").glob("*.json")]
    if not all(scope and scope.get("phase") in {"shared", "setup_cleanup", "turn"} for scope in scopes):
        errors.append("holdout_unscoped_request")
    if len(scopes) != ledger["attempts"]:
        errors.append("holdout_usage_ledger_mismatch")
    summary = {
        "status": "joint_holdout_collected_sealed" if not errors else "joint_holdout_stopped_sealed",
        "errors": sorted(set(errors)), "families": families, "ledger": ledger,
        "planned_runs": protocol["planned_runs"],
        "provider_faults": meter.faults, "reference_contents_read": False,
        "business_success_rate": None, "joint_collection_complete": not errors,
        "scores_pending_separate_offline_process": True,
    }
    dump_json(output / "summary.json", summary)
    dump_json(output / "manifest.json", {
        "binding_sha256": file_sha256(directory / "binding.json"),
        "approved_budget_sha256": file_sha256(directory / "approved_budget.json"),
        "collection_complete": not errors,
        "files_sha256": {
            path.relative_to(output).as_posix(): file_sha256(path)
            for path in output.rglob("*") if path.is_file() and path.name != "manifest.json"
        },
    })
    return summary


def cmd_optimization_holdout(args: argparse.Namespace) -> int:
    """统一eval入口：新授权冻结或采集，配置使用本机可靠档副本，不修改.env。"""
    from config.local_profile import build_local_launch
    from config.rag_config import RAGConfig

    launch = build_local_launch(ROOT, "reliable")
    with patch.dict(os.environ, launch.environment):
        config = RAGConfig()
        if args.action == "prepare":
            summary = prepare_holdout(
                Path(args.out_dir), config, Path(args.public_tasks), Path(args.corpus_sidecar),
                Path(args.sql_snapshot), Path(args.prices_dir),
                [Path(path) for path in args.sealed_reference], Path(args.acceptance),
                args.approval_text, args.approval_date,
            )
        else:
            summary = run_holdout(Path(args.binding_dir), config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(bool(summary.get("errors")))
