"""评测运行资格：绑定冻结四表、评分版本与同进程只读API记录。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any
from functools import wraps
from zoneinfo import ZoneInfo
from urllib.parse import urlparse

from eval.benchmark_assets import file_sha256, inspect_mysql


TABLES = ("income_sheet", "cash_flow_sheet", "balance_sheet", "core_performance_indicators_sheet")
AGENT_CONFIG_FIELDS = (
    "AGENT_PLANNER_BACKEND", "AGENT_LANGGRAPH_MULTI_AGENT", "AGENT_PARALLEL_TOOLS",
    "AGENT_LANGGRAPH_CHECKPOINT", "AGENT_LANGGRAPH_CHECKPOINT_BACKEND",
    "AGENT_MULTI_DIRECT_RESULT", "AGENT_ENABLE_THINKING",
    "AGENT_CONTRACT_SHADOW", "AGENT_CONTRACT_MAX_FACTS",
    "AGENT_RELIABILITY_ENABLED", "AGENT_RELIABILITY_MAX_SOURCE_CHARS",
    "SUPERVISOR_MODEL", "AGGREGATOR_MODEL",
)
EVIDENCE_CONFIG_FIELDS = (
    "TABLE_EVIDENCE_REPAIR_ENABLED", "EVIDENCE_SELECTION_ENABLED", "EVIDENCE_MIN_RERANK_SCORE",
)
ADAPTIVE_CONFIG_FIELDS = (
    "ADAPTIVE_EVIDENCE_ENABLED", "ADAPTIVE_EVIDENCE_MODEL", "ADAPTIVE_EVIDENCE_MAX_ROUNDS",
    "ADAPTIVE_EVIDENCE_MAX_CANDIDATES", "ADAPTIVE_EVIDENCE_MAX_INPUT_CHARS",
    "ADAPTIVE_EVIDENCE_MAX_CANDIDATE_CHARS", "ADAPTIVE_EVIDENCE_MAX_CONTEXT_CHARS",
    "ADAPTIVE_EVIDENCE_MAX_SECONDS", "ADAPTIVE_EVIDENCE_MAX_OUTPUT_TOKENS",
)


def install_preflight_network_guard() -> None:
    """预检进程只允许本机HTTP连接，意外供应商请求在发送前阻断。"""
    import httpx
    import requests

    def check(url: str) -> None:
        if urlparse(url).hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise RuntimeError("preflight_external_http_forbidden")

    original_httpx = httpx.Client.send
    original_async = httpx.AsyncClient.send
    original_requests = requests.Session.send

    @wraps(original_httpx)
    def send_httpx(client: Any, request: Any, **kwargs: Any) -> Any:
        check(str(request.url))
        return original_httpx(client, request, **kwargs)

    @wraps(original_async)
    async def send_async(client: Any, request: Any, **kwargs: Any) -> Any:
        check(str(request.url))
        return await original_async(client, request, **kwargs)

    @wraps(original_requests)
    def send_requests(session: Any, request: Any, **kwargs: Any) -> Any:
        check(request.url)
        return original_requests(session, request, **kwargs)

    httpx.Client.send = send_httpx
    httpx.AsyncClient.send = send_async
    requests.Session.send = send_requests


def _capture_arguments(value: Any) -> Any:
    """为轨迹复制参数；回调仅记类型，不执行、不作为模型证据或修改原参数。"""
    if callable(value):
        return {
            "capture_type": "runtime_callback",
            "callable_type": type(value).__name__,
            "model_evidence": False,
        }
    if isinstance(value, dict):
        return {key: _capture_arguments(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_capture_arguments(item) for item in value]
    return value


def install_runtime_capture(pipeline: Any, directory: Path) -> None:
    """仅在评测进程记录真实调用输入输出，原方法的返回值和异常继续透传。

    参数为既有pipeline及本轮独立目录；记录生成上下文、规划与财务工具，
    不读取环境变量或密钥，不把记录写回模型输入。
    """
    from utils.observability import get_trace
    from eval.pipeline.pipeline_benchmark import write_json

    directory.mkdir(parents=True, exist_ok=True)

    def wrap_call(method: Any, stage: str) -> Any:
        @wraps(method)
        def captured(*args: Any, **kwargs: Any) -> Any:
            trace = get_trace()
            call_id = uuid.uuid4().hex
            record = {
                "stage": stage, "call_id": call_id,
                "trace_id": trace.trace_id if trace else None,
                "recorded_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                "args": _capture_arguments(args), "kwargs": _capture_arguments(kwargs),
            }
            write_json(directory / f"{call_id}_input.json", record)
            try:
                result = method(*args, **kwargs)
            except Exception as exc:
                write_json(directory / f"{call_id}_output.json", {
                    "call_id": call_id, "stage": stage, "error_type": type(exc).__name__,
                })
                raise
            write_json(directory / f"{call_id}_output.json", {
                "call_id": call_id, "stage": stage, "result": result,
            })
            return result
        return captured

    pipeline.generator.generate = wrap_call(pipeline.generator.generate, "rag_generation")
    if hasattr(pipeline, "_judge_adaptive_evidence"):
        pipeline._judge_adaptive_evidence = wrap_call(pipeline._judge_adaptive_evidence, "rag_evidence_judge")
    ranker = getattr(pipeline, "reranker", None)
    if ranker is not None:
        ranker.rerank = wrap_call(ranker.rerank, "rag_rerank")
    original_factory = pipeline._get_agent_planner
    installed: set[int] = set()

    @wraps(original_factory)
    def planner_factory(*args: Any, **kwargs: Any) -> Any:
        planner = original_factory(*args, **kwargs)
        if id(planner) not in installed:
            installed.add(id(planner))
            for name in ("_run_financial", "_run_research", "_call_llm"):
                if hasattr(planner, name):
                    setattr(planner, name, wrap_call(getattr(planner, name), name))
        return planner

    pipeline._get_agent_planner = planner_factory
    if not hasattr(pipeline, "agent_query") or not hasattr(pipeline, "_load_conversation"):
        return
    original_agent_query = pipeline.agent_query

    @wraps(original_agent_query)
    def capture_observation(*args: Any, **kwargs: Any) -> Any:
        result = original_agent_query(*args, **kwargs)
        user_id = kwargs.get("user_id", args[1] if len(args) > 1 else "default")
        trace = get_trace()
        write_json(directory / f"{uuid.uuid4().hex}_observation.json", {
            "stage": "agent_contract_observation", "user_id": user_id,
            "trace_id": trace.trace_id if trace else None,
            "observation": pipeline._load_conversation(user_id).evidence_observation,
        })
        return result

    pipeline.agent_query = capture_observation


def read_json(path: Path) -> Any:
    """读取UTF-8评测记录，不执行记录中的SQL。"""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def snapshot_tables(path: Path) -> dict[str, dict[str, Any]]:
    """按原只读审查的同一规范计算冻结四表指纹。"""
    data = read_json(path)
    if set(data) != set(TABLES):
        raise ValueError("frozen_four_tables_required")
    result = {}
    for table in TABLES:
        if not isinstance(data[table], list) or not data[table]:
            raise ValueError("frozen_table_empty")
        rows = sorted(
            data[table],
            key=lambda row: json.dumps(row, sort_keys=True, default=str),
        )
        result[table] = {
            "row_count": len(rows),
            "sha256": hashlib.sha256(json.dumps(
                rows, sort_keys=True, default=str, ensure_ascii=False,
            ).encode("utf-8")).hexdigest(),
        }
    return result


def verify_live_snapshot(config: Any, path: Path) -> dict[str, Any]:
    """重新验证显式只读权限及全部四表，旧通过标志不能代替实时核验。"""
    expected = snapshot_tables(path)
    probe = inspect_mysql(config)
    verified = (
        probe.get("available") is True and probe.get("readonly_verified") is True
        and set(probe.get("tables", {})) == set(TABLES)
        and all(
            probe["tables"][table]["sha256"] == expected[table]["sha256"]
            and probe["tables"][table]["row_count"] == expected[table]["row_count"]
            for table in TABLES
        )
    )
    return {
        "verified": verified, "snapshot_sha256": file_sha256(path),
        "checked_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "probe": probe,
    }


def verify_scoring_binding(path: Path, dataset: Path, snapshot: Path | None) -> dict[str, Any]:
    """检查评分引用及原输入哈希，仅返回元数据，事实不传入推理。"""
    binding = read_json(path)
    if binding.get("version") != "scoring_reference_binding_v2_20261129":
        raise ValueError("unsupported_scoring_binding")
    directory = path.resolve().parent
    files = {}
    contents = {}
    for key in ("extends_rules", "reference"):
        item = binding[key]
        target = (directory / item["file"]).resolve()
        if not target.is_relative_to(directory) or file_sha256(target) != item["sha256"]:
            raise ValueError("scoring_binding_hash_mismatch")
        files[key] = {"file": str(target), "sha256": item["sha256"]}
        contents[key] = read_json(target)
    rules = contents["extends_rules"]
    inputs = rules["original_inputs_sha256"]
    plan = directory.parent
    for name, expected in inputs.items():
        target = (plan / name).resolve()
        if not target.is_relative_to(plan) or file_sha256(target) != expected:
            raise ValueError("scoring_original_input_changed")
    if inputs.get(dataset.name) != file_sha256(dataset):
        raise ValueError("scoring_dataset_not_bound")
    population_path = directory / rules["population"]["file"]
    if file_sha256(population_path) != rules["population"]["sha256"]:
        raise ValueError("scoring_population_changed")
    population = read_json(population_path)
    if snapshot is not None and file_sha256(snapshot) != population["source_sha256"]:
        raise ValueError("scoring_snapshot_not_bound")
    reference_snapshot = contents["reference"].get("snapshot_sha256")
    if reference_snapshot is not None and reference_snapshot != population["source_sha256"]:
        raise ValueError("scoring_reference_snapshot_mismatch")
    return {
        "file": str(path.resolve()), "sha256": file_sha256(path),
        "files": files, "population_count": population["count"],
        "snapshot_sha256": population["source_sha256"],
        "reference_status": contents["reference"]["status"],
        "complete_reference_ready": contents["reference"]["DEV11_complete_reference_ready"],
        "remaining_reference_gap": binding["remaining_reference_gap"],
        "automatic_business_scoring": False,
        "not_sent_to_inference": True,
    }


def qualify_sql_runtime(
    config: Any, snapshot: Path | None, runtime: dict[str, Any] | None,
    host: str, scoring: dict[str, Any] | None,
) -> dict[str, Any]:
    """把当前数据库、同进程启动证明、主机及评分范围同时绑定。"""
    blockers = []
    if snapshot is None or runtime is None or scoring is None:
        return {"verified": False, "blockers": ["sql_snapshot_runtime_and_scoring_required"]}
    fresh = verify_live_snapshot(config, snapshot)
    if fresh["verified"] is not True:
        blockers.append("live_readonly_snapshot_mismatch")
    startup = runtime.get("sql_runtime", {})
    if (
        startup.get("verified") is not True
        or startup.get("snapshot_sha256") != fresh["snapshot_sha256"]
        or not runtime.get("runtime_id")
        or runtime.get("startup_verified") is not True
        or runtime.get("url", "").rstrip("/") != host.rstrip("/")
    ):
        blockers.append("same_process_sql_startup_proof_missing")
    if scoring["snapshot_sha256"] != fresh["snapshot_sha256"]:
        blockers.append("sql_scoring_snapshot_mismatch")
    return {"verified": not blockers, "blockers": blockers, "fresh_check": fresh}


def cmd_pipeline_runtime(args: argparse.Namespace) -> int:
    """用评测专用进程启动原FastAPI；只加运行身份响应头，不改链路。"""
    if not args.run:
        print(json.dumps({"executed": False, "model_calls": 0, "host": args.host, "port": args.port}))
        return 0
    if args.host != "127.0.0.1":
        raise ValueError("benchmark_runtime_loopback_only")
    from dotenv import load_dotenv

    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env", override=False)
    os.environ["QUERY_CACHE_ENABLED"] = "false"
    os.environ["SEMANTIC_CACHE_ENABLED"] = "false"
    os.environ["QDRANT_HOST"] = "127.0.0.1"
    os.environ["QDRANT_COLLECTION_NAME"] = "research_reports_v3_full"
    from config.rag_config import get_config

    config = get_config()
    budget_path = getattr(args, "budget", "")
    budget = read_json(Path(budget_path)) if budget_path else None
    deny_provider = getattr(args, "deny_provider", False)
    if deny_provider:
        if budget is not None:
            raise ValueError("preflight_cannot_consume_paid_budget")
        install_preflight_network_guard()
    if budget is not None:
        from eval.benchmark_budget import ProviderMeter

        if not getattr(args, "capture_dir", ""):
            raise ValueError("budget_requires_independent_capture_dir")
        ProviderMeter(budget, Path(args.capture_dir) / "provider_usage").install()
    snapshot = Path(args.sql_snapshot)
    proof = verify_live_snapshot(config, snapshot)
    if proof["verified"] is not True:
        raise ValueError("runtime_readonly_snapshot_verification_failed")
    from app import api

    if budget is not None and budget.get("authorization") in {
        "local_delivery_sse_20261208", "local_clarification_sse_20261208",
    }:
        from eval.delivery.local_delivery_live import install_delivery_guard

        install_delivery_guard(api.app, Path(budget_path).resolve().parent)
    if api.config is not config:
        raise ValueError("runtime_config_singleton_mismatch")
    capture_dir = getattr(args, "capture_dir", "")
    if capture_dir:
        install_runtime_capture(api.pipeline, Path(capture_dir))
    runtime_id = uuid.uuid4().hex

    @api.app.middleware("http")
    async def identify_runtime(request: Any, call_next: Any) -> Any:
        """响应标记只证明命中此评测进程，不进入模型上下文。"""
        response = await call_next(request)
        response.headers["X-Benchmark-Runtime"] = runtime_id
        return response

    import subprocess
    import uvicorn
    from eval.pipeline.pipeline_benchmark import CONFIG_FIELDS

    record = {
        "runtime_id": runtime_id, "pid": os.getpid(),
        "url": f"http://{args.host}:{args.port}",
        "started_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "code_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
        ).strip(),
        "startup_verified": True,
        "sql_runtime": proof,
        "process_overrides": {
            "QUERY_CACHE_ENABLED": "false", "SEMANTIC_CACHE_ENABLED": "false",
            "QDRANT_HOST": "127.0.0.1",
            "QDRANT_COLLECTION_NAME": "research_reports_v3_full",
            "API_RATE_LIMIT_PER_MINUTE": str(config.API_RATE_LIMIT_PER_MINUTE),
            "FINANCIAL_SOURCE_MANIFEST_PATH": getattr(config, "FINANCIAL_SOURCE_MANIFEST_PATH", ""),
            "FINANCIAL_SOURCE_MANIFEST_SHA256": getattr(config, "FINANCIAL_SOURCE_MANIFEST_SHA256", ""),
        },
        "business_source_sha256": {
            str(path.relative_to(root)): file_sha256(path)
            for path in sorted((root / "src").rglob("*.py"))
        },
        "credentials_recorded": False,
        "budget": budget,
        "provider_access": "denied_external_http" if deny_provider else "budgeted" if budget else "not_metered",
        "capture_dir": str(Path(capture_dir).resolve()) if capture_dir else None,
        "selected_config": {field: getattr(config, field, None) for field in CONFIG_FIELDS},
        "agent_config": {field: getattr(config, field, None) for field in AGENT_CONFIG_FIELDS},
        "evidence_config": {field: getattr(config, field, None) for field in EVIDENCE_CONFIG_FIELDS},
        "adaptive_config": {field: getattr(config, field, None) for field in ADAPTIVE_CONFIG_FIELDS},
        "prompt_sha256": {
            str(path.relative_to(root)): file_sha256(path)
            for path in sorted((root / "src" / "prompts").rglob("*"))
            if path.suffix in {".py", ".json", ".jsonl"}
        },
        "note": "只读核验与原API使用同一个get_config单例；健康需另外验证响应头与缓存。",
    }
    output = Path(args.runtime_record)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    uvicorn.run(api.app, host=args.host, port=args.port, log_level="info")
    return 0
