"""经新双预算批准后的小样执行器；只采集连通与接线，不评分，不开留出。"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import pickle
from typing import Any, Callable
from unittest.mock import patch
from zoneinfo import ZoneInfo

from eval.benchmark_assets import dump_json, file_sha256
from eval.optimization.optimization_binding import ROOT, verify_execution_binding
from eval.optimization.optimization_budget import OptimizationProviderMeter, validate_optimization_budget
from eval.optimization.optimization_factory import create_product_pipeline
from eval.optimization.optimization_preflight import run_optimization_preflight
from eval.optimization.optimization_retrieval import (
    bm25_search_provider, execute_retrieval_arm, qdrant_search_provider,
)
from eval.optimization.optimization_runtime import rerank_search_provider
from eval.optimization.optimization_schedule import (
    close_pipeline_resources, execute_isolated_pipeline_task, isolated_pipeline_config,
    run_independent_schedule,
)
from eval.provider_capture import sanitize_request


def validate_pilot_approval(directory: Path, approval: dict[str, Any], config: Any) -> dict[str, Any]:
    """核对本次明确批准副本与完整申请；旧预算、改价、换模型或换计划均不能启动。"""
    validate_optimization_budget(approval, "live")
    proposal = json.loads((directory / "budget_proposal_not_approval.json").read_text(encoding="utf-8"))
    excluded = {"approved", "approval_text", "approval_date"}
    if (
        {key: value for key, value in approval.items() if key not in excluded}
        != {key: value for key, value in proposal.items() if key not in excluded}
        or approval.get("stage") != "pilot_only"
        or approval.get("approval_date") != datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
        or approval["execution_binding_sha256"] != file_sha256(directory / "binding.json")
        or approval["protocol_sha256"] != file_sha256(directory / "protocol.json")
        or not 0 < approval["max_cost_cny"] <= 10
        or not 0 < approval["max_provider_attempts"] <= 200
    ):
        raise ValueError("pilot_approval_not_bound_to_current_proposal")
    binding = verify_execution_binding(directory, config)
    if any(approval.get(key) != value for key, value in binding["pilot_budget_spec"].items()):
        raise ValueError("pilot_budget_spec_changed")
    prices = json.loads((directory / "prices.json").read_text(encoding="utf-8"))
    checked = datetime.fromisoformat(prices["checked_at"])
    age = datetime.now(ZoneInfo("Asia/Shanghai")) - checked
    if not 0 <= age.total_seconds() <= 7 * 86400:
        raise ValueError("pilot_price_check_expired")
    return binding


def run_model_connectivity(pipeline: Any, output: Path) -> dict[str, Any]:
    """经原客户端分别最小调用两种Chat、Embedding和精排，失败保留原件并停止后续。"""
    config = pipeline.config
    records = []
    for model, execute in (
        ("qwen3.5-plus", lambda: pipeline.llm_generator.client.chat.completions.create(
            model="qwen3.5-plus", messages=[{"role": "user", "content": "仅回答OK"}],
            max_tokens=16, extra_body={"enable_thinking": False},
        ).choices[0].message.content),
        ("qwen-flash", lambda: pipeline.llm_generator.client.chat.completions.create(
            model="qwen-flash", messages=[{"role": "user", "content": "仅回答OK"}],
            max_tokens=16, extra_body={"enable_thinking": False},
        ).choices[0].message.content),
        ("text-embedding-v2", lambda: pipeline.embedding_client.generate_embeddings(
            ["连通测试"], text_type="query",
        )),
        ("qwen3-rerank", lambda: pipeline.rerank_client.rerank(
            "连通测试", ["连通测试", "其他材料"], top_n=2, return_documents=False,
        )),
    ):
        record: dict[str, Any] = {"model": model, "status": "failed"}
        try:
            value = execute()
            if model in {"qwen3.5-plus", "qwen-flash"}:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("connectivity_chat_empty")
                record["content"] = value
            elif model == "text-embedding-v2":
                if len(value) != 1 or len(value[0]) != config.VECTOR_DIMENSION:
                    raise ValueError("connectivity_embedding_dimension_mismatch")
                record["dimension"] = len(value[0])
            else:
                if len(value) != 2 or {item["index"] for item in value} != {0, 1}:
                    raise ValueError("connectivity_rerank_indices_mismatch")
                record["indices"] = [item["index"] for item in value]
            record["status"] = "completed"
        except Exception as exc:
            record["error_type"] = type(exc).__name__
        records.append(record)
        dump_json(output / f"{model}.json", sanitize_request(record))
        if record["status"] != "completed":
            break
    summary = {"records": records, "verified": len(records) == 4 and all(item["status"] == "completed" for item in records)}
    dump_json(output / "summary.json", summary)
    return summary


def run_approved_pilot(
    directory: Path, approval_path: Path, config: Any, *,
    factory: Callable[[Any], Any] = create_product_pipeline,
) -> dict[str, Any]:
    """获批后重验数据、连通及固定21组小样；每次HTTP共用预算，运行后暂停，不自动扩大。"""
    return run_approved_comparison(
        directory, approval_path, config, factory=factory, family="pilot",
        validate=validate_pilot_approval, verify=verify_execution_binding,
    )


def run_approved_comparison(
    directory: Path, approval_path: Path, config: Any, *,
    factory: Callable[[Any], Any], family: str,
    validate: Callable[[Path, dict[str, Any], Any], dict[str, Any]],
    verify: Callable[[Path, Any], dict[str, Any]],
) -> dict[str, Any]:
    """按独立批准的固定调度采集小样或完整开发；共用计量，不读取金标或自动开留出。"""
    if family not in {"pilot", "development"}:
        raise ValueError("invalid_comparison_family")
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    binding = validate(directory, approval, config)
    output = directory / ("approved_pilot" if family == "pilot" else "approved_development")
    if output.exists():
        raise ValueError("output_already_exists")
    output.mkdir(parents=True)
    dump_json(output / "approved_budget.json", approval)
    locations = binding["locations"]
    preflight = run_optimization_preflight(
        config, Path(locations["sidecar"]), Path(locations["sql_snapshot"]), output / "data_preflight",
    )
    if preflight["errors"]:
        summary = {"status": f"{family}_data_preflight_failed", "real_provider_attempts": 0, "errors": preflight["errors"]}
        dump_json(output / "summary.json", summary)
        return summary
    metadata = {}
    with (Path(locations["sidecar"]) / "points.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            metadata[str(item["id"])] = item
    with Path(locations["cache"]).open("rb") as stream:
        bm25 = pickle.load(stream)
    sparse = bm25_search_provider(bm25)
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    meter = OptimizationProviderMeter(approval, output / "provider_usage", execution="live")
    base = None
    errors = []
    try:
        with meter.capture_http():
            base = factory(isolated_pipeline_config(config, "R_current", output / "connectivity_state"))
            connectivity = run_model_connectivity(base, output / "connectivity")
            if not connectivity["verified"]:
                errors.append("provider_connectivity_failed")
            else:
                dense = qdrant_search_provider(
                    base.qdrant_client.client, config.QDRANT_COLLECTION_NAME,
                    lambda query: base.embedding_client.generate_embeddings([query], text_type="query")[0],
                    metadata,
                )
                rerank = rerank_search_provider(base.rerank_client)
                headroom = protocol[f"{family}_start_headroom"]

                def ready(item: dict[str, Any]) -> None:
                    meter.check_task_headroom(headroom["cny"], headroom["attempts"])

                def retrieve(item: dict[str, Any], state: Path) -> dict[str, Any]:
                    if item["arm"] == "R_current":
                        return execute_isolated_pipeline_task(config, factory, item, state, metadata)
                    return execute_retrieval_arm(
                        item["arm"], item["turns"][0], metadata, dense, sparse, rerank,
                        **protocol["retrieval_limits"],
                    )

                retrieval = run_independent_schedule(
                    protocol["pilot_retrieval_schedule" if family == "pilot" else "retrieval_development_schedule"],
                    retrieve, output / "retrieval",
                    check_headroom=ready,
                )
                agent = run_independent_schedule(
                    protocol["pilot_agent_schedule" if family == "pilot" else "agent_development_schedule"],
                    lambda item, state: execute_isolated_pipeline_task(config, factory, item, state, metadata),
                    output / "agent", check_headroom=ready,
                )
                errors.extend(retrieval["errors"] + agent["errors"])
                if any(result["failed"] or result["budget_not_started"] for result in (retrieval, agent)):
                    errors.append(f"{family}_incomplete_tasks")
    except Exception as exc:
        errors.append(type(exc).__name__)
    finally:
        if base is not None:
            if close_pipeline_resources(base):
                errors.append(f"{family}_client_cleanup_failed")
    try:
        verify(directory, config)
        final_preflight = run_optimization_preflight(
            config, Path(locations["sidecar"]), Path(locations["sql_snapshot"]), output / "data_postflight",
        )
        if final_preflight["errors"]:
            errors.append(f"{family}_final_data_check_failed")
    except Exception as exc:
        errors.append("postflight_" + type(exc).__name__)
    summary = {
        "status": f"{family}_collected_review_required" if not errors else f"{family}_stopped_review_required",
        "errors": sorted(set(errors)), "ledger": meter.shared.snapshot(),
        "real_provider_attempts": meter.shared.snapshot()["attempts"], "business_success_rate": None,
        "latency_p95_seconds": None, "holdout_opened": False,
        "full_development_authorized": family == "development", "automatic_expansion": False,
        "scope": (
            "小样仅核验真实接线、成本和失败，不据此发布泛化或技术收益。"
            if family == "pilot" else
            "仅固定开发集统一采集；后续评分分开，未执行留出或发布泛化结论。"
        ),
    }
    dump_json(output / "summary.json", summary)
    dump_json(output / "manifest.json", {
        "binding_sha256": file_sha256(directory / "binding.json"),
        "approved_budget_sha256": file_sha256(approval_path),
        "files_sha256": {
            str(path.relative_to(output)): file_sha256(path)
            for path in output.rglob("*") if path.is_file()
        },
    })
    return summary


def cmd_optimization_pilot(args: argparse.Namespace) -> int:
    """只运行当前绑定和明确批准副本对应的小样；没有自动批准或完整开发开关。"""
    from config.local_profile import build_local_launch
    from config.rag_config import RAGConfig

    launch = build_local_launch(ROOT, "reliable")
    with patch.dict(os.environ, launch.environment):
        config = RAGConfig()
        if getattr(args, "compact_tool_payload", False):
            config.AGENT_TOOL_PAYLOAD_COMPACT = True
        summary = run_approved_pilot(Path(args.binding_dir), Path(args.approval_file), config)
    print(json.dumps(sanitize_request(summary), ensure_ascii=False, indent=2))
    return int(bool(summary.get("errors")))
