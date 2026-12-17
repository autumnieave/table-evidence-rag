"""独立预算、精排及R_current轨迹的合成离线验收，不打开开发或留出答案。"""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import dashscope
import requests

from chains.rerank import RerankClient
from eval.benchmark_assets import dump_json, file_sha256
from eval.benchmark_budget import MODELS
from eval.optimization.optimization_budget import BATCH_ID, OptimizationProviderMeter
from eval.optimization.optimization_replay import AGENT_ARMS, SCENARIOS, replay_agent_case
from eval.optimization.optimization_runtime import PipelineCapture, rerank_search_provider
from eval.retrieval.retrieval_routes import deny_network
from filters import QueryFilters
from pipelines.rag_pipeline import RAGPipeline
from utils.observability import RequestTrace, reset_trace, set_trace


def mock_budget(output: Path) -> dict[str, Any]:
    """显式未授权的虚构预算，只能用于阻断套接字的离线Mock上下文。"""
    return {
        "authorization": BATCH_ID, "batch_id": BATCH_ID, "phase": "development",
        "approved": False, "max_cost_cny": 1, "max_provider_attempts": 10,
        "protocol_sha256": "0" * 64, "execution_binding_sha256": "1" * 64,
        "provider_host": "dashscope.aliyuncs.com", "region": "cn-beijing",
        "shared_ledger": str((output / "synthetic_budget.sqlite3").resolve()),
        "capture_provider_body": True, "price_source": "offline_fixture",
        "prices_per_million": {
            model: {"input": 1, "output": 0 if model in {"text-embedding-v2", "qwen3-rerank"} else 2}
            for model in MODELS
        },
    }


def mock_pipeline(ranker: Any) -> tuple[RAGPipeline, dict[str, dict[str, Any]]]:
    """执行原RAGPipeline.query，检索和生成使用合成组件，不读取语料或连接外部服务。"""
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = SimpleNamespace(
        ENTITY_GATE_ENABLED=False, RETRIEVAL_K=50, RERANK_TOP_N=10,
        RERANK_OVERSAMPLE=2, RERANK_MAX_PER_FILE=2, GENERATOR_CONTEXT_TOP_N=2,
        ROW_GATE_ENABLED=False, BOILERPLATE_STRIP_ENABLED=False,
        TABLE_EVIDENCE_REPAIR_ENABLED=False, ADAPTIVE_EVIDENCE_ENABLED=False,
        QUERY_CACHE_ENABLED=False, SEMANTIC_CACHE_ENABLED=False,
    )
    hits = [
        {"id": index, "score": 0.9 - index * 0.1,
         "payload": {"source": f"合成报告{index}.md", "content": f"合成说明材料{index}。"}}
        for index in range(2)
    ]
    pipeline.use_langchain_chain = False
    pipeline.use_langchain_retriever = False
    pipeline.use_hybrid_retriever = True
    pipeline._parse_filters_with_llm = lambda question: QueryFilters()
    pipeline._get_stock_vocabulary = lambda: ()
    pipeline._get_retriever = lambda: SimpleNamespace(retrieve=lambda *args, **kwargs: hits)
    pipeline._should_aggregate_table = lambda question: False
    pipeline.reranker = ranker
    pipeline.generator = SimpleNamespace(generate=lambda **kwargs: "合成答案，不作为业务评测。")
    pipeline._build_reference_for_doc = lambda index, *args: {
        "paper_path": hits[index]["payload"]["source"], "text": hits[index]["payload"]["content"],
    }
    pipeline._filter_citations = lambda references, **kwargs: references
    pipeline._annotate_reference_claims = lambda *args, **kwargs: None
    metadata = {
        str(hit["id"]): {
            "table_id": f"synthetic-source-{hit['id']}#t1",
            "payload_content_sha256": hashlib.sha256(hit["payload"]["content"].encode()).hexdigest(),
        } for hit in hits
    }
    return pipeline, metadata


def run_runtime_adapter_replay(output: Path) -> dict[str, Any]:
    """验收本批新适配边界，所有网络被Mock或阻断，业务成绩始终为空。"""
    if output.exists():
        raise ValueError("output_already_exists")
    output.mkdir(parents=True)
    budget = mock_budget(output)
    meter = OptimizationProviderMeter(budget, output / "provider_usage", execution="offline_mock")
    payloads = []

    def respond(session: Any, request: Any, **kwargs: Any) -> requests.Response:
        payload = json.loads(request.body)
        payloads.append(payload)
        documents = payload.get("input", {}).get("documents", [])
        results = [
            {
                "index": index, "relevance_score": 1 - index / 100,
                **({"document": {"text": documents[index]}}
                   if payload.get("parameters", {}).get("return_documents") else {}),
            }
            for index in reversed(range(len(documents)))
        ]
        response = requests.Response()
        response.status_code = 200
        response.headers["Content-Type"] = "application/json"
        response._content = json.dumps({
            "request_id": "offline-sdk-fixture", "usage": {"total_tokens": 17}, "output": {"results": results},
        }).encode("utf-8")
        return response

    ranker = RerankClient.__new__(RerankClient)
    ranker.api_key = "MOCK_ONLY"
    ranker.config = SimpleNamespace(RERANK_MODEL="qwen3-rerank", RERANK_TOP_N=10, MAX_RETRIES=1)
    ranker.dashscope = dashscope
    with patch.object(requests.Session, "send", respond):
        with meter.capture_http() as network:
            meter.check_task_headroom("0.1", 2)
            reordered = rerank_search_provider(ranker)("合成问题", [
                {"table_id": f"synthetic#t{index}", "content": f"合成行{index}"} for index in range(3)
            ])
            pipeline, metadata = mock_pipeline(ranker)
            token = set_trace(RequestTrace("optimization-runtime-synthetic", mode="rag"))
            try:
                with PipelineCapture(pipeline, metadata) as capture:
                    pipeline.query("合成材料介绍了什么？", verbose=False)
                product_trace = capture.snapshot()
            finally:
                reset_trace(token)
    with deny_network() as agent_network:
        agent_records = [
            replay_agent_case(arm, SCENARIOS[1], lambda pipeline: PipelineCapture(pipeline, {}, arm=arm))
            for arm in AGENT_ARMS
        ]
    errors = []
    if reordered != ["synthetic#t0", "synthetic#t1", "synthetic#t2"]:
        errors.append("same_pool_rerank_order_not_verified")
    if not product_trace["generator_called"] or not any(
        event["stage"] == "retriever.retrieve" for event in product_trace["events"]
    ):
        errors.append("product_generation_or_retrieval_not_observed")
    for record in agent_records:
        selected = [
            event["output"]["actual_planner_class"] for event in record["runtime_capture"]["events"]
            if event["stage"] == "planner.selected" and event["status"] == "completed"
        ]
        if (
            record["status"] != "completed" or record["actual_planner_class"] not in selected
            or record["runtime_capture"]["arm"] != record["arm"]
            or record["runtime_capture"]["caches_explicitly_off"] is not True
        ):
            errors.append("actual_planner_class_not_observed")
    if network["blocked_socket_attempts"] or agent_network:
        errors.append("unexpected_socket_attempt")
    summary = {
        "execution": "offline_mock_adapters_not_business_evaluation",
        "errors": sorted(set(errors)), "actual_rag_query_executed": True,
        "same_pool_rerank_verified": not any("rerank" in error for error in errors),
        "sdk_serializer_verified": True, "sdk_version": version("dashscope"),
        "sdk_boundary": "执行原RerankClient与已安装SDK的最终HTTP序列化；响应由本地替身提供，不认证真实供应商服务。",
        "agent_cases": len(agent_records), "mock_http_attempts": meter.shared.snapshot()["attempts"],
        "synthetic_reserved_cny": meter.shared.snapshot()["reserved_cny"],
        "real_provider_attempts": 0, "network_attempts": len(network["blocked_socket_attempts"]) + len(agent_network),
        "index_database_mutations": 0, "business_success_rate": None, "ready_for_paid_run": False,
        "remaining": [
            "在线Qdrant和SQL快照一致性预检及模型服务可用性",
            "各组独立执行调度与整题计时，不把共用组件时间冒充组别P95",
            "题集、模型价格及实现绑定核对后联合冻结并申请本批新双预算",
        ],
    }
    dump_json(output / "mock_budget_not_approval.json", budget)
    dump_json(output / "product_pipeline_trace.json", product_trace)
    dump_json(output / "agent_runtime_traces.json", {"records": agent_records})
    dump_json(output / "summary.json", summary)
    dump_json(output / "manifest.json", {
        "gold_dataset_read": False, "real_provider_attempts": 0,
        "implementation_sha256": {
            str(path): file_sha256(path) for path in (
                Path(__file__), Path(__file__).with_name("optimization_runtime.py"),
                Path(__file__).with_name("optimization_budget.py"), Path(__file__).with_name("optimization_replay.py"),
                Path("eval/benchmark_budget.py"), Path("src/chains/rerank.py"),
                Path("src/pipelines/rag_pipeline.py"), Path("eval/provider_capture.py"),
            )
        },
        "files_sha256": {
            str(path.relative_to(output)): file_sha256(path)
            for path in output.rglob("*") if path.is_file()
        },
    })
    return summary


def cmd_optimization_runtime_replay(args: argparse.Namespace) -> int:
    """统一eval离线入口，拒绝覆盖旧材料，没有live选项。"""
    summary = run_runtime_adapter_replay(Path(args.out_dir))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(bool(summary["errors"]))
