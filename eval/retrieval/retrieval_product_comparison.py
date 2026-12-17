"""真实产品配置或指标匹配器比较的独立绑定与执行；准备阶段不调用模型或读取答案。"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import patch
from zoneinfo import ZoneInfo

from eval.benchmark_assets import dump_json, file_sha256, verify_corpus_sidecar
from eval.index_health import run_health
from eval.optimization.optimization_binding import dependency_versions, implementation_hashes, public_config
from eval.optimization.optimization_budget import BATCH_ID, validate_optimization_budget
from eval.optimization.optimization_factory import create_product_pipeline, factory_network_guard
from eval.optimization.optimization_preflight import index_alignment
from eval.optimization.optimization_prepare import ROOT
from eval.optimization.optimization_results import verify_files
from eval.optimization.optimization_schedule import close_pipeline_resources, isolated_pipeline_config
from eval.retrieval.retrieval_product_preflight import (
    ARMS, _IndexedPoints, audit_query_wiring, comparison_protocol, final_retrieval_protocol,
    metric_row_patch_protocol, product_arm_config,
)
from eval.retrieval.retrieval_product_runtime import ProductProviderMeter, ProductQueryCapture, SCOPE
from eval.retrieval.retrieval_routes import deny_network


LIMITS = {"max_cost_cny": 20, "max_provider_attempts": 1600, "max_input_proxy_per_attempt": 200000}
METRIC_PATCH_LIMITS = {
    "max_cost_cny": 10, "max_provider_attempts": 800, "max_input_proxy_per_attempt": 200000,
}
FINAL_RETRIEVAL_LIMITS = {
    "max_cost_cny": 6, "max_provider_attempts": 1000, "max_input_proxy_per_attempt": 200000,
}
MODELS_ALLOWED = ["qwen-flash", "qwen3-rerank", "text-embedding-v2"]


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _fresh_prices(prices: dict[str, Any]) -> None:
    age = datetime.now(ZoneInfo("Asia/Shanghai")) - datetime.fromisoformat(prices["checked_at"])
    if not 0 <= age.total_seconds() <= 7 * 86400:
        raise ValueError("product_price_snapshot_expired_rebind_required")


def runtime_config(base: Any, arm: str, state_directory: Path) -> Any:
    """共同关闭缓存并隔离任务状态；匹配器比较固定P0配置。"""
    source_arm = {"M0": "P0", "M1": "P0", "J0": "P0", "J1": "P0", "J2": "P1"}.get(arm, arm)
    return isolated_pipeline_config(product_arm_config(base, source_arm), "R_current", state_directory)


def legacy_exact_metric_row_indices(query: str, documents: list[dict[str, Any]]) -> list[int]:
    """复现HEAD版本的精确指标行匹配逻辑，作为M0对照。"""
    import re

    from filters.entity_gate import code_matches, query_entities
    from filters.row_gate import METRIC_TERMS

    question = re.sub(r"\s+", "", query).casefold()
    years = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", question))
    if not years:
        return []
    vocabulary = {
        str((document.get("payload") or {}).get("stockName")
            or (document.get("payload") or {}).get("stock_name") or "").strip()
        for document in documents
    } - {""}
    names, codes = query_entities(query, vocabulary)
    if not names and not codes:
        return []
    generic_terms = {"同比", "环比", "增速", "增长率", "复合增速"}
    metrics = {
        term.casefold() for term in METRIC_TERMS
        if term not in generic_terms and term.casefold() in question
    }
    metrics = {term for term in metrics if not any(term != other and term in other for other in metrics)}
    if not metrics:
        return []
    indices = []
    for index, document in enumerate(documents):
        payload = document.get("payload") or {}
        if not payload.get("is_table_row"):
            continue
        name = str(payload.get("stockName") or payload.get("stock_name") or "").strip()
        code = payload.get("stockCode") or payload.get("stock_code")
        if name not in names and not any(code_matches(code, wanted) for wanted in codes):
            continue
        content = str(payload.get("content") or "")
        label = re.sub(r"\s+", "", re.split(r"[;；\n]", content, maxsplit=1)[0]).casefold()
        if not any(term in label for term in metrics):
            continue
        if not any(re.search(
            rf"(?:^|[;；|])\s*{year}(?:[aAeE]|年)?\s*[:：|]", content,
        ) for year in years):
            continue
        indices.append(index)
    return indices


def protocol_for_mode(tasks: list[dict[str, str]], mode: str) -> dict[str, Any]:
    """按已冻结实验模式构造配对协议。"""
    if mode == "metric_row_patch":
        return metric_row_patch_protocol(tasks)
    if mode == "final_retrieval":
        return final_retrieval_protocol(tasks)
    if mode == "four_arm":
        protocol = comparison_protocol(tasks)
        protocol["comparison_mode"] = mode
        return protocol
    raise ValueError("unknown_product_comparison_mode")


def limits_for_protocol(protocol: dict[str, Any]) -> dict[str, Any]:
    """为独立运行范围返回对应硬上限。"""
    if protocol.get("comparison_mode") == "final_retrieval":
        return FINAL_RETRIEVAL_LIMITS
    return METRIC_PATCH_LIMITS if protocol.get("comparison_mode") == "metric_row_patch" else LIMITS


def replay_final_retrieval(prepared: Path, output: Path, config: Any) -> dict[str, Any]:
    """冻结向量候选下回放新匹配器及P0/P1接线；不读金标或声称真实精排效果。"""
    from core.retrievers import HybridRetriever, exact_metric_row_indices
    from qdrant_client import models

    if output.exists() or not output.resolve().is_relative_to(ROOT):
        raise ValueError("new_workspace_final_replay_required")
    validate_configuration(config)
    with deny_network() as network:
        verify_files(prepared, _read(prepared / "manifest.json"))
        run = prepared / "approved_product"
        verify_files(run, _read(run / "manifest.json"))
        binding, protocol = _read(prepared / "binding.json"), _read(prepared / "protocol.json")
        sidecar = Path(binding["sidecar"])
        mapping = verify_corpus_sidecar(sidecar)
        cache = Path(mapping["cache_path"])
        if file_sha256(cache) != mapping["cache_sha256"]:
            raise ValueError("final_replay_cache_changed")
        with cache.open("rb") as stream:
            bm25 = pickle.load(stream)
        points = _IndexedPoints(bm25.docs)
        records = _read(run / "records.json")["items"]
        output.mkdir(parents=True)
        cases = []
        for task in protocol["tasks"]:
            matching = [row for row in records if row["task_id"] == task["task_id"] and row["arm"] == "M1"]
            if len(matching) != 1 or matching[0]["status"] != "completed":
                raise ValueError("complete_matcher_patch_capture_required")
            capture = _read(run / matching[0]["folder"] / "capture.json")
            if capture["query"] != task["query"]:
                raise ValueError("final_replay_query_changed")
            vector = next(stage for stage in capture["stages"] if stage["stage"] == "HandwrittenRetriever.retrieve")
            hybrid_stage = next(stage for stage in capture["stages"] if stage["stage"] == "HybridRetriever.retrieve")
            query_filter = hybrid_stage["arguments"]["kwargs"].get("query_filter")
            if query_filter is not None:
                query_filter = models.Filter.model_validate(query_filter)
            retriever = HybridRetriever(
                vector_retriever=SimpleNamespace(retrieve=lambda *args, **kwargs: deepcopy(vector["output"])),
                bm25_retriever=bm25, top_k=config.RETRIEVAL_K, rrf_k=config.HYBRID_RRF_K,
                topk_vector=config.HYBRID_TOPK_VECTOR, topk_bm25=config.HYBRID_TOPK_BM25,
                vector_floor_ratio=config.HYBRID_VECTOR_FLOOR_RATIO,
            )
            hits = retriever.retrieve(task["query"], query_filter=query_filter)
            wiring = {
                arm: audit_query_wiring(task["query"], hits, points, config, arm)
                for arm in ("P0", "P1")
            }
            if wiring["P0"]["rerank_documents"] != wiring["P1"]["rerank_documents"]:
                raise ValueError("delivery_switch_changed_rerank_input")
            case = {
                **task, "fixture": "frozen_vector_new_local_matching_synthetic_rerank_not_live",
                "corrected_matcher_point_ids": [
                    str(bm25.docs[index]["id"]) for index in exact_metric_row_indices(task["query"], bm25.docs)
                ],
                "fused_point_ids": [str(hit["id"]) for hit in hits], "delivery_input_equal": True,
                "wiring": wiring,
            }
            cases.append(case)
            dump_json(output / f"case-{len(cases)-1:03d}.json", case)
            print(json.dumps({"replayed_tasks": len(cases), "latest_task_id": task["task_id"]}), flush=True)
        completed = {
            arm: sum(case["wiring"][arm]["status"] == "completed" for case in cases) for arm in ("P0", "P1")
        }
        summary = {
            "status": "offline_final_retrieval_ready" if completed == {"P0": 20, "P1": 20}
            else "offline_final_retrieval_blocked",
            "completed_by_arm": completed, "tasks": len(cases), "provider_calls": 0,
            "network_attempts": len(network), "gold_read": False, "holdout_executed": False,
            "actual_rerank_scores_used": False, "product_hit10": None, "answer_accuracy": None,
        }
        dump_json(output / "summary.json", summary)
        dump_json(output / "protocol_draft.json", {"tasks": protocol["tasks"]})
        dump_json(output / "binding.json", {
            "configuration": public_config(config), "implementation_sha256": implementation_hashes(),
            "inputs_sha256": {str(path.resolve()): file_sha256(path) for path in (
                prepared / "binding.json", run / "manifest.json", sidecar / "manifest.json", cache,
            )},
        })
        dump_json(output / "manifest.json", {
            "files_sha256": {path.name: file_sha256(path) for path in output.iterdir() if path.is_file()},
        })
        return summary


def validate_configuration(config: Any) -> None:
    """当前范围只允许已登记的本地混合检索，不隐式切换生产模型或持久化后端。"""
    if (
        config.QDRANT_HOST not in {"localhost", "127.0.0.1"} or config.QDRANT_PORT != 6333
        or config.EMBEDDING_MODEL != "text-embedding-v2" or config.RERANK_MODEL != "qwen3-rerank"
        or config.VECTOR_DIMENSION != 1536 or not config.HYBRID_ENABLED
        or config.ADAPTIVE_EVIDENCE_ENABLED or config.MEMORY_BACKEND != "sqlite"
    ):
        raise ValueError("unsupported_product_comparison_configuration")


def prepare_comparison(
    preflight: Path, prices_directory: Path, output: Path, config: Any, mode: str = "four_arm",
) -> dict[str, Any]:
    """核验已通过接线原件、公开题和来源，冻结新的实现及预算，不继承历史批准。"""
    if output.exists() or not output.resolve().is_relative_to(ROOT):
        raise ValueError("new_workspace_product_binding_required")
    validate_configuration(config)
    with deny_network():
        verify_files(preflight, _read(preflight / "manifest.json"))
        previous = _read(preflight / "binding.json")
        summary = _read(preflight / "summary.json")
        ready = (
            summary["status"] == "offline_full_query_wiring_ready"
            and summary["completed_by_arm"] == {arm: 20 for arm in ARMS}
        ) or (
            mode == "final_retrieval" and summary["status"] == "offline_final_retrieval_ready"
            and summary["completed_by_arm"] == {"P0": 20, "P1": 20}
        )
        if not ready or previous["configuration"] != public_config(config):
            raise ValueError("product_preflight_not_complete_or_configuration_changed")
        for filename, digest in previous["inputs_sha256"].items():
            if file_sha256(Path(filename)) != digest:
                raise ValueError("product_preflight_input_changed")
        protocol = protocol_for_mode(_read(preflight / "protocol_draft.json")["tasks"], mode)
        search_binding_path = next(
            Path(name) for name in previous["inputs_sha256"] if Path(name).name == "binding.json"
        )
        sidecar = Path(_read(search_binding_path)["sidecar"])
        mapping = verify_corpus_sidecar(sidecar)
        if (
            mapping["collection"] != config.QDRANT_COLLECTION_NAME
            or file_sha256(Path(mapping["cache_path"])) != mapping["cache_sha256"]
        ):
            raise ValueError("product_bound_index_changed")
        prices = _read(prices_directory / "prices.json")
        verify_files(prices_directory, _read(prices_directory / "manifest.json"))
        _fresh_prices(prices)
        protocol.pop("budget_draft", None)
        run_limits = limits_for_protocol(protocol)
        planned_queries = len(protocol["schedule"])
        protocol.update({
            "planned_queries": planned_queries, "connectivity_calls": 0,
            "warmup": "仅构造器、BM25缓存加载及词表准备，不发送模型请求；不计入查询耗时",
            "image_title_policy": "保留产品原分支，过滤及图片标题调用和所有重试均逐次计量",
            "limits": run_limits, "models_allowed": MODELS_ALLOWED,
            "latency_boundary": "_filter_citations_return",
            "latency_observation": "同时保留观测总耗时和扣除主线程显式复制序列化开销后的耗时；仍有观测扰动",
            "missing_boundary": "空召回或实体全漏没有该边界，单列缺失；不填0或当成提速",
            "failure_policy": "任一供应商失败或拦截即停止，保留部分原件，不自动恢复",
            "budget_warning": (
                f"{run_limits['max_cost_cny']}元与{run_limits['max_provider_attempts']}次均为硬上限，"
                f"不保证全部{planned_queries}组完成"
            ),
        })
        output.mkdir(parents=True)
        dump_json(output / "protocol.json", protocol)
        dump_json(output / "prices.json", prices)
        inputs = dict(previous["inputs_sha256"])
        for path in (
            preflight / "manifest.json", preflight / "binding.json", preflight / "protocol_draft.json",
            preflight / "summary.json", prices_directory / "prices.json", prices_directory / "manifest.json",
        ):
            inputs[str(path.resolve())] = file_sha256(path)
        dump_json(output / "binding.json", {
            "scope": SCOPE, "sidecar": str(sidecar.resolve()),
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "implementation_sha256": implementation_hashes(), "dependencies": dependency_versions(),
            "configuration_by_arm": {
                arm: public_config(runtime_config(config, arm, output / "state-placeholder"))
                for arm in protocol["arms"]
            },
            "inputs_sha256": inputs, "preflight_history_not_execution_binding": str(preflight.resolve()),
        })
        proposal = {
            "authorization": BATCH_ID, "batch_id": BATCH_ID, "phase": "development",
            "scope": SCOPE, "approved": False, **run_limits,
            "protocol_sha256": file_sha256(output / "protocol.json"),
            "execution_binding_sha256": file_sha256(output / "binding.json"),
            "shared_ledger": str((output / "approved_product/budget.sqlite3").resolve()),
            "provider_host": "dashscope.aliyuncs.com", "region": "cn-beijing",
            "capture_provider_body": True, "models_allowed": MODELS_ALLOWED,
            "price_source": prices["source"], "checked_at": prices["checked_at"],
            "prices_per_million": {
                model: item["conservative_per_million"] for model, item in prices["models"].items()
            },
            "qdrant_collection": config.QDRANT_COLLECTION_NAME,
            "independent_budget_not_previous_batch_remainder": True,
            "prior_partial_batch_not_resumed": True,
        }
        dump_json(output / "budget_proposal.json", proposal)
        result = {
            "status": "product_executor_bound_not_approved", "planned_queries": planned_queries,
            "comparison_mode": mode, "models_allowed": MODELS_ALLOWED, **run_limits, "provider_calls": 0,
            "gold_read": False, "holdout_executed": False, "approved": False,
        }
        dump_json(output / "summary.json", result)
        dump_json(output / "manifest.json", {
            "files_sha256": {path.name: file_sha256(path) for path in output.iterdir() if path.is_file()},
        })
    return result


def verify_binding(directory: Path, config: Any) -> dict[str, Any]:
    """任何代码、依赖、组配置、公开输入或原文变化均使新绑定失效。"""
    validate_configuration(config)
    verify_files(directory, _read(directory / "manifest.json"))
    binding = _read(directory / "binding.json")
    protocol = _read(directory / "protocol.json")
    expected_protocol = protocol_for_mode(protocol["tasks"], protocol.get("comparison_mode", "four_arm"))
    if (
        binding["scope"] != SCOPE or binding["implementation_sha256"] != implementation_hashes()
        or binding["dependencies"] != dependency_versions()
        or binding["configuration_by_arm"] != {
            arm: public_config(runtime_config(config, arm, directory / "state-placeholder"))
            for arm in protocol["arms"]
        }
    ):
        raise ValueError("product_execution_binding_changed")
    for filename, digest in binding["inputs_sha256"].items():
        if file_sha256(Path(filename)) != digest:
            raise ValueError("product_execution_input_changed")
    mapping = verify_corpus_sidecar(Path(binding["sidecar"]))
    if file_sha256(Path(mapping["cache_path"])) != mapping["cache_sha256"]:
        raise ValueError("product_bm25_cache_changed")
    if (
        protocol["schedule"] != expected_protocol["schedule"]
        or protocol["arms"] != expected_protocol["arms"]
        or protocol.get("matcher_by_arm") != expected_protocol.get("matcher_by_arm")
    ):
        raise ValueError("product_protocol_schedule_changed")
    _fresh_prices(_read(directory / "prices.json"))
    return binding


def approve_comparison(directory: Path, config: Any, text: str, date: str) -> dict[str, Any]:
    """显式新授权只落盘，不启动模型；历史批准与剩余额度不可使用。"""
    verify_binding(directory, config)
    if not text.strip() or date != datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat():
        raise ValueError("explicit_current_product_approval_required")
    if (directory / "approved_budget.json").exists():
        raise ValueError("product_approval_already_exists")
    proposal = _read(directory / "budget_proposal.json")
    approval = {**proposal, "approved": True, "approval_text": text, "approval_date": date}
    validate_optimization_budget(approval, "live")
    dump_json(directory / "approved_budget.json", approval)
    return {"status": "product_budget_approved_not_executed"}


def verified_approval(directory: Path) -> dict[str, Any]:
    """在创建真实客户端前检查独立范围、双上限、账本与原件指纹。"""
    approval = _read(directory / "approved_budget.json")
    proposal = _read(directory / "budget_proposal.json")
    protocol = _read(directory / "protocol.json")
    run_limits = limits_for_protocol(protocol)
    validate_optimization_budget(approval, "live")
    excluded = {"approved", "approval_text", "approval_date"}
    if (
        {key: value for key, value in approval.items() if key not in excluded}
        != {key: value for key, value in proposal.items() if key not in excluded}
        or approval["scope"] != SCOPE or approval["models_allowed"] != MODELS_ALLOWED
        or any(approval[name] != value for name, value in run_limits.items())
        or approval["protocol_sha256"] != file_sha256(directory / "protocol.json")
        or approval["execution_binding_sha256"] != file_sha256(directory / "binding.json")
        or Path(approval["shared_ledger"]).resolve() != (directory / "approved_product/budget.sqlite3").resolve()
    ):
        raise ValueError("product_authorization_changed")
    _fresh_prices(_read(directory / "prices.json"))
    return approval


def verify_instance(pipeline: Any, config: Any) -> None:
    """核对完整构造实例及真实组件，检索缓存只允许加载已有文件，禁止重建。"""
    from core.generators import GeneratorAdapter
    from core.rerankers import RerankerAdapter
    from core.retrievers import BM25Retriever, HandwrittenRetriever, HybridRetriever
    from embeddings.client import EmbeddingClient
    from memory.store import SQLiteMemoryStore
    from pipelines.rag_pipeline import RAGPipeline
    from vectorstore.qdrant_wrapper import QdrantClientWrapper

    if (
        type(pipeline) is not RAGPipeline or type(pipeline.embedding_client) is not EmbeddingClient
        or type(pipeline.qdrant_client) is not QdrantClientWrapper
        or type(pipeline.reranker) is not RerankerAdapter or type(pipeline.generator) is not GeneratorAdapter
        or type(pipeline.memory_store) is not SQLiteMemoryStore or pipeline.query_cache is not None
        or pipeline.config is not config or pipeline.use_langchain_chain or not pipeline.use_hybrid_retriever
    ):
        raise ValueError("product_actual_component_or_cache_mismatch")
    with patch.object(BM25Retriever, "__init__", side_effect=ValueError("product_bm25_rebuild_forbidden")):
        retriever = pipeline._get_retriever()
    if (
        type(retriever) is not HybridRetriever or type(retriever.vector_retriever) is not HandwrittenRetriever
        or type(retriever.bm25_retriever) is not BM25Retriever
    ):
        raise ValueError("product_actual_retriever_mismatch")
    actual_db = pipeline.memory_store._conn().execute("PRAGMA database_list").fetchone()[2]
    if Path(actual_db).resolve() != Path(config.MEMORY_DB_PATH).resolve():
        raise ValueError("product_memory_not_isolated")
    pipeline._get_stock_vocabulary()


def collect_schedule(
    protocol: dict[str, Any], output: Path, config: Any, meter: ProductProviderMeter,
    factory: Callable[[Any], Any] = create_product_pipeline,
    instance_verifier: Callable[[Any, Any], None] = verify_instance,
) -> list[dict[str, Any]]:
    """每任务组独立构造、加载本地缓存、计时、落盘和释放，失败保留分母并停止。"""
    tasks = {task["task_id"]: task["query"] for task in protocol["tasks"]}
    records = []
    for sequence, entry in enumerate(protocol["schedule"]):
        folder = output / f"case-{sequence:03d}"
        folder.mkdir(parents=True)
        case_id = f"product-{sequence:03d}-{entry['arm']}"
        arm_config = runtime_config(config, entry["arm"], folder / "state")
        record = {**entry, "sequence": sequence, "case_id": case_id, "folder": folder.name, "status": "failed"}
        pipeline = None
        fault_count = len(meter.faults)
        try:
            if meter.shared.snapshot()["stopped"]:
                raise ValueError("product_batch_already_stopped")
            with factory_network_guard(config.QDRANT_HOST, config.QDRANT_PORT, config.QDRANT_COLLECTION_NAME):
                pipeline = factory(arm_config)
            instance_verifier(pipeline, arm_config)
            capture = ProductQueryCapture(pipeline, meter, case_id)
            matcher_context = (
                patch("core.retrievers.exact_metric_row_indices", legacy_exact_metric_row_indices)
                if entry["arm"] in {"M0", "J0"} else nullcontext()
            )
            with matcher_context:
                result = capture.run(tasks[entry["task_id"]])
            dump_json(folder / "capture.json", result)
            record.update(status=result["status"], error_type=result["error_type"],
                          before_generation_ms=result["before_generation_ms"])
        except Exception as exc:
            record["error_type"] = type(exc).__name__
        finally:
            cleanup = close_pipeline_resources(pipeline) if pipeline is not None else []
            if cleanup or len(meter.faults) != fault_count:
                record.update(status="failed", cleanup_errors=cleanup)
            records.append(record)
            dump_json(folder / "record.json", record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
        if record["status"] != "completed":
            break
    dump_json(output / "records.json", {"items": records})
    return records


def run_comparison(directory: Path, config: Any) -> dict[str, Any]:
    """仅新批准可运行冻结查询；只读前后验，采集完成后另进程读金标计分。"""
    binding = verify_binding(directory, config)
    approval = verified_approval(directory)
    output = directory / "approved_product"
    if output.exists():
        raise ValueError("product_run_exists_no_automatic_resume")
    output.mkdir()
    meter = ProductProviderMeter(approval, output / "provider_usage", execution="live")
    protocol = _read(directory / "protocol.json")
    planned_queries = len(protocol["schedule"])
    records, errors = [], []
    try:
        with meter.capture_http():
            health = run_health(config, output / "index_preflight")
            initial = index_alignment(health, _read(Path(binding["sidecar"]) / "manifest.json"), config)
            dump_json(output / "index_preflight_result.json", initial)
            if not initial["verified"]:
                raise ValueError("product_online_index_not_aligned")
            records = collect_schedule(protocol, output, config, meter)
            if len(records) != planned_queries or any(item["status"] != "completed" for item in records):
                errors.append("product_schedule_stopped")
            health = run_health(config, output / "index_postflight")
            final = index_alignment(health, _read(Path(binding["sidecar"]) / "manifest.json"), config)
            dump_json(output / "index_postflight_result.json", final)
            if not final["verified"] or initial["payload_fingerprints"] != final["payload_fingerprints"]:
                errors.append("product_online_index_changed")
    except Exception as exc:
        errors.append(type(exc).__name__)
        records = [_read(path) for path in sorted(output.glob("case-*/record.json"))]
    try:
        verify_binding(directory, config)
        verified_approval(directory)
    except Exception as exc:
        errors.append("postflight_" + type(exc).__name__)
    result = {
        "status": "product_collected" if not errors else "product_stopped",
        "errors": sorted(set(errors)), "planned_queries": planned_queries,
        "completed": sum(item["status"] == "completed" for item in records),
        "failed": sum(item["status"] == "failed" for item in records),
        "not_started": planned_queries - len(records),
        "comparison_mode": protocol.get("comparison_mode", "four_arm"),
        "ledger": meter.shared.snapshot(), "provider_faults": meter.faults,
        "gold_read_by_inference": False, "answer_generation_executed": False,
        "answer_accuracy": None, "agent_completion": None, "holdout_executed": False,
        "product_modified": False, "scores_pending_separate_offline_process": True,
    }
    dump_json(output / "summary.json", result)
    dump_json(output / "manifest.json", {
        "binding_sha256": file_sha256(directory / "binding.json"),
        "approval_sha256": file_sha256(directory / "approved_budget.json"),
        "files_sha256": {
            path.relative_to(output).as_posix(): file_sha256(path) for path in output.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        },
    })
    return result


def run_offline_probe(output: Path) -> dict[str, Any]:
    """真实Embedding／精排／Chat序列化及query小样；响应与索引显式替身，绝不发送网络。"""
    from threading import Lock
    from types import SimpleNamespace

    import httpx
    from openai import OpenAI
    import requests

    from chains.rerank import RerankClient
    from config.rag_config import RAGConfig
    from core.retrievers import BM25Retriever, HandwrittenRetriever, HybridRetriever
    from embeddings.client import EmbeddingClient
    from eval.optimization.optimization_runtime_replay import mock_budget, mock_pipeline
    from pipelines.rag_pipeline import RAGPipeline

    if output.exists() or not output.resolve().is_relative_to(ROOT):
        raise ValueError("new_workspace_product_offline_probe_required")
    output.mkdir(parents=True)
    budget = {
        **mock_budget(output), "scope": SCOPE, "models_allowed": MODELS_ALLOWED,
        "max_input_proxy_per_attempt": LIMITS["max_input_proxy_per_attempt"],
    }
    meter = ProductProviderMeter(budget, output / "provider_usage", execution="offline_mock")
    config = RAGConfig()
    config.DASHSCOPE_API_KEY, config.MAX_RETRIES = "MOCK_ONLY", 1
    sdk_payloads = []

    def respond_request(session: Any, request: Any, **kwargs: Any) -> Any:
        payload = json.loads(request.body)
        sdk_payloads.append(payload)
        if payload["model"] == "text-embedding-v2":
            body = {"output": {"embeddings": [{"embedding": [1.0, 0.0]}]}}
        else:
            documents = payload["input"]["documents"]
            body = {"output": {"results": [
                {"index": index, "relevance_score": 0.9 - index / 10, "document": {"text": text}}
                for index, text in enumerate(documents)
            ]}}
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps({**body, "usage": {"total_tokens": 7}}).encode("utf-8")
        return response

    def respond_chat(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        content = "{}" if payload["max_tokens"] == 256 else "合成图片说明"
        return httpx.Response(200, json={
            "id": "offline-product-sdk", "object": "chat.completion", "model": "qwen-flash",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 1, "total_tokens": 8},
        })

    with (
        patch.object(requests.Session, "send", respond_request),
        OpenAI(api_key="MOCK_ONLY", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
               http_client=httpx.Client(transport=httpx.MockTransport(respond_chat))) as chat,
        meter.capture_http() as network,
    ):
        ranker = RerankClient(config)
        pipeline, _ = mock_pipeline(ranker)
        pipeline.embedding_client = EmbeddingClient(config)
        pipeline.llm_generator = SimpleNamespace(client=chat)
        pipeline._img_title_cache, pipeline._img_title_lock = {}, Lock()
        pipeline._parse_filters_with_llm = RAGPipeline._parse_filters_with_llm.__get__(pipeline)
        hits = [
            {"id": index, "score": 0.9 - index / 10, "payload": {
                "source": f"合成报告{index}.md", "content": f"合成说明材料{index}。![](images/chart{index}.png)",
            }} for index in range(2)
        ]
        dense = HandwrittenRetriever(
            pipeline.embedding_client, SimpleNamespace(search_similar=lambda *args, **kwargs: hits), 50,
        )
        hybrid = HybridRetriever(dense, BM25Retriever(hits), top_k=50)
        pipeline._get_retriever = lambda: hybrid

        def reference(index: int, *args: Any) -> dict[str, Any]:
            pipeline._extract_image_title_with_llm(hits[index]["payload"]["content"])
            return {"paper_path": hits[index]["payload"]["source"], "text": hits[index]["payload"]["content"]}

        pipeline._build_reference_for_doc = reference
        captured = ProductQueryCapture(pipeline, meter, "product-offline-sdk").run("合成说明材料介绍了什么？")
    usages = [_read(path) for path in (output / "provider_usage").glob("*.json")]
    roles = {role: sum(row["role"] == role for row in usages) for role in ("embedding", "filter", "rerank", "image_title")}
    errors = []
    if captured["status"] != "completed" or roles != {"embedding": 1, "filter": 1, "rerank": 1, "image_title": 2}:
        errors.append("offline_sdk_query_or_thread_meter_failed")
    if network["blocked_socket_attempts"]:
        errors.append("unexpected_socket_attempt")
    dump_json(output / "capture.json", captured)
    dump_json(output / "mock_budget_not_approval.json", budget)
    summary = {
        "status": "offline_product_executor_ready" if not errors else "offline_product_executor_blocked",
        "errors": errors, "mock_http_attempts": len(usages), "mock_calls_by_role": roles,
        "actual_query_executed": True, "actual_sdk_serializers_executed": True,
        "external_components_mocked": ["HTTP_response", "Qdrant_results", "references_source_validation"],
        "generator_intercepted": captured["generator_intercepted"],
        "independent_real_factory_verified": False, "real_provider_calls": 0,
        "network_attempts": len(network["blocked_socket_attempts"]), "gold_read": False,
        "product_hit10": None, "answer_accuracy": None, "agent_completion": None,
        "live_p95_ms": None, "budget_approved": False,
    }
    dump_json(output / "summary.json", summary)
    dump_json(output / "manifest.json", {
        "implementation_sha256": implementation_hashes(),
        "files_sha256": {
            path.relative_to(output).as_posix(): file_sha256(path) for path in output.rglob("*") if path.is_file()
        },
    })
    return summary


def cmd_retrieval_product_comparison(args: argparse.Namespace) -> int:
    """统一入口：准备与检查不联网，批准不执行，真实运行需已有独立授权原件。"""
    from config.rag_config import RAGConfig

    config = RAGConfig()
    if args.action == "offline-probe":
        result = run_offline_probe(Path(args.out_dir))
    elif args.action == "offline-final":
        result = replay_final_retrieval(Path(args.prepared_dir), Path(args.out_dir), config)
    elif args.action == "prepare":
        result = prepare_comparison(
            Path(args.preflight_dir), Path(args.prices_dir), Path(args.out_dir), config, args.mode,
        )
    elif args.action == "approve":
        result = approve_comparison(Path(args.prepared_dir), config, args.approval_text, args.approval_date)
    elif args.action == "verify":
        verify_binding(Path(args.prepared_dir), config)
        result = {"status": "product_binding_verified", "provider_calls": 0}
    else:
        result = run_comparison(Path(args.prepared_dir), config)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if result["status"] in {
        "product_stopped", "offline_product_executor_blocked", "offline_final_retrieval_blocked",
    } else 0
