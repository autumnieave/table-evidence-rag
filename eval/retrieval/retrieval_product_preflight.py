"""真实产品比较的离线接线预检；外部组件用显式替身，不产出检索或答案成绩。"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from copy import copy, deepcopy
from datetime import datetime
import json
from pathlib import Path
import pickle
from threading import Lock
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from zoneinfo import ZoneInfo

from qdrant_client import models

from config.rag_config import RAGConfig
from eval.benchmark_assets import dump_json, file_sha256
from eval.optimization.optimization_binding import implementation_hashes, public_config
from eval.optimization.optimization_prepare import ROOT
from eval.optimization.optimization_results import verify_files
from eval.provider_capture import sanitize_request
from eval.retrieval.retrieval_routes import deny_network
from pipelines.citation_validator import CitationValidator
from pipelines.rag_pipeline import RAGPipeline
from utils.observability import RequestTrace, reset_trace, set_trace


ARMS = {
    "P0": {"VECTOR_SEARCH_EXACT": False, "TABLE_RERANK_REPRESENTATION": "current",
           "TABLE_REQUIRED_FACTS_ENABLED": False, "TABLE_QUERY_ROWS_ENABLED": False},
    "P1": {"VECTOR_SEARCH_EXACT": False, "TABLE_RERANK_REPRESENTATION": "current",
           "TABLE_REQUIRED_FACTS_ENABLED": True, "TABLE_QUERY_ROWS_ENABLED": True},
    "P2": {"VECTOR_SEARCH_EXACT": True, "TABLE_RERANK_REPRESENTATION": "current",
           "TABLE_REQUIRED_FACTS_ENABLED": True, "TABLE_QUERY_ROWS_ENABLED": True},
    "P3": {"VECTOR_SEARCH_EXACT": True, "TABLE_RERANK_REPRESENTATION": "whole_table",
           "TABLE_REQUIRED_FACTS_ENABLED": True, "TABLE_QUERY_ROWS_ENABLED": True},
}


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def product_arm_config(base: Any, arm: str) -> Any:
    """只复制组间四个开关并共同关闭缓存，不更改原配置或实际环境文件。"""
    if arm not in ARMS:
        raise ValueError("unknown_product_comparison_arm")
    config = copy(base)
    for name, value in ARMS[arm].items():
        setattr(config, name, value)
    config.QUERY_CACHE_ENABLED = False
    config.SEMANTIC_CACHE_ENABLED = False
    if getattr(config, "ADAPTIVE_EVIDENCE_ENABLED", False):
        raise ValueError("product_comparison_requires_nonadaptive_scope")
    return config


def comparison_protocol(tasks: list[dict[str, str]]) -> dict[str, Any]:
    """只接受公开开发题，冻结逐项对照、独立计时和禁止混写的成绩边界。"""
    if (
        len(tasks) != 20 or len({task.get("task_id") for task in tasks}) != 20
        or any(set(task) != {"task_id", "query"} or not task["query"].strip() for task in tasks)
    ):
        raise ValueError("twenty_public_queries_only")
    arms = list(ARMS)
    schedule = [
        {"task_id": task["task_id"], "arm": arms[(position + offset) % len(arms)]}
        for position, task in enumerate(tasks) for offset in range(len(arms))
    ]
    return {
        "scope": "product_retrieval_development_twenty_20261216",
        "tasks": tasks, "arms": ARMS, "schedule": schedule,
        "pairwise_effects": {"P1-P0": "事实配额保留与所问原行交付修复",
                            "P2-P1": "仅向量搜索exact参数", "P3-P2": "仅整表精排表示"},
        "scope_boundary": "RAGPipeline.query真实研报工具路径，不执行Agent或答案模型",
        "common_policy": "所有组共用同版本其余代码、索引、来源、实体门禁、父表与引用规则",
        "measurement": {
            "retrieval": "片段召回与精排候选分别按唯一来源原表映射；不能用50张表替代50片段",
            "ranking": "实际精排后前十的题级Hit、MRR及登记原表覆盖分开",
            "delivery": "选择、投影、引用核验后的登记单元格可见性；同值备选不按独立必答计数",
            "latency": "各题各组独立Embedding、检索、过滤、精排；预热另记，比较生成前同口径耗时",
            "latency_gate": "开发集配对正确性不退化；同口径P95增幅不超过20%，20题尾延迟仅作初筛",
            "answer_accuracy": None, "agent_completion": None,
        },
        "live_requirements": [
            "正式执行器和请求计量完成离线验收后再绑定代码、依赖及独立新预算",
            "每组独立真实召回和精排，不复用旧表示排名或共享Embedding计作独立耗时",
            "所有实际生成入参或确定性回答路径另存；生成器截获不得冒充模型答案",
            "采集阶段不读金标，原始材料落盘冻结后另进程计分",
            "独立实例与本地状态目录；禁止SQL、索引写入、留出与答案模型调用",
            "保留失败、部分记录和所有重试账；不得静默回退、换组或调阈值补成绩",
        ],
        "budget_draft": {
            "approved": False, "maximum_cost_cny": 5, "maximum_provider_attempts": 400,
            "planned_product_queries": 80, "planned_initial_calls": {
                "text-embedding-v2": 80, "qwen-flash": 80, "qwen3-rerank": 80,
            },
            "additional_image_title_calls_upper_bound": 800,
            "maximum_initial_calls_including_titles_and_connectivity": 1043,
            "attempt_cap_may_stop_before_all_queries_complete": True,
            "requires_reestimate_after_image_title_branch_discovery": True,
            "maximum_connectivity_calls": 3, "prices_and_token_reservation_verified": False,
            "scope": "草案上限；不是费用预测或可执行授权，不复用第44或47批批准",
        },
        "holdout_allowed": False, "production_defaults_changed": False,
    }


def metric_row_patch_protocol(tasks: list[dict[str, str]]) -> dict[str, Any]:
    """冻结旧版与修复版精确指标行匹配器的同配置配对比较。"""
    if (
        len(tasks) != 20 or len({task.get("task_id") for task in tasks}) != 20
        or any(set(task) != {"task_id", "query"} or not task["query"].strip() for task in tasks)
    ):
        raise ValueError("twenty_public_queries_only")
    arms = ("M0", "M1")
    schedule = [
        {"task_id": task["task_id"], "arm": arms[(position + offset) % len(arms)]}
        for position, task in enumerate(tasks) for offset in range(len(arms))
    ]
    common = {
        "VECTOR_SEARCH_EXACT": False, "TABLE_RERANK_REPRESENTATION": "current",
        "TABLE_REQUIRED_FACTS_ENABLED": False, "TABLE_QUERY_ROWS_ENABLED": False,
    }
    return {
        "scope": "metric_row_matcher_product_development_twenty_20261216",
        "comparison_mode": "metric_row_patch",
        "tasks": tasks,
        "arms": {"M0": common, "M1": common},
        "matcher_by_arm": {"M0": "legacy_HEAD_exact_metric_row_indices", "M1": "patched_exact_metric_row_indices"},
        "schedule": schedule,
        "pairwise_effects": {"M1-M0": "仅替换exact_metric_row_indices匹配逻辑；其余代码、配置、索引与来源相同"},
        "scope_boundary": "RAGPipeline.query真实研报工具路径，不执行Agent或答案模型",
        "common_policy": "两组固定P0产品开关；唯一差异为精确指标行匹配器的HEAD逻辑与当前修复逻辑",
        "measurement": {
            "retrieval": "记录原始混合召回与精排候选的登记原表覆盖",
            "ranking": "实际精排前十的题级Hit、MRR及登记原表覆盖分别统计",
            "delivery": "选择、投影、引用核验后的登记单元格可见性；不是答案正确率",
            "latency": "每题每组独立执行；P2精确向量搜索不纳入本次对照",
            "answer_accuracy": None, "agent_completion": None,
        },
        "live_requirements": [
            "M0逐字复现HEAD中的指标行匹配逻辑，M1执行当前修复实现",
            "每组独立Embedding、召回、过滤与精排；缓存关闭并隔离本地状态",
            "答案生成器截获，不读取金标；采集冻结后另进程计分",
            "禁止SQL、索引写入、答案模型调用及留出集",
            "任何供应商失败或预算拦截即停止，保留部分原件，不自动恢复",
        ],
        "holdout_allowed": False, "production_defaults_changed": False,
    }


def final_retrieval_protocol(tasks: list[dict[str, str]]) -> dict[str, Any]:
    """在共同正确性修复下分别比较指标匹配及后置交付，不引入搜索参数变化。"""
    protocol = metric_row_patch_protocol(tasks)
    arms = ("J0", "J1", "J2")
    protocol.update({
        "scope": "final_retrieval_product_development_twenty_20261216",
        "comparison_mode": "final_retrieval",
        "arms": {"J0": dict(ARMS["P0"]), "J1": dict(ARMS["P0"]), "J2": dict(ARMS["P1"])},
        "matcher_by_arm": {
            "J0": "legacy_HEAD_exact_metric_row_indices",
            "J1": "patched_exact_metric_row_indices", "J2": "patched_exact_metric_row_indices",
        },
        "schedule": [
            {"task_id": task["task_id"], "arm": arms[(position + offset) % len(arms)]}
            for position, task in enumerate(tasks) for offset in range(len(arms))
        ],
        "pairwise_effects": {"J1-J0": "仅指标行匹配器", "J2-J1": "仅事实保留及所问行交付组合"},
        "common_policy": "三组共用别名幂等与指标词面边界等正确性修复；不复用旧运行成绩",
        "live_requirements": [
            "J0仅单次query替换旧匹配器；J1/J2使用共同修后版本",
            "每组独立构造和Embedding、召回、过滤、精排；缓存共同关闭",
            "不读金标，生成器截获；采集冻结后另进程评分",
            "禁止SQL、答案模型、索引写入及留出；首错或预算拦截停止",
        ],
    })
    return protocol


class _IndexedPoints(list):
    """本地只读快照按实际查询字段建立惰性索引，保留原点顺序和缺字段语义。"""

    def __init__(self, points: list[dict[str, Any]]) -> None:
        super().__init__(points)
        self._fields: dict[str, dict[Any, list[dict[str, Any]]]] = {}

    def select(self, conditions: list[Any]) -> list[dict[str, Any]]:
        """先按首个条件缩小扫描范围，再逐项验证所有等值条件。"""
        if not conditions:
            return list(self)
        first = conditions[0]
        if first.key not in self._fields:
            grouped: dict[Any, list[dict[str, Any]]] = {}
            for point in self:
                value = point["payload"].get(first.key)
                if isinstance(value, (str, int, float, bool, type(None))):
                    grouped.setdefault(value, []).append(point)
            self._fields[first.key] = grouped
        return [
            point for point in self._fields[first.key].get(first.match.value, [])
            if all(point["payload"].get(condition.key) == condition.match.value for condition in conditions)
        ]


def _offline_scroll(points: list[dict[str, Any]], **options: Any) -> tuple[list[Any], Any]:
    conditions = options["scroll_filter"].must
    selected = points.select(conditions) if isinstance(points, _IndexedPoints) else [
        point for point in points if all(
            point["payload"].get(condition.key) == condition.match.value for condition in conditions
        )
    ]
    offset = int(options.get("offset") or 0)
    limit = options["limit"]
    page = selected[offset:offset + limit]
    following = offset + limit if offset + limit < len(selected) else None
    return [SimpleNamespace(id=point["id"], payload=deepcopy(point["payload"])) for point in page], following


def audit_query_wiring(
    query: str, hits: list[dict[str, Any]], points: list[dict[str, Any]], base_config: Any, arm: str,
) -> dict[str, Any]:
    """完整执行真实query内部逻辑；召回、过滤模型、精排与生成均为明确标记的离线替身。"""
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = product_arm_config(base_config, arm)
    pipeline.use_langchain_chain = False
    pipeline.use_langchain_retriever = False
    pipeline.use_hybrid_retriever = True
    pipeline._stock_vocabulary = {
        str(point["payload"].get("stock_name") or point["payload"].get("stockName"))
        for point in points if point["payload"].get("stock_name") or point["payload"].get("stockName")
    }
    pipeline._table_agg_lock = Lock()
    pipeline._table_agg_cache = {}
    pipeline._img_title_lock = Lock()
    pipeline._img_title_cache = {}
    pipeline.citation_validator = CitationValidator(corpus_root=pipeline.config.CITATION_CORPUS_ROOT)
    scroll_calls: list[dict[str, Any]] = []

    def scroll(**options: Any) -> tuple[list[Any], Any]:
        page, following = _offline_scroll(points, **options)
        scroll_calls.append({"returned": len(page), "has_next_page": following is not None})
        return page, following

    pipeline.qdrant_client = SimpleNamespace(models=models, client=SimpleNamespace(scroll=scroll))
    stages: list[str] = []
    rerank_documents: list[str] = []
    supplied: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    generated: list[list[str]] = []
    image_title_calls: list[str] = []

    def retrieve(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        stages.append("retriever.retrieve")
        return deepcopy(hits)

    def rerank(query: str, documents: list[str], top_n: int) -> list[dict[str, Any]]:
        stages.append("reranker.rerank")
        rerank_documents.extend(documents)
        supplied.extend([
            {"index": position, "relevance_score": 1 - position / 1000}
            for position in range(min(len(documents), top_n))
        ])
        return deepcopy(supplied)

    def generate(**kwargs: Any) -> str:
        stages.append("generator.generate")
        generated.append(list(kwargs["contexts"]))
        return "离线接线替身，不是模型回答或质量成绩。"

    def image_title(**kwargs: Any) -> Any:
        image_title_calls.append(str(kwargs["model"]))
        return SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content="离线图片标题替身")),
        ])

    retriever = SimpleNamespace(retrieve=retrieve)
    pipeline._get_retriever = lambda: retriever
    pipeline.reranker = SimpleNamespace(rerank=rerank)
    pipeline.generator = SimpleNamespace(generate=generate)
    pipeline.llm_generator = SimpleNamespace(client=SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=image_title)),
    ))
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))])
    trace = RequestTrace("offline-product-wiring-" + arm, mode="rag")
    token = set_trace(trace)
    original = deepcopy(hits)
    result: dict[str, Any] = {}
    error = None

    def observe(method: Any, name: str) -> Any:
        def observed(*args: Any, **kwargs: Any) -> Any:
            stages.append(name)
            output = method(*args, **kwargs)
            if name == "_select_evidence":
                selected.extend(deepcopy(output))
            return output
        return observed

    try:
        with ExitStack() as stack:
            filter_mock = stack.enter_context(patch(
                "pipelines.rag_pipeline._chat_create_with_retry", return_value=response,
            ))
            for name in (
                "_gate_query_entities", "_restore_revenue_growth_rows", "_restore_weekly_table_rows",
                "_restore_candidate_table_evidence", "_aggregate_parent_table",
                "_build_candidate_contexts", "_select_evidence", "_project_selected_table_rows",
                "_filter_citations",
            ):
                stack.enter_context(patch.object(pipeline, name, observe(getattr(pipeline, name), name)))
            try:
                result = pipeline.query(query, verbose=False)
            except Exception as exc:
                error = {"type": type(exc).__name__, "reason": str(exc)}
    finally:
        reset_trace(token)
    if hits != original:
        raise ValueError("preflight_mutated_original_candidates")
    if not {item["index"] for item in selected} <= {item["index"] for item in supplied}:
        raise ValueError("selection_resurrected_unranked_candidate")
    contexts = generated[0] if generated else None
    ids = [reference["evidence_id"] for reference in result.get("references", [])]
    if contexts is not None and (
        len(contexts) != len(ids) or any(not context.startswith(f"[{identifier}]\n")
                                      for identifier, context in zip(ids, contexts))
    ):
        raise ValueError("generation_reference_identity_mismatch")
    return sanitize_request({
        "arm": arm, "status": "blocked" if error else "completed", "error": error,
        "external_components_mocked": ["retriever", "filter_model_empty_json", "reranker_input_order",
                                       "generator", "image_title_model", "qdrant_scroll_local_snapshot"],
        "input_fragments": len(hits), "input_unchanged": hits == original,
        "stage_order": stages,
        "parent_aggregation_executed": "_aggregate_parent_table" in stages, "scroll_calls": scroll_calls,
        "rerank_documents": rerank_documents, "supplied_indices": [item["index"] for item in supplied],
        "selected_indices": [item["index"] for item in selected],
        "generator_called": bool(generated), "actual_generator_contexts": contexts,
        "mock_filter_model_calls": filter_mock.call_count,
        "mock_image_title_model_calls": len(image_title_calls),
        "reference_count": len(ids), "reference_statuses": dict(Counter(
            (reference.get("citation") or {}).get("status", "disabled")
            for reference in result.get("references", [])
        )),
        "deterministic_answer_path": not generated and bool(result.get("calculation_contract")),
        "trace_extra": trace.extra, "answer_accuracy": None, "product_hit10": None,
        "independent_live_p95_ms": None, "exact_search_exercised": False,
    })


def prepare_product_preflight(search: Path, public_tasks: Path, output: Path, config: Any) -> dict[str, Any]:
    """校验冻结公开片段和整库快照，运行80次离线完整query，不读开发或留出金标。"""
    if output.exists() or not output.resolve().is_relative_to(ROOT):
        raise ValueError("new_workspace_product_preflight_output_required")
    with deny_network() as network:
        run = search / "approved_search"
        run_manifest = _read(run / "manifest.json")
        verify_files(run, run_manifest)
        if file_sha256(search / "binding.json") != run_manifest["binding_sha256"]:
            raise ValueError("preflight_search_binding_changed")
        binding = _read(search / "binding.json")
        sidecar = Path(binding["sidecar"])
        side_manifest = _read(sidecar / "manifest.json")
        verify_files(sidecar, side_manifest)
        cache = Path(side_manifest["cache_path"])
        if file_sha256(cache) != side_manifest["cache_sha256"]:
            raise ValueError("preflight_cache_changed")
        for source in side_manifest["sources"]:
            if file_sha256(Path(source["path"])) != source["sha256"]:
                raise ValueError("preflight_original_source_changed")
        with cache.open("rb") as stream:
            index = pickle.load(stream)
        points = {str(point["id"]): point for point in index.docs}
        tasks = _read(public_tasks)["items"]
        protocol = comparison_protocol(tasks)
        records = {item["task_id"]: item for item in _read(run / "records.json")["items"]}
        output.mkdir(parents=True)
        dump_json(output / "protocol_draft.json", protocol)
        cases = []
        for task in tasks:
            record = records[task["task_id"]]
            frozen = _read(run / record["trace_id"] / "result.json")
            if task["query"] != frozen["query"]:
                raise ValueError("preflight_public_query_changed")
            identifiers = frozen["arms"]["exact"]["fused_point_ids"][:config.RETRIEVAL_K]
            hits = [
                {**deepcopy(points[identifier]), "score": 0.99 - position / 1000}
                for position, identifier in enumerate(identifiers)
            ]
            for arm in ARMS:
                case = {
                    "task_id": task["task_id"], "query": task["query"],
                    "fixture": "batch44_exact_fused_fragments_synthetic_monotonic_scores_not_live_product",
                    **audit_query_wiring(task["query"], hits, list(points.values()), config, arm),
                }
                cases.append(case)
                with (output / "progress.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({
                        "task_id": task["task_id"], "arm": arm, "status": case["status"],
                        "error": case["error"],
                    }, ensure_ascii=False) + "\n")
            print(json.dumps({
                "preflight_completed_tasks": len(cases) // len(ARMS),
                "latest_task_id": task["task_id"],
            }, ensure_ascii=False), flush=True)
        summary = {
            "status": "offline_preflight_blocked" if any(case["error"] for case in cases)
            else "offline_full_query_wiring_ready",
            "tasks": len(tasks), "arms": list(ARMS), "offline_queries": len(cases),
            "completed_by_arm": {arm: sum(
                case["arm"] == arm and case["status"] == "completed" for case in cases
            ) for arm in ARMS},
            "blocked_reasons": dict(Counter(
                case["error"]["reason"] for case in cases if case["error"]
            )),
            "aggregation_executed_cases": sum(case["parent_aggregation_executed"] for case in cases),
            "generator_mock_called_cases": sum(case["generator_called"] for case in cases),
            "deterministic_answer_cases": sum(case["deterministic_answer_path"] for case in cases),
            "mock_filter_model_calls": sum(case["mock_filter_model_calls"] for case in cases),
            "mock_image_title_model_calls": sum(case["mock_image_title_model_calls"] for case in cases),
            "citation_rejections_or_empty_cases": [
                {"task_id": case["task_id"], "arm": case["arm"]}
                for case in cases if not case["reference_count"] and not case["error"]
            ],
            "provider_calls": 0, "network_attempts": len(network), "gold_read": False,
            "live_executor_ready": False, "budget_approved": False,
            "product_hit10": None, "answer_accuracy": None, "agent_completion": None,
            "comparable_p95_ms": None, "holdout_executed": False, "defaults_changed": False,
        }
        dump_json(output / "per_case.json", {"items": cases})
        dump_json(output / "summary.json", summary)
        dump_json(output / "binding.json", {
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "configuration": public_config(config), "implementation_sha256": implementation_hashes(),
            "inputs_sha256": {
                str(path.resolve()): file_sha256(path) for path in (
                    search / "binding.json", run / "manifest.json", sidecar / "manifest.json", cache, public_tasks,
                )
            },
            "preflight_only_not_live_execution_binding": True,
        })
        dump_json(output / "manifest.json", {
            "files_sha256": {path.name: file_sha256(path) for path in output.iterdir() if path.is_file()},
        })
    return summary


def cmd_retrieval_product_preflight(args: argparse.Namespace) -> int:
    """统一评测入口，仅允许本地离线预检；不接收批准参数或连接供应商。"""
    result = prepare_product_preflight(
        Path(args.search_dir), Path(args.public_tasks), Path(args.out_dir), RAGConfig(),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "offline_full_query_wiring_ready" else 1
