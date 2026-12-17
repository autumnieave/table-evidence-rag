"""原有链路评测适配：默认只预览，推理不读取金标事实。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence
from zoneinfo import ZoneInfo

from core.retrievers import HybridRetriever


ROOT = Path(__file__).resolve().parents[2]
ARMS = ("current", "R0", "R1", "R2", "A0", "A1", "A2", "B0")
HTTP_ARMS = {"current", "B0", "B2pilot"}
RAG_CATEGORIES = {"single_table", "cross_period_or_table"}
PUBLIC_FIELDS = ("task_id", "split", "category", "turns", "endpoint", "mode")
CONFIG_FIELDS = (
    "LLM_MODEL", "EMBEDDING_MODEL", "RERANK_MODEL", "TEMPERATURE", "MAX_TOKENS",
    "MAX_RETRIES", "REQUEST_TIMEOUT", "LLM_TIMEOUT", "QDRANT_COLLECTION_NAME",
    "HYBRID_ENABLED", "HYBRID_TOPK_VECTOR", "HYBRID_TOPK_BM25", "HYBRID_RRF_K",
    "HYBRID_VECTOR_FLOOR_RATIO", "RETRIEVAL_K", "RERANK_TOP_N", "RERANK_OVERSAMPLE",
    "RERANK_MAX_PER_FILE", "GENERATOR_CONTEXT_TOP_N", "TABLE_AGG_TOPK",
    "ENTITY_GATE_ENABLED", "ROW_GATE_ENABLED", "BOILERPLATE_STRIP_ENABLED",
    "ENTITY_GATE_KEEP_UNKNOWN", "ENTITY_GATE_MIN_KEEP", "ENTITY_GATE_VOCAB_ENABLED",
    "QUERY_CACHE_ENABLED", "SEMANTIC_CACHE_ENABLED",
    "FINANCIAL_SOURCE_MANIFEST_PATH", "FINANCIAL_SOURCE_MANIFEST_SHA256",
)


class PreflightError(ValueError):
    """运行条件不满足，不降级成另一个实验组。"""


def read_json(path: Path) -> Any:
    """读取本地JSON；不调用模型或服务。"""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: Any) -> None:
    """写入UTF-8证据文件；拒绝覆盖已有运行。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def public_tasks(dataset: dict[str, Any], only: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """剥离事实、来源范围、GT表ID与预期工具，仅保留公开输入。"""
    items = dataset["items"]
    identifiers = [item["task_id"] for item in items]
    if len(identifiers) != len(set(identifiers)):
        raise PreflightError("duplicate_task_id")
    if only and set(only) - set(identifiers):
        raise PreflightError("unknown_task_id")
    selected = [
        {key: item[key] for key in PUBLIC_FIELDS}
        for item in items if not only or item["task_id"] in only
    ]
    for item in selected:
        if item["endpoint"] != "/chat" or item["mode"] not in {"rag", "agent"}:
            raise PreflightError("unsupported_endpoint_or_mode")
        if not item["turns"] or not all(isinstance(turn, str) and turn.strip() for turn in item["turns"]):
            raise PreflightError("invalid_turns")
        if item["split"] not in {"development", "holdout"}:
            raise PreflightError("invalid_split")
    if not selected:
        raise PreflightError("empty_task_selection")
    return selected


@dataclass(frozen=True)
class FilterPlan:
    """只由问题与公开历史解析出的共享条件；空维度不约束。"""

    entities: tuple[str, ...] = ()
    periods: tuple[str, ...] = ()
    period_types: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()


def entity_values(payload: dict[str, Any]) -> set[str]:
    """归一化索引已有实体，不用答案或任意正文猜测实体。"""
    if "benchmark_metadata" in payload:
        return set(payload["benchmark_metadata"].get("entities") or [])
    names = {
        str(payload[key]).strip()
        for key in ("stockName", "stock_name", "entity") if payload.get(key)
    }
    for key in ("stockCode", "stock_code"):
        if payload.get(key) is not None:
            value = str(payload[key]).split(".")[0]
            if value.isdigit():
                names.add(value.zfill(6))
    return names


def build_filter_plan(query: str, vocabulary: Sequence[str]) -> FilterPlan:
    """解析显式公司、年份及季度；不把报告标题年份当财务期间。"""
    entities = {name for name in vocabulary if name and name in query}
    entities.update(re.findall(r"(?<!\d)\d{6}(?!\d)", query))
    text = re.sub(r"《[^》]*》", "", query)
    periods: set[str] = set()
    for match in re.finditer(r"(?<!\d)(20\d{2})(?:年)?\s*(?:Q([1-4])|第?([一二三四1234])季度)?", text, re.I):
        year, latin_quarter, chinese_quarter = match.groups()
        quarter = latin_quarter or (str("一二三四".index(chinese_quarter) + 1) if chinese_quarter in tuple("一二三四") else chinese_quarter)
        periods.add(year + (f"Q{quarter}" if quarter else ""))
    types = set()
    if re.search(r"预测|预计|(?<![A-Za-z])20\d{2}E\b", text, re.I):
        types.add("forecast")
    if re.search(r"实际|(?<![A-Za-z])20\d{2}A\b", text, re.I):
        types.add("actual")
    if "单季" in text or re.search(r"第[一二三四1234]季度", text):
        types.add("single_quarter")
    unresolved = []
    if not entities:
        unresolved.append("entity_not_identified")
    if not periods:
        unresolved.append("financial_period_not_identified")
    if re.search(r"近[两三四五\d]+年|20\d{2}年?\s*[至到~—-]\s*20\d{2}|上半年|下半年|H[12]|前三季度", text, re.I):
        periods.clear()
        unresolved.append("unsupported_period_expression")
    return FilterPlan(tuple(sorted(entities)), tuple(sorted(periods)), tuple(sorted(types)), tuple(unresolved))


def fiscal_values(payload: dict[str, Any]) -> set[str]:
    """仅接受显式财务期间元数据；绝不读取publishDate/publish_year。"""
    if "benchmark_metadata" in payload:
        payload = payload["benchmark_metadata"]
    raw = payload.get("fiscal_periods", payload.get("report_period", payload.get("period")))
    values = raw if isinstance(raw, list) else [raw]
    result = set()
    for value in values:
        if value is None:
            continue
        normalized = str(value).upper().replace("年", "").replace(" ", "")
        normalized = re.sub(r"[AE]$", "", normalized)
        if re.fullmatch(r"20\d{2}(?:Q[1-4]|H[12])?", normalized):
            result.add(normalized)
    return result


def eligible_indices(docs: Sequence[dict[str, Any]], plan: FilterPlan) -> list[int]:
    """在打分前选双路共享候选；缺必要字段报错，空池不放宽。"""
    if "unsupported_period_expression" in plan.unresolved:
        raise PreflightError("unsupported_period_expression")
    if {"actual", "forecast"}.issubset(plan.period_types):
        raise PreflightError("mixed_actual_forecast_period_mapping_unresolved")
    eligible = []
    for index, item in enumerate(docs):
        payload = item["payload"]
        metadata = payload.get("benchmark_metadata", payload)
        entities = entity_values(payload)
        periods = fiscal_values(payload)
        if plan.entities and not entities:
            raise PreflightError("entity_payload_missing")
        if plan.periods and not periods:
            raise PreflightError("financial_period_payload_missing")
        status_types = set(plan.period_types) & {"actual", "forecast"}
        records = metadata.get("period_records") or []
        if status_types and not records and metadata.get("period_type") not in {"actual", "forecast"}:
            raise PreflightError("actual_forecast_payload_missing")
        if status_types and records and any(record["period_type"] not in {"actual", "forecast"} for record in records):
            raise PreflightError("actual_forecast_payload_missing")
        if "single_quarter" in plan.period_types and metadata.get("period_basis") not in {"single_quarter", "cumulative"}:
            raise PreflightError("quarter_basis_payload_missing")
        if plan.entities and not set(plan.entities).intersection(entities):
            continue
        if plan.periods and not any(
            actual == wanted or (len(wanted) == 4 and actual.startswith(wanted))
            for wanted in plan.periods for actual in periods
        ):
            continue
        if status_types:
            if records:
                if not any(
                    record["period_type"] in status_types and (
                        not plan.periods or any(
                            record["period"] == wanted
                            or (len(wanted) == 4 and record["period"].startswith(wanted))
                            for wanted in plan.periods
                        )
                    ) for record in records
                ):
                    continue
            elif metadata["period_type"] not in status_types:
                continue
        if "single_quarter" in plan.period_types and metadata["period_basis"] != "single_quarter":
            continue
        eligible.append(index)
    return eligible


class RestrictedBM25:
    """给现有BM25注入候选下标，保留全库词频统计。"""

    def __init__(self, backend: Any, indices: list[int]) -> None:
        self.backend = backend
        self.indices = indices

    def retrieve(self, query: str, query_filter: Any = None, top_k: int | None = None) -> list[dict[str, Any]]:
        """调用原有子集打分，不先全库Top-K再过滤。"""
        return self.backend.retrieve(query, top_k=top_k, candidate_indices=self.indices)


class BenchmarkRetriever:
    """复用既有RRF，在R1/R2向两路传入完全相同的候选集合。"""

    def __init__(self, vector: Any, bm25: Any, plan: FilterPlan, filtered: bool, config: Any) -> None:
        self.vector = vector
        self.bm25 = bm25
        self.plan = plan
        self.filtered = filtered
        self.config = config
        self.last_results: list[dict[str, Any]] = []

    def retrieve(self, query: str, query_filter: Any = None, top_k: int | None = None) -> list[dict[str, Any]]:
        """执行实际双路召回；拒绝外部额外过滤以免组间条件不一致。"""
        if query_filter is not None:
            raise PreflightError("unexpected_external_filter")
        selected = eligible_indices(self.bm25.docs, self.plan) if self.filtered else None
        if selected == []:
            self.last_results = []
            return []
        vector_filter = None
        bm25 = self.bm25
        if selected is not None:
            from qdrant_client.models import Filter, HasIdCondition

            ids = [self.bm25.docs[index].get("id") for index in selected]
            if any(identifier is None for identifier in ids):
                raise PreflightError("missing_point_id")
            vector_filter = Filter(must=[HasIdCondition(has_id=ids)])
            bm25 = RestrictedBM25(self.bm25, selected)
        hybrid = HybridRetriever(
            self.vector, bm25, top_k=self.config.RETRIEVAL_K,
            rrf_k=self.config.HYBRID_RRF_K,
            topk_vector=self.config.HYBRID_TOPK_VECTOR,
            topk_bm25=self.config.HYBRID_TOPK_BM25,
            vector_floor_ratio=self.config.HYBRID_VECTOR_FLOOR_RATIO,
        )
        self.last_results = hybrid.retrieve(query, query_filter=vector_filter, top_k=top_k)
        return self.last_results


class CapturingReranker:
    """R0/R1保持候选顺序，R2才委托现有精排；记录父表回拉后的输入。"""

    def __init__(self, backend: Any = None) -> None:
        self.backend = backend
        self.inputs: list[str] = []
        self.outputs: list[dict[str, Any]] = []

    def rerank(self, query: str, documents: list[str], top_n: int | None = None) -> list[dict[str, Any]]:
        """返回与主链路相同结构，禁用时不调用模型。"""
        self.inputs = list(documents)
        if self.backend is None:
            self.outputs = [
                {"index": index, "relevance_score": 1.0, "document": document}
                for index, document in enumerate(documents[:top_n])
            ]
        else:
            self.outputs = self.backend.rerank(query=query, documents=documents, top_n=top_n)
        return self.outputs


class CapturingGenerator:
    """保存真实送生成的上下文，R1到此即停止，不调用生成器。"""

    def __init__(self, backend: Any, generate: bool) -> None:
        self.backend = backend
        self.enabled = generate
        self.contexts: list[str] = []

    def generate(self, query: str, contexts: list[str], **kwargs: Any) -> str:
        """委托原有生成器，或终止只检索组。"""
        self.contexts = list(contexts)
        if not self.enabled:
            raise RetrievalComplete()
        return self.backend.generate(query=query, contexts=contexts, **kwargs)


class RetrievalComplete(Exception):
    """只检索实验已取得上下文，停止后续生成。"""


def run_current(
    task: dict[str, Any], client: Any, run_id: str, runtime_id: str | None = None,
    arm: str = "current",
) -> dict[str, Any]:
    """逐轮真实HTTP调用；一次主尝试，HTTP200不自动判业务成功。"""
    if arm not in HTTP_ARMS or (arm in {"B0", "B2pilot"} and task["mode"] != "agent"):
        raise PreflightError("invalid_http_arm_or_agent_mode")
    user_id = f"bench-{run_id}-{arm}-{task['task_id']}"
    turns = []
    for number, question in enumerate(task["turns"], 1):
        request = {"question": question, "mode": task["mode"], "user_id": user_id}
        started = time.perf_counter()
        item: dict[str, Any] = {
            "turn": number, "request": request, "response": None,
            "http_status": None, "error_type": None, "timeout_censored": False,
            "business_success": None, "human_label": None,
        }
        try:
            response = client.post("/chat", json=request)
            item.update({
                "http_status": response.status_code,
                "trace_id": response.headers.get("X-Trace-Id"),
                "cache_status": response.headers.get("X-Cache-Status"),
                "benchmark_runtime": response.headers.get("X-Benchmark-Runtime"),
            })
            try:
                item["response"] = response.json()
            except ValueError:
                item["response"] = {"unparsed_body": response.text}
                item["error_type"] = "InvalidJSON"
            if response.status_code != 200:
                item["error_type"] = f"HTTP{response.status_code}"
            if item["cache_status"] in {"exact_hit", "semantic_hit"}:
                item["error_type"] = "UnexpectedCacheHit"
            if runtime_id and item["benchmark_runtime"] != runtime_id:
                item["error_type"] = "UnexpectedRuntime"
        except Exception as exc:
            import httpx

            item["error_type"] = type(exc).__name__
            item["timeout_censored"] = isinstance(exc, httpx.TimeoutException)
        item["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
        item["slow_over_40s"] = item["elapsed_ms"] > 40000
        turns.append(item)
        if item["error_type"]:
            break
    return {
        "task_id": task["task_id"], "arm": arm, "category": task["category"],
        "user_id": user_id, "turns": turns, "business_success": None,
        "remaining_turns_not_attempted": len(task["turns"]) - len(turns),
        "elapsed_ms": sum(turn["elapsed_ms"] for turn in turns),
        "retrieval_candidates": None, "total_model_tokens": None,
        "human_review_required": True,
    }


def run_ablation(pipeline: Any, task: dict[str, Any], arm: str, plan: FilterPlan) -> dict[str, Any]:
    """在独立评测实例上接入三协议适配；完整复用原query编排。"""
    if (
        arm not in {"R0", "R1", "R2"} or task["category"] not in RAG_CATEGORIES
        or task["mode"] != "rag" or len(task["turns"]) != 1
    ):
        raise PreflightError("ablation_requires_single_turn_rag_task")
    from core.retrievers import HandwrittenRetriever
    from filters.query_filters import QueryFilters
    from utils.observability import RequestTrace, reset_trace, set_trace

    bm25 = pipeline.build_bm25_index()
    if arm in {"R1", "R2"}:
        eligible_indices(bm25.docs, plan)

    class SharedFilters(QueryFilters):
        """三组共享实体软排序，不从GT补过滤。"""

        def compute_match_score(self, payload: dict[str, Any]) -> float:
            """对多实体取并集；没有识别实体时不施加约束。"""
            return float(not plan.entities or bool(set(plan.entities) & entity_values(payload)))

    retriever = BenchmarkRetriever(
        HandwrittenRetriever(pipeline.embedding_client, pipeline.qdrant_client, pipeline.config.RETRIEVAL_K),
        bm25, plan, arm in {"R1", "R2"}, pipeline.config,
    )
    reranker = CapturingReranker(pipeline.reranker if arm == "R2" else None)
    generator = CapturingGenerator(pipeline.generator, generate=arm != "R1")
    original_reranker, original_generator = pipeline.reranker, pipeline.generator
    had_retriever = "_get_retriever" in pipeline.__dict__
    had_parser = "_parse_filters_with_llm" in pipeline.__dict__
    original_retriever = pipeline.__dict__.get("_get_retriever")
    original_parser = pipeline.__dict__.get("_parse_filters_with_llm")
    had_reference_builder = "_build_reference_for_doc" in pipeline.__dict__
    original_reference_builder = pipeline.__dict__.get("_build_reference_for_doc")
    started = time.perf_counter()
    trace = RequestTrace(trace_id=uuid.uuid4().hex, path="eval/pipeline-benchmark", mode="rag")
    trace_token = set_trace(trace)
    try:
        pipeline._get_retriever = lambda: retriever
        pipeline._parse_filters_with_llm = lambda question: SharedFilters()
        pipeline.reranker = reranker
        pipeline.generator = generator
        if arm == "R1":
            pipeline._build_reference_for_doc = lambda *args: {}
        try:
            response = pipeline.query(task["turns"][0], verbose=False)
        except RetrievalComplete:
            response = None
        return {
            "task_id": task["task_id"], "arm": arm, "filter_plan": asdict(plan),
            "response": response, "retrieval_candidates_before_parent": retriever.last_results,
            "parent_expanded_rerank_inputs": reranker.inputs, "rerank_outputs": reranker.outputs,
            "generation_contexts": generator.contexts if arm != "R1" else [],
            "retrieval_only_contexts": generator.contexts if arm == "R1" else [],
            "generation_called": generator.enabled and bool(generator.contexts),
            "business_success": None, "human_review_required": True,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 3),
            "slow_over_40s": time.perf_counter() - started > 40,
            "trace": trace.finalize(status="retrieval_only" if arm == "R1" else "ok").as_dict(),
            "trace_usage_scope": "existing_single_record_not_total_model_usage",
        }
    finally:
        reset_trace(trace_token)
        pipeline.reranker, pipeline.generator = original_reranker, original_generator
        for name, existed, previous in (
            ("_get_retriever", had_retriever, original_retriever),
            ("_parse_filters_with_llm", had_parser, original_parser),
        ):
            if existed:
                setattr(pipeline, name, previous)
            else:
                delattr(pipeline, name)
        if arm == "R1":
            if had_reference_builder:
                pipeline._build_reference_for_doc = original_reference_builder
            else:
                delattr(pipeline, "_build_reference_for_doc")


def preflight(
    client: Any, audit: dict[str, Any], arm: str, runtime: dict[str, Any] | None,
    corpus_manifest: dict[str, Any] | None = None,
    tasks: Sequence[dict[str, Any]] | None = None,
    sql_qualification: dict[str, Any] | None = None,
    holdout_qualification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """读取健康及缓存状态；索引缺财政期时拒绝R1/R2，不自动换集合。"""
    blockers = []
    if tasks and any(task["mode"] == "agent" for task in tasks) and (
        not sql_qualification or sql_qualification.get("verified") is not True
    ):
        blockers.append("sql_readonly_account_and_snapshot_not_verified")
    if tasks and any(task["split"] != "development" for task in tasks) and (
        not holdout_qualification or holdout_qualification.get("verified") is not True
    ):
        blockers.append("holdout_execution_not_enabled_in_development_adapter")
    if arm == "B0" and (
        not holdout_qualification or holdout_qualification.get("execution_gate")
    ):
        blockers.append("P0_preparation_only_P1_budget_and_runtime_freeze_pending")
    if holdout_qualification and arm in HTTP_ARMS:
        shared = holdout_qualification["selected_config"]
        if not runtime or any(
            runtime.get("selected_config", {}).get(key) != value for key, value in shared.items()
        ):
            blockers.append("holdout_api_shared_config_mismatch")
        startup_files = {
            **(runtime or {}).get("business_source_sha256", {}),
            **(runtime or {}).get("prompt_sha256", {}),
        }
        if any(
            startup_files.get(name) != digest
            for name, digest in holdout_qualification.get("business_and_prompt_sha256", {}).items()
        ):
            blockers.append("holdout_api_business_or_prompt_mismatch")
        if arm == "B0" and any(
            (runtime or {}).get("agent_config", {}).get(key) != value
            for key, value in holdout_qualification.get("agent_config", {}).items()
        ):
            blockers.append("agent_runtime_config_mismatch")
        if arm == "B0" and holdout_qualification.get("budget", {}).get("authorization") == "P1_B0_only":
            if (runtime or {}).get("budget") != holdout_qualification["budget"]:
                blockers.append("agent_runtime_budget_mismatch")
    collection = audit.get("collection")
    if collection != "research_reports_v3_full" or audit.get("reported_points") != 57178:
        blockers.append("index_snapshot_mismatch")
    fields = audit.get("nonempty_payload_field_counts", {})
    if corpus_manifest is not None and (
        corpus_manifest.get("collection") != collection
        or corpus_manifest.get("reported_points_after") != audit.get("reported_points")
    ):
        blockers.append("corpus_sidecar_snapshot_mismatch")
    if arm in {"R1", "R2"}:
        if corpus_manifest is not None:
            if corpus_manifest.get("strict_filter_ready") is not True:
                blockers.append("corpus_metadata_incomplete")
        elif not any(fields.get(key) for key in ("fiscal_periods", "report_period", "period")):
            blockers.append("financial_period_payload_missing")
    if arm in HTTP_ARMS:
        if not runtime or runtime.get("process_overrides", {}).get("QUERY_CACHE_ENABLED") != "false" or runtime.get("process_overrides", {}).get("SEMANTIC_CACHE_ENABLED") != "false":
            blockers.append("process_cache_off_provenance_missing")
        try:
            health_response = client.get("/health").raise_for_status()
            health = health_response.json()
            cache = client.get("/cache/stats").raise_for_status().json()
            if health.get("status") != "ok" or health.get("collection") != collection:
                blockers.append("api_health_mismatch")
            if cache != {"exact": None, "semantic": None}:
                blockers.append("cache_not_disabled")
            if runtime and runtime.get("runtime_id") and (
                health_response.headers.get("X-Benchmark-Runtime") != runtime["runtime_id"]
            ):
                blockers.append("api_runtime_identity_mismatch")
            if (
                tasks and any(task["mode"] == "agent" for task in tasks)
                and (not runtime or not runtime.get("runtime_id"))
            ):
                blockers.append("api_runtime_identity_missing")
        except Exception as exc:
            blockers.append(f"api_probe_{type(exc).__name__}")
    return {
        "arm": arm, "blockers": blockers, "runtime_ready": not blockers,
        "table_level_metrics_ready": False,
        "table_mapping_note": "parent_id可作运行候选定位，但尚未核实PDF金标与在线表ID的一一映射，不产出Hit/MRR。",
        "corpus_metadata_counts": corpus_manifest.get("counts") if corpus_manifest else None,
        "sql_qualification": sql_qualification,
    }


def cmd_pipeline_benchmark(args: argparse.Namespace) -> int:
    """统一CLI入口，默认预览；留出必须具备显式资格和实时预检。"""
    tasks = public_tasks(read_json(Path(args.dataset)), args.only)
    if args.arm == "B0":
        from eval.agent.agent_protocol import agent_public_tasks

        tasks = agent_public_tasks(read_json(Path(args.dataset)), args.only)
    if args.arm not in HTTP_ARMS:
        tasks = [
            task for task in tasks
            if task["category"] in RAG_CATEGORIES and task["mode"] == "rag"
        ]
    if not tasks:
        raise PreflightError("no_applicable_tasks")
    if not args.run and not args.preflight:
        print(json.dumps({"arm": args.arm, "tasks": tasks, "model_calls": 0}, ensure_ascii=False, indent=2))
        return 0
    import httpx
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    headers = {}
    if os.getenv("BENCHMARK_API_KEY"):
        headers["X-API-Key"] = os.environ["BENCHMARK_API_KEY"]
    audit = read_json(Path(args.index_audit))
    runtime = read_json(Path(args.runtime_record)) if args.runtime_record else None
    from eval.benchmark_runtime import qualify_sql_runtime, verify_scoring_binding
    from config.rag_config import RAGConfig

    sql_snapshot = Path(args.sql_snapshot) if args.sql_snapshot else None
    holdout = None
    qualification_path = getattr(args, "holdout_qualification", "")
    if qualification_path:
        from eval.pipeline.pipeline_holdout import verify_qualification

        holdout = verify_qualification(
            Path(qualification_path), ROOT, Path(args.dataset), sql_snapshot, args.arm, tasks,
        )
        if args.scoring_binding or args.corpus_sidecar:
            raise PreflightError("holdout_qualification_must_not_mix_development_scoring_or_overlay")
    scoring = holdout or (
        verify_scoring_binding(Path(args.scoring_binding), Path(args.dataset), sql_snapshot)
        if args.scoring_binding else None
    )
    if holdout:
        actual_config = RAGConfig()
        mismatches = [
            key for key, value in holdout["selected_config"].items()
            if getattr(actual_config, key, None) != value
        ]
        if mismatches:
            raise PreflightError("holdout_shared_config_changed:" + ",".join(mismatches))
    sql_qualification = None
    if any(task["mode"] == "agent" for task in tasks):
        sql_qualification = qualify_sql_runtime(
            RAGConfig(), sql_snapshot, runtime, args.host, scoring,
        )
    corpus_manifest = None
    if args.corpus_sidecar:
        from eval.benchmark_assets import verify_corpus_sidecar

        corpus_manifest = verify_corpus_sidecar(Path(args.corpus_sidecar))
    with httpx.Client(base_url=args.host, timeout=900, trust_env=False, headers=headers) as client:
        readiness = preflight(
            client, audit, args.arm, runtime, corpus_manifest, tasks, sql_qualification, holdout,
        )
        readiness["scoring_binding"] = scoring
        if holdout:
            try:
                live = httpx.get(
                    "http://127.0.0.1:6333/collections/research_reports_v3_full",
                    timeout=30, trust_env=False,
                ).raise_for_status().json()["result"]
                readiness["live_index_points"] = live["points_count"]
                if live["points_count"] != audit["reported_points"]:
                    readiness["blockers"].append("live_index_count_changed")
            except Exception as exc:
                readiness["blockers"].append(f"live_index_probe_{type(exc).__name__}")
            readiness["runtime_ready"] = not readiness["blockers"]
        if not args.run:
            print(json.dumps(readiness, ensure_ascii=False, indent=2))
            return 0 if readiness["runtime_ready"] else 2
        if any(task["split"] != "development" for task in tasks) and not holdout:
            raise PreflightError("holdout_execution_not_enabled_in_development_adapter")
        if not readiness["runtime_ready"]:
            raise PreflightError(",".join(readiness["blockers"]))
        if args.arm in HTTP_ARMS and runtime.get("url", "").rstrip("/") != args.host.rstrip("/"):
            raise PreflightError("runtime_record_host_mismatch")
        online = httpx.get(
            "http://127.0.0.1:6333/collections/research_reports_v3_full",
            timeout=30, trust_env=False,
        ).raise_for_status().json()["result"]
        if online["points_count"] != audit["reported_points"]:
            raise PreflightError("live_index_count_changed")
        run_id = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
        output = Path(args.out_dir) / run_id
        from config.rag_config import RAGConfig

        config = RAGConfig()
        config.QUERY_CACHE_ENABLED = False
        config.SEMANTIC_CACHE_ENABLED = False
        if args.arm in {"R0", "R1", "R2"}:
            for field, value in {
                "ROW_GATE_ENABLED": False, "ENTITY_GATE_ENABLED": False,
                "BOILERPLATE_STRIP_ENABLED": False, "HYBRID_ENABLED": True,
                "HYBRID_TOPK_VECTOR": 200, "HYBRID_TOPK_BM25": 200,
                "HYBRID_RRF_K": 60, "HYBRID_VECTOR_FLOOR_RATIO": 0.95,
                "RETRIEVAL_K": 50, "RERANK_TOP_N": 10, "RERANK_OVERSAMPLE": 2,
                "RERANK_MAX_PER_FILE": 2, "TABLE_AGG_TOPK": 20,
                "GENERATOR_CONTEXT_TOP_N": 10,
            }.items():
                setattr(config, field, value)
        config_fields = CONFIG_FIELDS
        comparison_path = getattr(args, "comparison_manifest", "")
        comparison = None
        if args.arm in {"A0", "A1", "A2"}:
            from eval.pipeline.pipeline_arms import arm_config, arm_definition

            if args.corpus_sidecar:
                raise PreflightError("development_arms_use_native_product_metadata_without_overlay")
            if comparison_path:
                comparison = read_json(Path(comparison_path))
                mismatches = [
                    field for field, value in comparison["selected_config"].items()
                    if field in config_fields and getattr(config, field, None) != value
                ]
                changed_prompts = [
                    name for name, digest in comparison["prompt_sha256"].items()
                    if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest
                ]
                if mismatches or changed_prompts:
                    raise PreflightError("comparison_config_or_prompt_changed:" + ",".join(mismatches + changed_prompts))
            config = arm_config(config, args.arm)
        if holdout:
            from eval.pipeline.pipeline_holdout import claim_execution

            claim_execution(Path(qualification_path), args.arm, run_id, output)
        write_json(output / "run_manifest.json", {
            "run_id": run_id, "arm": args.arm, "split": tasks[0]["split"],
            "dataset_sha256": hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest(),
            "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "eval_files_sha256": {
                path.relative_to(ROOT / "eval").as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted((ROOT / "eval").rglob("*.py"))
            },
            "index_audit_sha256": hashlib.sha256(Path(args.index_audit).read_bytes()).hexdigest(),
            "corpus_sidecar_manifest_sha256": hashlib.sha256(
                (Path(args.corpus_sidecar) / "manifest.json").read_bytes()
            ).hexdigest() if args.corpus_sidecar else None,
            "source_diff_sha256": hashlib.sha256(subprocess.check_output(
                ["git", "diff", "HEAD", "--", "eval", "src"], cwd=ROOT,
            )).hexdigest(),
            "selected_config": {field: getattr(config, field, None) for field in config_fields},
            "arm_definition": arm_definition(config, args.arm) if args.arm in {"A0", "A1", "A2"} else None,
            "comparison_manifest_sha256": hashlib.sha256(Path(comparison_path).read_bytes()).hexdigest() if comparison_path else None,
            "config_provenance": "local_same_dotenv_plus_recorded_process_overrides_not_remote_introspection",
            "runtime_record_sha256": hashlib.sha256(Path(args.runtime_record).read_bytes()).hexdigest() if args.arm in HTTP_ARMS else None,
            "prompt_sha256": {
                str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted((ROOT / "src" / "prompts").rglob("*"))
                if path.suffix in {".py", ".json", ".jsonl"}
            },
            "readiness": readiness, "tasks": [task["task_id"] for task in tasks],
            "scoring_binding": scoring,
            "holdout_qualification_sha256": holdout["sha256"] if holdout else None,
            "evaluation_scope": holdout.get("evaluation_scope") if holdout else "development",
            "client_retries": 0, "http_timeout_seconds": 900, "max_inflight": 1,
            "slow_requests_excluded": False, "business_scoring": "human_pending",
        })
        pipeline = None
        vocabulary: list[str] = []
        if args.arm not in HTTP_ARMS:
            from pipelines.rag_pipeline import RAGPipeline

            pipeline = RAGPipeline(config)
            if args.corpus_sidecar:
                from eval.benchmark_assets import overlay_corpus_metadata

                overlay_corpus_metadata(pipeline.build_bm25_index().docs, Path(args.corpus_sidecar))
            vocabulary = sorted(set().union(*(entity_values(item["payload"]) for item in pipeline.build_bm25_index().docs)))
        for task in tasks:
            print(f"执行{task['split']}题 {task['task_id']} / {args.arm}", flush=True)
            try:
                if args.arm in HTTP_ARMS:
                    result = run_current(
                        task, client, run_id, runtime.get("runtime_id") if runtime else None, arm=args.arm,
                    )
                elif args.arm in {"A0", "A1", "A2"}:
                    from eval.pipeline.pipeline_arms import run_development_arm

                    result = run_development_arm(pipeline, task, args.arm, qualification=holdout)
                else:
                    result = run_ablation(
                        pipeline, task, args.arm, build_filter_plan(task["turns"][0], vocabulary),
                    )
            except Exception as exc:
                result = {
                    "task_id": task["task_id"], "arm": args.arm,
                    "error_type": type(exc).__name__, "business_success": None,
                }
            write_json(output / f"{task['task_id']}.json", result)
        gold_by_id = {task["task_id"]: task for task in read_json(Path(args.dataset))["items"]}
        write_json(output / "human_review.json", {
            "status": "pending", "not_sent_to_inference": True,
            "scoring_binding": scoring,
            "items": [
                {
                    "task_id": task["task_id"], "arm": args.arm,
                    "result_file": f"{task['task_id']}.json",
                    "gold": gold_by_id[task["task_id"]],
                    "label": None, "evidence_compliant": None,
                    "reviewer": "", "notes": "",
                } for task in tasks
            ],
        })
        print(f"原始记录：{output.resolve()}；业务正确性待独立金标复核")
    return 0
