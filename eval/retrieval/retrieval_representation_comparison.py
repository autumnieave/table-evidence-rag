"""固定精确候选池的三表示执行与离线计分；推理不读取金标。"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Iterator
from unittest.mock import patch
from zoneinfo import ZoneInfo

from eval.benchmark_assets import dump_json, file_sha256
from eval.benchmark_budget import ProviderBudgetExceeded, input_token_upper_estimate
from eval.optimization.optimization_binding import ROOT, dependency_versions, implementation_hashes
from eval.optimization.optimization_budget import BATCH_ID, OptimizationProviderMeter, validate_optimization_budget
from eval.optimization.optimization_prepare import table_ranking_metrics
from eval.optimization.optimization_results import verify_files
from eval.provider_capture import sanitize_request
from eval.retrieval.retrieval_representation_inputs import VIEWS
from utils.observability import RequestTrace, reset_trace, set_trace


SCOPE = "B6_exact_pool_twenty_three_views_20261215"
CONNECTIVITY = {
    "model": "qwen3-rerank", "input": {"query": "连通测试", "documents": ["连通测试", "其他材料"]},
    "parameters": {"top_n": 2, "return_documents": False},
}


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def rerank_payload(case: dict[str, Any], view: str) -> dict[str, Any]:
    """构造与准备阶段相同的完整精排请求，不追加来源、题号或参考答案。"""
    documents = case["views"][view]["documents"]
    return {
        "model": "qwen3-rerank", "input": {"query": case["query"], "documents": documents},
        "parameters": {"top_n": len(documents), "return_documents": False},
    }


def sdk_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """登记现有SDK额外写入请求正文的timeout参数，材料内容和TopN保持不变。"""
    return {**payload, "parameters": {**payload["parameters"], "timeout": 30.0}}


def validate_cases(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """检查固定输入的身份、顺序、内容指纹与限长，生成轮换三组的60项调度。"""
    if len(cases) != 20 or len({case["task_id"] for case in cases}) != 20:
        raise ValueError("twenty_unique_representation_tasks_required")
    schedule = []
    for position, case in enumerate(cases):
        views = case["views"]
        identifiers = views["representative"]["table_ids"]
        limit = case["effective_document_byte_limit"]
        if (
            set(views) != set(VIEWS) or not 0 < len(identifiers) <= 50
            or len(set(identifiers)) != len(identifiers) or not 0 < limit <= 3800
            or not case["query"].strip() or len(case["query"].encode("utf-8")) > limit
        ):
            raise ValueError("invalid_representation_pool_or_query")
        for view in VIEWS:
            value = views[view]
            payload = rerank_payload(case, view)
            documents = value["documents"]
            sizes = [len(document.encode("utf-8")) for document in documents]
            proxy = input_token_upper_estimate(payload, repeat_rerank_query=True)
            if (
                value["table_ids"] != identifiers or len(documents) != len(identifiers)
                or any(not document.strip() for document in documents)
                or max(sizes) > limit or value["document_utf8_bytes"] != sizes
                or value["payload_sha256"] != _digest(payload)
                or value["input_token_proxy_upper"] != proxy or proxy > 110000
                or input_token_upper_estimate(sdk_payload(payload), repeat_rerank_query=True) > 110000
                or (view != "whole_table" and value["truncation"])
                or (view == "whole_table" and (
                    len(value["truncation"]) != len(identifiers)
                    or any(
                        audit["effective_utf8_bytes"] != size
                        or type(audit["truncated"]) is not bool
                        or audit["omitted_units"] != audit["original_units"] - audit["retained_units"]
                        or audit["truncated"] != (audit["omitted_units"] > 0)
                        for audit, size in zip(value["truncation"], sizes)
                    )
                ))
            ):
                raise ValueError("representation_input_changed_or_over_limit")
        order = VIEWS[position % 3:] + VIEWS[:position % 3]
        for view in order:
            schedule.append({
                "sequence": len(schedule), "task_id": case["task_id"], "view": view,
                "payload_sha256": views[view]["payload_sha256"],
                "http_payload_sha256": _digest(sdk_payload(rerank_payload(case, view))),
            })
    return schedule


def verify_prepared_source(source: Path) -> list[dict[str, Any]]:
    """校验历史准备原件及直接依赖；旧实现不要求与新执行器相同。"""
    verify_files(source, _read(source / "manifest.json"))
    binding = _read(source / "binding.json")
    if binding["scope"] != SCOPE:
        raise ValueError("wrong_representation_scope")
    for name, digest in binding["prepared_files_sha256"].items():
        if file_sha256(source / name) != digest:
            raise ValueError("prepared_representation_file_changed")
    for name, digest in binding["inputs_sha256"].items():
        if file_sha256(Path(name)) != digest:
            raise ValueError("representation_source_dependency_changed")
    cases = _read(source / "same_pool_inputs.json")["items"]
    validate_cases(cases)
    return cases


def prepare_comparison(source: Path, output: Path) -> dict[str, Any]:
    """引用已有60份材料绑定当前执行器及独立预算草案，不调用网络或读取金标。"""
    if output.exists() or not output.resolve().is_relative_to(ROOT):
        raise ValueError("new_workspace_representation_binding_required")
    cases = verify_prepared_source(source)
    schedule = validate_cases(cases)
    source_binding = _read(source / "binding.json")
    prices = _read(source / "prices.json")
    rate = Decimal(str(prices["models"]["qwen3-rerank"]["conservative_per_million"]["input"]))
    proxy_total = sum(
        input_token_upper_estimate(sdk_payload(rerank_payload(case, view)), repeat_rerank_query=True)
        for case in cases for view in VIEWS
    )
    connectivity_proxy = input_token_upper_estimate(sdk_payload(CONNECTIVITY), repeat_rerank_query=True)
    protocol = {
        "scope": SCOPE, "schedule": schedule, "views": list(VIEWS), "tasks": 20,
        "model": "qwen3-rerank", "planned_rerank_calls": 60, "maximum_connectivity_calls": 1,
        "sdk_max_retries": 1, "failure_policy": "stop_preserve_partial_no_automatic_resume",
        "sdk_additional_http_parameter": {"timeout": 30.0},
        "pool": "batch44_exact_original_order", "final_limit": 10,
        "whole_table_label": "原表原文／限长完整行前缀，不能声称全部完整看表",
        "embedding_allowed": False, "answer_generation_allowed": False,
        "judge_allowed": False, "agent_allowed": False, "holdout_allowed": False,
        "gold_read_by_inference": False,
        "scoring": "fixed_20_tasks_28_tables_no_answer_success_or_OR_group_claim",
    }
    output.mkdir(parents=True)
    dump_json(output / "protocol.json", protocol)
    dump_json(output / "prices.json", prices)
    dump_json(output / "binding.json", {
        "scope": SCOPE, "source": str(source.resolve()),
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "configuration": {"RERANK_MODEL": "qwen3-rerank", "MAX_RETRIES": 1},
        "dependencies": dependency_versions(), "implementation_sha256": implementation_hashes(),
        "inputs_sha256": {
            str((source / name).resolve()): file_sha256(source / name)
            for name in ("manifest.json", "binding.json", "same_pool_inputs.json", "prices.json", "protocol.json")
        },
        "prepared_files_sha256": {
            name: file_sha256(output / name) for name in ("protocol.json", "prices.json")
        },
        "previous_search_configuration_for_provenance_only": source_binding["configuration"],
    })
    proposal = {
        "authorization": BATCH_ID, "batch_id": BATCH_ID, "phase": "development", "scope": SCOPE,
        "approved": False, "max_cost_cny": 5, "max_provider_attempts": 100,
        "protocol_sha256": file_sha256(output / "protocol.json"),
        "execution_binding_sha256": file_sha256(output / "binding.json"),
        "provider_host": "dashscope.aliyuncs.com", "region": "cn-beijing",
        "shared_ledger": str((output / "approved_representation/budget.sqlite3").resolve()),
        "capture_provider_body": True, "price_source": prices["source"], "checked_at": prices["checked_at"],
        "prices_per_million": {
            model: value["conservative_per_million"] for model, value in prices["models"].items()
        },
        "models_allowed": ["qwen3-rerank"], "planned_rerank_calls": 60, "maximum_connectivity_calls": 1,
        "independent_budget_not_previous_batch_remainder": True,
    }
    dump_json(output / "budget_proposal.json", proposal)
    summary = {
        "status": "representation_executor_bound_not_approved", "tasks": 20, "planned_requests": 60,
        "maximum_initial_requests": 61, "model_calls": 0, "approved": False,
        "input_proxy_reservation_cny": str(Decimal(proxy_total) * rate / 1_000_000),
        "including_connectivity_proxy_reservation_cny": str(Decimal(proxy_total + connectivity_proxy) * rate / 1_000_000),
        "estimate_is_not_actual_tokens_or_invoice": True,
        "max_cost_cny": 5, "max_provider_attempts": 100,
    }
    dump_json(output / "summary.json", summary)
    dump_json(output / "manifest.json", {
        "files_sha256": {path.name: file_sha256(path) for path in output.iterdir() if path.is_file()},
    })
    return summary


def verify_execution_binding(directory: Path) -> list[dict[str, Any]]:
    """核验新实现、依赖与冻结材料；历史代码绑定仅保留作来源记录。"""
    verify_files(directory, _read(directory / "manifest.json"))
    binding = _read(directory / "binding.json")
    if (
        binding["scope"] != SCOPE or binding["implementation_sha256"] != implementation_hashes()
        or binding["dependencies"] != dependency_versions()
        or binding["configuration"] != {"RERANK_MODEL": "qwen3-rerank", "MAX_RETRIES": 1}
    ):
        raise ValueError("representation_execution_binding_changed")
    for name, digest in binding["inputs_sha256"].items():
        if file_sha256(Path(name)) != digest:
            raise ValueError("representation_execution_input_changed")
    cases = verify_prepared_source(Path(binding["source"]))
    protocol = _read(directory / "protocol.json")
    if protocol["scope"] != SCOPE or protocol["schedule"] != validate_cases(cases):
        raise ValueError("representation_schedule_changed")
    return cases


def approve_comparison(directory: Path, text: str, date: str) -> dict[str, Any]:
    """仅在用户明确批准独立范围后记录授权；授权动作本身不发送模型请求。"""
    verify_execution_binding(directory)
    if not text.strip() or date != datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat():
        raise ValueError("explicit_current_representation_approval_required")
    proposal = _read(directory / "budget_proposal.json")
    age = datetime.now(ZoneInfo("Asia/Shanghai")) - datetime.fromisoformat(proposal["checked_at"])
    if not 0 <= age.total_seconds() <= 7 * 86400:
        raise ValueError("representation_price_snapshot_expired_rebind_required")
    approval = {**proposal, "approved": True, "approval_text": text, "approval_date": date}
    validate_optimization_budget(approval, "live")
    dump_json(directory / "approved_budget.json", approval)
    return {"status": "representation_budget_approved_not_executed"}


def verified_approval(directory: Path) -> dict[str, Any]:
    """未批准、旧预算、换账本或范围变化均在创建客户端前拒绝。"""
    approval = _read(directory / "approved_budget.json")
    proposal = _read(directory / "budget_proposal.json")
    validate_optimization_budget(approval, "live")
    excluded = {"approved", "approval_text", "approval_date"}
    if (
        {key: value for key, value in approval.items() if key not in excluded}
        != {key: value for key, value in proposal.items() if key not in excluded}
        or approval["scope"] != SCOPE or approval["max_cost_cny"] != 5
        or approval["max_provider_attempts"] != 100
        or approval["protocol_sha256"] != file_sha256(directory / "protocol.json")
        or approval["execution_binding_sha256"] != file_sha256(directory / "binding.json")
        or Path(approval["shared_ledger"]).resolve()
        != (directory / "approved_representation/budget.sqlite3").resolve()
    ):
        raise ValueError("representation_authorization_changed")
    return approval


class RepresentationMeter(OptimizationProviderMeter):
    """独立范围只接受冻结请求，禁止Embedding、Chat及现场变更输入。"""

    def __init__(
        self, budget: dict[str, Any], directory: Path, *, execution: str,
        allowed_payloads: set[str],
    ) -> None:
        super().__init__(budget, directory, execution=execution)
        self.allowed_payloads = allowed_payloads
        self.active_call_id: str | None = None

    def reserve(self, payload: dict[str, Any]) -> dict[str, Any]:
        """真实HTTP出口逐次校验身份并预留费用，错误请求不产生供应商尝试。"""
        if (
            self.budget.get("scope") != SCOPE or payload.get("model") != "qwen3-rerank"
            or set(payload) != {"model", "input", "parameters"}
            or _digest(payload) not in self.allowed_payloads
        ):
            raise ProviderBudgetExceeded("representation_model_scope_or_payload_forbidden")
        record = super().reserve(payload)
        self.active_call_id = record["call_id"]
        return record

    @contextmanager
    def capture_http(self) -> Iterator[dict[str, Any]]:
        """沿用逐次计量并保存供应商完整响应JSON，不记录凭据或请求头。"""
        import httpx
        import requests

        def save(response: Any) -> Any:
            try:
                body = response.json()
            except ValueError:
                body = {"non_json_body": response.text}
            folder = self.directory.parent / "provider_responses"
            folder.mkdir(exist_ok=True)
            dump_json(folder / f"{self.active_call_id}.json", {
                "call_id": self.active_call_id, "http_status": response.status_code,
                "response_json": sanitize_request(body), "headers_recorded": False,
            })
            return response

        with super().capture_http() as capture:
            original_httpx, original_requests = httpx.Client.send, requests.Session.send

            def send_httpx(client: Any, request: Any, **kwargs: Any) -> Any:
                return save(original_httpx(client, request, **kwargs))

            def send_requests(session: Any, request: Any, **kwargs: Any) -> Any:
                return save(original_requests(session, request, **kwargs))

            with patch.object(httpx.Client, "send", send_httpx), patch.object(requests.Session, "send", send_requests):
                yield capture


def validate_ranking(raw: list[dict[str, Any]], table_ids: list[str]) -> list[str]:
    """精排必须完整返回同池索引，分数有限且非递增；不补齐或静默丢弃结果。"""
    if (
        not isinstance(raw, list) or len(raw) != len(table_ids)
        or any(
            not isinstance(row, dict) or type(row.get("index")) is not int
            or type(row.get("relevance_score")) not in (float, int)
            or not math.isfinite(row["relevance_score"])
            or not 0 <= row["relevance_score"] <= 1 for row in raw
        )
        or {row["index"] for row in raw} != set(range(len(table_ids)))
        or any(left["relevance_score"] < right["relevance_score"] for left, right in zip(raw, raw[1:]))
    ):
        raise ValueError("invalid_full_pool_rerank_response")
    return [table_ids[row["index"]] for row in raw]


def collect_schedule(
    cases: list[dict[str, Any]], output: Path, ranker: Callable[..., Any],
    meter: RepresentationMeter,
) -> list[dict[str, Any]]:
    """轮换执行固定60项；保存请求和原返回，失败保留此前完成项并停止。"""
    records = []
    by_id = {case["task_id"]: case for case in cases}
    for entry in validate_cases(cases):
        folder = output / f"request-{entry['sequence']:03d}"
        folder.mkdir()
        case, view = by_id[entry["task_id"]], entry["view"]
        payload = rerank_payload(case, view)
        dump_json(folder / "input.json", {
            **entry, "payload": payload, "expected_http_payload": sdk_payload(payload),
            "table_ids": case["views"][view]["table_ids"],
            "truncation": case["views"][view]["truncation"],
        })
        record = {**entry, "folder": folder.name, "status": "failed"}
        token = set_trace(RequestTrace(trace_id=f"B6-{entry['sequence']:03d}", mode=SCOPE))
        try:
            bound = input_token_upper_estimate(sdk_payload(payload), repeat_rerank_query=True)
            rate = Decimal(str(meter.budget["prices_per_million"]["qwen3-rerank"]["input"]))
            meter.check_task_headroom(str(Decimal(bound) * rate / 1_000_000), 1)
            raw = ranker(
                case["query"], case["views"][view]["documents"],
                top_n=len(case["views"][view]["table_ids"]), return_documents=False,
            )
            dump_json(folder / "raw_rerank.json", {"results": raw})
            ranking = validate_ranking(raw, case["views"][view]["table_ids"])
            dump_json(folder / "result.json", {"candidate_table_ids": ranking, "final_table_ids": ranking[:10]})
            record["status"] = "completed"
        except Exception as exc:
            record["error_type"] = type(exc).__name__
        finally:
            reset_trace(token)
            records.append(record)
            dump_json(folder / "record.json", record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
        if record["status"] != "completed":
            break
    return records


def run_comparison(directory: Path, config: Any) -> dict[str, Any]:
    """只有新授权与一致绑定可启动；SDK只尝试一次，任何失败均不自动恢复。"""
    cases = verify_execution_binding(directory)
    approval = verified_approval(directory)
    if config.RERANK_MODEL != "qwen3-rerank" or config.MAX_RETRIES != 1:
        raise ValueError("representation_runtime_configuration_changed")
    output = directory / "approved_representation"
    if output.exists():
        raise ValueError("representation_run_exists_no_automatic_resume")
    from chains.rerank import RerankClient

    ranker = RerankClient(config)
    output.mkdir()
    allowed = {_digest(sdk_payload(CONNECTIVITY))} | {
        _digest(sdk_payload(rerank_payload(case, view))) for case in cases for view in VIEWS
    }
    meter = RepresentationMeter(approval, output / "provider_usage", execution="live", allowed_payloads=allowed)
    records, errors = [], []
    try:
        with meter.capture_http():
            raw = ranker.rerank("连通测试", CONNECTIVITY["input"]["documents"], top_n=2, return_documents=False)
            dump_json(output / "connectivity.json", {"results": raw})
            validate_ranking(raw, ["connectivity-0", "connectivity-1"])
            records = collect_schedule(cases, output, ranker.rerank, meter)
            if len(records) != 60 or any(row["status"] != "completed" for row in records):
                errors.append("representation_schedule_stopped")
    except Exception as exc:
        errors.append(type(exc).__name__)
        records = [
            _read(path) for path in sorted(output.glob("request-*/record.json"))
        ]
    try:
        verify_execution_binding(directory)
        verified_approval(directory)
    except Exception as exc:
        errors.append("postflight_" + type(exc).__name__)
    dump_json(output / "records.json", {"items": records})
    summary = {
        "status": "representation_collected" if not errors else "representation_stopped",
        "errors": sorted(set(errors)), "planned_requests": 60,
        "completed": sum(row["status"] == "completed" for row in records),
        "failed": sum(row["status"] == "failed" for row in records), "not_started": 60 - len(records),
        "ledger": meter.shared.snapshot(), "gold_read_by_inference": False,
        "answer_generation_executed": False, "holdout_executed": False, "product_modified": False,
    }
    dump_json(output / "summary.json", summary)
    dump_json(output / "manifest.json", {
        "binding_sha256": file_sha256(directory / "binding.json"),
        "approval_sha256": file_sha256(directory / "approved_budget.json"),
        "files_sha256": {
            str(path.relative_to(output)): file_sha256(path) for path in output.rglob("*") if path.is_file()
        },
    })
    return summary


def score_records(
    cases: list[dict[str, Any]], records: list[dict[str, Any]], run: Path, gold: dict[str, list[str]],
) -> dict[str, Any]:
    """保留20题全部分母；失败项零分，候选覆盖与精排收益分别记录。"""
    schedule = validate_cases(cases)
    if len(records) > 60:
        raise ValueError("unexpected_representation_records")
    for entry, record in zip(schedule, records):
        if (
            any(record.get(key) != entry[key] for key in entry)
            or record.get("folder") != f"request-{entry['sequence']:03d}"
            or record.get("status") not in {"completed", "failed"}
        ):
            raise ValueError("representation_records_do_not_match_schedule")
    if any(record["status"] != "completed" for record in records[:-1]):
        raise ValueError("representation_records_continued_after_failure")
    lookup = {(row["task_id"], row["view"]): row for row in records}
    rows = []
    for case in cases:
        expected = gold[case["task_id"]]
        candidates = case["views"]["representative"]["table_ids"]
        pool = table_ranking_metrics(candidates, expected, 50)
        scores = {}
        for view in VIEWS:
            record = lookup.get((case["task_id"], view))
            ranking = []
            if record and record["status"] == "completed":
                folder = run / record["folder"]
                observed = _read(folder / "input.json")
                if (
                    observed["payload"] != rerank_payload(case, view) or observed["table_ids"] != candidates
                    or observed["expected_http_payload"] != sdk_payload(rerank_payload(case, view))
                    or observed["truncation"] != case["views"][view]["truncation"]
                ):
                    raise ValueError("scored_representation_input_mismatch")
                ranking = validate_ranking(_read(folder / "raw_rerank.json")["results"], candidates)
                result = _read(folder / "result.json")
                if result != {"candidate_table_ids": ranking, "final_table_ids": ranking[:10]}:
                    raise ValueError("scored_representation_ranking_mismatch")
            scores[view] = {
                "status": record["status"] if record else "not_started",
                **table_ranking_metrics(ranking, expected, 10),
            }
        truncated_ids = {
            identifier for identifier, audit in zip(candidates, case["views"]["whole_table"]["truncation"])
            if audit["truncated"]
        }
        rows.append({
            "task_id": case["task_id"], "pool50": pool, "views": scores,
            "any_pool_table_truncated": bool(truncated_ids),
            "any_gold_in_pool_truncated": bool(truncated_ids & set(expected)),
            "gold_tables_absent_from_pool": sorted(set(expected) - set(candidates)),
        })

    def aggregate(selected: list[dict[str, Any]], view: str) -> dict[str, Any]:
        values = [row["views"][view] for row in selected]
        total_gold = sum(value["gold_tables"] for value in values)
        return {
            "tasks": len(values), "gold_tables": total_gold,
            "completed": sum(value["status"] == "completed" for value in values),
            "hit_tasks": sum(value["hit"] for value in values),
            "hit_at10": sum(value["hit"] for value in values) / len(values) if values else None,
            "hit_tables": sum(value["hit_tables"] for value in values),
            "recall_at10": sum(value["hit_tables"] for value in values) / total_gold if total_gold else None,
            "mrr_at10": sum(value["reciprocal_rank"] for value in values) / len(values) if values else None,
            "all_tables_hit_tasks": sum(value["all_tables_hit"] for value in values),
        }

    return {
        "tasks": len(rows), "gold_tables": sum(row["pool50"]["gold_tables"] for row in rows),
        "pool50_hit_tasks": sum(row["pool50"]["hit"] for row in rows),
        "pool50_hit_tables": sum(row["pool50"]["hit_tables"] for row in rows),
        "pool50_all_tables_hit_tasks": sum(row["pool50"]["all_tables_hit"] for row in rows),
        "views": {view: aggregate(rows, view) for view in VIEWS},
        "truncation_slices": {
            label: {view: aggregate([row for row in rows if row["any_gold_in_pool_truncated"] == flag], view) for view in VIEWS}
            for label, flag in (("gold_in_pool_has_truncation", True), ("gold_in_pool_without_truncation", False))
        },
        "changes_from_representative": {
            view: {
                "new_hits": [row["task_id"] for row in rows if row["views"][view]["hit"] > row["views"]["representative"]["hit"]],
                "lost_hits": [row["task_id"] for row in rows if row["views"][view]["hit"] < row["views"]["representative"]["hit"]],
            } for view in VIEWS[1:]
        },
        "all_original_tables_is_not_OR_group_or_answer_success": True, "per_task": rows,
    }


def score_comparison(directory: Path, output: Path) -> dict[str, Any]:
    """验证采集终态后独立读取开发金标；不要求当前实现等于历史执行实现。"""
    if output.exists() or not output.resolve().is_relative_to(ROOT):
        raise ValueError("new_workspace_representation_score_directory_required")
    run = directory / "approved_representation"
    manifest = _read(run / "manifest.json")
    verify_files(run, manifest)
    verify_files(directory, _read(directory / "manifest.json"))
    if (
        manifest["binding_sha256"] != file_sha256(directory / "binding.json")
        or manifest["approval_sha256"] != file_sha256(directory / "approved_budget.json")
    ):
        raise ValueError("representation_score_binding_changed")
    binding = _read(directory / "binding.json")
    cases = verify_prepared_source(Path(binding["source"]))
    run_summary = _read(run / "summary.json")
    if run_summary["status"] not in {"representation_collected", "representation_stopped"}:
        raise ValueError("representation_collection_not_terminal")
    records = _read(run / "records.json")["items"]
    if (
        run_summary["completed"] != sum(row["status"] == "completed" for row in records)
        or run_summary["failed"] != sum(row["status"] == "failed" for row in records)
        or run_summary["not_started"] != 60 - len(records)
        or (run_summary["status"] == "representation_collected" and (
            run_summary["errors"] or len(records) != 60 or run_summary["completed"] != 60
        ))
    ):
        raise ValueError("representation_terminal_summary_mismatch")
    gold_file = directory.parent / "14_评分协议最终验收/retrieval_development_revised_private.json"
    gold = {
        row["qid"]: [entry["candidate_current_table_id"] for entry in row["current_mapping"]]
        for row in _read(gold_file)["items"]
    }
    result = score_records(cases, records, run, gold)
    rows = result.pop("per_task")
    costs = []
    usages = [_read(path) for path in (run / "provider_usage").glob("*.json")]
    rate = Decimal(str(_read(directory / "prices.json")["models"]["qwen3-rerank"]["conservative_per_million"]["input"]))
    for usage in usages:
        reported = usage.get("usage") or {}
        tokens = reported.get("input_tokens", reported.get("prompt_tokens", reported.get("total_tokens")))
        if usage["usage_status"] == "reported" and type(tokens) is int and tokens >= 0:
            costs.append(Decimal(tokens) * rate / 1_000_000)
    result.update({
        "status": "representation_scored", "run_summary": run_summary, "provider_attempts": len(usages),
        "usage_cost_records": len(costs), "usage_list_price_estimate_cny": str(sum(costs, Decimal(0))),
        "cost_is_not_invoice": True, "holdout_executed": False, "not_product_or_answer_success": True,
    })
    output.mkdir(parents=True)
    dump_json(output / "per_task.json", {"items": rows})
    dump_json(output / "summary.json", result)
    dump_json(output / "manifest.json", {
        "inputs_sha256": {str(path.resolve()): file_sha256(path) for path in (
            run / "manifest.json", directory / "binding.json", directory / "protocol.json", gold_file,
        )},
        "implementation_sha256": {str(Path(__file__).resolve()): file_sha256(Path(__file__))},
        "files_sha256": {path.name: file_sha256(path) for path in output.glob("*.json")},
    })
    return result


def cmd_retrieval_representation_comparison(args: argparse.Namespace) -> int:
    """统一入口分离准备、明确授权、真实执行和离线计分。"""
    directory = Path(args.binding_dir).resolve()
    if args.action == "prepare":
        result = prepare_comparison(directory, Path(args.out_dir).resolve())
    elif args.action == "approve":
        result = approve_comparison(directory, args.approval_text, args.approval_date)
    elif args.action == "score":
        result = score_comparison(directory, Path(args.out_dir).resolve())
    else:
        from config.local_profile import build_local_launch
        from config.rag_config import RAGConfig

        launch = build_local_launch(ROOT, "reliable")
        with patch.dict(os.environ, {**launch.environment, "MAX_RETRIES": "1"}):
            config = RAGConfig()
            result = run_comparison(directory, config)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(result.get("errors") or result.get("run_summary", {}).get("errors")))
