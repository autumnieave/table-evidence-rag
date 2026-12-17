"""基础收口的证据与新预算提案；所有操作离线，不形成执行授权。"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
from typing import Any

from eval.benchmark_budget import input_token_upper_estimate
from eval.foundation.extraction_acceptance import build_execution_proposal
from eval.foundation.foundation_trace import file_hash, read_record, write_record


def audit_extraction_reference(prepared: Path, reference: dict[str, Any]) -> dict[str, Any]:
    """只在请求准备后核对独立参考是否有输入原值；不把字串出现当列关系正确。"""
    summary = read_record(prepared / "summary.json")
    sources = {report["report_id"]: report for report in summary["reports"]}
    requests = [read_record(prepared / name) for name in summary["runtime_request_files"]]
    checks = []
    for report in reference["reports"]:
        if sources[report["report_id"]]["source_sha256"] != report["source_sha256"]:
            raise ValueError("extraction_reference_pdf_hash_mismatch")
        for fact in report["fields"]:
            matched = [item for item in requests if (
                item["report_id"] == report["report_id"] and item["stage"] == "field_extraction"
                and item["sheet"] == fact["sheet"]
            )]
            if len(matched) != 1:
                raise ValueError("extraction_reference_request_not_unique")
            text = json.dumps(matched[0]["original_payload"]["messages"], ensure_ascii=False)
            normalized = "".join(text.replace(",", "").split())
            expected = Decimal(fact["original_yuan"]) / Decimal("10000")
            checks.append({
                "report_id": report["report_id"], **fact,
                "request_id": matched[0]["request_id"],
                "original_numeric_string_present": fact["original_yuan"] in normalized,
                "expected_stored_10k_yuan": str(expected.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
                "not_a_model_result": True,
            })
    if not checks or any(not item["original_numeric_string_present"] for item in checks):
        raise ValueError("extraction_reference_value_missing_from_prepared_input")
    return {
        "selected_reference_fields": len(checks), "checks": checks,
        "reference_not_sent_to_model": True, "model_calls": 0,
        "scope": "仅确认14个精选原值出现在对应请求；实体、期间、单位和列关系仍需真实响应对账。",
        "reference_review_kind": reference["review_kind"],
    }


def cmd_foundation_closeout_prepare(args: argparse.Namespace) -> int:
    """通过统一eval入口汇总A1、A2、C0/C1准备和待批准费用范围。"""
    root = Path(__file__).resolve().parents[2]
    prepared, comparison, audit, pricing, reference_path, output = [Path(getattr(args, name)).resolve() for name in (
        "extraction_dir", "comparison_dir", "trace_dir", "pricing_dir", "reference", "out_dir",
    )]
    if output.exists() or any(output.is_relative_to(path) or path.is_relative_to(output) for path in (prepared, comparison, audit, pricing)):
        raise ValueError("foundation_closeout_output_must_be_new_and_separate")
    proposal = build_execution_proposal(prepared)
    reference_check = audit_extraction_reference(prepared, read_record(reference_path))
    trace = read_record(audit / "audit.json")
    pair = read_record(comparison / "运行资格草案.json")
    if trace["task_count"] != 6 or pair["http_turns_total"] != 130:
        raise ValueError("foundation_closeout_fixed_scope_changed")
    html = pricing / "model-pricing-20261207.html"
    thinking = pricing / "deep-thinking.html"
    from bs4 import BeautifulSoup

    text = BeautifulSoup(html.read_bytes(), "html.parser").get_text(" ", strip=True)
    thinking_text = BeautifulSoup(thinking.read_bytes(), "html.parser").get_text(" ", strip=True)
    models = ("qwen-long", "qwen3.5-flash", "qwen3.5-plus", "qwen-flash", "text-embedding-v2", "qwen3-rerank")
    if any(model not in text for model in models) or "qwen3.5-flash" not in thinking_text:
        raise ValueError("foundation_current_official_model_documentation_missing")
    extraction_prices = {"qwen-long": {"input": 0.5, "output": 2.0}, "qwen3.5-flash": {"input": 1.2, "output": 12.0}}
    extraction_reserve = sum(
        (input_token_upper_estimate(item["payload"]) * extraction_prices[item["payload"]["model"]]["input"]
         + item["payload"]["max_tokens"] * extraction_prices[item["payload"]["model"]]["output"]) / 1_000_000
        for item in proposal["requests"]
    )
    budget = {
        "version": "foundation_and_agent_pair_budget_proposal_v1", "approved": False,
        "authorization": "proposal_only_no_paid_scope_approved",
        "checked_at": "2026-12-07", "region": "cn-beijing", "provider_host": "dashscope.aliyuncs.com",
        "price_source": "https://help.aliyun.com/zh/model-studio/model-pricing",
        "pricing_file_sha256": file_hash(html), "thinking_doc_sha256": file_hash(thinking),
        "price_fragments": {model: text[text.index(model):text.index(model) + 700] for model in models},
        "extraction": {
            "reports": 2, "request_limit": 14, "max_cost_cny": 2,
            "prices_per_million": extraction_prices,
            "fixed_payload_reservation_cny": round(extraction_reserve, 6),
            "configuration_changes_require_approval": proposal["changes_requiring_confirmation"],
        },
        "comparison": {
            "arms": ["C0_current", "C1_reliability"], "tasks_per_arm": 60,
            "http_turns_total": 130, "max_cost_cny": 50, "max_provider_requests": 1500,
            "capture_provider_body": True,
            "prices_per_million": {
                "qwen3.5-plus": {"input": 4.0, "output": 24.0},
                "qwen-flash": {"input": 1.2, "output": 12.0},
                "text-embedding-v2": {"input": 0.7, "output": 0.0},
                "qwen3-rerank": {"input": 0.5, "output": 0.0},
            },
            "estimate_limit": "130轮HTTP不是130次供应商调用；费用取决于规划与工具次数，50元是保守预留停止上限而非预计账单。",
        },
        "total_max_cost_cny": 52, "total_max_provider_attempts": 1514,
        "old_budgets_reused": False, "extra_diagnostic_or_judge_calls": 0,
        "stop_policy": "逐次HTTP尝试预留费用，失败也计数；任一分项上限触发则停止，不自动加预算、换模型或补跑。",
        "billing_limit": "Token预留按UTF8字节及协议余量保守估计，不是供应商账单硬封顶；实际usage和缺失另存。",
    }
    if extraction_reserve > budget["extraction"]["max_cost_cny"]:
        raise ValueError("foundation_extraction_proposal_exceeds_requested_cap")
    output.mkdir(parents=True)
    write_record(output / "精选抽取参考核对.json", reference_check)
    write_record(output / "新预算与执行配置提案.json", budget)
    decision = {
        "A1": "六道既有题历史Agent证据链审计完成；当前HTTP消息采集留待新运行，不宣称当前能力通过。",
        "A2": "两PDF14个请求、精选14字段参考及原文定位已准备；真实抽取尚未执行。",
        "A3": "本轮不执行：历史失分已能归因为缺字段关系、冲突规则及漏算；没有必要单独增加模型上限诊断。",
        "comparison": "C0/C1全Agent60题配对及130轮Mock接线完成；无真实答案，执行须新预算与实时预检。",
        "stop_reason": "需要用户确认新付费范围和抽取执行配置；未复用旧授权。",
        "model_calls": 0, "database_writes": 0, "index_writes": 0,
        "reference_sha256": file_hash(reference_path),
        "bound_preparations": {
            str(path.relative_to(root)): file_hash(path) for path in (
                audit / "manifest.json", prepared / "manifest.json", comparison / "manifest.json",
            )
        },
    }
    write_record(output / "阶段决策.json", decision)
    write_record(output / "manifest.json", {"files": [
        {"file": path.name, "sha256": file_hash(path)} for path in sorted(output.iterdir()) if path.is_file()
    ]})
    print({
        "model_calls": 0, "selected_reference_fields": len(reference_check["checks"]),
        "A3": "not_needed_this_round", "approved": False,
        "extraction_fixed_payload_reservation_cny": round(extraction_reserve, 6),
        "proposed_total_cost_cap_cny": 52, "proposed_total_provider_attempts": 1514,
    })
    return 0
