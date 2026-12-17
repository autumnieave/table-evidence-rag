"""开发比较的公开输入、配置、代码和价格联合绑定；不读取留出答案或发起模型请求。"""

from __future__ import annotations

import argparse
from dataclasses import fields
from datetime import datetime
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import re
import subprocess
from typing import Any
from unittest.mock import patch
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
import requests

from eval.benchmark_assets import dump_json, file_sha256, verify_corpus_sidecar
from eval.benchmark_budget import MODELS
from eval.optimization.optimization_budget import BATCH_ID
from eval.optimization.optimization_prepare import ROOT, verify_public_tasks
from eval.optimization.optimization_replay import AGENT_ARMS
from eval.optimization.optimization_schedule import RETRIEVAL_ARMS, build_independent_schedule
from eval.provider_capture import sanitize_request


PRICE_URL = "https://help.aliyun.com/zh/model-studio/model-pricing"
SECRET_FIELDS = {
    "DASHSCOPE_API_KEY", "API_KEYS", "MYSQL_USER", "MYSQL_PASSWORD",
    "MEMORY_REDIS_URL", "SEMANTIC_CACHE_REDIS_URL", "AGENT_LANGGRAPH_CHECKPOINT_REDIS_URL",
    "API_RATE_LIMIT_REDIS_URL", "SSE_RESUME_REDIS_URL",
}
STATE_FIELDS = {
    "MEMORY_DB_PATH", "AGENT_LANGGRAPH_CHECKPOINT_PATH", "QUERY_CACHE_DB", "OBSERVABILITY_LOG_DIR",
}


def canonical_sha256(value: Any) -> str:
    """计算排序JSON的稳定指纹，不依赖展示缩进。"""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def public_config(config: Any) -> dict[str, Any]:
    """保存实际评测参数，省略凭据及Redis连接串，任务状态路径使用固定占位符。"""
    return {
        item.name: "<isolated-task-directory>" if item.name in STATE_FIELDS else getattr(config, item.name)
        for item in fields(config) if item.name not in SECRET_FIELDS
    }


def dependency_versions() -> dict[str, Any]:
    """绑定Python及全部已安装包版本；不枚举环境变量。"""
    return {
        "python": platform.python_version(),
        "packages": dict(sorted(
            (distribution.metadata["Name"].lower(), distribution.version)
            for distribution in distributions() if distribution.metadata["Name"]
        )),
    }


def implementation_hashes(root: Path = ROOT) -> dict[str, str]:
    """绑定实际源码、提示词和评估实现，包含未提交文件；文档进度变化不使代码绑定失效。"""
    paths = {
        path for folder in ("src", "eval", "scripts") for path in (root / folder).rglob("*.py")
    }
    paths.update((root / "src/prompts").rglob("*.json"))
    paths.update((root / "src/config").glob("*.json"))
    paths.update(
        root / name for name in ("cli.py", "requirements.txt", "requirements.lock.txt", "requirements-dev.txt")
        if (root / name).is_file()
    )
    return {path.relative_to(root).as_posix(): file_sha256(path) for path in sorted(paths)}


def parse_official_prices(html: bytes) -> dict[str, Any]:
    """只取北京地域四模型的在线阶梯原价，结构变化时失败，不用优惠价填预算。"""
    soup = BeautifulSoup(html, "html.parser")
    results = {}
    for model in sorted(MODELS):
        candidates = [
            row for row in soup.select("tr")
            if row.find(["td", "th"]) is not None
            and model in row.find(["td", "th"]).get_text(" ", strip=True)
            and row.find_previous("h4") is not None
            and "北京" in row.find_previous("h4").get_text(" ", strip=True)
        ]
        if not candidates:
            raise ValueError("official_beijing_model_price_missing")
        row = candidates[0]
        first_cell = row.find(["td", "th"]).get_text(" ", strip=True)
        if not re.match(re.escape(model) + r"(?:\s|$)", first_cell):
            raise ValueError("official_exact_model_price_missing")
        rows = [row]
        if model in {"qwen3.5-plus", "qwen-flash"}:
            for sibling in row.find_next_siblings("tr"):
                text = sibling.find(["td", "th"]).get_text(" ", strip=True)
                if "Token" not in text or re.search(r"qwen", text):
                    break
                rows.append(sibling)
            if len(rows) != 3:
                raise ValueError("official_model_price_tier_count_changed")
        tiers = []
        for source in rows:
            text = source.get_text(" ", strip=True)
            amounts = [float(amount) for amount in re.findall(r"(\d+(?:\.\d+)?)\s*元", text)]
            expected = 3 if model == "qwen3.5-plus" else 2 if model == "qwen-flash" else 1
            if len(amounts) != expected or any(amount <= 0 for amount in amounts):
                raise ValueError("official_price_format_changed")
            tiers.append({"source_row": text, "input": amounts[0], "output": amounts[1] if expected > 1 else 0})
        results[model] = {
            "tiers": tiers,
            "conservative_per_million": {
                name: max(tier[name] for tier in tiers) for name in ("input", "output")
            },
        }
    return {
        "source": PRICE_URL, "region": "cn-beijing", "currency": "CNY", "unit": "per_million_tokens",
        "html_sha256": hashlib.sha256(html).hexdigest(), "models": results,
        "pricing_scope": "online_highest_input_tier_list_prices_no_batch_or_cache_discount_not_invoice",
    }


def build_protocol(retrieval: list[dict[str, Any]], agent: list[dict[str, Any]]) -> dict[str, Any]:
    """只从公开主切片选择接线小样；开发组全部保留，留出尚不选择候选。"""
    verify_public_tasks(agent)
    retrieval_schedule = build_independent_schedule(
        retrieval, RETRIEVAL_ARMS, family="retrieval", run_id="opt-dev-retrieval",
    )
    agent_schedule = build_independent_schedule(
        agent, tuple(AGENT_ARMS), family="agent", run_id="opt-dev-agent",
    )
    chosen = [
        next(task for task in agent if task["category"] == category)
        for category in ("sql", "mixed_tools", "multi_turn")
    ]
    return {
        "batch_id": BATCH_ID, "phase": "development", "seed": 20261215,
        "retrieval_development_schedule": retrieval_schedule,
        "agent_development_schedule": agent_schedule,
        "pilot_retrieval_schedule": build_independent_schedule(
            retrieval[:1], RETRIEVAL_ARMS, family="retrieval", run_id="opt-pilot-retrieval",
        ),
        "pilot_agent_schedule": build_independent_schedule(
            chosen, tuple(AGENT_ARMS), family="agent", run_id="opt-pilot-agent",
        ),
        "agent_arm_flags": {arm: list(values) for arm, values in AGENT_ARMS.items()},
        "agent_comparison_scope": (
            "沿用本机同一配置的整套实现对照。单Agent主要调用主模型；多Agent还使用已配置的规划/汇总模型，"
            "实际调用分布必须单列，不能把结果归因为仅改变Agent数量。小样不另行调参。"
        ),
        "retrieval_limits": {"depth": 200, "table_limit": 50, "final_limit": 10},
        "pilot_selection": "公开列表首题及SQL/混合/多轮各首题，按文件顺序；不按模型结果选题。",
        "pilot_counts": {"retrieval_runs": 6, "agent_runs": 15, "agent_turns": sum(len(task["turns"]) for task in chosen) * 5},
        "connectivity_models": sorted(MODELS),
        "pilot_is_not_independent_evaluation": True,
        "pilot_requires_pause_before_full_development": True,
        "pilot_start_headroom": {"cny": "0.5", "attempts": 20},
        "headroom_scope": "只是启动余量门槛，非整题调用/费用上界；逐HTTP硬上限始终生效。",
        "stop_rules": [
            "连通任一失败即停止；预算不足不启动，途中耗尽保留部分轨迹及未启动分母。",
            "首次失败不按成绩选择性补跑；实际后端不符、缓存命中、R3/R4候选漂移均阻断比较。",
            "小样后暂停，只按轨迹评估是否进入完整开发；修改实现后必须生成新绑定。",
        ],
        "holdout": {
            "opened": False, "candidates_selected": False,
            "rule": "两类候选联合冻结后再开留出，另行批准预算；本次不包含留出执行。",
        },
        "metrics": {
            "retrieval": "表级Recall@10为主；Hit/MRR/Recall@50/跨表全命中及逐题增退为辅。",
            "agent": "完整且有据、缺证据合规、无据核心断言分开；采集状态不等于业务成功。",
            "timing": "R_current含生成，R0–R4仅检索；小样不发布P95或总体任务成功率。",
        },
    }


def _verified_manifest_inputs(folder: Path) -> dict[str, str]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    result = {str((folder / "manifest.json").resolve()): file_sha256(folder / "manifest.json")}
    for name, expected in manifest["files_sha256"].items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or file_sha256(path) != expected:
            raise ValueError("preparation_manifest_output_changed")
        result[str(path)] = expected
    return result


def prepare_execution_binding(
    config: Any, prepared: Path, scored: Path, reviewed: Path, sidecar: Path,
    online: Path, factory: Path, output: Path, html: bytes,
    *, pricing_snapshot: Path | None = None,
) -> dict[str, Any]:
    """核对已验收原件，创建未批准的小样申请和可复查运行绑定；不复制凭据或留出内容。"""
    if output.exists():
        raise ValueError("output_already_exists")
    agent = json.loads((prepared / "agent_development_public.json").read_text(encoding="utf-8"))["items"]
    retrieval = json.loads((scored / "retrieval_development_public.json").read_text(encoding="utf-8"))["items"]
    protocol = build_protocol(retrieval, agent)
    from agents.tool_payload import PAYLOAD_VERSION

    protocol["tool_material_protocol"] = {
        "enabled": bool(getattr(config, "AGENT_TOOL_PAYLOAD_COMPACT", False)),
        "version": PAYLOAD_VERSION,
        "per_result_json_chars": getattr(config, "AGENT_TOOL_PAYLOAD_MAX_CHARS", 48000),
        "per_request_material_json_chars": getattr(config, "AGENT_TOOL_CONTEXT_MAX_CHARS", 96000),
        "applies_to": list(AGENT_ARMS),
        "budget_scope": "工具及结构化历史JSON字符；不等于全请求Token或供应商费用上限。",
        "omission_policy": "业务字段、表格与原文整块保留或显式缺失；不得静默切断数字。",
        "display_policy": "完整来源、claims及图表旁路保留；单Agent按实际选择的唯一来源恢复。",
        "architecture_boundary": "共同材料表达不使工具选择、调用数、模型分工或直出路径相同。",
    }
    if len(agent) != 20 or len(retrieval) != 20:
        raise ValueError("development_task_count_changed")
    pricing = parse_official_prices(html)
    snapshot_inputs = {}
    snapshot_prices = None
    if pricing_snapshot is not None:
        snapshot_html = pricing_snapshot / "official_pricing.html"
        snapshot_file = pricing_snapshot / "prices.json"
        snapshot_prices = json.loads(snapshot_file.read_text(encoding="utf-8"))
        if snapshot_html.read_bytes() != html or any(
            snapshot_prices.get(key) != value for key, value in pricing.items()
        ):
            raise ValueError("local_price_snapshot_mismatch")
        snapshot_inputs = {
            str(path.resolve()): file_sha256(path) for path in (snapshot_html, snapshot_file)
        }
        pricing["provenance"] = {
            "mode": "local_bound_snapshot_not_refetched",
            "source_checked_at": snapshot_prices["checked_at"],
            "source_prices_sha256": file_sha256(snapshot_file),
        }
    mapping = verify_corpus_sidecar(sidecar)
    online_summary = json.loads((online / "summary.json").read_text(encoding="utf-8"))
    factory_summary = json.loads((factory / "summary.json").read_text(encoding="utf-8"))
    if (
        online_summary.get("status") != "online_readonly_preflight_passed"
        or online_summary.get("errors")
        or factory_summary.get("status") != "factory_persistence_preflight_passed"
        or factory_summary.get("errors")
        or factory_summary.get("network", {}).get("blocked_attempts") != []
    ):
        raise ValueError("accepted_runtime_preflight_required")
    inputs = dict(snapshot_inputs)
    for folder in (online, factory):
        inputs.update(_verified_manifest_inputs(folder))
    inputs[str((sidecar / "manifest.json").resolve())] = file_sha256(sidecar / "manifest.json")
    for name, digest in mapping["files_sha256"].items():
        inputs[str((sidecar / name).resolve())] = digest
    cache = Path(mapping["cache_path"]).resolve()
    if file_sha256(cache) != mapping["cache_sha256"]:
        raise ValueError("bound_bm25_cache_changed")
    inputs[str(cache)] = mapping["cache_sha256"]
    for source in mapping["sources"]:
        inputs[str(Path(source["path"]).resolve())] = source["sha256"]
    for path in (
        prepared / "agent_development_public.json", scored / "retrieval_development_public.json",
        Path(config.FINANCIAL_SOURCE_MANIFEST_PATH),
    ):
        inputs[str(path.resolve())] = file_sha256(path)
    financial_path = Path(config.FINANCIAL_SOURCE_MANIFEST_PATH)
    if file_sha256(financial_path) != config.FINANCIAL_SOURCE_MANIFEST_SHA256:
        raise ValueError("financial_source_manifest_changed")
    financial = json.loads(financial_path.read_text(encoding="utf-8"))
    snapshot = Path(financial["snapshot_path"])
    if not snapshot.is_absolute():
        snapshot = ROOT / snapshot
    if file_sha256(snapshot) != financial["snapshot_sha256"]:
        raise ValueError("financial_snapshot_changed")
    inputs[str(snapshot.resolve())] = financial["snapshot_sha256"]
    sealed = {
        str(path.resolve()): file_sha256(path) for path in (
            reviewed / "holdout_reviewed_public.json", reviewed / "holdout_reviewed_private.json",
            reviewed / "retrieval_gold_reviewed.json", scored / "retrieval_scoring_private.json",
        )
    }
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False,
    )
    output.mkdir(parents=True)
    (output / "official_pricing.html").write_bytes(html)
    created_at = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    pricing["checked_at"] = snapshot_prices["checked_at"] if snapshot_prices else created_at
    dump_json(output / "prices.json", pricing)
    dump_json(output / "protocol.json", protocol)
    dump_json(output / "public_config.json", public_config(config))
    dump_json(output / "dependencies.json", dependency_versions())
    binding = {
        "batch_id": BATCH_ID, "phase": "development", "stage": "pilot_only",
        "created_at": created_at, "implementation_sha256": implementation_hashes(),
        "data_inputs_sha256": inputs, "sealed_reference_sha256": sealed,
        "prepared_files_sha256": {
            name: file_sha256(output / name) for name in (
                "official_pricing.html", "prices.json", "protocol.json", "public_config.json", "dependencies.json",
            )
        },
        "locations": {
            "sidecar": str(sidecar.resolve()), "sql_snapshot": str(snapshot.resolve()),
            "cache": str(cache), "online": str(online.resolve()), "factory": str(factory.resolve()),
        },
        "pilot_budget_spec": {
            "max_cost_cny": 10, "max_provider_attempts": 200,
            "prices_per_million": {
                model: details["conservative_per_million"] for model, details in pricing["models"].items()
            },
            "qdrant_collection": config.QDRANT_COLLECTION_NAME,
            "shared_ledger": str((output / "approved_pilot" / "provider_budget.sqlite3").resolve()),
        },
        "credential_values_recorded": False, "holdout_body_read": False,
        "git_head": git.stdout.strip() if git.returncode == 0 else None,
        "git_metadata_status": "available" if git.returncode == 0 else "unavailable_implementation_files_remain_bound",
        "dirty_workspace": True, "runtime_frozen": False, "ready_for_paid_run": False,
    }
    dump_json(output / "binding.json", binding)
    proposal = {
        "authorization": BATCH_ID, "batch_id": BATCH_ID, "phase": "development", "stage": "pilot_only",
        "approved": False, "approval_text": "", "approval_date": "",
        "max_cost_cny": 10, "max_provider_attempts": 200,
        "protocol_sha256": file_sha256(output / "protocol.json"),
        "execution_binding_sha256": file_sha256(output / "binding.json"),
        "provider_host": "dashscope.aliyuncs.com", "region": "cn-beijing",
        "qdrant_collection": config.QDRANT_COLLECTION_NAME,
        "capture_provider_body": True, "price_source": PRICE_URL, "checked_at": pricing["checked_at"],
        "prices_per_million": {
            model: details["conservative_per_million"] for model, details in pricing["models"].items()
        },
        "shared_ledger": str((output / "approved_pilot" / "provider_budget.sqlite3").resolve()),
        "scope": "四模型最小连通，然后1道检索题×6组、SQL/混合/多轮各1题×5组；只运行一次小样后暂停。",
        "not_guaranteed_to_finish": True,
        "approval_source": "需本次用户明确批准后另存批准副本；历史预算与本次继续执行不构成付费授权。",
    }
    dump_json(output / "budget_proposal_not_approval.json", proposal)
    summary = {
        "status": "binding_prepared_pilot_approval_required", "pilot": protocol["pilot_counts"],
        "development_planned_runs": {"retrieval": len(protocol["retrieval_development_schedule"]), "agent": len(protocol["agent_development_schedule"])},
        "max_cost_cny_proposed": 10, "max_provider_attempts_proposed": 200,
        "real_provider_attempts": 0, "business_success_rate": None,
        "ready_for_paid_run": False, "holdout_body_read": False, "errors": [],
    }
    dump_json(output / "summary.json", summary)
    return summary


def verify_execution_binding(
    directory: Path, config: Any, *, stage: str = "pilot_only",
) -> dict[str, Any]:
    """执行前重新检查代码、数据及配置；只哈希封存参考文件，禁止开封读答案。"""
    binding = json.loads((directory / "binding.json").read_text(encoding="utf-8"))
    if (
        stage not in {"pilot_only", "full_development"}
        or binding.get("batch_id") != BATCH_ID or binding.get("stage") != stage
        or binding["implementation_sha256"] != implementation_hashes()
    ):
        raise ValueError("execution_implementation_changed")
    for key in ("data_inputs_sha256", "sealed_reference_sha256"):
        for filename, expected in binding[key].items():
            if file_sha256(Path(filename)) != expected:
                raise ValueError("execution_bound_input_changed")
    for filename, expected in binding["prepared_files_sha256"].items():
        if file_sha256(directory / filename) != expected:
            raise ValueError("execution_prepared_file_changed")
    if public_config(config) != json.loads((directory / "public_config.json").read_text(encoding="utf-8")):
        raise ValueError("execution_configuration_changed")
    if dependency_versions() != json.loads((directory / "dependencies.json").read_text(encoding="utf-8")):
        raise ValueError("execution_dependency_versions_changed")
    return binding


def cmd_optimization_bind(args: argparse.Namespace) -> int:
    """读取官方价格或已绑定本地快照，固定材料；没有批准或真实模型执行开关。"""
    from config.local_profile import build_local_launch
    from config.rag_config import RAGConfig

    if Path(args.out_dir).exists():
        raise ValueError("output_already_exists")
    snapshot = Path(args.price_snapshot_dir) if getattr(args, "price_snapshot_dir", None) else None
    if snapshot is not None:
        html = (snapshot / "official_pricing.html").read_bytes()
    else:
        response = requests.get(PRICE_URL, timeout=30)
        response.raise_for_status()
        html = response.content
    launch = build_local_launch(ROOT, "reliable")
    with patch.dict(os.environ, launch.environment):
        config = RAGConfig()
        if getattr(args, "compact_tool_payload", False):
            config.AGENT_TOOL_PAYLOAD_COMPACT = True
        summary = prepare_execution_binding(
            config, Path(args.prepared_dir), Path(args.scored_dir), Path(args.reviewed_dir),
            Path(args.sidecar), Path(args.online_preflight), Path(args.factory_preflight),
            Path(args.out_dir), html, pricing_snapshot=snapshot,
        )
    print(json.dumps(sanitize_request(summary), ensure_ascii=False, indent=2))
    return 0
