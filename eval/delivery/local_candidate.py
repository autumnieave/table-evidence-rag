"""A1＋J2本机五类功能验收；准备不调用模型，真实六轮需独立预算批准。"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any
import uuid
from zoneinfo import ZoneInfo

from config.local_profile import LocalLaunch, build_local_launch, environment_value
from eval.benchmark_assets import file_sha256
from eval.optimization.optimization_binding import PRICE_URL, implementation_hashes, parse_official_prices
from eval.pipeline.pipeline_benchmark import read_json, write_json


ROOT = Path(__file__).resolve().parents[2]
AUTHORIZATION = "local_candidate_a1_j2_20261216"
SOURCE_RECHECK_AUTHORIZATION = "local_candidate_source_recheck_20261216"
SOURCE_RECHECK_TASKS = ("NEW01", "NEW09", "NEW35")
SOURCE_RECHECK_LIMITS = {"max_cost_cny": 2, "max_provider_requests": 30}
CATEGORIES = ("single_table", "cross_period_or_table", "sql", "multi_turn", "insufficient_evidence")
LIMITS = {"max_cost_cny": 8, "max_provider_requests": 60}


def candidate_schedule(
    tasks: list[dict[str, Any]], task_ids: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """按原始顺序选各类别首题，保留多轮关系，不依赖历史答案或得分。"""
    selected = []
    if task_ids is None:
        chosen = [next((item for item in tasks if item.get("category") == category), None)
                  for category in CATEGORIES]
    else:
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("candidate_task_identity_reused")
        chosen = [next((item for item in tasks if item.get("task_id") == task_id), None)
                  for task_id in task_ids]
    for task in chosen:
        if task is None or task.get("mode") != "agent":
            raise ValueError("candidate_task_missing")
        category = task.get("category")
        if category not in CATEGORIES:
            raise ValueError("candidate_category_missing")
        turns = task["turns"]
        if len(turns) != (2 if category == "multi_turn" else 1):
            raise ValueError("candidate_turn_count_changed")
        for number, question in enumerate(turns, 1):
            if not isinstance(question, str) or not question.strip():
                raise ValueError("candidate_question_missing")
            selected.append({
                "sequence": len(selected) + 1, "task_id": task["task_id"],
                "category": category, "turn": number, "question": question,
                "session_group": task["task_id"], "reset_followup": False,
            })
    expected_tasks = len(task_ids) if task_ids is not None else 5
    if len({item["task_id"] for item in selected}) != expected_tasks:
        raise ValueError("candidate_task_identity_reused")
    return selected


def candidate_launch(output: Path) -> LocalLaunch:
    """沿用候选业务参数，仅将本轮状态放入独立执行目录。"""
    launch = build_local_launch(ROOT, "a1_j2")
    directory = output.resolve() / "state"
    overrides = {**launch.overrides, **{
        name: str(directory / filename) for name, filename in (
            ("MEMORY_DB_PATH", "chat_memory.db"),
            ("AGENT_LANGGRAPH_CHECKPOINT_PATH", "checkpoints.sqlite"),
            ("QUERY_CACHE_DB", "disabled_query_cache.db"),
            ("OBSERVABILITY_LOG_DIR", "logs"),
        )
    }}
    environment = {
        **launch.environment,
        **{name: environment_value(value) for name, value in overrides.items()},
    }
    playwright = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright"
    browser_root = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local"))) / "ms-playwright"
    browsers = sorted(browser_root.glob(
        "chromium_headless_shell-*/chrome-headless-shell-win64/chrome-headless-shell.exe",
    ))
    if "LOCAL_QA_PLAYWRIGHT" not in environment and playwright.is_dir():
        environment["LOCAL_QA_PLAYWRIGHT"] = str(playwright)
    if "LOCAL_QA_BROWSER" not in environment and browsers:
        environment["LOCAL_QA_BROWSER"] = str(browsers[-1])
    return replace(launch, state_dir=directory, overrides=overrides, environment=environment)


def delivery_implementation_hashes(root: Path = ROOT) -> dict[str, str]:
    """绑定浏览器验收及引用展示实现，避免准备后更换验收门禁。"""
    names = (
        "eval/templates/local_delivery_live_browser.cjs",
        "qa-frontend/src/App.jsx",
        "qa-frontend/src/referenceGroups.js",
    )
    return {
        name: file_sha256(root / name) for name in names
    }


def prepare_candidate(
    binding: Path, output: Path, task_ids: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """冻结公开问题、候选参数及新预算草案；不读取金标或历史回答。"""
    if output.exists() or not output.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("new_workspace_candidate_directory_required")
    protocol_path, binding_path = binding / "protocol.json", binding / "binding.json"
    protocol = read_json(protocol_path)
    if protocol.get("scope") != "joint_holdout_j0_j2_a1_a2_20261216":
        raise ValueError("candidate_public_protocol_required")
    if task_ids is not None and task_ids != SOURCE_RECHECK_TASKS:
        raise ValueError("candidate_source_recheck_task_scope_changed")
    schedule = candidate_schedule(protocol["tasks"], task_ids)
    snapshot = Path(read_json(binding_path)["locations"]["sql_snapshot"])
    source_recheck = task_ids is not None
    authorization = SOURCE_RECHECK_AUTHORIZATION if source_recheck else AUTHORIZATION
    limits = SOURCE_RECHECK_LIMITS if source_recheck else LIMITS
    task_count = len({item["task_id"] for item in schedule})
    proposal = {
        "authorization": authorization, "approved": False, **limits,
        "api_turns": len(schedule), "tasks": task_count,
        "task_ids": list(task_ids) if source_recheck else None,
        "endpoint": "/chat/stream", "mode": "agent",
        "profile": "a1_j2", "automatic_task_retries": 0, "additional_judge_calls": 0,
        "old_budgets_reused": False,
        "stop_at": f"{len(schedule)}轮完成、首次执行错误或任一预算上限；失败原样保留，不自动重跑。",
    }
    prepared = {
        "status": "prepared_pending_new_budget_approval", "schedule": schedule,
        "configuration": build_local_launch(ROOT, "a1_j2").overrides,
        "sql_snapshot": str(snapshot.resolve()), "model_calls": 0,
        "input_sha256": {str(path.resolve()): file_sha256(path) for path in (
            protocol_path, binding_path, snapshot,
        )},
        "implementation_sha256": implementation_hashes(ROOT),
        "delivery_implementation_sha256": delivery_implementation_hashes(ROOT),
        "evaluation_boundary": (
            "只复验既有题的终稿引用与报告来源边界，不属于新留出或统计准确率实验。"
            if source_recheck else "现有题的本机SSE功能验收，非新留出或统计准确率实验。"
        ),
    }
    output.mkdir(parents=True)
    write_json(output / "准备汇总.json", prepared)
    write_json(output / "真实SSE演示预算草案.json", proposal)
    lines = [
        "# A1＋J2本机来源边界复验" if source_recheck else "# A1＋J2本机五类功能验收", "",
        "状态：已准备，尚未运行模型。按既有公开任务ID固定选择，不依据历史回答或评分挑题。",
        f"{task_count}个任务、{len(schedule)}轮真实前端请求；各任务使用独立会话身份。", "",
        "| 场景 | 原题 | 轮次 |", "| --- | --- | --- |",
    ]
    lines.extend(f"| {item['category']} | {item['task_id']} | {item['turn']} |" for item in schedule)
    lines.extend(["", "## 请求原文", ""])
    for item in schedule:
        lines.extend([f"### {item['task_id']} 第{item['turn']}轮", "", item["question"], ""])
    lines.extend([
        "## 验收内容", "",
        "- 真实React前端调用原SSE接口；配置、实际规划器、正常done、缓存关闭与会话身份可核验。",
        "- 研报查数核对原表数值、单位、A/E、来源；跨期核对两期及差额。",
        "- SQL核对取数期间、数据库原值与换算；多轮核对公司、指标与比较基期继承。",
        "- 缺证据题检查是否识别预测不能冒充已审计实际，避免猜测日期或完整披露范围。",
        "- 短引用可打开对应来源；检查答案是否泄漏工具JSON或内部证据ID。",
        "- 业务正确性须执行后对照既有参考及实际工具材料核验，不把HTTP 200当任务成功。",
        "", "## 独立预算与停止条件", "",
        f"草案上限{limits['max_cost_cny']}元、{limits['max_provider_requests']}次供应商HTTP尝试、{len(schedule)}轮；无整题重试、无额外模型评分。",
        "旧账本不复用。正式执行前需独立批准，并重新抓取官方定价页面冻结价格。",
        "本次只准备、检查运行条件及离线验收；没有生成新回答，不改写已冻结成绩。",
    ])
    (output / "00_验收范围与待批准预算.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(output / "manifest.json", {"files": {
        path.name: file_sha256(path) for path in sorted(output.iterdir()) if path.is_file()
    }})
    return {
        "status": prepared["status"], "tasks": task_count, "turns": len(schedule),
        "model_calls": 0, **limits,
    }


def load_candidate(prepared: Path) -> dict[str, Any]:
    """核对准备文件、原输入和实现指纹，拒绝在冻结后悄悄改题或换实现。"""
    for name, digest in read_json(prepared / "manifest.json")["files"].items():
        path = (prepared / name).resolve()
        if not path.is_relative_to(prepared.resolve()) or file_sha256(path) != digest:
            raise ValueError("candidate_prepared_file_changed")
    result = read_json(prepared / "准备汇总.json")
    proposal = read_json(prepared / "真实SSE演示预算草案.json")
    expected_authorization = (
        SOURCE_RECHECK_AUTHORIZATION if proposal.get("task_ids") else AUTHORIZATION
    )
    if proposal.get("authorization") != expected_authorization:
        raise ValueError("candidate_prepared_scope_changed")
    for name, digest in result["input_sha256"].items():
        if file_sha256(Path(name)) != digest:
            raise ValueError("candidate_input_changed")
    if implementation_hashes(ROOT) != result["implementation_sha256"]:
        raise ValueError("candidate_implementation_changed")
    if delivery_implementation_hashes(ROOT) != result["delivery_implementation_sha256"]:
        raise ValueError("candidate_delivery_implementation_changed")
    return result


def authorize_candidate(prepared: Path, output: Path, approval_text: str) -> dict[str, Any]:
    """取得本范围明确批准后冻结独立账本；批准前不访问供应商或创建执行目录。"""
    if approval_text != "批准":
        raise ValueError("candidate_new_budget_approval_required")
    frozen = load_candidate(prepared)
    proposal_path = prepared / "真实SSE演示预算草案.json"
    proposal = read_json(proposal_path)
    source_recheck = proposal.get("authorization") == SOURCE_RECHECK_AUTHORIZATION
    limits = SOURCE_RECHECK_LIMITS if source_recheck else LIMITS
    if (
        proposal.get("authorization") not in {AUTHORIZATION, SOURCE_RECHECK_AUTHORIZATION}
        or proposal.get("approved") is not False
        or any(proposal.get(name) != value for name, value in limits.items())
        or proposal.get("api_turns") != len(frozen["schedule"])
        or proposal.get("tasks") != len({item["task_id"] for item in frozen["schedule"]})
        or source_recheck and proposal.get("task_ids") != list(SOURCE_RECHECK_TASKS)
        or not source_recheck and len(frozen["schedule"]) != 6
        or proposal.get("old_budgets_reused") is not False
        or proposal.get("automatic_task_retries") != 0 or proposal.get("additional_judge_calls") != 0
        or len(frozen["schedule"]) != (3 if source_recheck else 6)
    ):
        raise ValueError("candidate_budget_proposal_changed")
    if output.exists() or not output.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("new_workspace_candidate_execution_required")
    import requests

    response = requests.get(PRICE_URL, timeout=30)
    response.raise_for_status()
    prices = parse_official_prices(response.content)
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    prices["checked_at"] = now.isoformat()
    launch = candidate_launch(output)
    if any(
        launch.overrides[name] != value for name, value in frozen["configuration"].items()
        if name not in {"MEMORY_DB_PATH", "AGENT_LANGGRAPH_CHECKPOINT_PATH",
                        "QUERY_CACHE_DB", "OBSERVABILITY_LOG_DIR"}
    ):
        raise ValueError("candidate_profile_changed")
    approval = {
        "authorization": proposal["authorization"], "approved": True, "approval_text": approval_text,
        "approval_date": now.date().isoformat(), "schedule": frozen["schedule"],
        "configuration": launch.overrides, "implementation_sha256": frozen["implementation_sha256"],
        "delivery_implementation_sha256": frozen["delivery_implementation_sha256"],
        "proposal_sha256": file_sha256(proposal_path),
        "prepared_manifest_sha256": file_sha256(prepared / "manifest.json"),
        "sql_snapshot": frozen["sql_snapshot"], "snapshot_sha256": file_sha256(Path(frozen["sql_snapshot"])),
        "default_env_sha256": file_sha256(ROOT / ".env"),
        "frontend_env_sha256": file_sha256(ROOT / "qa-frontend/.env"),
        "old_budget_reused": False, "answers_or_gold_in_schedule": False,
        "database_writes_allowed": False, "index_writes_allowed": False,
    }
    output.mkdir(parents=True)
    (output / "official_pricing.html").write_bytes(response.content)
    write_json(output / "prices.json", prices)
    write_json(output / "批准与执行冻结.json", approval)
    budget = {
        "authorization": proposal["authorization"], "approved": True, "approval_text": approval_text,
        "approval_date": now.date().isoformat(), **limits,
        "region": "cn-beijing", "provider_host": "dashscope.aliyuncs.com",
        "price_source": prices["source"], "checked_at": now.date().isoformat(),
        "prices_per_million": {
            name: value["conservative_per_million"] for name, value in prices["models"].items()
        },
        "proposal_sha256": file_sha256(proposal_path),
        "execution_binding_sha256": file_sha256(output / "批准与执行冻结.json"),
        "shared_ledger": str((output / "shared_budget.sqlite3").resolve()),
        "capture_provider_body": True,
    }
    from eval.benchmark_budget import validate_foundation_budget

    validate_foundation_budget(budget)
    write_json(output / "budget.json", budget)
    return approval


def install_candidate_identity(app: Any) -> str:
    """为一次验收生成ASCII身份并注册响应头，避免中文路径导致HTTP编码失败。"""
    runtime_id = uuid.uuid4().hex

    @app.middleware("http")
    async def identify_runtime(request: Any, call_next: Any) -> Any:
        """仅给本轮进程加身份响应头，不把验收信息写入模型上下文。"""
        response = await call_next(request)
        response.headers["X-Benchmark-Runtime"] = runtime_id
        return response

    return runtime_id


def serve_candidate(output: Path) -> None:
    """在独立进程给原本机入口挂载预算、轨迹及冻结请求边界，不替换业务工具。"""
    from eval.benchmark_budget import ProviderMeter
    from eval.benchmark_runtime import install_runtime_capture, verify_live_snapshot
    from eval.delivery.local_delivery_live import install_delivery_guard
    from app.local_runtime import serve_backend

    budget = read_json(output / "budget.json")
    approval_path = output / "批准与执行冻结.json"
    if budget["execution_binding_sha256"] != file_sha256(approval_path):
        raise ValueError("candidate_approval_binding_changed")
    approval = read_json(approval_path)
    if implementation_hashes(ROOT) != approval["implementation_sha256"]:
        raise ValueError("candidate_execution_implementation_changed")
    if delivery_implementation_hashes(ROOT) != approval["delivery_implementation_sha256"]:
        raise ValueError("candidate_execution_delivery_implementation_changed")
    launch = candidate_launch(output)
    if launch.overrides != approval["configuration"]:
        raise ValueError("candidate_execution_configuration_changed")
    os.environ.update(launch.environment)
    ProviderMeter(budget, output / "capture/provider_usage").install()
    from app import api

    proof = verify_live_snapshot(api.config, Path(approval["sql_snapshot"]))
    if not proof["verified"]:
        raise ValueError("candidate_readonly_snapshot_changed")
    install_delivery_guard(api.app, output)
    install_runtime_capture(api.pipeline, output / "capture")
    runtime_id = install_candidate_identity(api.app)
    write_json(output / "runtime.json", {
        "runtime_id": runtime_id,
        "selected_config": {name: getattr(api.config, name) for name in launch.overrides},
        "agent_config": {}, "evidence_config": {}, "adaptive_config": {},
    })
    serve_backend(launch)


def cmd_local_candidate(args: argparse.Namespace) -> int:
    """统一eval入口：默认仅准备；执行需显式run及本范围批准文本。"""
    if args.action in {"prepare", "prepare-source-recheck"}:
        task_ids = getattr(args, "source_recheck_task_ids", None)
        result = prepare_candidate(
            Path(args.binding_dir).resolve(), Path(args.out_dir).resolve(), task_ids=task_ids,
        )
    elif args.action == "serve-candidate":
        serve_candidate(Path(args.out_dir).resolve())
        return 0
    elif not args.run:
        proposal = read_json(Path(args.prepared_dir) / "真实SSE演示预算草案.json")
        result = {
            "executed": False, "model_calls": 0,
            "max_cost_cny": proposal["max_cost_cny"],
            "max_provider_requests": proposal["max_provider_requests"],
            "turns": proposal["api_turns"],
        }
    else:
        from eval.delivery.local_delivery_live import execute_delivery

        result = execute_delivery(
            Path(args.prepared_dir).resolve(), Path(args.out_dir).resolve(),
            approval_text=args.approval_text,
        )
    print(json.dumps(result, ensure_ascii=False))
    return 2 if result.get("failure") else 0
