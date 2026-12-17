"""按需证据选择的同版本配对准备；只读预检，不授权或执行付费请求。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from eval.benchmark_assets import file_sha256
from eval.benchmark_runtime import ADAPTIVE_CONFIG_FIELDS
from eval.evidence.evidence_comparison import ROOT, build_preparation, run_live_preflight
from eval.foundation.foundation_execute import implementation_files
from eval.pipeline.pipeline_benchmark import write_json
from eval.pipeline.pipeline_holdout import verify_files


ARMS = ("A0_existing", "A1_adaptive")


def build_adaptive_preparation(
    root: Path, historical_path: Path, pricing_path: Path, config: Any,
) -> dict[str, Any]:
    """复用已核原题与同日价格，只改变按需选择开关；不传金标给推理。"""
    prepared = build_preparation(root, historical_path, pricing_path, config, refresh_dependencies=True)
    adaptive = {name: getattr(config, name) for name in ADAPTIVE_CONFIG_FIELDS}
    if (
        adaptive["ADAPTIVE_EVIDENCE_MODEL"] != "qwen-flash"
        or adaptive["ADAPTIVE_EVIDENCE_MAX_ROUNDS"] != 1
        or adaptive["ADAPTIVE_EVIDENCE_MAX_CANDIDATES"] != 100
        or adaptive["ADAPTIVE_EVIDENCE_MAX_INPUT_CHARS"] != 48000
        or adaptive["ADAPTIVE_EVIDENCE_MAX_CANDIDATE_CHARS"] != 4000
        or adaptive["ADAPTIVE_EVIDENCE_MAX_CONTEXT_CHARS"] != 20000
        or adaptive["ADAPTIVE_EVIDENCE_MAX_SECONDS"] != 90
        or adaptive["ADAPTIVE_EVIDENCE_MAX_OUTPUT_TOKENS"] != 1536
    ):
        raise ValueError("adaptive_comparison_requires_agreed_default_budget")
    prices = prepared["budget_proposal"]["prices_per_million"]
    required_models = {config.LLM_MODEL, config.SUPERVISOR_MODEL, config.AGGREGATOR_MODEL, adaptive["ADAPTIVE_EVIDENCE_MODEL"],
                       config.EMBEDDING_MODEL, config.RERANK_MODEL}
    if required_models - prices.keys():
        raise ValueError("adaptive_comparison_model_price_missing")
    common = {
        **next(iter(prepared["arms"].values())), **adaptive,
        "TABLE_EVIDENCE_REPAIR_ENABLED": True, "EVIDENCE_SELECTION_ENABLED": True,
    }
    prepared.update(
        version="adaptive_evidence_pair_preparation_v1",
        arm_order=list(ARMS),
        arms={arm: {**common, "ADAPTIVE_EVIDENCE_ENABLED": arm == ARMS[1]} for arm in ARMS},
        configuration_differences=["ADAPTIVE_EVIDENCE_ENABLED"],
        evaluation_scope="six_exposed_tasks_same_version_adaptive_selection_regression",
        additional_judge_calls=0,
        selection_judge_budget={
            "maximum_calls_per_rag_tool": 2, "maximum_supplement_retrievals_per_rag_tool": 1,
            "counted_in_shared_provider_budget": True,
            "independent_scoring_judge_calls": 0,
            "agent_tool_call_count_not_assumed_fixed": True,
        },
    )
    prepared["schedule"] = []
    for index, task in enumerate(prepared["public_tasks"]):
        for arm in ARMS if index % 2 == 0 else tuple(reversed(ARMS)):
            prepared["schedule"].append({
                "sequence": len(prepared["schedule"]) + 1, "arm": arm, **task,
                "session_suffix": arm + "-" + task["task_id"],
            })
    prepared["budget_proposal"].update(
        scope="同六题×两组，各一次真实/chat；候选的最多两次判定/每RAG调用及补查均计共享预算，不另调评分judge",
        stop_policy="两组合计保守预留达5元或200次供应商HTTP尝试前阻断新请求；不重试任务，不追加预算",
    )
    prepared["capture_requirements"].extend([
        "按需判定实际输入、原始输出及异常；实际补查轮数、缺项、停止原因及候选与最终引用映射",
        "判定模型usage单列并计共享预算；区分已有候选追加阅读与外部补检索",
    ])
    prepared["scoring_protocol"]["attribution"] = (
        "两组共同开启表头恢复及规则筛选，只切换按需选择；不归因为此前两个修复，不拼接旧答案"
    )
    prepared["scoring_protocol"]["activation"] = (
        "逐题记录是否进入按需流程；确定性与专用旁路题保留为兼容检查，不算已验证按需收益"
    )
    return prepared


def cmd_adaptive_comparison_prepare(args: argparse.Namespace) -> int:
    """生成新预算、固定调度、版本冻结与可选零供应商预检；拒绝覆盖。"""
    from config.rag_config import RAGConfig
    from dotenv import load_dotenv

    output = Path(args.out_dir).resolve()
    if output.exists() or not output.is_relative_to(ROOT):
        raise ValueError("adaptive_comparison_requires_new_workspace_output")
    load_dotenv(ROOT / ".env", override=False)
    config = RAGConfig()
    config.QDRANT_HOST = "127.0.0.1"
    prepared = build_adaptive_preparation(
        ROOT, Path(args.historical_preparation).resolve(), Path(args.pricing_proposal).resolve(), config,
    )
    output.mkdir(parents=True)
    write_json(output / "离线公开调度核对.json", {
        "items": [{
            "sequence": item["sequence"], "arm": item["arm"],
            "request": {"question": item["turns"][0], "mode": "agent",
                        "user_id": "bench-offline-" + item["session_suffix"]},
            "synthetic_mock_only": True, "business_success": None,
        } for item in prepared["schedule"]],
        "model_calls": 0, "http_calls": 0,
    })
    write_json(output / "新预算提案.json", prepared["budget_proposal"])
    preflight: dict[str, Any] = {"status": "not_requested"}
    if args.preflight:
        try:
            preflight = run_live_preflight(prepared, output / "preflight", config)
        except Exception as error:
            preflight = {"status": "blocked_before_paid_execution", "error_type": type(error).__name__}
        write_json(output / "运行预检.json", preflight)
    prepared["implementation_sha256"] = implementation_files()
    for field in ("bound_files_sha256", "source_material_sha256", "dependency_sha256"):
        verify_files(prepared[field], ROOT)
    write_json(output / "运行资格与比较协议.json", prepared)
    write_json(output / "manifest.json", {"files": [
        {"file": str(path.relative_to(output)), "sha256": file_sha256(path)}
        for path in sorted(output.rglob("*")) if path.is_file() and path.suffix not in {".db", ".sqlite3"}
    ]})
    print(json.dumps({
        "status": prepared["status"], "tasks_per_arm": 6, "http_turns_total": 12,
        "preflight": preflight["status"], "model_calls": 0, "paid_execution_authorized": False,
    }, ensure_ascii=False))
    return 1 if preflight["status"] == "blocked_before_paid_execution" else 0
