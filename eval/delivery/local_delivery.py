"""本机交付准备与历史回答SSE回放；不产生新的模型回答。"""

from __future__ import annotations

import argparse
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import patch

from eval.benchmark_assets import file_sha256
from eval.pipeline.pipeline_benchmark import read_json, write_json


CASES = (
    ("single_table", "HOLD01"),
    ("cross_period", "HOLD17"),
    ("multi_turn", "HOLD41"),
    ("insufficient_evidence", "HOLD46"),
)


def prepare_delivery(comparison: Path, output: Path) -> dict[str, Any]:
    """提取四类已有任务及原回答、冻结候选配置和待批准演示范围。"""
    if output.exists():
        raise ValueError("delivery_output_must_be_new")
    qualification_path = comparison / "01_冻结准备/运行资格草案.json"
    scores_path = comparison / "06_人评收口/双组人评与逐题增退.json"
    qualification = read_json(qualification_path)
    scores = read_json(scores_path)
    if not scores.get("all_main_scores_complete") or scores["candidate"] != "F1_reliability":
        raise ValueError("delivery_requires_completed_candidate_human_review")
    bindings = {str(path.resolve()): file_sha256(path) for path in (qualification_path, scores_path)}
    cases = []
    for category, task_id in CASES:
        task = next(item for item in qualification["public_tasks"] if item["task_id"] == task_id)
        paths = list((comparison / "03_批准执行/F0_F1_real/tasks").glob(f"*_{task_id}_F1_reliability.json"))
        if len(paths) != 1:
            raise ValueError("delivery_task_record_not_unique")
        record = read_json(paths[0])
        if (
            record["task_id"] != task_id or record["arm"] != scores["candidate"]
            or record["remaining_turns_not_attempted"] != 0
            or [turn["request"]["question"] for turn in record["turns"]] != task["turns"]
            or any(turn["http_status"] != 200 or turn["error_type"] for turn in record["turns"])
        ):
            raise ValueError("delivery_original_task_mismatch")
        bindings[str(paths[0].resolve())] = file_sha256(paths[0])
        cases.append({
            "category": category, "task_id": task_id, "questions": task["turns"],
            "responses": [turn["response"] for turn in record["turns"]],
            "source_record": str(paths[0].resolve()),
        })
    proposal = {
        "authorization": "local_delivery_sse_20261208",
        "approved": False, "max_cost_cny": 3, "max_provider_requests": 100,
        "api_turns": 6, "endpoint": "/chat/stream", "mode": "agent",
        "task_ids": [task_id for _, task_id in CASES],
        "extra_turn": "清空HOLD41会话后单独再次提交原追问，检查不继承旧公司和年份",
        "automatic_task_retries": 0, "additional_judge_calls": 0,
        "old_budgets_reused": False,
        "stop_at": "六轮完成或任一预算上限；失败保留，不自动扩题或重跑",
    }
    configuration = {
        "comparison_candidate": qualification["arms"]["F1_reliability"],
        "local_process_overrides": {
            "MEMORY_BACKEND": "sqlite",
            "MEMORY_DB_PATH": str((output / "live/chat_memory.db").resolve()),
            "AGENT_LANGGRAPH_CHECKPOINT_BACKEND": "sqlite",
            "AGENT_LANGGRAPH_CHECKPOINT_PATH": str((output / "live/checkpoints.sqlite").resolve()),
            "API_RATE_LIMIT_BACKEND": "memory", "SSE_RESUME_BACKEND": "memory",
            "OBSERVABILITY_LOG_DIR": str((output / "live/logs").resolve()),
        },
        "default_env_changed": False,
        "effective_infrastructure_note": "比较时Redis不可用而回退SQLite/内存；演示显式使用同类本机后端。",
        "live_launch_gate": "新范围批准且安装同范围供应商预算拦截器后才允许启动真实生成",
    }
    write_json(output / "演示任务与历史回答.json", {
        "mode": "saved_answer_replay_not_live_generation",
        "candidate": scores["candidate"], "cases": cases,
        "business_accuracy_not_remeasured": True,
    })
    write_json(output / "F1候选配置.json", configuration)
    write_json(output / "真实SSE演示预算草案.json", proposal)
    result = {
        "status": "offline_prepared_live_not_authorized",
        "original_input_sha256": bindings, "model_calls": 0,
        "cases": len(cases), "saved_answer_turns": sum(len(case["questions"]) for case in cases),
        "proposal": proposal,
    }
    write_json(output / "准备汇总.json", result)
    write_json(output / "manifest.json", {
        "files": {path.name: file_sha256(path) for path in sorted(output.iterdir()) if path.is_file()},
    })
    return result


def load_replay(prepared: Path) -> dict[str, Any]:
    """检查准备产物及原始回答指纹，拒绝把修改后的回答当成原件回放。"""
    manifest = read_json(prepared / "manifest.json")
    for name, digest in manifest["files"].items():
        target = (prepared / name).resolve()
        if not target.is_relative_to(prepared.resolve()) or file_sha256(target) != digest:
            raise ValueError("delivery_prepared_file_changed")
    summary = read_json(prepared / "准备汇总.json")
    for name, digest in summary["original_input_sha256"].items():
        if file_sha256(Path(name)) != digest:
            raise ValueError("delivery_original_file_changed")
    return read_json(prepared / "演示任务与历史回答.json")


class SavedAnswerPipeline:
    """以原始回答替代模型；仅验证真实API/SSE与前端接线，不验证模型状态能力。"""

    query_cache = None
    citation_validator = None

    def __init__(self, fixture: dict[str, Any], requests_path: Path) -> None:
        """接收准备产物及本次回放日志位置，内存会话按身份隔离。"""
        self.cases = fixture["cases"]
        self.requests_path = requests_path
        self.sessions: dict[str, list[str]] = {}

    def build_bm25_index(self) -> None:
        """回放不加载检索库。"""
        return None

    def agent_query(
        self, question: str, user_id: str | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_chunk: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """匹配已有原题并返回原回答；无前序的追问只返回明确标注的合成提示。"""
        history = self.sessions.setdefault(str(user_id), [])
        for case in self.cases:
            for index, expected in enumerate(case["questions"]):
                if question != expected:
                    continue
                orphan = index > 0 and case["questions"][index - 1] not in history
                result = {
                    "content": "【离线回放提示】新会话未提供公司和比较年份，请先补充。",
                    "references": [], "image": [], "route_type": "financial",
                } if orphan else deepcopy(case["responses"][index])
                self.requests_path.parent.mkdir(parents=True, exist_ok=True)
                with self.requests_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({
                        "task_id": case["task_id"], "turn": index + 1,
                        "user_id": user_id, "orphan_followup": orphan,
                        "synthetic_response": orphan, "model_calls": 0,
                    }, ensure_ascii=False) + "\n")
                history.append(question)
                if on_stage:
                    on_stage("query_financial" if result.get("route_type") == "financial" else "search_reports")
                return result
        raise ValueError("离线回放仅接受四类已保存任务，未调用模型")


def serve_replay(prepared: Path, port: int) -> None:
    """仅在本机启动原FastAPI的回放装配，禁止外部HTTP请求。"""
    import uvicorn

    from eval.benchmark_runtime import install_preflight_network_guard

    fixture = load_replay(prepared)
    install_preflight_network_guard()
    pipeline = SavedAnswerPipeline(fixture, prepared / "replay/requests.jsonl")
    config = SimpleNamespace(
        QUERY_CACHE_ENABLED=False, SEMANTIC_CACHE_ENABLED=False,
        API_AUTH_ENABLED=False, API_KEYS="", API_RATE_LIMIT_BACKEND="memory",
        USER_RATE_LIMIT_ENABLED=False, SSE_RESUME_ENABLED=True,
        SSE_RESUME_BACKEND="memory", SSE_RESUME_REDIS_URL="", SSE_RESUME_TTL_SECONDS=1800,
        QDRANT_COLLECTION_NAME="SAVED_ANSWER_REPLAY_NO_VECTOR_SEARCH",
        CITATION_CORPUS_ROOT="__delivery_replay_no_corpus__", CITATION_MATCH_MODE="smart",
        OBSERVABILITY_LOG_ENABLED=False,
    )
    with patch("core.pipeline.get_config", return_value=config), patch("core.pipeline.get_pipeline", return_value=pipeline):
        api = import_module("app.api")

    @api.app.middleware("http")
    async def identify_replay(request: Any, call_next: Any) -> Any:
        """在响应头声明回放身份，防止与真实生成混淆。"""
        response = await call_next(request)
        response.headers["X-Delivery-Mode"] = "saved-answer-replay"
        return response

    uvicorn.run(api.app, host="127.0.0.1", port=port, log_level="warning")


def cmd_local_delivery(args: argparse.Namespace) -> int:
    """统一eval入口：默认只准备资料，回放也不调用外部服务。"""
    if args.action == "prepare":
        result = prepare_delivery(Path(args.comparison_dir).resolve(), Path(args.out_dir).resolve())
        print(json.dumps(result, ensure_ascii=False))
    else:
        serve_replay(Path(args.prepared_dir).resolve(), args.port)
    return 0
