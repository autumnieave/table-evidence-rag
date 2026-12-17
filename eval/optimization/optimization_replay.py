"""运行真实规划器的固定模型/工具回放，检查接线而不生成业务评测成绩。"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
from threading import Barrier, Lock
import time
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import patch

from agents.planner import AgentPlanner
from eval.benchmark_assets import dump_json, file_sha256
from eval.optimization.optimization_prepare import PLANNER_CLASSES, validate_execution_records
from eval.optimization.optimization_retrieval import compare_retrieval_arms
from eval.retrieval.retrieval_routes import deny_network
from memory.conversation import ConversationState
from pipelines.rag_pipeline import RAGPipeline
from prompts.multi_agent import MULTI_AGENT_SUPERVISOR_PROMPT


AGENT_ARMS = {
    "A0": ("handwritten", False, False, False),
    "A1": ("langgraph", False, False, False),
    "A2": ("langgraph", True, False, False),
    "A3": ("langgraph", True, True, False),
    "A4": ("langgraph", True, True, True),
}
SCENARIOS = (
    {"task_id": "SYNTH_RESEARCH", "turns": ["请检索合成样本报告的说明。"], "tools": ["research"]},
    {"task_id": "SYNTH_INDEPENDENT", "turns": ["分别列出财务查询与研报检索的合成样本结果。"],
     "tools": ["financial", "research"]},
    {"task_id": "SYNTH_DEPENDENT", "turns": ["查询合成样本并解释原因。"],
     "tools": ["financial", "research"], "dependent": True},
    {"task_id": "SYNTH_MULTITURN", "turns": ["检索合成样本的第一段。", "继续检索同一样本的第二段。"],
     "tools": ["research"]},
    {"task_id": "SYNTH_TOOL_FAILURE", "turns": ["分别列出财务查询与研报检索的合成样本结果。"],
     "tools": ["financial", "research"], "financial_failure": True},
)


class ScriptedClient:
    """固定回包客户端，保留真实请求消息；所有输出为合成接线数据。"""

    def __init__(self, scenario: dict[str, Any]) -> None:
        self.scenario = scenario
        self.requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: Any) -> Any:
        """按实际规划器接口返回固定计划或终稿；不评判模型选择能力。"""
        self.requests.append(deepcopy(kwargs))
        messages = kwargs["messages"]
        names = self.scenario["tools"]
        final = json.dumps({"content": "合成接线终稿，不是业务答案。", "references": [], "image": []}, ensure_ascii=False)
        tool_calls = None
        if kwargs.get("tools") and messages[-1].get("role") != "tool":
            tool_calls = [
                SimpleNamespace(
                    id=f"synthetic-{index}", type="function",
                    function=SimpleNamespace(
                        name="search_reports" if name == "research" else "query_financial_and_visualize",
                        arguments=json.dumps({"query": self.scenario.get("tool_query", "合成样本说明")}, ensure_ascii=False),
                    ),
                ) for index, name in enumerate(names)
            ]
            final = ""
        elif messages[0]["content"].startswith(MULTI_AGENT_SUPERVISOR_PROMPT):
            final = json.dumps({"tasks": [
                {"agent": name, "query": self.scenario.get("tool_query", "合成样本说明")} for name in names
            ]}, ensure_ascii=False)
        message = SimpleNamespace(content=final, tool_calls=tool_calls)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def replay_agent_case(
    arm: str, scenario: dict[str, Any], capture_factory: Callable[[Any], Any] | None = None,
    *, user_id: str | None = None,
    turn_runner: Callable[[Any, str, list[str]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """经原agent_query和原规划器回放，模型与工具边界固定，保持产品默认值不变。"""
    backend, multi, parallel, reliable = AGENT_ARMS[arm]
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = SimpleNamespace(
        LLM_MODEL="offline-scripted", SUPERVISOR_MODEL="", AGENT_ENABLE_THINKING=False,
        MAX_TOKENS=2048,
        AGENT_PLANNER_BACKEND=backend, AGENT_LANGGRAPH_MULTI_AGENT=multi,
        AGENT_PARALLEL_TOOLS=parallel, AGENT_RELIABILITY_ENABLED=reliable,
        AGENT_LANGGRAPH_CHECKPOINT=True, AGENT_LANGGRAPH_CHECKPOINT_BACKEND="memory",
        AGENT_LANGGRAPH_MAX_HISTORY=40, CONVERSATION_TIMEOUT_SECONDS=1800,
        MEMORY_TTL_SECONDS=3600, QUERY_CACHE_ENABLED=False, SEMANTIC_CACHE_ENABLED=False,
    )
    pipeline.memory_store = None
    pipeline.conversation_state = ConversationState()
    pipeline._langgraph_multi_planner = None
    pipeline._langgraph_planner = None
    client = ScriptedClient(scenario)
    pipeline.llm_generator = SimpleNamespace(client=client)
    pipeline.agent_planner = AgentPlanner(client, pipeline.config, pipeline)
    pipeline._annotate_reference_claims = lambda *args, **kwargs: None
    pipeline._get_stock_vocabulary = lambda: ()
    calls: list[dict[str, Any]] = []
    guard = Lock()
    check_overlap = multi and parallel and len(scenario["tools"]) == 2 and not scenario.get("dependent")
    rendezvous = Barrier(2) if check_overlap else None

    def tool(name: str, query: str, user_id: str) -> dict[str, Any]:
        record = {"tool": name, "query": query, "user_id": user_id, "started": time.perf_counter()}
        with guard:
            calls.append(record)
        if rendezvous is not None:
            rendezvous.wait(timeout=3)
        result: dict[str, Any] = {"content": "合成工具材料。", "image": [], "references": []}
        if name == "financial" and scenario.get("financial_failure"):
            result["execution_error"] = {"version": "financial_execution_error_v1", "stage": "execution"}
            result["content"] = "合成财务查询失败，未取得结果。"
        record["returned_execution_error"] = bool(result.get("execution_error"))
        record["finished"] = time.perf_counter()
        return result

    identity = user_id or f"optimization-mock:{arm}:{scenario['task_id']}"
    pipeline.query = lambda question, **kwargs: tool("research", question, identity)

    def financial(rag: Any, question: str, user_id: str = "default") -> str:
        return json.dumps(tool("financial", question, user_id), ensure_ascii=False)

    record: dict[str, Any] = {
        "task_id": scenario["task_id"], "arm": arm, "user_id": identity,
        "cache_hit": False, "status": "failed", "business_success": None,
        "actual_planner_class": None, "fallback_reason": None,
        "model_calls": 0, "tool_calls": calls, "answers": [],
        "scope": "真实规划器与会话接线，模型/工具/引用标注为固定替身；不是真实业务成绩。",
    }
    planner = None
    capture = capture_factory(pipeline) if capture_factory is not None else None
    try:
        with patch("tools.typo_normalizer.load_company_abbrs_from_config", return_value=[]), patch(
            "agents.planner.call_financial_chatflow", side_effect=financial,
        ), patch("agents.langgraph_planner.call_financial_chatflow", side_effect=financial), (
            capture if capture is not None else nullcontext()
        ):
            planner = pipeline._get_agent_planner()
            record["actual_planner_class"] = type(planner).__name__
            if type(planner).__name__ != PLANNER_CLASSES[arm]:
                raise ValueError("backend_fallback_or_unverified")
            if turn_runner is not None:
                record["answers"] = turn_runner(pipeline, identity, list(scenario["turns"]))
            else:
                for question in scenario["turns"]:
                    record["answers"].append(pipeline.agent_query(question, user_id=identity, verbose=False))
        state = pipeline._load_conversation(identity)
        record.update({
            "status": "completed", "stub_model_calls": len(client.requests),
            "conversation_rounds": len(state.rounds),
            "reliability_observer_executed": bool(state.evidence_observation),
            "history_user_turns": [
                message["content"] for message in state.history if message["role"] == "user"
            ],
            "parallel_overlap_expected": check_overlap,
            "parallel_overlap_observed": any(
                first["started"] < second["finished"] and second["started"] < first["finished"]
                for index, first in enumerate(calls) for second in calls[index + 1:]
                if first["tool"] != second["tool"]
            ),
            "dependency_serial_order_verified": (
                not scenario.get("dependent") or not multi
                or next(item["finished"] for item in calls if item["tool"] == "financial")
                <= next(item["started"] for item in calls if item["tool"] == "research")
            ),
            "second_turn_received_history": len(scenario["turns"]) == 1 or any(
                sum(
                    isinstance(message, dict) and message.get("role") == "user"
                    for message in request["messages"]
                ) >= 2 for request in client.requests
            ),
        })
        if scenario.get("capture_requests"):
            record["forwarded_model_requests"] = deepcopy(client.requests)
    except Exception as exc:
        record["error_type"] = type(exc).__name__
        record["error_message"] = str(exc)
    finally:
        if capture is not None:
            record["runtime_capture"] = capture.snapshot()
        if planner is not None and hasattr(planner, "close"):
            planner.close()
    return record


def run_offline_replay(output: Path) -> dict[str, Any]:
    """联合离线回放，不读取开发/留出答案，拒绝覆盖旧产物。"""
    if output.exists():
        raise ValueError("output_already_exists")
    metadata = {
        "wrong": {"table_id": "synthetic#t1", "entities": ["乙公司"], "fiscal_periods": ["2024"]},
        "right": {"table_id": "synthetic#t2", "entities": ["甲公司"], "fiscal_periods": ["2024"]},
    }
    hits = [
        {"id": identifier, "score": score, "payload": {"content": "合成检索材料"}}
        for identifier, score in (("wrong", 2.0), ("right", 1.0))
    ]

    def search(query: str, allowed: frozenset[str] | None, depth: int) -> list[dict[str, Any]]:
        return [deepcopy(item) for item in hits if allowed is None or item["id"] in allowed][:depth]

    with deny_network() as network_attempts:
        retrieval = compare_retrieval_arms(
            "甲公司2024年", metadata, search, search,
            lambda query, pool: [item["table_id"] for item in reversed(pool)],
        )
        records = [replay_agent_case(arm, scenario) for scenario in SCENARIOS for arm in AGENT_ARMS]
    errors = validate_execution_records(records, records)
    if any(record.get("status") != "completed" for record in records):
        errors.append("synthetic_case_execution_failed")
    for record in records:
        if record.get("status") != "completed":
            continue
        if record["parallel_overlap_expected"] != record["parallel_overlap_observed"]:
            errors.append("parallel_overlap_not_verified")
        if not record["dependency_serial_order_verified"] or not record["second_turn_received_history"]:
            errors.append("dependency_or_history_not_verified")
        if record["reliability_observer_executed"] != (record["arm"] == "A4"):
            errors.append("reliability_observer_not_verified")
    if network_attempts:
        errors.append("unexpected_network_attempt")
    summary = {
        "execution": "offline_scripted_wiring_only", "agent_cases": len(records),
        "actual_planner_classes": sorted({record["actual_planner_class"] for record in records if record["actual_planner_class"]}),
        "errors": sorted(set(errors)), "model_calls": 0, "network_attempts": len(network_attempts),
        "index_mutations": 0, "business_success_rate": None, "ready_for_paid_run": False,
        "remaining_adapters": [
            "全库向量前置过滤与当前R_current阶段轨迹接入。",
            "真实运行供应商次数/费用账本、每组独立计时和最终上下文轨迹。",
            "开发题参考缺口解释与实际在线集合/SQL快照一致性预检，随后联合冻结。",
        ],
    }
    output.mkdir(parents=True)
    dump_json(output / "retrieval_synthetic_trace.json", retrieval)
    dump_json(output / "agent_synthetic_traces.json", {"records": records})
    dump_json(output / "summary.json", summary)
    dump_json(output / "manifest.json", {
        "implementation_sha256": {
            str(path): file_sha256(path) for path in (
                Path(__file__), Path(__file__).with_name("optimization_retrieval.py"),
                Path("src/pipelines/rag_pipeline.py"), Path("src/agents/planner.py"),
                Path("src/agents/langgraph_planner.py"), Path("src/agents/langgraph_multi_agent.py"),
            )
        },
        "files_sha256": {path.name: file_sha256(path) for path in output.glob("*.json")},
        "gold_dataset_read": False, "model_calls": 0,
    })
    return summary


def cmd_optimization_replay(args: argparse.Namespace) -> int:
    """统一离线入口；没有真实运行选项，不继承历史供应商预算。"""
    summary = run_offline_replay(Path(args.out_dir))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(bool(summary["errors"]))
