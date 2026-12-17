"""J2与实际Agent规划器的合成离线接线验收，不读取题集或调用供应商。"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from core.table_evidence import restore_table_evidence
from eval.benchmark_assets import dump_json, file_sha256
from eval.optimization.optimization_replay import replay_agent_case
from eval.optimization.optimization_runtime_replay import mock_pipeline
from eval.optimization.optimization_schedule import build_independent_schedule, execute_pipeline_task
from eval.retrieval.retrieval_routes import deny_network
from pipelines.rag_pipeline import RAGPipeline
from prompts.multi_agent import MULTI_AGENT_AGGREGATOR_PROMPT
from utils.observability import get_trace


SYNTHETIC_TABLE = (
    "图表1：合成公司估值\n<table><tr><td>指标</td><td>2024A</td><td>2025E</td></tr>"
    "<tr><td>市盈率(倍)</td><td>12.34</td><td>11.11</td></tr>"
    "<tr><td>市净率(倍)</td><td>2.34</td><td>2.11</td></tr>"
    "<tr><td>净利率(%)</td><td>27.8</td><td>28.9</td></tr></table>"
)


def replay_joint_case(arm: str, branch: str) -> dict[str, Any]:
    """运行实际query和Agent，检索、SQL及模型返回使用合成替身；记录真正转发的材料。"""
    if arm not in {"A1", "A2"} or branch not in {"generation", "direct", "mixed", "multiturn"}:
        raise ValueError("unsupported_joint_replay")
    direct = branch == "direct"
    metric = "净利率" if direct else "市净率"
    query = f"合成公司2024年{metric}是多少"
    turns = [query]
    if branch == "mixed":
        turns = [query + "，并列出财务工具结果。"]
    elif branch == "multiturn":
        turns.append(query + "，继续保留原始列名及单位。")
    scenario = {
        "task_id": f"SYNTH_JOINT_{branch}", "turns": turns, "tool_query": query,
        "tools": ["financial", "research"] if branch == "mixed" else ["research"],
        "capture_requests": True,
    }
    public = [{
        "task_id": scenario["task_id"], "turns": turns, "category": "synthetic",
        "mode": "agent", "endpoint": "/chat",
    }]
    item = build_independent_schedule(public, (arm,), family="agent", run_id=f"joint-{branch}")[0]
    anchor = (
        "指标: 净利率(%); 2024A: 27.8; 2025E: 28.9" if direct
        else "指标: 市盈率(倍); 2024A: 12.34; 2025E: 11.11"
    )
    hits = restore_table_evidence([{
        "id": 1, "score": 0.9, "payload": {
            "source": "合成公司.md", "file_path": "合成公司.md", "stockName": "合成公司",
            "parent_id": "合成公司.md_tables", "is_table_row": True, "content": anchor,
        },
    }], lambda source: SYNTHETIC_TABLE)
    original_hits = deepcopy(hits)
    observations: list[dict[str, Any]] = []
    outcome: dict[str, Any] = {}

    def observe(stage: str) -> None:
        trace = get_trace()
        observations.append({
            "stage": stage, "trace_id": trace.trace_id if trace else None,
            "scope": deepcopy(trace.extra) if trace else None,
        })

    def run_turns(pipeline: Any, identity: str, questions: list[str]) -> list[dict[str, Any]]:
        ranker = SimpleNamespace(rerank=lambda **kwargs: [{"index": 0, "relevance_score": 0.9}])
        fixture, _ = mock_pipeline(ranker)
        for name, value in vars(fixture.config).items():
            setattr(pipeline.config, name, value)
        for name, value in vars(fixture).items():
            if name != "config":
                setattr(pipeline, name, value)
        pipeline.config.TABLE_EVIDENCE_REPAIR_ENABLED = True
        pipeline.config.TABLE_REQUIRED_FACTS_ENABLED = True
        pipeline.config.TABLE_QUERY_ROWS_ENABLED = True
        pipeline.config.AGENT_TOOL_PAYLOAD_COMPACT = True
        pipeline._get_retriever = lambda: SimpleNamespace(retrieve=lambda *args, **kwargs: deepcopy(hits))
        original_filter = pipeline._parse_filters_with_llm
        original_reference = RAGPipeline._build_reference_for_doc.__get__(pipeline)

        def parse_filters(question: str) -> Any:
            observe("background_filter")
            return original_filter(question)

        def build_reference(*args: Any, **kwargs: Any) -> dict[str, Any]:
            observe("reference_worker")
            return original_reference(*args, **kwargs)

        pipeline._parse_filters_with_llm = parse_filters
        pipeline._build_reference_for_doc = build_reference
        pipeline.generator = SimpleNamespace(
            generate=lambda **kwargs: "合成说明：2024A市净率为2.34倍，预测列为2025E。"
        )
        pipeline.query = RAGPipeline.query.__get__(pipeline)
        with patch("pipelines.rag_pipeline.read_unique_source", return_value=SYNTHETIC_TABLE):
            outcome.update(execute_pipeline_task(pipeline, item, {}))
        return [turn["result"] for turn in outcome["turns"]]

    wiring = replay_agent_case(
        arm, scenario, user_id=item["user_id"], turn_runner=run_turns,
    )
    capture = outcome.get("runtime_capture", {})
    events = capture.get("events", [])
    generated = [event for event in events if event["stage"] == "generator.generate"]
    research_outputs = [
        event["output"] for event in events
        if event["stage"] == "query" and event["status"] == "completed"
    ]
    requests = wiring.get("forwarded_model_requests", [])
    tool_material = [
        message["content"] for request in requests for message in request["messages"]
        if message.get("role") == "tool"
    ]
    aggregate_material = [
        request["messages"][1]["content"] for request in requests
        if str(request["messages"][0].get("content") or "").startswith(MULTI_AGENT_AGGREGATOR_PROMPT)
    ]
    materials = tool_material if arm == "A1" else aggregate_material
    errors = []
    if wiring["status"] != "completed" or outcome.get("status") != "completed":
        errors.append("joint_execution_failed")
    if len(research_outputs) != len(turns) or len(generated) != (0 if direct else len(turns)):
        errors.append("actual_query_branch_not_verified")
    expected = ("净利率", "27.8", "2024A", "%") if direct else ("市净率", "2.34", "2024A", "倍")
    if not all(all(token in json.dumps(raw, ensure_ascii=False) for token in expected) for raw in research_outputs):
        errors.append("research_tool_fact_not_delivered")
    if arm == "A2" and branch != "mixed":
        if aggregate_material or not all(
            "".join(raw["content"].split()) in "".join(turn["result"]["content"].split())
            for raw, turn in zip(research_outputs, outcome.get("turns", []))
        ):
            errors.append("single_subtask_direct_path_not_verified")
    elif not materials or not all(any(token in material for material in materials) for token in expected):
        errors.append("actual_model_material_not_verified")
    for event in generated:
        if not all(token in json.dumps(event["input"], ensure_ascii=False) for token in expected):
            errors.append("generator_missing_selected_fact")
    for raw in research_outputs:
        refs = raw.get("references") or []
        if not refs or any(ref.get("paper_path") != "合成公司.md" or not ref.get("source_table_binding") for ref in refs):
            errors.append("original_source_binding_not_verified")
    if hits != original_hits:
        errors.append("input_fixture_mutated")
    for observed in observations:
        scope = observed.get("scope") or {}
        if scope.get("task_id") != item["task_id"] or scope.get("arm") != arm or scope.get("phase") != "turn":
            errors.append("thread_request_scope_missing_or_wrong")
    if len(observations) != len(turns) * 2:
        errors.append("thread_boundary_not_observed")
    return {
        "arm": arm, "branch": branch, "errors": sorted(set(errors)),
        "wiring": wiring, "actual_execution": outcome, "thread_observations": observations,
        "actual_model_material": materials, "actual_generator_calls": len(generated),
        "source_input_unchanged": hits == original_hits,
    }


def run_joint_wiring_replay(output: Path) -> dict[str, Any]:
    """八条合成路径覆盖单／多Agent、生成／直返、混合及多轮；不打开真实问题或金标。"""
    if output.exists():
        raise ValueError("output_already_exists")
    with deny_network() as attempts:
        records = [
            replay_joint_case(arm, branch)
            for branch in ("generation", "direct", "mixed", "multiturn") for arm in ("A1", "A2")
        ]
    summary = {
        "execution": "offline_synthetic_actual_query_and_planners",
        "cases": len(records), "errors": sorted({error for row in records for error in row["errors"]}),
        "network_attempts": len(attempts), "real_provider_attempts": 0,
        "heldout_or_gold_read": False, "default_changed": False,
        "business_accuracy": None, "ready_for_paid_run": False,
    }
    if attempts:
        summary["errors"].append("unexpected_network_attempt")
    output.mkdir(parents=True)
    dump_json(output / "records.json", records)
    dump_json(output / "summary.json", summary)
    dump_json(output / "manifest.json", {
        "implementation_sha256": {
            str(path): file_sha256(path) for path in (
                Path(__file__), Path("eval/optimization/optimization_replay.py"), Path("eval/optimization/optimization_schedule.py"),
                Path("src/pipelines/rag_pipeline.py"), Path("src/agents/tool_payload.py"),
                Path("src/agents/langgraph_planner.py"), Path("src/agents/langgraph_multi_agent.py"),
                Path("src/tools/native_financial.py"), Path("eval/benchmark_budget.py"),
                Path("eval/optimization/optimization_budget.py"),
                Path("eval/provider_capture.py"),
            )
        },
        "files_sha256": {path.name: file_sha256(path) for path in output.glob("*.json")},
        "heldout_or_gold_read": False, "real_provider_attempts": 0,
    })
    return summary


def cmd_optimization_joint_replay(args: argparse.Namespace) -> int:
    """统一eval入口，仅离线合成接线，不提供live选项。"""
    summary = run_joint_wiring_replay(Path(args.out_dir))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(bool(summary["errors"]))
