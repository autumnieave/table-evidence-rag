"""固定工具回放验证真实状态路径；合成通过数不能作为任务成功率。"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.optimization.optimization_replay import SCENARIOS, replay_agent_case, run_offline_replay
from pipelines.rag_pipeline import RAGPipeline


def test_real_planner_replay_checks_parallel_dependency_history_and_reliability(tmp_path: Path) -> None:
    output = tmp_path / "replay"
    result = run_offline_replay(output)
    assert result["errors"] == [] and result["agent_cases"] == 25
    assert result["network_attempts"] == result["model_calls"] == result["index_mutations"] == 0
    assert result["business_success_rate"] is None and result["ready_for_paid_run"] is False
    records = json.loads((output / "agent_synthetic_traces.json").read_text(encoding="utf-8"))["records"]
    assert len({item["user_id"] for item in records}) == 25
    assert all(item["business_success"] is None and item["cache_hit"] is False for item in records)
    assert all(item["reliability_observer_executed"] == (item["arm"] == "A4") for item in records)
    assert all(item["conversation_rounds"] == 2 and item["second_turn_received_history"]
               for item in records if item["task_id"] == "SYNTH_MULTITURN")
    assert all(item["dependency_serial_order_verified"] and not item["parallel_overlap_observed"]
               for item in records if item["task_id"] == "SYNTH_DEPENDENT")
    assert all(item["parallel_overlap_observed"] == (item["arm"] in {"A3", "A4"})
               for item in records if item["task_id"] == "SYNTH_INDEPENDENT")
    failed_tools = [item for item in records if item["task_id"] == "SYNTH_TOOL_FAILURE"]
    assert all(any(call["returned_execution_error"] for call in item["tool_calls"]) for item in failed_tools)


def test_actual_backend_substitution_is_not_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RAGPipeline, "_get_agent_planner", lambda owner: SimpleNamespace())
    record = replay_agent_case("A2", SCENARIOS[0])
    assert record["actual_planner_class"] == "SimpleNamespace"
    assert record["status"] == "failed" and record["error_message"] == "backend_fallback_or_unverified"
    assert record["business_success"] is None


def test_replay_never_overwrites_existing_artifacts(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="output_already_exists"):
        run_offline_replay(tmp_path)
