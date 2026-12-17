"""独立组别的调用公平性、多轮状态、失败分母与预算停止回归。"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from eval.benchmark_budget import ProviderBudgetExceeded
from eval.optimization.optimization_replay import SCENARIOS, replay_agent_case
from eval.optimization.optimization_retrieval import execute_retrieval_arm
from eval.optimization.optimization_runtime_replay import mock_pipeline
from eval.optimization.optimization_schedule import (
    build_independent_schedule, execute_isolated_pipeline_task, execute_pipeline_task,
    isolated_pipeline_config, run_independent_schedule, validate_independent_records,
)
from eval.optimization.optimization_schedule_replay import run_schedule_replay


def tasks() -> list[dict]:
    """返回只含公开查询的三道合成输入。"""
    return [{"task_id": f"SYNTH{index}", "query": f"甲公司2024年合成指标{index}"} for index in range(3)]


def schedule() -> list[dict]:
    """返回无需真实模型的单组调度。"""
    return build_independent_schedule(tasks(), ("R0",), family="retrieval", run_id="test")


def traces(output: Path) -> list[dict]:
    """读取逐任务终态原件。"""
    return [json.loads(line) for line in (output / "traces.jsonl").read_text(encoding="utf-8").splitlines()]


def test_schedule_rotates_first_group_reproducibly_and_isolates_batches() -> None:
    arms = ("R0", "R1", "R2")
    first = build_independent_schedule(tasks(), arms, family="retrieval", run_id="first")
    second = build_independent_schedule(tasks(), arms, family="retrieval", run_id="second")
    assert first == build_independent_schedule(tasks(), arms, family="retrieval", run_id="first")
    assert len({item["arm"] for item in first[::3]}) == 3
    assert len({item["user_id"] for item in first + second}) == 18
    assert len({item["state_namespace"] for item in first + second}) == 18


@pytest.mark.parametrize("change", [
    {"gold_tables": ["private"]}, {"source_scope": "private"}, {"query": ""},
])
def test_retrieval_schedule_rejects_private_fields_and_invalid_query(change: dict) -> None:
    with pytest.raises(ValueError, match="invalid_public"):
        build_independent_schedule([{**tasks()[0], **change}], ("R0",), family="retrieval", run_id="test")


def test_schedule_rejects_duplicate_tasks_mixed_families_and_unsafe_run_id() -> None:
    with pytest.raises(ValueError):
        build_independent_schedule([tasks()[0], tasks()[0]], ("R0",), family="retrieval", run_id="test")
    with pytest.raises(ValueError):
        build_independent_schedule(tasks(), ("R0", "A1"), family="retrieval", run_id="test")
    with pytest.raises(ValueError):
        build_independent_schedule(tasks(), ("R0",), family="retrieval", run_id="../outside")


def test_independent_retrieval_only_invokes_its_own_routes_and_never_reuses_results() -> None:
    hits = [{"id": "1", "score": 0.9, "payload": {"content": "合成原行"}}]
    dense, sparse = Mock(return_value=hits), Mock(return_value=hits)
    rerank = Mock(side_effect=lambda query, pool: [item["table_id"] for item in pool])
    metadata = {"1": {"table_id": "report#t1", "entities": ["甲公司"], "fiscal_periods": ["2024"]}}
    results = {}
    for arm in ("R0", "R1", "R2", "R3", "R4"):
        dense.reset_mock()
        sparse.reset_mock()
        rerank.reset_mock()
        results[arm] = execute_retrieval_arm(arm, "甲公司2024年", metadata, dense, sparse, rerank)
        assert sparse.call_count == int(arm != "R0")
        assert dense.call_count == int(arm != "R1")
        assert rerank.call_count == int(arm == "R4")
        assert results[arm]["shared_results_used"] is False
    assert results["R3"]["input_pool_sha256"] == results["R4"]["input_pool_sha256"]
    assert dense.call_args.args[1] == frozenset({"1"})


def test_isolated_config_preserves_product_settings_and_separates_files(tmp_path: Path) -> None:
    base = SimpleNamespace(
        QUERY_CACHE_ENABLED=True, SEMANTIC_CACHE_ENABLED=True, MEMORY_BACKEND="sqlite",
        AGENT_LANGGRAPH_CHECKPOINT_BACKEND="redis", LLM_MODEL="same-model",
    )
    configs = [isolated_pipeline_config(base, arm, tmp_path / arm) for arm in ("A1", "A3")]
    assert base.QUERY_CACHE_ENABLED is True and not hasattr(base, "MEMORY_DB_PATH")
    assert configs[0].MEMORY_DB_PATH != configs[1].MEMORY_DB_PATH
    assert configs[0].AGENT_LANGGRAPH_CHECKPOINT_PATH != configs[1].AGENT_LANGGRAPH_CHECKPOINT_PATH
    assert all(
        config.LLM_MODEL == "same-model" and config.AGENT_LANGGRAPH_CHECKPOINT_BACKEND == "redis"
        and config.QUERY_CACHE_ENABLED is False and config.SEMANTIC_CACHE_ENABLED is False
        for config in configs
    )


def test_task_factory_receives_isolated_config_and_closes_resources_on_failure(tmp_path: Path) -> None:
    pipeline, metadata = mock_pipeline(SimpleNamespace(rerank=lambda **kwargs: []))
    pipeline.query = Mock(side_effect=TimeoutError("fixture"))
    resource = SimpleNamespace(close=Mock())
    pipeline.agent_planner = pipeline.memory_store = resource
    base = pipeline.config
    item = build_independent_schedule(tasks()[:1], ("R_current",), family="retrieval", run_id="close")[0]

    def factory(config: object) -> object:
        assert config is not base
        pipeline.config = config
        return pipeline

    result = execute_isolated_pipeline_task(base, factory, item, tmp_path / "state", metadata)
    assert result["status"] == "failed"
    assert result["remaining_turns_not_attempted"] == 0
    resource.close.assert_called_once()


def test_task_cleanup_failure_is_reported_and_other_clients_are_closed(tmp_path: Path) -> None:
    pipeline, metadata = mock_pipeline(SimpleNamespace(rerank=lambda **kwargs: []))
    pipeline.query = Mock(side_effect=TimeoutError("fixture"))
    pipeline.memory_store = SimpleNamespace(close=Mock(side_effect=RuntimeError("secret")))
    client = SimpleNamespace(close=Mock())
    pipeline.llm_generator = SimpleNamespace(client=client)
    item = build_independent_schedule(tasks()[:1], ("R_current",), family="retrieval", run_id="cleanup")[0]

    def factory(config: object) -> object:
        pipeline.config = config
        return pipeline

    result = execute_isolated_pipeline_task(pipeline.config, factory, item, tmp_path / "state", metadata)
    assert result["status"] == "failed" and result["turns"][0]["error_type"] == "TimeoutError"
    assert result["cleanup_errors"] == [{"resource": "memory_store", "error_type": "RuntimeError"}]
    client.close.assert_called_once()


def test_pipeline_budget_exception_keeps_partial_turn_and_stops_batch(tmp_path: Path) -> None:
    items = build_independent_schedule(tasks(), ("R_current",), family="retrieval", run_id="budget")

    def execute(item: dict, directory: Path) -> dict:
        pipeline, metadata = mock_pipeline(SimpleNamespace(rerank=lambda **kwargs: []))
        pipeline.query = Mock(side_effect=ProviderBudgetExceeded("fixture"))
        return execute_pipeline_task(pipeline, item, metadata)

    output = tmp_path / "run"
    result = run_independent_schedule(items, execute, output)
    assert (result["failed"], result["budget_not_started"]) == (1, 2)
    first = traces(output)[0]["result"]
    assert first["budget_exhausted"] is True and len(first["turns"]) == 1
    assert first["turns"][0]["error_type"] == "ProviderBudgetExceeded"
    assert first["runtime_capture"]["events"][0]["status"] == "failed"


def test_independent_rerank_still_rejects_changed_pool() -> None:
    search = lambda *args: [{"id": "1", "score": 0.8, "payload": {"content": "行"}}]
    with pytest.raises(ValueError, match="reranker_changed_same_candidate_pool"):
        execute_retrieval_arm(
            "R4", "问题", {"1": {"table_id": "report#t1"}}, search, search,
            lambda query, pool: ["injected"],
        )


def test_scheduler_preserves_failed_task_and_continues_without_retry(tmp_path: Path) -> None:
    invoked = []

    def execute(item: dict, directory: Path) -> dict:
        assert directory.is_dir() and directory.is_relative_to(tmp_path)
        invoked.append(item["task_id"])
        if len(invoked) == 1:
            raise TimeoutError("synthetic")
        return {"status": "completed"}

    output = tmp_path / "run"
    result = run_independent_schedule(schedule(), execute, output)
    assert invoked == [item["task_id"] for item in schedule()]
    assert (result["failed"], result["completed"], result["planned_task_runs"]) == (1, 2, 3)
    records = traces(output)
    assert records[0]["error_type"] == "TimeoutError"
    assert all(record["elapsed_seconds"] >= 0 for record in records)
    assert result["business_success_rate"] is result["latency_p95_seconds"] is None
    assert len((output / "events.jsonl").read_text(encoding="utf-8").splitlines()) == 6


@pytest.mark.parametrize("budget_error", [
    ProviderBudgetExceeded("stop"), ValueError("insufficient_budget_for_next_task"),
])
def test_pre_task_budget_exhaustion_preserves_unstarted_denominator(
    tmp_path: Path, budget_error: Exception,
) -> None:
    execute = Mock()
    headroom = Mock(side_effect=budget_error)
    result = run_independent_schedule(schedule(), execute, tmp_path / "run", check_headroom=headroom)
    assert result["budget_not_started"] == 3 and result["failed"] == 0
    execute.assert_not_called()
    assert headroom.call_count == 1
    assert all(record["elapsed_seconds"] is None for record in traces(tmp_path / "run"))


def test_mid_task_budget_failure_retains_first_attempt_and_stops_later_tasks(tmp_path: Path) -> None:
    execute = Mock(side_effect=ProviderBudgetExceeded("during_call"))
    output = tmp_path / "run"
    result = run_independent_schedule(schedule(), execute, output)
    assert (result["failed"], result["budget_not_started"]) == (1, 2)
    assert execute.call_count == 1
    assert traces(output)[0]["elapsed_seconds"] is not None


def test_scheduler_rejects_duplicate_schedule_and_existing_output_before_execution(tmp_path: Path) -> None:
    execute = Mock()
    items = schedule()
    items[1]["user_id"] = items[0]["user_id"]
    with pytest.raises(ValueError, match="invalid_or_duplicate"):
        run_independent_schedule(items, execute, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    with pytest.raises(ValueError, match="output_already_exists"):
        run_independent_schedule(schedule(), execute, tmp_path)
    execute.assert_not_called()


def test_incomplete_duplicate_and_identity_changed_records_fail_validation() -> None:
    items = schedule()
    record = {
        **{name: items[0][name] for name in ("sequence", "task_id", "arm", "user_id", "state_namespace")},
        "status": "failed", "result": None,
    }
    changed = {**record, "user_id": "someone-else"}
    assert validate_independent_records(items, [changed, changed]) == [
        "duplicate_record", "missing_record", "record_identity_or_order_mismatch",
    ]


def test_independently_rerun_r3_r4_pool_drift_is_visible_and_blocks_comparison(tmp_path: Path) -> None:
    items = build_independent_schedule(tasks()[:1], ("R3", "R4"), family="retrieval", run_id="drift")
    result = run_independent_schedule(
        items, lambda item, directory: {"status": "completed", "input_pool_sha256": item["arm"]},
        tmp_path / "drift",
    )
    assert result["errors"] == ["independent_r3_r4_candidate_pool_drift"]
    assert result["completed"] == 2


def test_current_product_cache_must_be_explicitly_off_and_hit_cannot_pass() -> None:
    pipeline, metadata = mock_pipeline(SimpleNamespace(rerank=lambda **kwargs: []))
    item = build_independent_schedule(tasks()[:1], ("R_current",), family="retrieval", run_id="cache")[0]
    pipeline.config.QUERY_CACHE_ENABLED = True
    with pytest.raises(ValueError, match="cache_not_verified"):
        execute_pipeline_task(pipeline, item, metadata)
    pipeline.config.QUERY_CACHE_ENABLED = False
    pipeline.query = lambda *args, **kwargs: {"content": "cached", "cache_hit": True}
    result = execute_pipeline_task(pipeline, item, metadata)
    assert result["status"] == "failed" and result["cache_hit"] is True
    assert result["turns"][0]["status"] == "failed"


def test_multiturn_uses_same_real_pipeline_and_identity_with_per_turn_traces() -> None:
    scenario = SCENARIOS[3]
    public = [{
        "task_id": scenario["task_id"], "category": "synthetic", "turns": scenario["turns"],
        "mode": "agent", "endpoint": "/chat",
    }]
    item = build_independent_schedule(public, ("A1",), family="agent", run_id="multiturn")[0]
    observed = {}

    def turns(pipeline: object, identity: str, questions: list[str]) -> list[dict]:
        observed.update(execute_pipeline_task(pipeline, item, {}))
        return [turn["result"] for turn in observed["turns"]]

    wiring = replay_agent_case("A1", scenario, user_id=item["user_id"], turn_runner=turns)
    assert wiring["status"] == observed["status"] == "completed"
    assert wiring["conversation_rounds"] == 2 and wiring["second_turn_received_history"]
    assert len({turn["trace_id"] for turn in observed["turns"]}) == 2
    assert {turn["request"]["user_id"] for turn in observed["turns"]} == {item["user_id"]}
    assert all(turn["elapsed_seconds"] >= 0 for turn in observed["turns"])


def test_offline_scheduler_runs_original_entrypoints_and_all_groups_without_network(tmp_path: Path) -> None:
    result = run_schedule_replay(tmp_path / "run")
    assert result["errors"] == []
    assert result["retrieval_task_runs"] == 30 and result["agent_task_runs"] == 25
    assert result["retrieval_provider_calls"] == 40
    assert result["real_provider_attempts"] == result["network_attempts"] == 0
    assert result["latency_p95_seconds"] is result["business_success_rate"] is None
    with pytest.raises(ValueError, match="output_already_exists"):
        run_schedule_replay(tmp_path / "run")
