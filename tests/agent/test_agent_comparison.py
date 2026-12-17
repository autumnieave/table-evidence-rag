"""同版本双组比较的离线资格与调度回归。"""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from eval.agent.agent_comparison import ARMS, FINAL_ARMS, FINAL_VERSION, paired_schedule, prepare_comparison, replay_schedule
from eval.agent.agent_protocol import agent_public_tasks, build_agent_protocol
from eval.benchmark_assets import file_sha256
from eval.benchmark_runtime import ADAPTIVE_CONFIG_FIELDS, EVIDENCE_CONFIG_FIELDS


def dataset() -> dict[str, Any]:
    """构造与既有分层数量一致、包含私有参考的纯离线任务。"""
    tasks = []
    for category, count in (("single_table", 15), ("cross_period_or_table", 15), ("sql", 5),
                            ("mixed_tools", 5), ("multi_turn", 5), ("insufficient_evidence", 15)):
        for number in range(count):
            tasks.append({
                "task_id": f"HOLD{len(tasks) + 1:02d}", "category": category, "split": "holdout",
                "mode": "rag", "endpoint": "/chat", "turns": [f"公开问题{len(tasks)}"]
                + (["继承上一轮"] if category == "multi_turn" else []),
                "answerable": category != "insufficient_evidence", "facts": ["PRIVATE_GOLD"],
            })
    return {"items": tasks}


def write(path: Path, value: Any) -> None:
    """保存临时测试输入。"""
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


@pytest.mark.parametrize("arms", [ARMS, FINAL_ARMS])
def test_schedule_has_130_turns_alternating_groups_and_no_gold(arms: tuple[str, str]) -> None:
    inputs = agent_public_tasks(dataset())
    plan = paired_schedule(inputs, arms)
    assert len(plan) == 120 and sum(len(item["turns"]) for item in plan) == 130
    assert [item["arm"] for item in plan[:4]] == [arms[0], arms[1], arms[1], arms[0]]
    assert "PRIVATE_GOLD" not in json.dumps(plan)
    assert len({item["session_suffix"] for item in plan}) == 120
    assert build_agent_protocol(dataset())["http_turn_count"] == 65


def test_dispatch_preserves_multiturn_session_and_failure_without_retry() -> None:
    task = agent_public_tasks(dataset(), ["HOLD41"])
    sent = []

    def invoke(arm: str, request: dict[str, Any]) -> dict[str, Any]:
        sent.append((arm, request))
        return {"http_status": 500 if arm == ARMS[0] else 200}

    result = replay_schedule(paired_schedule(task), invoke, "frozen")
    assert len(sent) == 3 and result[0]["remaining_turns_not_attempted"] == 1
    assert result[0]["business_success"] is None
    assert sent[1][1]["user_id"] == sent[2][1]["user_id"] != sent[0][1]["user_id"]
    assert all(request["mode"] == "agent" for arm, request in sent)


@pytest.mark.parametrize("final_candidate", [False, True])
def test_new_qualification_binds_changed_snapshot_without_editing_old_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, final_candidate: bool,
) -> None:
    root = tmp_path
    baseline, tasks, snapshot, manifest, reference = [root / name for name in (
        "old.json", "dataset.json", "snapshot.json", "manifest.json", "reference.json",
    )]
    write(tasks, dataset())
    write(snapshot, {"current": "snapshot"})
    write(manifest, {"snapshot_sha256": file_sha256(snapshot), "snapshot_path": "snapshot.json", "records": []})
    write(reference, {"reference": "PRIVATE_REFERENCE"})
    (root / "requirements-dev.txt").write_text("old-dependency\n", encoding="utf-8")
    old = {
        "version": "unified_agent_regression_qualification_v2", "dataset_sha256": file_sha256(tasks),
        "snapshot_sha256": "a" * 64, "bound_files_sha256": {"reference.json": file_sha256(reference)},
        "source_material_sha256": {},
        "dependency_sha256": {"requirements-dev.txt": file_sha256(root / "requirements-dev.txt")},
    }
    write(baseline, old)
    config = SimpleNamespace(
        AGENT_PLANNER_BACKEND="langgraph", AGENT_LANGGRAPH_MULTI_AGENT=True,
        FINANCIAL_SOURCE_MANIFEST_PATH=str(manifest), FINANCIAL_SOURCE_MANIFEST_SHA256=file_sha256(manifest),
    )
    for name in (*EVIDENCE_CONFIG_FIELDS, *ADAPTIVE_CONFIG_FIELDS):
        setattr(config, name, True if name.endswith("_ENABLED") else None)
    if final_candidate:
        (root / "requirements-dev.txt").write_text("current-dependency\n", encoding="utf-8")
        with pytest.raises(ValueError, match="unexplained_dependency_file_change"):
            prepare_comparison(root, baseline, tasks, snapshot, manifest, reference, config)
    monkeypatch.setattr("eval.agent.agent_comparison.compare_sql_reference", lambda *args: {"status_counts": {"match": 23, "data_missing": 2}})
    result = prepare_comparison(
        root, baseline, tasks, snapshot, manifest, reference, config, final_candidate=final_candidate,
    )
    arms = FINAL_ARMS if final_candidate else ARMS
    assert result["configuration_differences"] == ["AGENT_RELIABILITY_ENABLED"]
    assert result["snapshot_sha256"] != result["historical_snapshot_sha256"]
    assert result["paid_execution_authorized"] is False
    assert json.loads(baseline.read_text(encoding="utf-8")) == old
    assert result["arms"][arms[0]]["QUERY_CACHE_ENABLED"] is False
    assert result["arms"][arms[1]]["AGENT_CONTRACT_SHADOW"] is False
    if final_candidate:
        assert set(result["historical_dependency_changes"]) == {"requirements-dev.txt"}
        assert result["version"] == FINAL_VERSION
        assert result["arms"][arms[0]]["AGENT_RELIABILITY_ENABLED"] is False
        assert result["arms"][arms[1]]["AGENT_RELIABILITY_ENABLED"] is True
        for arm in arms:
            assert result["arms"][arm]["ADAPTIVE_EVIDENCE_ENABLED"] is False
            assert result["arms"][arm]["TABLE_EVIDENCE_REPAIR_ENABLED"] is True
            assert result["arms"][arm]["EVIDENCE_SELECTION_ENABLED"] is True
            assert all(name in result["arms"][arm] for name in ADAPTIVE_CONFIG_FIELDS)
        del config.ADAPTIVE_EVIDENCE_MODEL
        with pytest.raises(ValueError, match="final_configuration_missing_ADAPTIVE_EVIDENCE_MODEL"):
            prepare_comparison(root, baseline, tasks, snapshot, manifest, reference, config, final_candidate=True)
    altered = deepcopy(old)
    altered["dataset_sha256"] = "b" * 64
    write(baseline, altered)
    with pytest.raises(ValueError, match="original_dataset_changed"):
        prepare_comparison(root, baseline, tasks, snapshot, manifest, reference, config)


def test_manifest_snapshot_mismatch_blocks_preparation(tmp_path: Path) -> None:
    baseline, tasks, snapshot, manifest, reference = [tmp_path / name for name in (
        "old.json", "dataset.json", "snapshot.json", "manifest.json", "reference.json",
    )]
    write(tasks, dataset())
    write(snapshot, {})
    write(reference, {})
    write(baseline, {
        "version": "unified_agent_regression_qualification_v2", "dataset_sha256": file_sha256(tasks),
        "bound_files_sha256": {"reference.json": file_sha256(reference)},
        "source_material_sha256": {}, "dependency_sha256": {},
    })
    write(manifest, {"snapshot_sha256": "wrong"})
    with pytest.raises(ValueError, match="manifest_snapshot_mismatch"):
        prepare_comparison(tmp_path, baseline, tasks, snapshot, manifest, reference, SimpleNamespace())
