"""既有轨迹按层绑定，工具结果不能被冒称为生成请求。"""

from copy import deepcopy
from pathlib import Path

import pytest

from eval.foundation.foundation_trace import collect_trace_evidence, file_hash, write_record


@pytest.fixture
def trace_records(tmp_path: Path) -> tuple[Path, Path, dict]:
    """构造一个规划、一个工具结果及独立原答，均为虚构内容。"""
    run, capture = tmp_path / "run", tmp_path / "capture"
    run.mkdir()
    capture.mkdir()
    write_record(run / "run_manifest.json", {"arm": "B0", "tasks": ["HOLD01"]})
    write_record(run / "HOLD01.json", {
        "arm": "B0", "task_id": "HOLD01", "turns": [{
            "trace_id": "trace-one", "request": {"mode": "agent", "question": "样例问题"},
            "response": {"content": "保留原答"},
        }],
    })
    write_record(capture / "tool_input.json", {
        "trace_id": "trace-one", "call_id": "tool", "stage": "_run_research", "args": ["样例问题"],
    })
    write_record(capture / "tool_output.json", {
        "call_id": "tool", "stage": "_run_research", "result": {"content": "工具已返回10%"},
    })
    annotations = {
        "review_kind": "assistant_semantic_audit_not_human_signoff",
        "run_manifest_sha256": file_hash(run / "run_manifest.json"),
        "tasks": {"HOLD01": {
            "finding": "工具结果已返回，不等同最终入模", "current_runtime_limit": "仅历史轨迹",
            "quotes": [{"layer": "research_tool_result", "text": "工具已返回10%"}],
        }},
    }
    return run, capture, annotations


def test_tool_only_does_not_become_model_input(trace_records: tuple) -> None:
    """缺生成事件时保持未采集，不凭工具已有数字捏造入模。"""
    run, capture, annotations = trace_records
    result = collect_trace_evidence(run, capture, annotations, ["HOLD01"])
    assert result["rows"][0]["layers"]["generator_input"] == []
    assert result["rows"][0]["rag_generator_called"] is False
    assert result["rows"][0]["raw_provider_request_captured"] is False
    assert result["current_runtime_certified"] is False
    assert result["model_calls"] == result["database_calls"] == 0


@pytest.mark.parametrize("layer", ["generator_input", "answer", "planner_or_aggregator_messages"])
def test_quote_cannot_cross_evidence_layers(trace_records: tuple, layer: str) -> None:
    """同一trace也不能拿工具文本冒充另一层证据。"""
    run, capture, annotations = trace_records
    changed = deepcopy(annotations)
    changed["tasks"]["HOLD01"]["quotes"][0]["layer"] = layer
    with pytest.raises(ValueError, match="quote_not_in_layer"):
        collect_trace_evidence(run, capture, changed, ["HOLD01"])


def test_foreign_trace_cannot_supply_evidence(trace_records: tuple) -> None:
    """其他请求的相同文字不能填补本题缺口。"""
    run, capture, annotations = trace_records
    record = {"trace_id": "another-trace", "call_id": "tool", "stage": "_run_research", "args": ["样例问题"]}
    (capture / "tool_input.json").unlink()
    write_record(capture / "tool_input.json", record)
    with pytest.raises(ValueError, match="quote_not_in_layer"):
        collect_trace_evidence(run, capture, annotations, ["HOLD01"])


def test_capture_pair_identity_is_required(trace_records: tuple) -> None:
    """配对错位会阻断，不把另一调用返回归给本请求。"""
    run, capture, annotations = trace_records
    (capture / "tool_output.json").unlink()
    write_record(capture / "tool_output.json", {"call_id": "wrong", "stage": "_run_research", "result": {}})
    with pytest.raises(ValueError, match="capture_pair_mismatch"):
        collect_trace_evidence(run, capture, annotations, ["HOLD01"])


def test_captured_generation_stays_generator_input(trace_records: tuple) -> None:
    """记录生成参数并保存原始片段，不伪称已经抓到HTTP正文。"""
    run, capture, annotations = trace_records
    write_record(capture / "gen_input.json", {
        "trace_id": "trace-one", "call_id": "gen", "stage": "rag_generation",
        "kwargs": {"query": "样例问题", "contexts": ["表头 年度", "样例 10%"]},
    })
    write_record(capture / "gen_output.json", {"call_id": "gen", "stage": "rag_generation", "result": "样例 10%"})
    annotations["tasks"]["HOLD01"]["quotes"].append({"layer": "generator_input", "text": "表头 年度"})
    row = collect_trace_evidence(run, capture, annotations, ["HOLD01"])["rows"][0]
    assert row["rag_generator_called"] is True
    assert row["layers"]["generator_input"][0]["contexts"] == ["表头 年度", "样例 10%"]
    assert row["raw_provider_request_captured"] is False


def test_old_manifest_or_fake_human_review_is_rejected(trace_records: tuple) -> None:
    """标注必须绑定原运行，并明确助手初审身份。"""
    run, capture, annotations = trace_records
    for key, value in [("review_kind", "human_reviewed"), ("run_manifest_sha256", "0" * 64)]:
        changed = {**annotations, key: value}
        with pytest.raises(ValueError, match="annotation_binding_mismatch"):
            collect_trace_evidence(run, capture, changed, ["HOLD01"])


def test_records_never_overwrite_previous_artifacts(tmp_path: Path) -> None:
    """重复写入同一原件必须失败。"""
    target = tmp_path / "record.json"
    write_record(target, {"original": True})
    with pytest.raises(FileExistsError):
        write_record(target, {"original": False})
