"""作答材料按真实路径与Trace展示，不用金标或扩展父表补造模型输入。"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from eval.benchmark_assets import file_sha256
from eval.evidence.evidence_review import REVIEW_HTML
from eval.evidence.evidence_review_view import render_review_html
from eval.pipeline.pipeline_benchmark import write_json
from eval.evidence.review_execution_materials import collect_execution_materials, refresh_execution_materials
from prompts.rag import build_prompt


def _fixture(root: Path) -> tuple[Path, Path, dict, dict]:
    run, review = root / "run", root / "review"
    write_json(run / "protocol.json", {"version": "fixture"})
    digest = file_sha256(run / "protocol.json")
    data = {
        "run_sha256": digest, "dataset_sha256": "fixed_gold", "reviewer": "已审",
        "reviewed_at": "2026-12-08", "tasks": [{
            "task_id": "HOLD01", "question": "医疗设备涨跌幅及日期？",
            "reference": {"answerable": True, "facts": [{"value": "金标不能当输入"}]},
            "required_items": ["数值与日期"], "answers": [{
                "label": "A", "answer": "12.54% [E1]", "http_status": 200, "error_type": None,
                "references": [{"evidence_id": "E1", "text": "引用片段", "parent_markdown": "额外父表"}],
                "materials": [], "provider_messages": [], "required_items_status": ["met"],
                "completion": "complete", "evidence_compliant": True,
                "unsupported_core_claim": False, "notes": "已有备注",
            }],
        }],
    }
    task_path = run / "tasks/first.json"
    write_json(task_path, {
        "task_id": "HOLD01", "arm": "F0", "turns": [{"turn": 1, "trace_id": "trace-1"}],
    })
    mapping = {"run_sha256": digest, "items": [{
        "task_id": "HOLD01", "label": "A", "arm": "F0", "trace_ids": ["trace-1"],
        "task_record_path": str(task_path.relative_to(root)),
        "task_record_sha256": file_sha256(task_path),
    }]}
    write_json(review / "人工复核模板.json", data)
    write_json(review / "解盲映射_评分后查看.json", mapping)
    (review / "集中人工复核.html").write_text(render_review_html(REVIEW_HTML, data), encoding="utf-8")
    return run, review, data, mapping


def _tool(
    run: Path, stage: str = "_run_research", result: dict | str | None = None,
    trace: str = "trace-1", call: str = "tool",
) -> None:
    capture = run / "F0/capture"
    write_json(capture / f"{call}_input.json", {
        "call_id": call, "stage": stage, "trace_id": trace, "args": ["实际问题"], "kwargs": {},
    })
    write_json(capture / f"{call}_output.json", {
        "call_id": call, "stage": stage, "result": result,
    })


def _request(run: Path, name: str, trace: str | None, messages: list) -> None:
    write_json(run / f"F0/capture/provider_requests/{name}.json", {
        "call_id": name, "trace_id": trace, "model": "fixture-model", "redacted": False,
        "request_json": {"messages": messages},
    })


def test_program_answer_shows_actual_facts_and_planning_separately(tmp_path: Path) -> None:
    run, _, data, mapping = _fixture(tmp_path)
    _tool(run, result={
        "content": "12.54%，2月5日至14日", "calculation_contract": {
            "version": "weekly_report_facts_v1", "facts": [{"value": "12.54", "evidence_id": "E1"}],
            "period": {"display": "2025年2月5日至2月14日"},
        },
    })
    _request(run, "planning", "trace-1", [{"role": "system", "content": "你是一个金融问答任务规划器。"}])
    original = deepcopy(data)
    result = collect_execution_materials(run, data, mapping, tmp_path)
    turn = result["tasks"]["HOLD01"]["A"]["turns"][0]
    assert turn["route"] == "研报程序作答"
    assert turn["rag_generation_calls"] == 0
    assert turn["tools"][0]["contract"]["period"]["display"] == "2025年2月5日至2月14日"
    assert turn["model_requests"][0]["label"] == "Agent任务规划（不是回答生成）"
    assert "额外父表" not in json.dumps(result, ensure_ascii=False)
    assert "金标不能当输入" not in json.dumps(result, ensure_ascii=False)
    assert data == original


def test_sql_json_string_return_is_not_claimed_as_model_input(tmp_path: Path) -> None:
    run, _, data, mapping = _fixture(tmp_path)
    _tool(run, "_run_financial", json.dumps({
        "content": "金额100万元", "sql": "SELECT amount FROM income_sheet",
        "calculation_contract": {"version": "money_facts_v1", "facts": [{"raw_value": "100"}]},
    }))
    turn = collect_execution_materials(run, data, mapping, tmp_path)["tasks"]["HOLD01"]["A"]["turns"][0]
    assert turn["route"] == "财务SQL工具"
    assert turn["tools"][0]["contract"]["facts"][0]["raw_value"] == "100"
    assert turn["model_requests"] == []
    assert any("执行行不补造" in note for note in turn["notes"])


def test_final_http_text_is_not_replaced_by_generator_argument(tmp_path: Path) -> None:
    run, _, data, mapping = _fixture(tmp_path)
    text = "原文数值12\n\n**图表说明：**自动猜测999"
    write_json(run / "F0/capture/generator_input.json", {
        "stage": "rag_generation", "call_id": "generator", "trace_id": "trace-1",
        "args": [], "kwargs": {"query": "问题", "contexts": [text]},
    })
    messages = [{"role": "user", "content": build_prompt("问题", [text])}]
    _request(run, "generation", "trace-1", messages)
    turn = collect_execution_materials(run, data, mapping, tmp_path)["tasks"]["HOLD01"]["A"]["turns"][0]
    assert turn["model_requests"][0]["label"] == "研报RAG回答生成"
    assert turn["model_requests"][0]["messages"] == messages
    assert "自动猜测999" not in json.dumps(turn["model_requests"], ensure_ascii=False)


def test_other_traces_and_unbound_requests_are_not_guessed(tmp_path: Path) -> None:
    run, _, data, mapping = _fixture(tmp_path)
    _request(run, "other", "other-trace", [{"role": "user", "content": "另一题"}])
    _request(run, "unbound", None, [{"role": "user", "content": "无Trace"}])
    _tool(run, result={"content": "另一题工具结果"}, trace="other-trace")
    result = collect_execution_materials(run, data, mapping, tmp_path)
    turn = result["tasks"]["HOLD01"]["A"]["turns"][0]
    assert turn["tools"] == [] and turn["model_requests"] == []
    assert turn["route"] == "路径记录不足"
    assert result["unbound_provider_requests"] == {"F0": 1}
    assert any("不能仅据此判断" in note for note in turn["notes"])


def test_planning_direct_answer_does_not_pretend_to_have_retrieval_evidence(tmp_path: Path) -> None:
    run, _, data, mapping = _fixture(tmp_path)
    _tool(run, "_call_llm", json.dumps({"tasks": [], "direct_answer": "报告没有数据"}))
    _request(run, "planning", "trace-1", [{"role": "system", "content": "你是一个金融问答任务规划器。"}])
    turn = collect_execution_materials(run, data, mapping, tmp_path)["tasks"]["HOLD01"]["A"]["turns"][0]
    assert turn["route"] == "规划模型直接回答（未捕获检索调用）"
    assert turn["model_outputs"][0]["direct_answer"] == "报告没有数据"
    assert turn["tools"] == []
    assert turn["model_requests"][0]["label"] == "Agent任务规划与直接回答候选生成（是否采用见实际路径）"
    assert any("不能自动记证据合规" in note for note in turn["notes"])


def test_failed_tool_preserves_error_instead_of_showing_empty_evidence(tmp_path: Path) -> None:
    run, _, data, mapping = _fixture(tmp_path)
    _tool(run)
    (run / "F0/capture/tool_output.json").write_text(json.dumps({
        "call_id": "tool", "stage": "_run_research", "error_type": "KeyError",
    }), encoding="utf-8")
    turn = collect_execution_materials(run, data, mapping, tmp_path)["tasks"]["HOLD01"]["A"]["turns"][0]
    assert turn["tools"][0]["error_type"] == "KeyError"
    assert turn["route"] == "工具失败；接口返回兜底"


def test_mixed_tool_failure_remains_visible_with_financial_capability_response(tmp_path: Path) -> None:
    run, _, data, mapping = _fixture(tmp_path)
    _tool(run)
    (run / "F0/capture/tool_output.json").write_text(json.dumps({
        "call_id": "tool", "stage": "_run_research", "error_type": "KeyError",
    }), encoding="utf-8")
    _tool(run, "_run_financial", {"content": "不支持此指标"}, call="financial")
    turn = collect_execution_materials(run, data, mapping, tmp_path)["tasks"]["HOLD01"]["A"]["turns"][0]
    assert turn["route"] == "财务SQL工具 + 部分工具失败（研报工具）"
    assert turn["tools"][0]["sql"] is None


@pytest.mark.parametrize(("prefix", "label"), [
    ("你是一个金融指标标准化器（Text-to-SQL 第 1 步）", "SQL指标标准化"),
    ("你是一个 MySQL 查询语句拼装器（Text-to-SQL 第 2 步）", "SQL语句拼装"),
    ("你是一个金融查询解析助手", "查询条件解析"),
    ("判断以下金融研报文本块中是否包含图片", "图片标题检测"),
    ("你是一位专业的财务数据助手", "SQL结果回答生成"),
    ("你是一个金融图表生成器", "金融图表生成"),
])
def test_stage_classification_and_unbound_inventory(tmp_path: Path, prefix: str, label: str) -> None:
    run, _, data, mapping = _fixture(tmp_path)
    messages = [{"role": "system", "content": prefix + "。"}]
    _request(run, "bound", "trace-1", messages)
    _request(run, "unbound", None, [{"role": "user", "content": prefix + "。"}])
    result = collect_execution_materials(run, data, mapping, tmp_path)
    assert result["tasks"]["HOLD01"]["A"]["turns"][0]["model_requests"][0]["label"] == label
    assert result["unbound_request_index"][0]["label"] == label
    assert "task_id" not in result["unbound_request_index"][0]
    assert result["unbound_request_index"][0]["provenance"]["sha256"]


@pytest.mark.parametrize("change", ["hash", "trace", "outside", "duplicate"])
def test_changed_or_ambiguous_bindings_are_rejected(tmp_path: Path, change: str) -> None:
    run, _, data, mapping = _fixture(tmp_path)
    item = mapping["items"][0]
    if change == "hash":
        item["task_record_sha256"] = "wrong"
    elif change == "trace":
        item["trace_ids"] = ["wrong"]
    elif change == "outside":
        write_json(tmp_path / "outside.json", {})
        item["task_record_path"] = "outside.json"
    else:
        mapping["items"].append(deepcopy(item))
    with pytest.raises(ValueError, match="review_materials_"):
        collect_execution_materials(run, data, mapping, tmp_path)


def test_missing_capture_is_reported_as_missing_not_program_answer(tmp_path: Path) -> None:
    run, _, data, mapping = _fixture(tmp_path)
    _tool(run, result={"content": "此结果随后丢失"})
    (run / "F0/capture/tool_output.json").unlink()
    turn = collect_execution_materials(run, data, mapping, tmp_path)["tasks"]["HOLD01"]["A"]["turns"][0]
    assert turn["route"] == "路径记录不足"
    assert turn["tools"] == []
    assert any("未捕获返回" in note for note in turn["notes"])


def test_refresh_preserves_payload_scores_navigation_and_capture_bytes(tmp_path: Path) -> None:
    run, review, data, _ = _fixture(tmp_path)
    _tool(run, result={
        "content": "</script><script>alert(1)</script>",
        "calculation_contract": {"version": "weekly_report_facts_v1", "facts": [{"value": "12.54"}]},
    })
    html_path = review / "集中人工复核.html"
    previous = html_path.read_bytes()
    protected = [*run.rglob("*.json"), review / "人工复核模板.json", review / "解盲映射_评分后查看.json"]
    hashes = {path: file_sha256(path) for path in protected}
    result = refresh_execution_materials(run, review, tmp_path)
    assert result["model_calls"] == 0
    assert result["scoring_payload_and_mapping_unchanged"] is True
    assert (review / result["previous_presentation"] / html_path.name).read_bytes() == previous
    assert all(file_sha256(path) == digest for path, digest in hashes.items())
    html = html_path.read_text(encoding="utf-8")
    assert 'key=\'evidence-pair-\'+initial.run_sha256' in html
    assert "reviewAnswer(panel,task,answer,view.answers[answer.label])" in html
    assert "</script><script>alert(1)</script>" not in html
    assert json.loads((review / "人工复核模板.json").read_text(encoding="utf-8")) == data
    repeated = refresh_execution_materials(run, review, tmp_path)
    assert repeated["html_sha256"] == result["html_sha256"]
    assert html_path.read_text(encoding="utf-8").count("function executionMaterials(") == 1


def test_unsupported_metric_status_is_preserved_without_claiming_sql_execution(tmp_path: Path) -> None:
    run, _, data, mapping = _fixture(tmp_path)
    _tool(run, "_run_financial", {
        "content": "指标不支持", "execution_error": {
            "version": "financial_execution_error_v1", "stage": "unsupported_metric",
        },
    })
    turn = collect_execution_materials(run, data, mapping, tmp_path)["tasks"]["HOLD01"]["A"]["turns"][0]
    assert turn["tools"][0]["execution_error"]["stage"] == "unsupported_metric"
    assert turn["tools"][0]["sql"] is None
