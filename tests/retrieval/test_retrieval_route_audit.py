"""正式检索证据审计的离线绑定、评分边界及配对分母测试。"""

import copy
from pathlib import Path
from typing import Any

import pytest

from eval.retrieval.retrieval_route_audit import (
    assess_record, audit_formal_run, required_checks, summarize_rows, verify_manifest,
)
from eval.retrieval.retrieval_routes import file_hash, write_json
from eval.runner import build_parser


def make_reference() -> dict[str, Any]:
    """构造带原始值与计算差值的参考，不依赖真实报告。"""
    return {
        "task_id": "TASK_A", "slice": "T", "answerable": True,
        "facts": [
            {
                "fact_id": "F01", "metric": "利润", "value": "2",
                "support": [{"source_sha256": "pdf_A"}],
            },
            {"fact_id": "F02", "metric": "前项减后项的百分点差", "value": "3", "support": []},
        ],
    }


def make_annotation(status: str = "covered") -> dict[str, Any]:
    """构造实际引用与派生值排除项。"""
    return {
        "task_id": "TASK_A", "issue_ids": [], "note": "语义初审",
        "checks": [
            {
                "id": "F01", "status": status, "raw_value_present": True,
                "reason": "甲公司2025利润原值2。",
                "quotes": [{"document_id": "DOC_A", "text": "甲公司2025利润2元"}],
            },
            {
                "id": "F02", "status": "not_applicable", "raw_value_present": False,
                "reason": "只检查操作数，不要求计算结果字面命中。", "quotes": [],
            },
        ],
    }


def make_result(group: str = "R0") -> dict[str, Any]:
    """构造只包含文本的最终上下文与对应证据项。"""
    return {
        "task_id": "TASK_A", "group": group, "question": "甲公司利润多少？",
        "evidence": {
            "context": "[DOC_A] 甲公司2025利润2元",
            "items": [{
                "candidate_id": "DOC_A:chunk:1",
                "payload": {"document_id": "DOC_A", "content": "甲公司2025利润2元"},
            }],
        },
    }


@pytest.mark.parametrize(
    ("status", "complete", "recoverable"),
    [("covered", True, True), ("partial", False, False), ("ambiguous", False, True)],
)
def test_raw_value_does_not_replace_date_or_header_binding(
    status: str, complete: bool, recoverable: bool,
) -> None:
    """相同原值在日期缺失或表头冲突时不能默认为完整覆盖。"""
    row = assess_record(make_result(), make_annotation(status), make_reference(), {"DOC_A"})
    assert row["complete_unambiguous"] is complete
    assert row["complete_if_header_conflict_recovered"] is recoverable
    assert row["required_check_count"] == 1
    assert row["all_raw_values_located"] is True


@pytest.mark.parametrize("mutation", ["wrong_source", "absent_quote", "no_quotes", "missing_fact", "excluded_fact"])
def test_reject_unbound_or_incomplete_coverage_claim(mutation: str) -> None:
    """不得用其他来源、未送入上下文的片段或删减必答项制造覆盖。"""
    annotation = make_annotation()
    if mutation == "wrong_source":
        annotation["checks"][0]["quotes"][0]["document_id"] = "DOC_B"
    elif mutation == "absent_quote":
        annotation["checks"][0]["quotes"][0]["text"] = "其他题中才出现的日期"
    elif mutation == "no_quotes":
        annotation["checks"][0]["quotes"] = []
    elif mutation == "missing_fact":
        annotation["checks"] = annotation["checks"][1:]
    else:
        annotation["checks"][0]["status"] = "not_applicable"
    with pytest.raises(ValueError, match="audit_"):
        assess_record(make_result(), annotation, make_reference(), {"DOC_A"})


def test_hidden_payload_is_not_final_context_evidence() -> None:
    """payload可携带父表元数据，但未输入生成上下文的内容不能得分。"""
    result = make_result()
    result["evidence"]["context"] = "没有原表的最终上下文"
    with pytest.raises(ValueError, match="not_in_final_context"):
        assess_record(result, make_annotation(), make_reference(), {"DOC_A"})


def test_image_link_is_not_pixels_or_fact_coverage() -> None:
    """目标图片链接可命中，图内值仍为缺失；边界规则不计召回分母。"""
    reference = {
        "answerable": True, "slice": "V", "image_required_facts": ["2018年1740", "错误来源尚不能确定"],
        "page_mapping": {"target_crop": {"path": "images/target.jpg"}},
    }
    annotation = {
        "checks": [
            {"id": "V01", "status": "missing", "reason": "未提供像素。", "raw_value_present": False, "quotes": []},
            {"id": "V02", "status": "not_applicable", "reason": "是边界。", "raw_value_present": False, "quotes": []},
        ], "issue_ids": [], "note": "未输入像素",
    }
    result = make_result()
    result["evidence"]["items"][0]["payload"]["content"] = "![](images/target.jpg)"
    result["evidence"]["context"] = "![](images/target.jpg)"
    row = assess_record(result, annotation, reference, {"DOC_A"})
    assert row["target_image_link_in_context"] is True
    assert row["pixels_supplied"] is False
    assert row["covered_checks"] == 0
    assert row["required_check_count"] == 1


def test_negative_controls_are_excluded_and_pairing_preserves_losses() -> None:
    """不把18题与12题总数相减；同题事实新增和丢失必须分别保留。"""
    baseline = assess_record(make_result(), make_annotation("partial"), make_reference(), {"DOC_A"})
    improved = assess_record(make_result("T"), make_annotation(), make_reference(), {"DOC_A"})
    original_complete = {**copy.deepcopy(improved), "group": "R0", "task_id": "TASK_B"}
    lost = {**copy.deepcopy(baseline), "group": "T", "task_id": "TASK_B"}
    negative = {
        **copy.deepcopy(baseline), "task_id": "NEGATIVE", "answerable": False,
        "checks": [], "covered_checks": 0, "required_check_count": 0,
    }
    visual = {**copy.deepcopy(baseline), "task_id": "VISUAL", "slice": "V"}
    result = summarize_rows(
        [baseline, improved, original_complete, lost, negative, visual],
        {"TASK_A", "TASK_B", "NEGATIVE"},
    )
    common = [row for row in result["summaries"] if row["scope"] == "common_T"]
    assert {row["answerable_tasks"] for row in common} == {2}
    pairs = result["paired_common_answerable"]
    assert pairs[0]["new_covered_check_ids"] == ["F01"]
    assert pairs[1]["lost_covered_check_ids"] == ["F01"]
    assert result["T_admission"]["net_new_covered_checks"] == 0
    assert result["T_admission"]["route_admitted_to_S3"] is False
    assert required_checks({"answerable": False}) == {}


def write_manifest(directory: Path, root: Path | None = None) -> None:
    """为微型离线资产写入文件哈希清单。"""
    base = root or directory
    name = "交付指纹.json" if root else "manifest.json"
    write_json(directory / name, {"files": [
        {"path": path.relative_to(base).as_posix(), "sha256": file_hash(path)}
        for path in sorted(directory.rglob("*")) if path.is_file()
    ]})


@pytest.fixture
def formal_bundle(tmp_path: Path) -> dict[str, Path]:
    """冻结微型S1、真实执行标记及执行源码副本，全程无需供应商。"""
    stage = tmp_path / "S1"
    runtime = stage / "runtime"
    corpus_dir = runtime / "corpus"
    corpus_dir.mkdir(parents=True)
    text = corpus_dir / "report.md"
    text.write_text("甲公司2025利润2元", encoding="utf-8")
    corpus = runtime / "corpus.json"
    write_json(corpus, {"n_documents": 1, "documents": [{
        "document_id": "DOC_A", "title": "甲报告", "pdf": {"sha256": "pdf_A"},
        "text": {"path": str(text.relative_to(tmp_path)), "sha256": file_hash(text)},
    }]})
    tasks = runtime / "tasks.json"
    write_json(tasks, {"tasks": [{
        "task_id": "TASK_A", "turns": [{"question": "甲公司利润多少？", "mode": "agent"}],
    }]})
    reference = stage / "reference.json"
    write_json(reference, {"items": [make_reference()]})
    protocol = stage / "protocol.json"
    groups = {group: {"tasks": ["TASK_A"]} for group in ("R0", "RQ", "T")}
    write_json(protocol, {
        "task_count": 1, "groups": groups,
        **{key: {"path": str(path.relative_to(tmp_path)), "sha256": file_hash(path)}
           for key, path in (("tasks", tasks), ("corpus", corpus), ("references", reference))},
    })
    write_manifest(stage, tmp_path)
    source_dir = tmp_path / "snapshot"
    source_dir.mkdir()
    source = source_dir / "execution.py"
    source.write_text("VERSION = 'frozen'\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    run_protocol = run_dir / "protocol.json"
    write_json(run_protocol, {
        "groups": groups, "parent": {
            "parent_protocol_sha256": file_hash(protocol),
            "implementation": {"execution.py": file_hash(source)},
        },
    })
    records = []
    for group in groups:
        path = run_dir / f"{group}.json"
        write_json(path, make_result(group))
        records.append({"task_id": "TASK_A", "group": group, "path": path.name, "sha256": file_hash(path)})
    write_json(run_dir / "run.json", {
        "execution": "live", "answer_generated": False, "provider_attempts": 17,
        "records": records, "protocol_sha256": file_hash(run_protocol),
    })
    write_manifest(run_dir)
    annotations = tmp_path / "annotations.json"
    write_json(annotations, {
        "run_sha256": file_hash(run_dir / "run.json"), "reference_sha256": file_hash(reference),
        "review_kind": "agent_assisted_semantic_audit_not_human_signoff", "items": [make_annotation()],
    })
    return {
        "run_dir": run_dir, "protocol_path": protocol, "reference_path": reference,
        "annotations_path": annotations, "source_dir": source_dir,
        "output": tmp_path / "audit", "root": tmp_path,
    }


def test_audit_uses_frozen_snapshot_and_preserves_original_run(formal_bundle: dict[str, Path]) -> None:
    """审计汇总绑定旧执行源码，不要求当前工作区源码仍等于执行时版本。"""
    before = file_hash(formal_bundle["run_dir"] / "manifest.json")
    report = audit_formal_run(**formal_bundle)
    assert len(report["rows"]) == 3
    assert report["network_attempts"] == report["model_calls"] == 0
    assert report["provider_attempts_cumulative_unchanged"] == 17
    assert report["T_admission"]["decision"] == "not_admitted_no_positive_increment"
    assert report["is_task_accuracy"] is False
    assert file_hash(formal_bundle["run_dir"] / "manifest.json") == before
    assert verify_manifest(formal_bundle["output"]) == 2
    with pytest.raises(ValueError, match="already_exists"):
        audit_formal_run(**formal_bundle)


@pytest.mark.parametrize("target", ["snapshot", "record", "frozen_source", "output_in_run"])
def test_audit_rejects_changed_inputs_or_output_inside_run(
    formal_bundle: dict[str, Path], target: str,
) -> None:
    """任何旧输入被改或输出试图写回旧运行都必须停止。"""
    if target == "snapshot":
        (formal_bundle["source_dir"] / "execution.py").write_text("changed", encoding="utf-8")
    elif target == "record":
        (formal_bundle["run_dir"] / "R0.json").write_text("{}", encoding="utf-8")
    elif target == "frozen_source":
        (formal_bundle["protocol_path"].parent / "runtime/corpus/report.md").write_text("changed", encoding="utf-8")
    else:
        formal_bundle["output"] = formal_bundle["run_dir"] / "audit"
    with pytest.raises(ValueError, match="audit_"):
        audit_formal_run(**formal_bundle)


def test_formal_audit_cli_requires_separate_annotations_and_output() -> None:
    """正式审计通过既有统一评测入口，不复用旧词面审计输出。"""
    arguments = build_parser().parse_args([
        "retrieval-routes", "audit-formal", "--run-dir", "run", "--protocol", "S1",
        "--reference", "gold", "--annotations", "review", "--source-dir", "snapshot", "--out-dir", "new",
    ])
    assert arguments.action == "audit-formal"
    assert arguments.annotations == "review"
