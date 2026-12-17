"""正式开发评分不混淆表排名、产品引用、失败和人工结论。"""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from eval.benchmark_assets import file_sha256
from eval.optimization.optimization_results import (
    aggregate_retrieval, bind_reference_table, build_review_task, import_results_review,
    parse_review_scores, render_review_task, score_retrieval_record, validate_schedule, verify_files,
)


def _record(arm: str = "R0", status: str = "completed") -> dict:
    return {"sequence": 1, "task_id": "one", "arm": arm, "status": status, "elapsed_seconds": 2.0,
            "result": {"candidate_table_ids": ["noise", "gold"], "final_table_ids": ["noise", "gold"],
                       "elapsed_seconds": 1.0}}


def _task() -> tuple[dict, dict]:
    reference = {"task_id": "HOLD01", "answerable": True, "facts": [],
                 "required_relations": [], "missing_requirements": []}
    schedule = {"task_id": "HOLD01", "category": "single_table", "turns": ["问题？", "接上轮？"]}
    records = [
        {"arm": arm, "status": "completed", "result": {"turns": [
            {"turn": 1, "request": {"question": "问题？"}, "result": {"content": "12 [E1]", "references": [
                {"evidence_id": "E1", "text": "原文12"},
            ]}},
            {"turn": 2, "request": {"question": "接上轮？"}, "result": {"content": "14", "references": []}},
        ]}} for arm in ("A0", "A1", "A2", "A3", "A4")
    ]
    return build_review_task(reference, schedule, records, 20261215)


def _filled(task: dict) -> str:
    return render_review_task(task).replace("| completion | 待填写 |", "| completion | complete |").replace(
        "| evidence_compliant | 待填写 |", "| evidence_compliant | true |"
    ).replace("| unsupported_core_claim | 待填写 |", "| unsupported_core_claim | false |")


def test_original_table_and_or_group_denominators_differ() -> None:
    result = score_retrieval_record(_record(), ["gold", "alternative"])
    assert result["metrics"]["10"]["primary_table_metrics"]["recall"] == 0.5
    assert result["metrics"]["10"]["all_required_groups_hit"] is True
    assert result["metrics"]["10"]["primary_table_metrics"]["reciprocal_rank"] == 0.5


def test_failed_preserves_denominator_without_ranking() -> None:
    result = score_retrieval_record(_record(status="failed"), ["gold"])
    assert result["ranked_table_ids"] == []
    assert aggregate_retrieval([result])["R0"]["hit_table_instances_at_10"] == 0


def test_unstarted_is_not_measured_zero() -> None:
    result = score_retrieval_record(_record(status="budget_not_started"), ["gold"])
    assert aggregate_retrieval([result])["R0"]["micro_recall_at_10"] is None


def test_product_uses_observed_retriever_not_final_references() -> None:
    record = _record("R_current")
    record["result"] = {
        "runtime_capture": {"events": [{"stage": "retriever.retrieve", "status": "completed",
                                       "output": {"verified_table_ids": ["noise"]}}]},
        "turns": [{"result": {"references": [{"table_id": "gold"}]}}],
    }
    result = score_retrieval_record(record, ["gold"])
    assert result["metrics"]["10"]["primary_table_metrics"]["hit"] == 0
    assert result["timing_scope"] == "includes_generation"
    record["result"]["runtime_capture"]["events"] *= 2
    with pytest.raises(ValueError, match="ambiguous"):
        score_retrieval_record(record, ["gold"])


def test_reference_requires_filename_hash_ordinal_unique_binding() -> None:
    tables = [{"filename": "报告.md", "raw_sha256": "hash", "ordinal": 3, "table_id": "source#t3"}]
    reference = {"paper_path": "old\\报告.md", "source_table_binding": {
        "table_text_sha256": "hash", "table_index": 2,
    }}
    assert bind_reference_table(reference, tables) == "source#t3"
    assert bind_reference_table(reference, tables * 2) is None
    assert bind_reference_table({**reference, "paper_path": "另一个.md"}, tables) is None


def test_review_keeps_turns_references_and_all_five_arms_unscored() -> None:
    task, mapping = _task()
    assert set(mapping.values()) == {"A0", "A1", "A2", "A3", "A4"}
    assert all(answer["completion"] is None for answer in task["answers"])
    assert all(len(answer["turns"]) == 2 for answer in task["answers"])
    assert task["answers"][0]["references"][0]["review_turn"] == 1
    assert render_review_task(task).count("<!-- SCORE ") == 5
    assert _task()[1] == mapping


def test_review_parser_allows_only_scores_and_notes() -> None:
    task, _ = _task()
    rows = parse_review_scores(_filled(task), render_review_task(task))
    assert len(rows) == 5
    assert all(row["completion"] == "complete" for row in rows)
    with pytest.raises(ValueError, match="immutable"):
        parse_review_scores(_filled(task).replace("接上轮？", "换问题？"), render_review_task(task))
    with pytest.raises(ValueError, match="pending"):
        parse_review_scores(render_review_task(task), render_review_task(task))


def test_review_parser_rejects_duplicate_or_missing_score_blocks() -> None:
    task, _ = _task()
    text = _filled(task)
    with pytest.raises(ValueError, match="identity|immutable"):
        parse_review_scores(text.replace("<!-- SCORE E -->", "<!-- SCORE A -->"), render_review_task(task))


def test_schedule_and_manifest_fail_closed(tmp_path: Path) -> None:
    record = _record()
    validate_schedule([record], [record])
    with pytest.raises(ValueError, match="schedule"):
        validate_schedule([record], [record, record])
    path = tmp_path / "raw.json"
    path.write_text("{}", encoding="utf-8")
    manifest = {"files_sha256": {"raw.json": file_sha256(path)}}
    assert verify_files(tmp_path, manifest) == 1
    path.write_text('{"changed":true}', encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        verify_files(tmp_path, manifest)


def test_import_checks_immutable_reference_and_keeps_failed_denominator(tmp_path: Path) -> None:
    task, mapping = _task()
    task["answers"][0]["status"] = "failed"
    (tmp_path / "人工评分").mkdir()
    text = _filled(task).replace("| completion | complete |", "| completion | incorrect |", 1)
    (tmp_path / "人工评分/HOLD01.md").write_text(text, encoding="utf-8")
    for name, content in [
        ("匿名复核模板.json", {"tasks": [task]}),
        ("分析用_组别映射_评分前勿读.json", {"mapping": {"HOLD01": mapping}}),
    ]:
        (tmp_path / name).write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "files_sha256": {path.name: file_sha256(path) for path in tmp_path.glob("*.json")},
        "editable_files": ["人工评分/HOLD01.md"], "inputs_sha256": {},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = import_results_review(tmp_path, tmp_path / "imported", "本人", "2026-12-15")
    assert result[mapping["A"]]["complete_and_supported"] == 0
    assert all(row["tasks"] == 1 for row in result.values())
    changed = deepcopy(task)
    changed["reference"]["answerable"] = False
    (tmp_path / "匿名复核模板.json").write_text(json.dumps({"tasks": [changed]}), encoding="utf-8")
    with pytest.raises(ValueError, match="static_asset"):
        import_results_review(tmp_path, tmp_path / "other", "本人", "2026-12-15")
