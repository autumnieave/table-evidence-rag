"""人工MD评分导入的原件保护、严格解析及配对分母验证。"""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from eval.evidence.review_markdown import _answer_markdown, _reference_guide, _score_lines
from eval.benchmark_assets import file_sha256
from eval.evidence.review_score_import import import_markdown_review, parse_markdown_scores, summarize_paired_scores


def _fixture() -> tuple[dict, str, dict]:
    tasks = []
    for number, answerable in ((1, True), (2, False)):
        tasks.append({
            "task_id": f"HOLD{number:02}", "question": "原题" + str(number),
            "category": "single_table" if answerable else "insufficient_evidence",
            "reference": {"answerable": answerable, "facts": [], "required_relations": [], "missing_requirements": []},
            "required_items": ["原始评分项"], "answers": [{
                "label": label, "answer": "原始回答" + label, "http_status": 200, "error_type": None,
                "references": [], "required_items_status": [None],
                "completion": "complete" if answerable else "bounded",
                "evidence_compliant": True, "unsupported_core_claim": False,
                "notes": "原始备注\n第二行", "materials": [
                    {"material_id": 1, "text": "候选", "relevance": None},
                ],
            } for label in ("A", "B")],
        })
    data = {
        "version": "fixture", "run_sha256": "run", "dataset_sha256": "dataset",
        "reviewer": "SQ", "reviewed_at": "2026-12-08", "tasks": tasks,
    }
    lines = ["复核者：SQ", "复核时间：2026-12-08", "run_sha256：run", "dataset_sha256：dataset", ""]
    for task in tasks:
        link = f"核查材料/{task['task_id']}.md"
        lines += [f"## {task['task_id']}", "", task["question"], "",
                  f"[本题全部来源、候选上下文和实际作答依据]({link})", ""]
        lines.extend(_reference_guide(task))
        for answer in task["answers"]:
            lines += [f"### 回答 {answer['label']}", "", _answer_markdown(answer, link), ""]
            lines.extend(_score_lines(task, answer))
    mapping = {"run_sha256": "run", "items": [
        {"task_id": task["task_id"], "label": label, "arm": arm}
        for task in tasks for label, arm in (("A", "F0_current"), ("B", "F1_reliability"))
    ]}
    return data, "\n".join(lines) + "\n", mapping


def test_import_preserves_human_scores_notes_and_optional_nulls_without_changing_answers() -> None:
    data, markdown, _ = _fixture()
    original = deepcopy(data)
    scores = parse_markdown_scores(markdown, data)
    assert scores["reviewer"] == "SQ" and scores["reviewed_at"] == "2026-12-08"
    row = scores["tasks"][0]["answers"][0]
    assert row["evidence_compliant"] is True and row["unsupported_core_claim"] is False
    assert row["notes"] == "原始备注\n第二行"
    assert row["required_items_status"] == [None]
    assert row["materials"] == [{"material_id": 1, "relevance": None}]
    assert "answer" not in row and data == original


@pytest.mark.parametrize(("old", "new", "error"), [
    ("run_sha256：run", "run_sha256：other", "batch_changed"),
    ("原题1", "另一题", "question_or_reference_changed"),
    ("原始回答A", "被修改的回答", "actual_answer_changed"),
    ("| true |", "| TRUE |", "invalid_value"),
    ("| complete |", "| pass |", "invalid_value"),
    ("required_items_status[1]", "required_items_status[2]", "required_item_identity_changed"),
    ("必答项1：原始评分项", "必答项1：新口径", "required_item_text_changed"),
    ("material_id=1", "material_id=2", "material_identity_changed"),
    ("## HOLD01", "## HOLD99", "task_identity_or_order_changed"),
    ("### 回答 A", "### 回答 B", "answer_identity_or_order_changed"),
    ("复核时间：2026-12-08", "复核时间：随便", "reviewed_at_invalid"),
])
def test_invalid_or_changed_review_documents_are_rejected(old: str, new: str, error: str) -> None:
    data, markdown, _ = _fixture()
    with pytest.raises(ValueError, match=error):
        parse_markdown_scores(markdown.replace(old, new, 1), data)


def test_optional_edits_parse_but_missing_main_scores_do_not_count_as_reviewed() -> None:
    data, markdown, mapping = _fixture()
    markdown = markdown.replace("required_items_status[1]：待填写", "required_items_status[1]：met", 1)
    markdown = markdown.replace("material_id=1：待填写", "material_id=1：fact", 1)
    markdown = markdown.replace("| complete |", "| 待填写 |", 1)
    scores = parse_markdown_scores(markdown, data)
    summary = summarize_paired_scores(scores, data, mapping)
    assert not summary["all_main_scores_complete"]
    assert scores["tasks"][0]["answers"][0]["required_items_status"] == ["met"]
    assert scores["tasks"][0]["answers"][0]["materials"][0]["relevance"] == "fact"
    assert summary["per_arm"]["F0_current"]["reviewed"] == 1


def test_unsupported_bounded_answers_never_receive_supported_success_credit() -> None:
    data, markdown, mapping = _fixture()
    scores = parse_markdown_scores(markdown, data)
    before = scores["tasks"][0]["answers"][0]
    before.update(completion="partial")
    bounded = scores["tasks"][1]["answers"][1]
    bounded.update(evidence_compliant=False, unsupported_core_claim=True)
    original = deepcopy(scores)
    summary = summarize_paired_scores(scores, data, mapping)
    assert summary["per_arm"]["F1_reliability"]["insufficient_evidence_bounded"] == 1
    assert summary["per_arm"]["F1_reliability"]["insufficient_evidence_supported_success"] == 0
    assert summary["paired_changes"]["answerable_gains"] == ["HOLD01"]
    assert summary["paired_changes"]["insufficient_evidence_losses"] == ["HOLD02"]
    assert summary["paired_changes"]["new_unsupported_core_claim_tasks"] == ["HOLD02"]
    assert not summary["human_scoring_gate"]["no_previously_successful_task_regressions"]
    assert scores == original


@pytest.mark.parametrize("change", ["duplicate", "missing", "swap"])
def test_mapping_errors_cannot_change_anonymous_arm_attribution(change: str) -> None:
    data, markdown, mapping = _fixture()
    scores = parse_markdown_scores(markdown, data)
    if change == "duplicate":
        mapping["items"].append(deepcopy(mapping["items"][0]))
    elif change == "missing":
        mapping["items"].pop()
    else:
        mapping["items"][1]["arm"] = "F0_current"
    with pytest.raises(ValueError, match="mapping_identity_invalid|each_task_requires_both_arms"):
        summarize_paired_scores(scores, data, mapping)


def test_file_import_verifies_historical_manifest_and_preserves_human_originals(tmp_path: Path) -> None:
    data, markdown, mapping = _fixture()
    review = tmp_path / "04_集中复核"
    directory = review / "Markdown复核"
    directory.mkdir(parents=True)
    for name, value in (
        ("人工复核模板.json", data), ("解盲映射_评分后查看.json", mapping),
        ("实际作答材料索引.json", {"sources_sha256": {}}),
    ):
        (review / name).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    human = directory / "集中人工复核.md"
    human.write_text(markdown, encoding="utf-8")
    (directory / "导出记录.json").write_text(json.dumps({
        "source_files_sha256": {"人工复核模板.json": file_sha256(review / "人工复核模板.json")},
        "files": {"集中人工复核.md": "historical_blank_export_hash_not_human_score_hash"},
    }), encoding="utf-8")
    (tmp_path / "执行完成manifest.json").write_text(json.dumps({"files": [
        {"file": str(path.relative_to(tmp_path)), "sha256": file_sha256(path)}
        for path in (review / "人工复核模板.json", review / "解盲映射_评分后查看.json")
    ]}), encoding="utf-8")
    protected = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    output = tmp_path / "result"
    result = import_markdown_review(review, human, output)
    assert result["all_main_scores_complete"] is True
    assert result["recommendation"] == "keep_current_default_pending_checks"
    record = json.loads((output / "人评导入manifest.json").read_text(encoding="utf-8"))
    assert record["execution_manifest_originals_verified"] == 2
    assert record["human_completed_md_sha256"] == file_sha256(human)
    assert (output / "人工复核原件.md").read_bytes() == human.read_bytes()
    assert all(path.read_bytes() == original for path, original in protected.items())
    with pytest.raises(ValueError, match="output_exists"):
        import_markdown_review(review, human, output)
