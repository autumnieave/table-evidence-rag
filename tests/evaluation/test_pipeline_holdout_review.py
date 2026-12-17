"""留出评分核验回归：不改评分、固定分母、不把未决或拒答混成成功。"""

from copy import deepcopy
import json
from pathlib import Path
import random
from types import SimpleNamespace

import pytest

from eval.pipeline.pipeline_holdout_review import (
    ARMS, candidate_text, cmd_pipeline_holdout_review, load_verified_scores, summarize_scores,
)
from eval.pipeline.pipeline_review import file_digest


def make_score(label: str = "complete") -> dict:
    """构造已填写的事实与关系评分。"""
    return {
        "quality_label": label, "evidence_compliant": label == "complete",
        "required_fact_results": [{"fact_id": "F01", "status": "pass" if label == "complete" else "omitted"}],
        "required_relation_results": [{"relation": "保持期间", "status": "pass"}],
        "notes": "", "error_dimensions": [], "reviewer": "Codex", "reviewed_at": "2026-11-30T23:05:32+08:00",
    }


def make_rows() -> list[dict]:
    """构造一对净增成功和一对未决，另含不足题及数据缺口。"""
    rows = []
    for task_id in ("HOLD01", "HOLD02"):
        for arm in ("A0", "A1", "A2", "A3"):
            score = make_score("complete" if arm in {"A2", "A3"} else "false_refusal")
            if task_id == "HOLD02" and arm == "A3":
                score["quality_label"] = "undetermined"
                score["required_fact_results"][0]["status"] = "unverified"
            rows.append({
                "task_id": task_id, "arm": arm, "category": "single_table",
                "answerable": True, "reference_unresolved": False, "data_gap": False, "score": score,
            })
    insufficient = make_score()
    insufficient["quality_label"] = "correct_insufficient"
    rows.append({
        "task_id": "HOLD46", "arm": "A3", "category": "insufficient_evidence",
        "answerable": False, "reference_unresolved": False, "data_gap": False, "score": insufficient,
    })
    rows.append({
        "task_id": "HOLD42", "arm": "A3", "category": "multi_turn",
        "answerable": True, "reference_unresolved": False, "data_gap": True, "score": make_score("false_refusal"),
    })
    return rows


def test_separates_unresolved_insufficient_and_fixed_answerable_denominator() -> None:
    """不足题不抬高可答题完整率，缺行与未决均不删分母。"""
    rows = make_rows()
    original = deepcopy(rows)
    result = summarize_scores(rows, ["HOLD01", "HOLD02"])
    assert result["current_answerable"]["n_tasks"] == 3
    assert result["current_answerable"]["validated_complete_count"] == 1
    assert result["current_insufficient"]["validated_correct_insufficient_count"] == 1
    assert result["paired_comparisons"][1]["delta_percentage_points"] == 100
    assert result["paired_comparisons"][2]["delta_percentage_points"] is None
    assert result["paired_comparisons"][2]["complete_event_task_ids"]["undetermined"] == ["HOLD02"]
    assert result["independent_human_review_verified"] is False
    assert result["reviewer_counts"] == {"Codex": 10}
    assert rows == original


def test_inconsistent_success_labels_preserved_but_excluded_from_validated_success() -> None:
    """保留人工或模型原标签，矛盾完整标签不能自动计为已确认成功。"""
    rows = make_rows()
    rows[0]["score"]["quality_label"] = "complete"
    result = summarize_scores(rows, ["HOLD01", "HOLD02"])
    assert result["items"][0]["score"]["quality_label"] == "complete"
    assert result["items"][0]["validation_issues"]
    assert result["paired_groups"]["A0"]["validated_complete_count"] == 0


def test_reference_conflict_cannot_be_closed_by_label_alone() -> None:
    """历史参考冲突必须另行裁定，不能靠改标签冒充认证。"""
    rows = make_rows()
    rows[2]["reference_unresolved"] = True
    result = summarize_scores(rows, ["HOLD01", "HOLD02"])
    assert result["paired_groups"]["A2"]["validated_complete_count"] == 1
    assert "unresolved_reference_without_separate_adjudication" in result["items"][2]["validation_issues"]


@pytest.mark.parametrize("mutation", ["missing_arm", "duplicate", "empty_label", "invalid_fact", "empty_evidence"])
def test_incomplete_or_invalid_matrix_is_rejected(mutation: str) -> None:
    """缺题、重复和未填字段不能被当成普通失败吞掉。"""
    rows = make_rows()
    if mutation == "missing_arm":
        rows.pop(0)
    elif mutation == "duplicate":
        rows.append(deepcopy(rows[0]))
    elif mutation == "empty_label":
        rows[0]["score"]["quality_label"] = None
    elif mutation == "invalid_fact":
        rows[0]["score"]["required_fact_results"][0]["status"] = None
    else:
        rows[0]["score"]["evidence_compliant"] = None
    with pytest.raises(ValueError):
        summarize_scores(rows, ["HOLD01", "HOLD02"])


def write_json(path: Path, content: dict) -> None:
    """写入本地测试资产。"""
    path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")


def prepare_inputs(tmp_path: Path) -> SimpleNamespace:
    """建立有原始回答、随机候选及运行清单绑定的小型离线材料。"""
    run = tmp_path / "run"
    packet = run / "集中盲化评分"
    answers = packet / "候选回答"
    answers.mkdir(parents=True)
    task = {
        "task_id": "HOLD01", "category": "single_table", "turns": ["查收入"],
        "answerable": True, "facts": [{"fact_id": "F01", "value": "10"}],
        "required_relations": ["保持期间"], "missing_requirements": [],
    }
    dataset_path = tmp_path / "dataset.json"
    write_json(dataset_path, {"items": [task]})
    qualification_path = tmp_path / "qualification.json"
    write_json(qualification_path, {
        "dataset_sha256": file_digest(dataset_path),
        "task_ids_by_arm": {arm: ["HOLD01"] for arm in ARMS},
        "unresolved_task_ids": [], "data_gap_task_ids": [], "scope_note": "医药限定",
    })
    manifests = {}
    for arm in ARMS:
        directory = run / arm / "first"
        directory.mkdir(parents=True)
        write_json(directory / "run_manifest.json", {
            "arm": arm, "tasks": ["HOLD01"], "dataset_sha256": file_digest(dataset_path),
            "holdout_qualification_sha256": file_digest(qualification_path),
        })
        write_json(directory / "HOLD01.json", {
            "task_id": "HOLD01", "arm": arm, "category": "single_table",
            "response": {"content": "收入10"}, "error_type": None,
        })
        path = directory / "run_manifest.json"
        manifests[arm] = {"file": str(path), "sha256": file_digest(path)}
    arms = list(ARMS)
    random.Random("holdout-first-attempt-20261130").shuffle(arms)
    candidates = []
    mapping = []
    for index, arm in enumerate(arms, 1):
        name = f"候选{index}"
        raw_path = run / arm / "first/HOLD01.json"
        record = json.loads(raw_path.read_text(encoding="utf-8"))
        answer_path = answers / f"HOLD01_{name}.md"
        answer_path.write_text(candidate_text(task, record, name), encoding="utf-8")
        candidates.append({"candidate": name, "answer_file": str(answer_path), **make_score()})
        mapping.append({
            "task_id": "HOLD01", "candidate": name, "arm": arm,
            "raw_file": str(raw_path), "raw_file_sha256": file_digest(raw_path),
            "answer_file": str(answer_path), "answer_file_sha256": file_digest(answer_path),
        })
    review_path = packet / "人工评分表.json"
    write_json(review_path, {
        "n_tasks": 1, "n_answers": 4, "dataset_sha256": file_digest(dataset_path),
        "qualification_sha256": file_digest(qualification_path), "run_manifests": manifests,
        "items": [{
            "task_id": "HOLD01", "category": task["category"], "turns": task["turns"],
            "answerable": True, "reference_facts": task["facts"],
            "required_relations": task["required_relations"], "missing_requirements": [],
            "reference_unresolved": False, "data_gap": False, "candidates": candidates,
        }],
    })
    mapping_path = packet / "映射.json"
    write_json(mapping_path, {"items": mapping})
    return SimpleNamespace(
        review=str(review_path), mapping=str(mapping_path), dataset=str(dataset_path),
        qualification=str(qualification_path), run_dir=str(run), out_dir=str(tmp_path / "summary"),
    )


def test_cli_verifies_originals_snapshots_inputs_and_refuses_overwrite(tmp_path: Path) -> None:
    """首次生成独立报告和原件快照，二次调用不得覆盖。"""
    args = prepare_inputs(tmp_path)
    digest = file_digest(Path(args.review))
    assert cmd_pipeline_holdout_review(args) == 0
    output = Path(args.out_dir)
    assert file_digest(output / "review_snapshot.json") == digest
    assert file_digest(Path(args.review)) == digest
    summary = json.loads((output / "评分汇总.json").read_text(encoding="utf-8"))
    assert summary["n_answers"] == 4
    assert (output / "首轮效果报告.md").is_file()
    with pytest.raises(FileExistsError):
        cmd_pipeline_holdout_review(args)


@pytest.mark.parametrize("mutation", ["raw", "display", "gold", "fact_keys", "arm_swap", "manifest"])
def test_provenance_rejects_substituted_evidence(tmp_path: Path, mutation: str) -> None:
    """替换原始回答、候选展示、金标或身份时必须拒绝借用旧评分。"""
    args = prepare_inputs(tmp_path)
    review = json.loads(Path(args.review).read_text(encoding="utf-8"))
    if mutation == "raw":
        write_json(Path(args.run_dir) / "A0/first/HOLD01.json", {})
    elif mutation == "display":
        Path(review["items"][0]["candidates"][0]["answer_file"]).write_text("新回答", encoding="utf-8")
    elif mutation == "manifest":
        write_json(Path(args.run_dir) / "A0/first/run_manifest.json", {})
    elif mutation == "arm_swap":
        mapping = json.loads(Path(args.mapping).read_text(encoding="utf-8"))
        mapping["items"][0]["arm"] = "nonexistent"
        write_json(Path(args.mapping), mapping)
    else:
        if mutation == "gold":
            review["items"][0]["reference_facts"][0]["value"] = "999"
        else:
            review["items"][0]["candidates"][0]["required_fact_results"][0]["fact_id"] = "F02"
        write_json(Path(args.review), review)
    with pytest.raises(ValueError):
        load_verified_scores(
            Path(args.review), Path(args.mapping), Path(args.dataset),
            Path(args.qualification), Path(args.run_dir),
        )
