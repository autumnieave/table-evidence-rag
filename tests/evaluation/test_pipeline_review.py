"""人工评分离线汇总测试：不改判、不混旧参考、不将执行成功当业务成功。"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.pipeline.pipeline_review import cmd_pipeline_review, summarize_review, verify_inputs


def make_review() -> dict:
    """构造一个完整答题和一个有边界的部分回答。"""
    return {
        "n_tasks": 2, "status": "pending", "formal_labels_filled": 0,
        "items": [
            {
                "task_id": "DEV01", "category": "single_table", "answerability": "full",
                "allowed_quality_labels": ["complete", "partial"],
                "turns": [{"response": {"content": "答案"}}],
                "human_score": {
                    "quality_label": "complete", "evidence_compliant": True,
                    "required_fact_results": [{"fact_id": "F1", "status": "pass"}],
                    "reviewer": "SQ", "reviewed_at": None,
                },
            },
            {
                "task_id": "DEV19", "category": "insufficient_evidence", "answerability": "partial",
                "allowed_quality_labels": ["partial", "incorrect"],
                "original_dynamic_values_are_historical_only": True,
                "remaining_reference_gap": "指定名单未知",
                "turns": [{"response": {"content": "有限样本回答"}}],
                "human_score": {
                    "quality_label": "partial", "evidence_compliant": None,
                    "required_fact_results": [{"fact_id": "F2", "status": None}],
                    "reviewer": "SQ", "reviewed_at": None,
                },
            },
        ],
    }


def test_summary_preserves_labels_and_does_not_publish_unbound_accuracy() -> None:
    """顶层旧pending不覆盖逐题标签，partial和未知证据不算完整成功。"""
    review = make_review()
    original = deepcopy(review)
    summary = summarize_review(review)
    assert summary["labels_filled"] == 2
    assert summary["human_label_counts"] == {"complete": 1, "partial": 1}
    assert summary["evidence_label_counts"] == {"true": 1, "unknown": 1}
    assert summary["formal_task_success_rate"] is None
    assert summary["fact_level_accuracy"] is None
    assert summary["items"][1]["unfilled_fact_ids"] == ["F2"]
    assert review == original


def test_complete_with_reference_gap_keeps_label_and_flags_conflict() -> None:
    """人评完整但参考未闭合时单独提示，不擅自重写为正确或错误。"""
    review = make_review()
    item = review["items"][0]
    item["original_dynamic_values_are_historical_only"] = True
    item["remaining_reference_gap"] = "跨期范围未认证"
    item["human_score"]["required_fact_results"][0]["status"] = None
    summary = summarize_review(review)
    assert summary["complete_with_validation_issues"] == ["DEV01"]
    assert summary["items"][0]["human_label"] == "complete"
    assert len(summary["items"][0]["validation_issues"]) == 3


@pytest.mark.parametrize("mutation", ["duplicate", "count", "label", "fact", "evidence"])
def test_malformed_scores_are_rejected(mutation: str) -> None:
    """重复题、数量、非法标签、事实状态与布尔证据标签不得悄悄进入统计。"""
    review = make_review()
    if mutation == "duplicate":
        review["items"][1]["task_id"] = "DEV01"
    elif mutation == "count":
        review["n_tasks"] = 20
    elif mutation == "label":
        review["items"][0]["human_score"]["quality_label"] = "good"
    elif mutation == "fact":
        review["items"][0]["human_score"]["required_fact_results"][0]["status"] = "good"
    else:
        review["items"][0]["human_score"]["evidence_compliant"] = "true"
    with pytest.raises(ValueError):
        summarize_review(review)


def prepare_run(tmp_path: Path) -> tuple[dict, Path]:
    """生成原始运行、输入哈希与人工评分的真实本地文件绑定。"""
    review = make_review()
    manifest = tmp_path / "run_manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    review["run_manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    review["input_files"] = {
        "dataset": {"path": str(manifest), "sha256": review["run_manifest_sha256"]},
    }
    for item in review["items"]:
        (tmp_path / f"{item['task_id']}.json").write_text(json.dumps({
            "task_id": item["task_id"], "turns": item["turns"],
        }), encoding="utf-8")
    return review, tmp_path


def test_answer_changed_in_review_fails_provenance_check(tmp_path: Path) -> None:
    """嵌入评分文件的回答被改写时，不能沿用原运行身份统计。"""
    review, run_dir = prepare_run(tmp_path)
    assert verify_inputs(review, run_dir)["verified"]
    review["items"][0]["turns"][0]["response"]["content"] = "人工改过的回答"
    with pytest.raises(ValueError, match="provenance_mismatch"):
        verify_inputs(review, run_dir)


def test_command_writes_new_artifacts_without_editing_scores(tmp_path: Path) -> None:
    """输出只写新目录，保留来源快照和空时间戳，拒绝覆盖已有汇总。"""
    review, run_dir = prepare_run(tmp_path)
    path = tmp_path / "review.json"
    path.write_text(json.dumps(review), encoding="utf-8")
    original = path.read_bytes()
    args = SimpleNamespace(review=str(path), run_dir=str(run_dir), out_dir=str(tmp_path / "summary"))
    assert cmd_pipeline_review(args) == 0
    assert path.read_bytes() == original
    output = tmp_path / "summary"
    assert (output / "人工评分原件快照.json").read_bytes() == original
    carryover = json.loads((output / "A3开发6题已评分_复用记录.json").read_text(encoding="utf-8"))
    assert carryover["items"][0]["human_score"]["reviewed_at"] is None
    with pytest.raises(FileExistsError):
        cmd_pipeline_review(args)
