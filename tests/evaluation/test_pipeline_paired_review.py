"""配对评分离线回归：固定分母、真实身份与来源争议，不替用户改判。"""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from eval.pipeline.pipeline_paired_review import (
    ARMS, TASK_IDS, apply_source_adjudication, collect_forecast_dispute,
    load_verified_pairs, summarize_pairs,
)
from eval.pipeline.pipeline_review import file_digest


def make_rows() -> list[dict]:
    """模拟过滤无增量、精排增加两题、产品六题完整的录入标签。"""
    rows = []
    for task_id in TASK_IDS:
        for arm in ARMS:
            complete = arm == "A3" or (arm == "A2" and task_id in {"DEV01", "DEV04"})
            label = "complete" if complete else "incorrect" if task_id == "DEV05" else "false_refusal"
            rows.append({
                "task_id": task_id, "arm": arm,
                "score": {
                    "quality_label": label, "evidence_compliant": complete,
                    "required_fact_results": [{
                        "fact_id": task_id + "-F001", "result": "pass" if complete else "omitted",
                    }],
                    "reviewer": "", "reviewed_at": None,
                },
            })
    return rows


def test_pairs_count_complete_events_without_inventing_component_gain() -> None:
    """过滤结果为零也照报，全部六题作为分母，不把误拒答删除。"""
    rows = make_rows()
    original = deepcopy(rows)
    result = summarize_pairs(rows)
    assert [arm["complete_count"] for arm in result["arms"]] == [0, 0, 2, 6]
    assert [pair["complete_event_wins"] for pair in result["comparisons"]] == [0, 2, 4, 6]
    assert result["comparisons"][0]["complete_event_ties"] == 6
    assert result["comparisons"][1]["recorded_delta_percentage_points"] == pytest.approx(33.3333)
    assert result["formal_generalization_rate"] is None
    assert rows == original


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "empty_label", "empty_fact", "complete_conflict"])
def test_bad_matrix_or_inconsistent_labels_cannot_silently_count(mutation: str) -> None:
    """缺题、重复、未填或完整标签与事实冲突时拒绝汇总。"""
    rows = make_rows()
    if mutation == "missing":
        rows.pop()
    elif mutation == "duplicate":
        rows[-1] = rows[0]
    elif mutation == "empty_label":
        rows[0]["score"]["quality_label"] = None
    elif mutation == "empty_fact":
        rows[0]["score"]["required_fact_results"][0]["result"] = None
    else:
        rows[0]["score"]["quality_label"] = "complete"
    with pytest.raises(ValueError):
        summarize_pairs(rows)


def test_undetermined_keeps_denominator_and_explicit_unknown_list() -> None:
    """未裁定不冒充答错或从分母移除，配对中单独列出。"""
    rows = make_rows()
    rows[0]["score"]["quality_label"] = "undetermined"
    result = summarize_pairs(rows)
    assert result["arms"][0]["n_tasks"] == 6
    assert result["comparisons"][0]["undetermined_task_ids"] == ["DEV01"]


def test_dispute_uses_actual_generation_context_and_preserves_human_labels(tmp_path: Path) -> None:
    """引用卡片截断不等于模型缺证，来源争议不自动覆盖人工错误标签。"""
    rows = []
    for arm in ARMS[:-1]:
        path = tmp_path / f"{arm}.json"
        path.write_text(json.dumps({
            "generation_contexts": ["预计2025-2027年业务收入307/338/373亿元，同比11/10/10%"],
            "response": {"references": [{"text": "业务营业收入达到307"}]},
        }), encoding="utf-8")
        rows.append({
            "task_id": "DEV05", "arm": arm, "raw_file": str(path),
            "raw_file_sha256": file_digest(path), "score": {"quality_label": "incorrect"},
        })
    result = collect_forecast_dispute(rows)
    assert all(item["matching_generation_contexts"] for item in result["evidence"])
    assert result["human_labels_overwritten"] is False
    assert all(row["score"]["quality_label"] == "incorrect" for row in rows)


def prepare_bound_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    """建立可验证的真实评分模板、映射、原始回答及A3评分快照。"""
    run = tmp_path / "run"
    review_dir = run / "配对人工评分"
    review_dir.mkdir(parents=True)
    score_dir = tmp_path / "scores"
    score_dir.mkdir()
    rows = make_rows()
    mapping = []
    template_items = []
    review_items = []
    a3 = []
    source_scores = []
    for task_id in TASK_IDS:
        facts = [{"fact_id": task_id + "-F001", "value": 1}]
        candidates = []
        for index, arm in enumerate(ARMS):
            name = ("甲", "乙", "丙", "丁")[index]
            path = run / f"{task_id}_{arm}.json"
            path.write_text(json.dumps({
                "task_id": task_id, "arm": "current" if arm == "A3" else arm,
            }), encoding="utf-8")
            score = deepcopy(next(row["score"] for row in rows if row["task_id"] == task_id and row["arm"] == arm))
            mapping.append({
                "task_id": task_id, "arm": arm, "candidate": name,
                "raw_file": str(path), "raw_file_sha256": file_digest(path),
            })
            candidates.append({"candidate": name, "answer_file": f"{task_id}_{name}.md", **score})
            if arm == "A3":
                a3.append({"task_id": task_id, "raw_file_sha256": file_digest(path), "human_score": score})
                source_scores.append({"task_id": task_id, "human_score": score})
        item = {"task_id": task_id, "question": "公开问题", "required_elements": ["必答项"], "reference_facts": facts, "candidates": candidates}
        template_items.append(item)
        entered = deepcopy(item)
        entered["candidates"] = entered["candidates"][:-1]
        for candidate in entered["candidates"]:
            candidate["answer_file"] = str((review_dir / candidate["answer_file"]).resolve())
        review_items.append(entered)
    template = review_dir / "配对人工评分表.json"
    template.write_text(json.dumps({"items": template_items}), encoding="utf-8")
    (run / "评分完成后再看_候选组名映射.json").write_text(json.dumps({"items": mapping}), encoding="utf-8")
    source = score_dir / "人工评分原件快照.json"
    source.write_text(json.dumps({"items": source_scores}), encoding="utf-8")
    carryover = score_dir / "carryover.json"
    carryover.write_text(json.dumps({
        "source_review_sha256": file_digest(source), "items": a3,
    }), encoding="utf-8")
    review = score_dir / "review.json"
    review.write_text(json.dumps({
        "source_paired_review_sha256": file_digest(template), "items": review_items,
    }), encoding="utf-8")
    return review, run, carryover


def test_pair_bindings_verify_24_original_answers(tmp_path: Path) -> None:
    """原24回答、模板和A3评分均核对后才揭示候选并计算。"""
    review, run, carryover = prepare_bound_files(tmp_path)
    rows, provenance = load_verified_pairs(review, run, carryover)
    assert provenance["raw_answers_verified"] == 24
    assert len(rows) == 24
    assert [arm["complete_count"] for arm in summarize_pairs(rows)["arms"]] == [0, 0, 2, 6]


@pytest.mark.parametrize("mutation", ["answer", "gold", "candidate", "a3score"])
def test_modified_inputs_cannot_borrow_old_candidate_identity(tmp_path: Path, mutation: str) -> None:
    """候选身份、原始输出或金标改动必须阻止汇总。"""
    review, run, carryover = prepare_bound_files(tmp_path)
    if mutation == "answer":
        (run / "DEV01_A0.json").write_text("{}", encoding="utf-8")
    elif mutation == "a3score":
        content = json.loads(carryover.read_text(encoding="utf-8"))
        content["items"][0]["human_score"]["quality_label"] = "incorrect"
        carryover.write_text(json.dumps(content), encoding="utf-8")
    else:
        content = json.loads(review.read_text(encoding="utf-8"))
        if mutation == "gold":
            content["items"][0]["reference_facts"][0]["value"] = 2
        else:
            content["items"][0]["candidates"][0]["answer_file"] = "another_answer.md"
        review.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError):
        load_verified_pairs(review, run, carryover)


def prepare_adjudication(tmp_path: Path) -> tuple[list[dict], dict, dict]:
    """绑定三个真实输入及两个预测必答项，模拟用户接受来源规则。"""
    rows = make_rows()
    context = "华润三九《中医药健康引领者》预计2025-2027收入307/338/373亿元，同比11/10/10%"
    provenance = {"new_scores_sha256": "original-score-digest"}
    items = []
    for row in rows:
        if row["task_id"] != "DEV05" or row["arm"] == "A3":
            continue
        raw_path = tmp_path / (row["arm"] + ".json")
        raw_path.write_text(json.dumps({"generation_contexts": [context]}), encoding="utf-8")
        row.update(raw_file=str(raw_path), raw_file_sha256=file_digest(raw_path))
        row["score"]["required_fact_results"].append({"fact_id": "DEV05-F002", "result": "incorrect"})
        items.append({
            "task_id": "DEV05", "arm": row["arm"],
            "raw_file_sha256": row["raw_file_sha256"],
            "original_score": deepcopy(row["score"]),
            "accepted_fact_ids": ["DEV05-F001", "DEV05-F002"],
            "verified_generation_context": context,
        })
    return rows, {
        "decision": "accept_actual_cited_forecast", "user_statement": "接受，然后做什么",
        "bound_provenance": deepcopy(provenance), "items": items,
    }, provenance


def test_adjudication_preserves_original_scores_and_separates_pdf_check(tmp_path: Path) -> None:
    """裁定只改变三个有效标签，不伪造原人评、PDF复核或其他题结果。"""
    rows, decision, provenance = prepare_adjudication(tmp_path)
    original = deepcopy(rows)
    revised = apply_source_adjudication(rows, decision, provenance)
    assert rows == original
    assert [arm["complete_count"] for arm in summarize_pairs(revised)["arms"]] == [1, 1, 3, 6]
    assert [pair["complete_event_wins"] for pair in summarize_pairs(revised)["comparisons"]] == [0, 2, 3, 5]
    for before, after in zip(rows, revised):
        if before["task_id"] == "DEV05" and before["arm"] != "A3":
            assert after["recorded_score"] == before["score"]
            assert after["adjudication"]["independent_pdf_verification"] is False
            assert after["score"]["reviewed_at"] is None
        else:
            assert before == after


@pytest.mark.parametrize("mutation", ["provenance", "scope", "duplicate", "score", "answer", "context", "facts"])
def test_adjudication_rejects_unbound_or_expanded_acceptance(tmp_path: Path, mutation: str) -> None:
    """来源规则接受不能扩展成其他题审批或套用改动后的回答。"""
    rows, decision, provenance = prepare_adjudication(tmp_path)
    if mutation == "provenance":
        decision["bound_provenance"] = {}
    elif mutation == "scope":
        decision["items"][0]["task_id"] = "DEV01"
    elif mutation == "duplicate":
        decision["items"].append(decision["items"][0])
    elif mutation == "score":
        decision["items"][0]["original_score"]["quality_label"] = "complete"
    elif mutation == "answer":
        Path(rows[16]["raw_file"]).write_text("{}", encoding="utf-8")
    elif mutation == "context":
        decision["items"][0]["verified_generation_context"] += "人工新增句"
    else:
        decision["items"][0]["accepted_fact_ids"] = ["DEV05-F001"]
    with pytest.raises(ValueError):
        apply_source_adjudication(rows, decision, provenance)
