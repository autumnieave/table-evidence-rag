"""联合留出计分的真实排名占位、跨表AND、单元格完整性及匿名复核边界。"""

import json
from pathlib import Path

import pytest

from eval.benchmark_assets import dump_json, file_sha256
from eval.optimization.optimization_holdout import QUOTAS, build_protocol
from eval.optimization.optimization_holdout_results import (
    capture_ranks, export_agent_review, grouped_delivery, grouped_ranking, import_holdout_review,
    paired_agent_changes, provider_statistics, summarize_agent_reviews,
)


def test_grouped_ranking_keeps_duplicate_and_unmapped_rank_positions() -> None:
    groups = [["primary", "alternative"], ["other_required"]]
    missed = grouped_ranking(["noise"] * 10 + ["primary", "other_required"], groups, 10)
    assert not missed["hit"] and missed["covered_groups"] == 0
    partial = grouped_ranking([None, "alternative", "alternative"], groups, 10)
    assert partial["hit"] and not partial["all_required_groups"]
    assert partial["reciprocal_rank"] == .5
    assert grouped_ranking(["alternative", "other_required"], groups, 10)["all_required_groups"]


def test_all_cells_in_a_table_and_all_required_source_groups_must_be_visible() -> None:
    groups = [["first", "equivalent"], ["second"]]
    assert not grouped_delivery({"first": [True, False], "second": [True]}, groups)
    assert not grouped_delivery({"first": [True, True]}, groups)
    assert grouped_delivery({"first": [False], "equivalent": [True], "second": [True, True]}, groups)
    with pytest.raises(ValueError, match="delivery_groups"):
        grouped_delivery({}, [])


def test_ambiguous_retrieval_stages_are_not_silently_overwritten() -> None:
    with pytest.raises(ValueError, match="ambiguous_holdout"):
        capture_ranks({"stages": [{"stage": "rerank"}, {"stage": "rerank"}]}, None)


def test_provider_cost_uses_reported_usage_keeps_attempts_and_checks_original_response(tmp_path: Path) -> None:
    scope = {"task_id": "SYNTH", "arm": "A1", "turn": 1, "phase": "turn"}
    row = {
        "call_id": "synthetic", "request_scope": scope, "model": "qwen3.5-plus",
        "reserved_cny": .5, "http_status": 200,
        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
    }
    dump_json(tmp_path / "provider_usage/synthetic.json", row)
    dump_json(tmp_path / "provider_requests/synthetic.json", {"call_id": "synthetic", "request_scope": scope})
    response = {"call_id": "synthetic", "http_status": 200, "response_json": {"usage": row["usage"]}}
    dump_json(tmp_path / "provider_responses/synthetic.json", response)
    prices = {"models": {"qwen3.5-plus": {"conservative_per_million": {"input": 4, "output": 24}}}}
    result = provider_statistics(tmp_path, prices)
    assert result["attempts"] == 1 and result["reserved_cny"] == "0.5"
    assert result["usage_list_price_estimate_cny"] == "0.00088" and result["not_invoice"]
    assert result["task_or_arm_unattributed_attempts"] == 0
    response["response_json"]["usage"]["completion_tokens"] = 999
    (tmp_path / "provider_responses/synthetic.json").write_text(json.dumps(response), encoding="utf-8")
    with pytest.raises(ValueError, match="response_usage_mismatch"):
        provider_statistics(tmp_path, prices)


def test_review_preserves_real_answers_and_both_turns_without_filling_scores(tmp_path: Path) -> None:
    run = tmp_path / "run"
    task = {"task_id": "SYNTH", "category": "multi_turn", "turns": ["先查2023", "继续查2024"]}
    reference = {
        "task_id": "SYNTH", "answerable": True,
        "facts_candidate": [{"entity": "合成公司", "year": 2024, "period": "FY", "field": "income",
                             "value_raw": "123.45", "unit_candidate": "万元", "converted_yuan_candidate": "1234500"}],
        "required_relations_candidate": ["应沿用公司并比较两年。"],
    }
    records = []
    for arm in ("A1", "A2"):
        capture = {
            "turns": [
                {"request": {"question": question}, "result": {
                    "content": f"原始第{number}轮回答，数值123.45。",
                    "references": [{"evidence_id": f"R0123456789ab-E{number}", "text": "合成来源"}],
                }} for number, question in enumerate(task["turns"], 1)
            ],
            "runtime_capture": {"events": []},
        }
        dump_json(run / "agent" / arm / "capture.json", capture)
        records.append({"task_id": "SYNTH", "arm": arm, "folder": arm})
    output = tmp_path / "review"
    result = export_agent_review(output, {"tasks": [task]}, {"SYNTH": reference}, records, run)
    text = (output / "逐题复核/SYNTH.md").read_text(encoding="utf-8")
    assert "原始第1轮回答，数值123.45。" in text and "原始第2轮回答，数值123.45。" in text
    assert text.count("| completion | 待填写 |") == 2
    assert text.count("| evidence_compliant | 待填写 |") == 2
    assert "不能直接等同于实际生成材料" in (output / "核查材料/SYNTH_A.md").read_text(encoding="utf-8")
    assert result["answers"] == result["pending_scores"] == 2
    assert not result["ai_quality_initial_review_done"]
    mapping = json.loads((output / "review_mapping_private.json").read_text(encoding="utf-8"))
    assert set(mapping["SYNTH"].values()) == {"A1", "A2"}


def _review_import_fixture(root: Path) -> tuple[Path, Path, list[dict]]:
    tasks = [
        {"task_id": f"SYNTH-{category}-{index}", "category": category,
         "turns": ["合成问题"] * (2 if category == "multi_turn" else 1),
         "mode": "agent", "endpoint": "/chat"}
        for category, count in QUOTAS.items() for index in range(count)
    ]
    protocol = build_protocol(tasks)
    binding, results = root / "binding", root / "results"
    run = binding / "collection"
    records = []
    for entry in protocol["agent_schedule"]:
        folder = f"case-{entry['sequence']:03d}"
        record = {**entry, "folder": folder, "status": "completed", "case_id": folder}
        records.append(record)
        dump_json(run / "agent" / folder / "capture.json", {
            "turns": [{"request": {"question": question}, "result": {"content": "原始数值123.45", "references": []}}
                      for question in entry["turns"]],
            "runtime_capture": {"events": []},
        })
    dump_json(run / "agent/records.json", {"items": records})
    dump_json(run / "summary.json", {"joint_collection_complete": True, "errors": []})
    dump_json(run / "manifest.json", {"files_sha256": {
        path.relative_to(run).as_posix(): file_sha256(path) for path in run.rglob("*") if path.is_file()
    }})
    dump_json(binding / "protocol.json", protocol)
    dump_json(binding / "binding.json", {"inputs_sha256": {}, "sealed_reference_sha256": {}})
    dump_json(binding / "manifest.json", {"files_sha256": {
        name: file_sha256(binding / name) for name in ("protocol.json", "binding.json")
    }})
    references = {
        task["task_id"]: {"task_id": task["task_id"], "answerable": task["category"] != "insufficient_evidence",
                          "facts_candidate": [], "required_relations_candidate": ["合成评分边界"]}
        for task in tasks
    }
    export_agent_review(results / "人工复核", protocol, references, records, run)
    dump_json(results / "source_and_fact_groups.json", {
        "scope": "synthetic", "company_source_groups": {"合成来源": [task["task_id"] for task in tasks]},
        "shared_report_groups": {},
    })
    dump_json(results / "summary.json", {
        "costs": {"by_arm": {arm: {"reserved_cny": "1", "usage_list_price_estimate_cny": ".1"}
                              for arm in ("A1", "A2")}},
        "agent_runtime": {arm: {"fresh_instance_task_p95_seconds": 10} for arm in ("A1", "A2")},
    })
    dump_json(results / "manifest.json", {
        "collection_manifest_sha256": file_sha256(run / "manifest.json"),
        "files_sha256": {path.relative_to(results).as_posix(): file_sha256(path)
                        for path in results.rglob("*") if path.is_file()},
    })
    for task in tasks:
        path = results / "人工复核/逐题复核" / (task["task_id"] + ".md")
        completion = "complete" if references[task["task_id"]]["answerable"] else "bounded"
        text = path.read_text(encoding="utf-8")
        text = text.replace("| completion | 待填写 |", f"| completion | {completion} |")
        text = text.replace("| evidence_compliant | 待填写 |", "| evidence_compliant | true |")
        text = text.replace("| unsupported_core_claim | 待填写 |", "| unsupported_core_claim | false |")
        path.write_text(text, encoding="utf-8")
    return binding, results, tasks


def test_imported_confirmation_does_not_turn_unsupported_complete_into_success(tmp_path: Path) -> None:
    binding, results, tasks = _review_import_fixture(tmp_path)
    task_id = tasks[0]["task_id"]
    mapping = json.loads((results / "人工复核/review_mapping_private.json").read_text(encoding="utf-8"))
    label = next(label for label, arm in mapping[task_id].items() if arm == "A2")
    path = results / "人工复核/逐题复核" / (task_id + ".md")
    text = path.read_text(encoding="utf-8")
    prefix, block = text.split(f"<!-- SCORE {label} -->", 1)
    block = block.replace("| unsupported_core_claim | false |", "| unsupported_core_claim | true |", 1)
    path.write_text(prefix + f"<!-- SCORE {label} -->" + block, encoding="utf-8")
    summary = import_holdout_review(results, binding, tmp_path / "imported", "用户确认AI初审", "2026-12-16", "确认评分")
    assert summary["imported_answers"] == 80 and summary["imported_score_fields"] == 240
    assert summary["arms"]["A1"]["complete_and_supported"] == 34
    assert summary["arms"]["A2"]["complete_label_answerable"] == 34
    assert summary["arms"]["A2"]["complete_and_supported"] == 33
    assert summary["paired_changes"]["new_unsupported_core_claim_tasks"] == [task_id]
    assert not summary["A2_passes_frozen_screen"]
    assert summary["new_provider_attempts"] == 0 and not summary["production_defaults_changed"]
    assert summary["verified_immutable_review_files"] > 80
    assert "非独立人工盲评" in summary["review_method"]


@pytest.mark.parametrize("mutation", ["answer", "pending", "labels", "template", "material", "capture"])
def test_review_import_rejects_changed_answers_assets_and_unfilled_scores(tmp_path: Path, mutation: str) -> None:
    binding, results, tasks = _review_import_fixture(tmp_path)
    path = results / "人工复核/逐题复核" / (tasks[0]["task_id"] + ".md")
    if mutation in {"answer", "pending", "labels"}:
        text = path.read_text(encoding="utf-8")
        before, after = {
            "answer": ("原始数值123.45", "改过的数值999"),
            "pending": ("| completion | complete |", "| completion | 待填写 |"),
            "labels": ("<!-- SCORE B -->", "<!-- SCORE A -->"),
        }[mutation]
        path.write_text(text.replace(before, after, 1), encoding="utf-8")
    elif mutation == "template":
        (results / "人工复核/review_templates.json").write_text("{}", encoding="utf-8")
    elif mutation == "material":
        next((results / "人工复核/核查材料").glob("*.md")).write_text("替换工具材料", encoding="utf-8")
    else:
        (binding / "collection/agent/case-001/capture.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="changed|pending|identity"):
        import_holdout_review(results, binding, tmp_path / "imported", "用户", "2026-12-16", "确认评分")
    assert not (tmp_path / "imported").exists()


def test_success_denominators_and_pair_changes_keep_missing_tasks_and_new_claims_separate() -> None:
    rows = []
    for arm in ("A1", "A2"):
        for task_id, answerable in (("FACT", True), ("MISSING", False)):
            rows.append({
                "arm": arm, "task_id": task_id, "answerable": answerable, "execution_status": "completed",
                "completion": "complete" if answerable else "bounded",
                "evidence_compliant": arm == "A1", "unsupported_core_claim": arm == "A2" and answerable,
            })
    baseline = summarize_agent_reviews(rows[:2])
    assert baseline["complete_and_supported"] == baseline["insufficient_evidence_compliant"] == 1
    candidate = summarize_agent_reviews(rows[2:])
    assert candidate["complete_label_answerable"] == 1 and candidate["successful_tasks"] == 0
    changes = paired_agent_changes(rows)
    assert changes["regressions"] == ["FACT", "MISSING"]
    assert changes["new_unsupported_core_claim_tasks"] == ["FACT"]
    with pytest.raises(ValueError, match="pairs"):
        paired_agent_changes(rows + [rows[0]])
