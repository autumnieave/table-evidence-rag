"""留出资格离线测试：资产冻结、参考冲突、固定分母及首次尝试保护。"""

from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from eval.benchmark_assets import file_sha256
from eval.pipeline.pipeline_benchmark import preflight, public_tasks
from eval.pipeline.pipeline_holdout import (
    claim_execution, compare_sql_reference, prepare_qualification, verify_qualification,
    prepare_regression_qualification,
    prepare_comparison_qualification,
)


def save(path: Path, value: dict) -> None:
    """创建离线测试资产。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def reference_inputs() -> tuple[dict, dict, dict]:
    """金额原值万元，金标元，SQL字段仅作为数据不执行。"""
    row = {"stock_code": "002107", "report_year": 2024, "report_period": "FY", "value": "10"}
    record = {
        "task_id": "HOLD31", "fact_id": "F01", "stock_code": "002107",
        "report_year": 2024, "report_period": "FY", "table": "income_sheet",
        "column": "value", "stored_value": "10", "reference_sql": "DO_NOT_EXECUTE",
    }
    fact = {
        "fact_id": "F01", "value": "100000", "unit": "元", "absolute_tolerance": 50,
        "support": [{"kind": "sql"}],
    }
    return {"income_sheet": [row]}, {"records": [record]}, {
        "items": [{"task_id": "HOLD31", "facts": [fact]}],
    }


@pytest.mark.parametrize(
    ("value", "status"),
    [("10", "match"), ("10.004", "within_gold_tolerance"), ("10.04", "reference_conflict"), (None, "ambiguous_or_null_data")],
)
def test_compare_retains_original_gold_and_uses_yuan_tolerance(value: str | None, status: str) -> None:
    """差异必须按原单位换算；不能把当前值自动当新金标。"""
    snapshot, reference, dataset = reference_inputs()
    snapshot["income_sheet"][0]["value"] = value
    originals = deepcopy((snapshot, reference, dataset))
    result = compare_sql_reference(snapshot, reference, dataset)
    assert result["items"][0]["status"] == status
    assert result["unresolved_task_ids"] == (["HOLD31"] if status == "reference_conflict" else [])
    assert result["reference_sql_executed"] == 0
    assert (snapshot, reference, dataset) == originals


@pytest.mark.parametrize("duplicate", [False, True])
def test_missing_or_duplicate_row_never_becomes_an_approved_new_reference(duplicate: bool) -> None:
    """缺行和重复键属于数据覆盖问题，不自动剔除问题或改正确值。"""
    snapshot, reference, dataset = reference_inputs()
    snapshot["income_sheet"] = snapshot["income_sheet"] * 2 if duplicate else []
    result = compare_sql_reference(snapshot, reference, dataset)
    assert result["data_gap_task_ids"] == ["HOLD31"]
    assert result["original_gold_modified"] is False


@pytest.mark.parametrize("mutation", ["missing_reference", "duplicate_reference", "gold_mismatch"])
def test_reference_cell_set_and_unit_normalization_must_match_gold(mutation: str) -> None:
    """参考缺失、重复或与原金标不同都不能静默批准。"""
    snapshot, reference, dataset = reference_inputs()
    if mutation == "missing_reference":
        reference["records"] = []
    elif mutation == "duplicate_reference":
        reference["records"] *= 2
    else:
        dataset["items"][0]["facts"][0]["value"] = "1"
    with pytest.raises(ValueError):
        compare_sql_reference(snapshot, reference, dataset)


def prepare_assets(tmp_path: Path) -> tuple[dict, dict, Path, Path]:
    """建立60个虚构任务、冻结版本及不可变材料，不访问网络。"""
    snapshot, reference, minimal = reference_inputs()
    paths = {name: tmp_path / (name + ".json") for name in (
        "candidate", "dataset", "sources", "reference", "snapshot", "comparison", "audit", "protocol",
    )}
    tasks = []
    categories = (
        ["single_table"] * 15 + ["cross_period_or_table"] * 15 + ["sql"] * 5
        + ["mixed_tools"] * 5 + ["multi_turn"] * 5 + ["insufficient_evidence"] * 15
    )
    for number, category in enumerate(categories, 1):
        tasks.append({
            "task_id": f"HOLD{number:02}", "split": "holdout", "category": category,
            "mode": "agent" if category in {"sql", "mixed_tools", "multi_turn"} else "rag",
            "endpoint": "/chat", "turns": ["公开问题", "继续问题"] if category == "multi_turn" else ["公开问题"],
            "answerable": category != "insufficient_evidence",
            "facts": minimal["items"][0]["facts"] if number == 31 else [],
            "human_review": {"status": "approved"},
        })
    save(paths["dataset"], {"items": tasks, "human_gold_approved_count": 60})
    save(paths["reference"], reference)
    save(paths["snapshot"], snapshot)
    save(paths["protocol"], {"change": {
        "family_correlation_must_be_reported": True,
        "probability_sampling_or_independence_claim": False, "max_tasks_per_family": None,
    }})
    paper = tmp_path / "paper.pdf"
    paper.write_bytes(b"synthetic")
    save(paths["sources"], {"sources": [{
        "qa_holdout_isolation_human_confirmed": True,
        "pdf_path": "paper.pdf", "pdf_sha256": file_sha256(paper),
        "markdown_path": "paper.pdf", "markdown_sha256": file_sha256(paper),
    }]})
    source_manifest = tmp_path / "financial_sources.json"
    save(source_manifest, {})
    save(paths["comparison"], {
        "prompt_sha256": {}, "selected_config": {
            "LLM_MODEL": "test-model",
            "FINANCIAL_SOURCE_MANIFEST_PATH": str(source_manifest),
            "FINANCIAL_SOURCE_MANIFEST_SHA256": file_sha256(source_manifest),
        },
    })
    save(paths["audit"], {"collection": "research_reports_v3_full", "reported_points": 57178})
    business = tmp_path / "business.py"
    business.write_text("pass\n", encoding="utf-8")
    adapter = tmp_path / "eval" / "adapter.py"
    adapter.parent.mkdir()
    adapter.write_text("pass\n", encoding="utf-8")
    save(paths["candidate"], {
        "business_candidate_frozen": True,
        "business_and_prompt_sha256": {"business.py": file_sha256(business)},
        "dependency_sha256": {},
        "protocol_and_data_files": {
            path.name: file_sha256(path) for name, path in paths.items()
            if name in {"dataset", "sources", "reference", "snapshot", "protocol"}
        },
        "shared_run_manifest": {"sha256": file_sha256(paths["comparison"])},
        "index_identity": {"audit_sha256": file_sha256(paths["audit"])},
    })
    qualification, comparison = prepare_qualification(
        tmp_path, *[paths[name] for name in (
            "candidate", "dataset", "sources", "reference", "snapshot", "comparison", "audit", "protocol",
        )],
    )
    output = tmp_path / "qualification.json"
    save(output, qualification)
    return paths, comparison, output, paper


def test_bound_qualification_exposes_no_gold_to_inference(tmp_path: Path) -> None:
    """资格输出固定60/30范围；推理只收到公开问题。"""
    paths, comparison, output, _ = prepare_assets(tmp_path)
    dataset = json.loads(paths["dataset"].read_text(encoding="utf-8"))
    tasks = public_tasks(dataset)[:30]
    proof = verify_qualification(output, tmp_path, paths["dataset"], paths["snapshot"], "A0", tasks)
    assert proof["verified"] is True
    assert proof["fixed_denominator"] == 60
    assert len(proof["task_ids_by_arm"]["current"]) == 60
    assert "facts" not in str(proof)
    assert "100000" not in str(proof)
    assert comparison["matched_cells"] == 1


@pytest.mark.parametrize("changed", ["dataset", "snapshot", "protocol", "business", "adapter", "material"])
def test_any_bound_asset_drift_stops_execution(tmp_path: Path, changed: str) -> None:
    """题目、快照、协议、业务、适配或证据文件变化均需要重新冻结。"""
    paths, _, output, paper = prepare_assets(tmp_path)
    tasks = public_tasks(json.loads(paths["dataset"].read_text(encoding="utf-8")))[:30]
    target = {
        **paths, "business": tmp_path / "business.py",
        "adapter": tmp_path / "eval" / "adapter.py", "material": paper,
    }[changed]
    target.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="bound_file_changed"):
        verify_qualification(output, tmp_path, paths["dataset"], paths["snapshot"], "A0", tasks)


@pytest.mark.parametrize("mutation", ["subset", "query_changed", "legacy_arm"])
def test_qualification_cannot_select_easy_tasks_or_change_questions(tmp_path: Path, mutation: str) -> None:
    """显式资格只允许既定完整任务集合，不能换题或放行旧R组。"""
    paths, _, output, _ = prepare_assets(tmp_path)
    tasks = public_tasks(json.loads(paths["dataset"].read_text(encoding="utf-8")))[:30]
    arm = "A0"
    if mutation == "subset":
        tasks.pop()
    elif mutation == "query_changed":
        tasks[0]["turns"] = ["新问题"]
    else:
        arm = "R0"
    with pytest.raises(ValueError):
        verify_qualification(output, tmp_path, paths["dataset"], paths["snapshot"], arm, tasks)


def test_duplicate_first_attempt_claim_cannot_silently_rerun(tmp_path: Path) -> None:
    """采集前排他登记，重复命令不产生第二个替代首轮。"""
    qualification = tmp_path / "qualification.json"
    save(qualification, {})
    claim_execution(qualification, "A0", "run-one", tmp_path / "run-one")
    with pytest.raises(FileExistsError):
        claim_execution(qualification, "A0", "run-two", tmp_path / "run-two")
    assert json.loads((tmp_path / "首次运行_A0.json").read_text(encoding="utf-8"))["run_id"] == "run-one"


def test_exposed_task_regression_preserves_old_freeze_and_rejects_other_arms(tmp_path: Path) -> None:
    paths, _, original, _ = prepare_assets(tmp_path)
    original_hash = file_sha256(original)
    (tmp_path / "business.py").write_text("changed_business\n", encoding="utf-8")
    record = prepare_regression_qualification(
        original, tmp_path, paths["dataset"], paths["snapshot"], ["HOLD01", "HOLD36"],
    )
    output = tmp_path / "regression" / "qualification.json"
    save(output, record)
    tasks = public_tasks(json.loads(paths["dataset"].read_text(encoding="utf-8")), ["HOLD01", "HOLD36"])
    proof = verify_qualification(output, tmp_path, paths["dataset"], paths["snapshot"], "current", tasks)
    assert proof["fixed_denominator"] == 2
    assert proof["evaluation_scope"] == "exposed_task_repair_regression_not_unseen"
    assert file_sha256(original) == original_hash
    with pytest.raises(ValueError, match="regression_scope_or_arm"):
        verify_qualification(output, tmp_path, paths["dataset"], paths["snapshot"], "A0", tasks)
    with pytest.raises(ValueError, match="full_arm_task_set"):
        verify_qualification(output, tmp_path, paths["dataset"], paths["snapshot"], "current", tasks[:1])
    claim_execution(output, "current", "repair-one", tmp_path / "run")
    assert (output.parent / "首次修复回归_current.json").is_file()


def test_current_preflight_requires_same_process_shared_config() -> None:
    """终端配置符合不代表API进程已加载同一模型配置。"""
    result = preflight(
        Mock(), {"collection": "research_reports_v3_full", "reported_points": 57178},
        "current", {"selected_config": {"LLM_MODEL": "old-model"}},
        tasks=[{"split": "holdout", "mode": "rag"}],
        holdout_qualification={"verified": True, "selected_config": {"LLM_MODEL": "frozen-model"}},
    )
    assert "holdout_api_shared_config_mismatch" in result["blockers"]


def comparison_assets(tmp_path: Path) -> tuple[dict, Path, Path]:
    """构造同版本比较所需的冻结协议，不读真实留出结果。"""
    paths, _, original, _ = prepare_assets(tmp_path)
    protocol = tmp_path / "comparison_protocol.json"
    baseline = json.loads(original.read_text(encoding="utf-8"))
    save(protocol, {
        "version": "same_version_comparison_protocol_v1",
        "evaluation_scope": "same_version_exposed_task_comparison_not_unseen",
        "task_ids_by_arm": baseline["task_ids_by_arm"],
        "first_attempt_only": True, "shared_correctness_repairs": True,
    })
    return paths, original, protocol


@pytest.mark.parametrize("arm", ["current", "A0", "A1", "A2"])
def test_same_version_comparison_preserves_exact_matrix_and_old_qualification(
    tmp_path: Path, arm: str,
) -> None:
    """新资格放行固定60/30完整集合，旧资格和历史成绩保持不变。"""
    paths, original, protocol = comparison_assets(tmp_path)
    old_hash = file_sha256(original)
    record = prepare_comparison_qualification(
        original, tmp_path, paths["dataset"], paths["snapshot"], protocol,
    )
    output = tmp_path / "new_comparison" / "qualification.json"
    save(output, record)
    tasks = public_tasks(json.loads(paths["dataset"].read_text(encoding="utf-8")), record["task_ids_by_arm"][arm])
    proof = verify_qualification(output, tmp_path, paths["dataset"], paths["snapshot"], arm, tasks)
    assert proof["evaluation_scope"] == "same_version_exposed_task_comparison_not_unseen"
    assert len(tasks) == (60 if arm == "current" else 30)
    assert file_sha256(original) == old_hash
    claim_execution(output, arm, "new-comparison", tmp_path / "run")
    assert (output.parent / f"首次统一比较_{arm}.json").is_file()


@pytest.mark.parametrize("mutation", ["shrink_matrix", "protocol_drift", "wrong_scope"])
def test_same_version_comparison_rejects_matrix_and_protocol_drift(
    tmp_path: Path, mutation: str,
) -> None:
    """不能缩小分母、改协议或冒充首次未见测试。"""
    paths, original, protocol = comparison_assets(tmp_path)
    record = prepare_comparison_qualification(
        original, tmp_path, paths["dataset"], paths["snapshot"], protocol,
    )
    if mutation == "shrink_matrix":
        record["task_ids_by_arm"]["A0"].pop()
    elif mutation == "wrong_scope":
        record["evaluation_scope"] = "initial_holdout_collection"
    else:
        save(protocol, {"changed": True})
    output = tmp_path / "comparison.json"
    save(output, record)
    tasks = public_tasks(json.loads(paths["dataset"].read_text(encoding="utf-8")))[:30]
    with pytest.raises(ValueError):
        verify_qualification(output, tmp_path, paths["dataset"], paths["snapshot"], "A0", tasks)


def revision_assets(tmp_path: Path) -> tuple[dict[str, Path], dict, dict]:
    """构造错误旧值、独立来源与已应用的新快照，不访问数据库或真实留出答案。"""
    paths = {name: tmp_path / f"{name}.json" for name in (
        "baseline", "dataset", "before", "after", "reference", "plan",
        "manifest", "old_manifest", "result", "revision",
    )}
    snapshot, reference, dataset = reference_inputs()
    snapshot["income_sheet"][0] = {
        "stock_code": "002107", "report_year": 2024, "report_period": "FY", "net_profit": "11.00",
    }
    for table in ("cash_flow_sheet", "balance_sheet", "core_performance_indicators_sheet"):
        snapshot[table] = []
    dataset["items"][0].update(
        split="holdout", category="sql", mode="agent", endpoint="/chat", turns=["测试公司2024年净利润"],
    )
    reference["records"][0]["column"] = "net_profit"
    save(paths["before"], snapshot)
    after = deepcopy(snapshot)
    after["income_sheet"][0]["net_profit"] = "10.00"
    save(paths["after"], after)
    save(paths["dataset"], dataset)
    save(paths["reference"], reference)
    paper = tmp_path / "source.pdf"
    paper.write_bytes(b"synthetic source")
    operation = {
        "table": "income_sheet", "field": "net_profit",
        "key": {"stock_code": "002107", "report_year": 2024, "report_period": "FY"},
        "old_value": "11.00", "new_value": "10.00", "storage_unit": "万元",
        "source_value_yuan": "100000.00", "source_path": paper.name,
        "source_sha256": file_sha256(paper), "physical_page_1based": 1,
    }
    save(paths["plan"], [operation])
    save(paths["old_manifest"], {"records": [], "cross_period_certifications": []})
    save(paths["manifest"], {
        "version": "financial_source_v1", "snapshot_path": paths["after"].name,
        "snapshot_sha256": file_sha256(paths["after"]), "cross_period_certifications": [],
        "records": [{
            **operation["key"], "table": "income_sheet", "field": "net_profit",
            "value": "10.00", "scope": "consolidated_net_profit", "period_basis": "year_to_date",
            "source_path": paper.name, "source_sha256": file_sha256(paper), "physical_page_1based": 1,
        }],
    })
    save(paths["result"], {"status": "committed_and_rechecked", "database_writes": 1})
    baseline = {
        "version": "holdout_execution_qualification_v1",
        "bound_files_sha256": {
            paths[name].name: file_sha256(paths[name])
            for name in ("before", "reference", "dataset", "old_manifest")
        },
        "source_material_sha256": {}, "dependency_sha256": {},
        "business_and_prompt_sha256": {}, "adapter_sha256": {},
        "dataset_sha256": file_sha256(paths["dataset"]), "snapshot_sha256": file_sha256(paths["before"]),
        "selected_config": {
            "LLM_MODEL": "unchanged-model",
            "FINANCIAL_SOURCE_MANIFEST_PATH": str(paths["old_manifest"]),
            "FINANCIAL_SOURCE_MANIFEST_SHA256": file_sha256(paths["old_manifest"]),
        },
        "task_ids_by_arm": {"current": ["HOLD31"]}, "fixed_denominator": 1,
        "unresolved_task_ids": ["HOLD31"], "data_gap_task_ids": [],
    }
    save(paths["baseline"], baseline)
    revision = {
        "version": "financial_cell_revision_v1",
        "before_snapshot": paths["before"].name, "after_snapshot": paths["after"].name,
        "reference": paths["reference"].name, "write_plan": paths["plan"].name,
        "source_manifest": paths["manifest"].name, "application_result": paths["result"].name,
        "bound_files_sha256": {
            **{
                paths[name].name: file_sha256(paths[name])
                for name in ("before", "after", "reference", "plan", "manifest", "result")
            },
            paper.name: file_sha256(paper),
        },
    }
    save(paths["revision"], revision)
    return paths, baseline, revision


def test_applied_revision_binds_new_data_and_preserves_original_qualification(tmp_path: Path) -> None:
    """新版本只更新数据及来源配置；旧资格和旧参考保持冻结。"""
    paths, baseline, _ = revision_assets(tmp_path)
    original_hash = file_sha256(paths["baseline"])
    result = prepare_regression_qualification(
        paths["baseline"], tmp_path, paths["dataset"], paths["after"], ["HOLD31"], paths["revision"],
    )
    assert result["original_snapshot_sha256"] == baseline["snapshot_sha256"]
    assert result["snapshot_sha256"] == file_sha256(paths["after"])
    assert result["unresolved_task_ids"] == []
    assert result["fixed_denominator"] == 1
    assert result["selected_config"]["LLM_MODEL"] == "unchanged-model"
    assert result["selected_config"]["FINANCIAL_SOURCE_MANIFEST_SHA256"] == file_sha256(paths["manifest"])
    output = tmp_path / "revised_qualification.json"
    save(output, result)
    tasks = public_tasks(json.loads(paths["dataset"].read_text(encoding="utf-8")))
    proof = verify_qualification(output, tmp_path, paths["dataset"], paths["after"], "current", tasks)
    assert proof["evaluation_scope"] == "exposed_task_repair_regression_not_unseen"
    assert file_sha256(paths["baseline"]) == original_hash
    with pytest.raises(ValueError, match="original_inputs_changed"):
        prepare_regression_qualification(
            paths["baseline"], tmp_path, paths["dataset"], paths["after"], ["HOLD31"],
        )


@pytest.mark.parametrize("mutation", [
    "extra_cell", "duplicate_row", "new_row", "old_value", "wrong_unit",
    "unbound_source", "pending_application", "wrong_certification", "original_reference",
])
def test_revision_rejects_unlisted_changes_or_unproven_sources(tmp_path: Path, mutation: str) -> None:
    """即使重算修订文件指纹，也不能越过旧资产、逐格白名单与来源约束。"""
    paths, _, revision = revision_assets(tmp_path)
    target = None
    if mutation in {"extra_cell", "duplicate_row", "new_row"}:
        target = paths["after"]
        changed = json.loads(target.read_text(encoding="utf-8"))
        row = changed["income_sheet"][0]
        if mutation == "extra_cell":
            row["unexpected_field"] = "1"
        else:
            added = deepcopy(row)
            if mutation == "new_row":
                added["stock_code"] = "999999"
            changed["income_sheet"].append(added)
    elif mutation in {"old_value", "wrong_unit"}:
        target = paths["plan"]
        changed = json.loads(target.read_text(encoding="utf-8"))
        changed[0]["old_value" if mutation == "old_value" else "storage_unit"] = "12.00" if mutation == "old_value" else "元"
    elif mutation == "unbound_source":
        revision["bound_files_sha256"].pop("source.pdf")
    elif mutation == "pending_application":
        target, changed = paths["result"], {"status": "dry_run_passed_not_applied", "database_writes": 0}
    elif mutation == "wrong_certification":
        target = paths["manifest"]
        changed = json.loads(target.read_text(encoding="utf-8"))
        changed["records"][0]["value"] = "12.00"
    else:
        target = paths["reference"]
        changed = json.loads(target.read_text(encoding="utf-8"))
        changed["records"][0]["stored_value"] = "11.00"
    if target is not None:
        save(target, changed)
        revision["bound_files_sha256"][target.name] = file_sha256(target)
    save(paths["revision"], revision)
    with pytest.raises(ValueError):
        prepare_regression_qualification(
            paths["baseline"], tmp_path, paths["dataset"], paths["after"], ["HOLD31"], paths["revision"],
        )
