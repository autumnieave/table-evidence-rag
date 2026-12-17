"""留出运行资格与参考差异：只读绑定资产，不将金标传入推理。"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

from eval.benchmark_assets import file_sha256
from eval.benchmark_snapshot import compare_reference_cells


def read_json(path: Path) -> Any:
    """读取本地JSON，不执行其中的SQL或指令。"""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_files(files: dict[str, str], root: Path) -> None:
    """校验登记文件，缺失或变化均中止。"""
    for name, digest in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or file_sha256(path) != digest:
            raise ValueError(f"holdout_bound_file_changed:{name}")


def compare_sql_reference(
    snapshot: dict[str, Any], reference: dict[str, Any], dataset: dict[str, Any],
) -> dict[str, Any]:
    """复用独立单元格对账，按既定元金额容差区分冲突、缺行与可比值。"""
    comparison = compare_reference_cells(snapshot, reference)
    facts = {
        (task["task_id"], fact["fact_id"]): fact
        for task in dataset["items"] for fact in task["facts"]
    }
    identifiers = [(cell["task_id"], cell["fact_id"]) for cell in reference["records"]]
    expected = {
        key for key, fact in facts.items()
        if len(fact.get("support", [])) == 1 and fact["support"][0].get("kind") == "sql"
    }
    if len(identifiers) != len(set(identifiers)) or set(identifiers) != expected:
        raise ValueError("holdout_reference_cell_set_changed")
    for item in comparison["items"]:
        fact = facts[(item["task_id"], item["fact_id"])]
        if fact["unit"] != "元" or Decimal(fact["value"]) != Decimal(item["snapshot_stored_value"]) * 10000:
            raise ValueError("holdout_reference_and_gold_value_mismatch")
        delta = None
        if item["matches"]:
            status = "match"
        elif item["matching_live_rows"] == 0:
            status = "data_missing"
        elif item["matching_live_rows"] != 1 or item["live_stored_value"] in {"None", None}:
            status = "ambiguous_or_null_data"
        else:
            delta = (Decimal(item["live_stored_value"]) - Decimal(item["snapshot_stored_value"])) * 10000
            status = "within_gold_tolerance" if abs(delta) <= Decimal(str(fact["absolute_tolerance"])) else "reference_conflict"
        item.update({
            "status": status, "delta_yuan": str(delta) if delta is not None else None,
            "absolute_tolerance_yuan": fact["absolute_tolerance"],
            "scoring_disposition": "unresolved_keep_denominator" if status == "reference_conflict" else "retain_original_gold",
        })
    comparison.update({
        "status_counts": dict(Counter(item["status"] for item in comparison["items"])),
        "unresolved_task_ids": sorted({
            item["task_id"] for item in comparison["items"] if item["status"] == "reference_conflict"
        }),
        "data_gap_task_ids": sorted({
            item["task_id"] for item in comparison["items"]
            if item["status"] in {"data_missing", "ambiguous_or_null_data"}
        }),
        "original_gold_modified": False,
        "missing_data_rule": "缺行不是参考自动失效；保留原事实及任务分母，按实际输出评数据覆盖和任务完成。",
        "conflict_rule": "未独立裁定前，不把新快照数值自动当新金标，也不因与旧值不同自动判模型错。",
    })
    return comparison


def prepare_qualification(
    root: Path, candidate_path: Path, dataset_path: Path, sources_path: Path,
    reference_path: Path, snapshot_path: Path, comparison_path: Path,
    audit_path: Path, protocol_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """检查已冻结业务、已批准题集与来源，生成可采集答案的显式资格。"""
    candidate = read_json(candidate_path)
    if candidate.get("business_candidate_frozen") is not True:
        raise ValueError("business_candidate_not_frozen")
    for key in ("business_and_prompt_sha256", "dependency_sha256", "protocol_and_data_files"):
        verify_files(candidate[key], root)
    for path in (dataset_path, sources_path, reference_path, snapshot_path, protocol_path):
        if candidate["protocol_and_data_files"].get(str(path.relative_to(root))) != file_sha256(path):
            raise ValueError("holdout_input_not_in_candidate_freeze")
    dataset = read_json(dataset_path)
    tasks = dataset["items"]
    ids = [task["task_id"] for task in tasks]
    counts = dict(Counter(task["category"] for task in tasks))
    required_counts = {
        "single_table": 15, "cross_period_or_table": 15, "sql": 5,
        "mixed_tools": 5, "multi_turn": 5, "insufficient_evidence": 15,
    }
    if (
        len(ids) != 60 or len(set(ids)) != 60 or counts != required_counts
        or dataset.get("human_gold_approved_count") != 60
        or any(task["split"] != "holdout" or task["human_review"]["status"] != "approved" for task in tasks)
    ):
        raise ValueError("holdout_approved_task_matrix_invalid")
    if any(
        task["mode"] != ("agent" if task["category"] in {"sql", "mixed_tools", "multi_turn"} else "rag")
        or (task["category"] != "multi_turn" and len(task["turns"]) != 1)
        for task in tasks
    ):
        raise ValueError("holdout_task_mode_or_turn_contract_changed")
    protocol = read_json(protocol_path)
    if (
        protocol["change"]["family_correlation_must_be_reported"] is not True
        or protocol["change"]["probability_sampling_or_independence_claim"] is not False
        or protocol["change"]["max_tasks_per_family"] is not None
    ):
        raise ValueError("accepted_cluster_scope_not_bound")
    sources = read_json(sources_path)
    material_files = {}
    for source in sources["sources"]:
        if source.get("qa_holdout_isolation_human_confirmed") is not True:
            raise ValueError("holdout_source_isolation_not_confirmed")
        for kind in ("pdf", "markdown"):
            material_files[source[f"{kind}_path"]] = source[f"{kind}_sha256"]
    verify_files(material_files, root)
    audit = read_json(audit_path)
    comparison_manifest = read_json(comparison_path)
    if (
        file_sha256(audit_path) != candidate["index_identity"]["audit_sha256"]
        or file_sha256(snapshot_path) not in candidate["protocol_and_data_files"].values()
        or file_sha256(comparison_path) != candidate["shared_run_manifest"]["sha256"]
    ):
        raise ValueError("holdout_snapshot_or_comparison_identity_changed")
    for name, digest in comparison_manifest["prompt_sha256"].items():
        if candidate["business_and_prompt_sha256"].get(name) != digest:
            raise ValueError("holdout_shared_prompt_not_frozen")
    review = compare_sql_reference(read_json(snapshot_path), read_json(reference_path), dataset)
    paired = [
        task["task_id"] for task in tasks
        if task["category"] in {"single_table", "cross_period_or_table"} and task["answerable"] is True
    ]
    if len(paired) != 30:
        raise ValueError("holdout_paired_rag_count_invalid")
    files = {
        str(path.relative_to(root)): file_sha256(path)
        for path in (
            candidate_path, dataset_path, sources_path, reference_path, snapshot_path,
            comparison_path, audit_path, protocol_path,
        )
    }
    source_manifest = Path(comparison_manifest["selected_config"]["FINANCIAL_SOURCE_MANIFEST_PATH"])
    if file_sha256(source_manifest) != comparison_manifest["selected_config"]["FINANCIAL_SOURCE_MANIFEST_SHA256"]:
        raise ValueError("financial_source_manifest_changed")
    files[str(source_manifest.relative_to(root))] = file_sha256(source_manifest)
    adapter_files = {
        str(path.relative_to(root)): file_sha256(path) for path in sorted((root / "eval").rglob("*.py"))
    }
    qualification = {
        "version": "holdout_execution_qualification_v1",
        "recorded_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "qualification_scope": "answer_collection_with_explicit_unresolved_references_not_final_accuracy",
        "bound_files_sha256": files, "source_material_sha256": material_files,
        "business_and_prompt_sha256": candidate["business_and_prompt_sha256"],
        "dependency_sha256": candidate["dependency_sha256"],
        "adapter_sha256": adapter_files,
        "dataset_sha256": file_sha256(dataset_path), "snapshot_sha256": file_sha256(snapshot_path),
        "selected_config": comparison_manifest["selected_config"],
        "task_ids_by_arm": {"current": ids, "A0": paired, "A1": paired, "A2": paired},
        "index_collection": audit["collection"], "index_points": audit["reported_points"],
        "unresolved_task_ids": review["unresolved_task_ids"],
        "data_gap_task_ids": review["data_gap_task_ids"],
        "formal_task_success_rate": None, "automatic_business_scoring": False,
        "not_sent_to_inference": True, "fixed_denominator": 60,
        "scope_note": "医药定向选材、按既定切片报告、披露文档家族相关性；不是概率独立抽样。",
        "first_attempt_policy": "保留首次失败及慢请求，不因错误重跑替换，不边看留出边改业务。",
    }
    return qualification, review


def verify_qualification(
    path: Path, root: Path, dataset: Path, snapshot: Path | None, arm: str,
    tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    """执行前重核全部绑定；只返回资格元数据，不返回金标或来源内容。"""
    record = read_json(path)
    version = record.get("version")
    if version not in {
        "holdout_execution_qualification_v1", "exposed_task_regression_qualification_v1",
        "exposed_task_comparison_qualification_v1",
        "unified_agent_regression_qualification_v1",
        "unified_agent_regression_qualification_v2",
    }:
        raise ValueError("unsupported_holdout_qualification")
    if version == "exposed_task_regression_qualification_v1":
        if record.get("evaluation_scope") != "exposed_task_repair_regression_not_unseen" or arm != "current":
            raise ValueError("regression_scope_or_arm_invalid")
    if version == "exposed_task_comparison_qualification_v1":
        if record.get("evaluation_scope") != "same_version_exposed_task_comparison_not_unseen":
            raise ValueError("comparison_scope_invalid")
        if record["task_ids_by_arm"] != comparison_task_matrix(read_json(dataset)):
            raise ValueError("comparison_full_matrix_required")
    if version in {"unified_agent_regression_qualification_v1", "unified_agent_regression_qualification_v2"}:
        from eval.agent.agent_protocol import SCOPE, RUN_VERSION, build_agent_protocol
        from eval.benchmark_budget import validate_budget

        protocol = build_agent_protocol(read_json(dataset))
        expected_gate = "P0_preparation_only_P1_budget_and_runtime_freeze_pending"
        if version == RUN_VERSION:
            validate_budget(record["protocol"]["budget"])
            protocol["budget"] = record["protocol"]["budget"]
            expected_gate = None
        if (
            arm != "B0" or record.get("evaluation_scope") != SCOPE
            or record.get("protocol") != protocol
            or record["task_ids_by_arm"] != protocol["task_ids_by_arm"]
            or record.get("execution_gate") != expected_gate
        ):
            raise ValueError("unified_agent_protocol_or_matrix_changed")
        verify_files(record["verification_tests_sha256"], root)
    for key in (
        "bound_files_sha256", "source_material_sha256", "business_and_prompt_sha256",
        "dependency_sha256", "adapter_sha256",
    ):
        verify_files(record[key], root)
    if (
        file_sha256(dataset) != record["dataset_sha256"] or snapshot is None
        or file_sha256(snapshot) != record["snapshot_sha256"]
    ):
        raise ValueError("holdout_dataset_or_snapshot_not_bound")
    if arm not in record["task_ids_by_arm"] or [task["task_id"] for task in tasks] != record["task_ids_by_arm"][arm]:
        raise ValueError("holdout_full_arm_task_set_required")
    from eval.pipeline.pipeline_benchmark import public_tasks

    expected = public_tasks(read_json(dataset), record["task_ids_by_arm"][arm])
    if version in {"unified_agent_regression_qualification_v1", "unified_agent_regression_qualification_v2"}:
        from eval.agent.agent_protocol import agent_public_tasks

        expected = agent_public_tasks(read_json(dataset), record["task_ids_by_arm"][arm])
    if tasks != expected:
        raise ValueError("holdout_public_task_input_changed")
    return {
        "verified": True, "file": str(path), "sha256": file_sha256(path),
        "snapshot_sha256": record["snapshot_sha256"],
        "selected_config": record["selected_config"],
        "business_and_prompt_sha256": record["business_and_prompt_sha256"],
        "task_ids_by_arm": record["task_ids_by_arm"],
        "unresolved_task_ids": record["unresolved_task_ids"],
        "data_gap_task_ids": record["data_gap_task_ids"],
        "fixed_denominator": record["fixed_denominator"], "automatic_business_scoring": False,
        "complete_reference_ready": not record["unresolved_task_ids"],
        "not_sent_to_inference": True,
        "evaluation_scope": record.get("evaluation_scope", "initial_holdout_collection"),
        **({
            "agent_config": record["agent_config"], "execution_gate": record["execution_gate"],
            "budget": record["protocol"]["budget"],
        } if version in {"unified_agent_regression_qualification_v1", "unified_agent_regression_qualification_v2"} else {}),
    }


def prepare_regression_qualification(
    baseline_path: Path, root: Path, dataset: Path, snapshot: Path, only: list[str],
    data_revision: Path | None = None,
) -> dict[str, Any]:
    """冻结已暴露题的修复版本，保留原题、金标、快照及首轮资格。

    参数为首轮资格、仓库、原题集、SQL快照、显式题号及可选数据修订。
    返回独立回归资格；新快照须逐格核验显式修订，不放行其他实验组。
    """
    baseline = read_json(baseline_path)
    if baseline.get("version") != "holdout_execution_qualification_v1":
        raise ValueError("regression_requires_original_qualification")
    for key in ("bound_files_sha256", "source_material_sha256", "dependency_sha256"):
        verify_files(baseline[key], root)
    if file_sha256(dataset) != baseline["dataset_sha256"]:
        raise ValueError("regression_original_inputs_changed")
    if data_revision is None and file_sha256(snapshot) != baseline["snapshot_sha256"]:
        raise ValueError("regression_original_inputs_changed")
    from eval.pipeline.pipeline_benchmark import public_tasks

    tasks = public_tasks(read_json(dataset), only)
    ids = [task["task_id"] for task in tasks]
    if not only or len(set(only)) != len(only) or not set(ids) <= set(baseline["task_ids_by_arm"]["current"]):
        raise ValueError("regression_task_selection_invalid")
    record = {
        **baseline,
        "version": "exposed_task_regression_qualification_v1",
        "recorded_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "evaluation_scope": "exposed_task_repair_regression_not_unseen",
        "task_ids_by_arm": {"current": ids}, "fixed_denominator": len(ids),
        "original_holdout_denominator": baseline["fixed_denominator"],
        "baseline_qualification_sha256": file_sha256(baseline_path),
        "business_and_prompt_sha256": {
            str(path.relative_to(root)): file_sha256(path)
            for path in sorted((root / "src").rglob("*"))
            if path.is_file() and "__pycache__" not in path.parts and (
                path.suffix == ".py"
                or (path.suffix in {".json", ".jsonl"} and (root / "src" / "prompts") in path.parents)
            )
        },
        "adapter_sha256": {
            str(path.relative_to(root)): file_sha256(path) for path in sorted((root / "eval").rglob("*.py"))
        },
        "first_attempt_policy": "独立保存修复回归首次请求，不替换首轮记录，不计作未见泛化或同版本消融。",
    }
    record["bound_files_sha256"] = {
        **baseline["bound_files_sha256"], str(baseline_path.relative_to(root)): file_sha256(baseline_path),
    }
    if data_revision is not None:
        revision = verify_data_revision(data_revision, root, baseline, dataset, snapshot)
        record["bound_files_sha256"].update(revision.pop("bound_files_sha256"))
        record.update(revision)
    return record


def comparison_task_matrix(dataset: dict[str, Any]) -> dict[str, list[str]]:
    """返回原60题和固定30题配对矩阵，不允许按新结果选择子集。"""
    tasks = dataset["items"]
    counts = dict(Counter(task["category"] for task in tasks))
    expected = {
        "single_table": 15, "cross_period_or_table": 15, "sql": 5,
        "mixed_tools": 5, "multi_turn": 5, "insufficient_evidence": 15,
    }
    ids = [task["task_id"] for task in tasks]
    paired = [
        task["task_id"] for task in tasks
        if task["category"] in {"single_table", "cross_period_or_table"}
        and task.get("answerable") is True
    ]
    if len(ids) != 60 or len(set(ids)) != 60 or counts != expected or len(paired) != 30:
        raise ValueError("comparison_original_60_30_matrix_required")
    return {"current": ids, "A0": paired, "A1": paired, "A2": paired}


def prepare_comparison_qualification(
    baseline_path: Path, root: Path, dataset: Path, snapshot: Path, protocol: Path,
    data_revision: Path | None = None,
) -> dict[str, Any]:
    """冻结共同修复后的完整同版本比较，保留首轮金标、分母及暴露声明。

    参数为首轮资格、仓库、原题集、快照、比较协议及可选已应用数据修订。
    返回独立资格；本轮不再宣称未见泛化，全部组共享同一资产冻结。
    """
    matrix = comparison_task_matrix(read_json(dataset))
    baseline = read_json(baseline_path)
    if matrix != baseline["task_ids_by_arm"]:
        raise ValueError("comparison_original_task_matrix_changed")
    record = prepare_regression_qualification(
        baseline_path, root, dataset, snapshot, matrix["current"], data_revision,
    )
    protocol_record = read_json(protocol)
    if (
        protocol_record.get("version") != "same_version_comparison_protocol_v1"
        or protocol_record.get("evaluation_scope") != "same_version_exposed_task_comparison_not_unseen"
        or protocol_record.get("task_ids_by_arm") != matrix
        or protocol_record.get("first_attempt_only") is not True
        or protocol_record.get("shared_correctness_repairs") is not True
    ):
        raise ValueError("comparison_protocol_invalid")
    record.update({
        "version": "exposed_task_comparison_qualification_v1",
        "evaluation_scope": "same_version_exposed_task_comparison_not_unseen",
        "task_ids_by_arm": matrix, "fixed_denominator": 60,
        "comparison_protocol_sha256": file_sha256(protocol),
        "first_attempt_policy": "同版本150份任务答案，各组仅一次，保留失败；不替换首轮，不声明未见泛化。",
    })
    record["bound_files_sha256"][str(protocol.resolve().relative_to(root.resolve()))] = file_sha256(protocol)
    return record


def cmd_pipeline_comparison_prepare(args: argparse.Namespace) -> int:
    """通过统一eval入口冻结同版本比较，仅读取资产，不发起模型请求。"""
    root = Path(__file__).resolve().parents[2]
    record = prepare_comparison_qualification(
        Path(args.baseline_qualification).resolve(), root, Path(args.dataset).resolve(),
        Path(args.sql_snapshot).resolve(), Path(args.protocol).resolve(),
        Path(args.data_revision).resolve() if args.data_revision else None,
    )
    from eval.pipeline.pipeline_benchmark import write_json

    write_json(Path(args.output), record)
    print(json.dumps({
        "output": str(Path(args.output).resolve()), "tasks_per_arm": {
            arm: len(ids) for arm, ids in record["task_ids_by_arm"].items()
        }, "scope": record["evaluation_scope"], "model_calls": 0,
    }, ensure_ascii=False))
    return 0


def verify_data_revision(
    path: Path, root: Path, baseline: dict[str, Any], dataset: Path, snapshot: Path,
) -> dict[str, Any]:
    """逐格核验财务数据修订，返回新快照与来源配置，保持原参考及题集不变。

    参数为显式修订文件、仓库、原资格、原题集及新快照。
    返回新资格所需字段；额外改格、改行、缺来源或参考漂移均中止。
    """
    from eval.benchmark_snapshot import KEY_FIELDS, TABLES
    from tools.financial_sources import load_financial_sources

    revision = read_json(path)
    if revision.get("version") != "financial_cell_revision_v1":
        raise ValueError("unsupported_data_revision")
    files = revision["bound_files_sha256"]
    verify_files(files, root)

    def bound_file(name: str) -> Path:
        target = root / revision[name]
        if revision[name] not in files:
            raise ValueError("revision_asset_not_bound")
        return target

    before_path = bound_file("before_snapshot")
    after_path = bound_file("after_snapshot")
    reference_path = bound_file("reference")
    if (
        baseline["bound_files_sha256"].get(revision["before_snapshot"]) != baseline["snapshot_sha256"]
        or file_sha256(before_path) != baseline["snapshot_sha256"]
        or after_path.resolve() != snapshot.resolve()
        or baseline["bound_files_sha256"].get(revision["reference"]) != file_sha256(reference_path)
    ):
        raise ValueError("revision_original_binding_mismatch")
    result = read_json(bound_file("application_result"))
    if result.get("status") != "committed_and_rechecked":
        raise ValueError("revision_not_applied")
    before, after = read_json(before_path), read_json(after_path)
    if set(before) != set(TABLES) or set(after) != set(TABLES):
        raise ValueError("revision_four_tables_required")

    def index(rows: list[dict[str, Any]]) -> dict[tuple[Any, ...], dict[str, Any]]:
        indexed = {tuple(row[field] for field in KEY_FIELDS): row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError("revision_duplicate_business_key")
        return indexed

    projected = {table: index(deepcopy(before[table])) for table in TABLES}
    operations = read_json(bound_file("write_plan"))
    if not operations or result.get("database_writes") != len(operations):
        raise ValueError("revision_write_count_mismatch")
    seen = set()
    for operation in operations:
        table, field, key = operation["table"], operation["field"], operation["key"]
        identity = (table, *(key[name] for name in KEY_FIELDS), field)
        if table not in TABLES or field in KEY_FIELDS or field == "serial_number" or identity in seen:
            raise ValueError("revision_invalid_or_duplicate_cell")
        seen.add(identity)
        row = projected[table].get(tuple(key[name] for name in KEY_FIELDS))
        if row is None or row.get(field) != operation["old_value"] or operation["new_value"] == operation["old_value"]:
            raise ValueError("revision_old_cell_mismatch")
        source = operation["source_path"]
        if (
            source not in files or files[source] != operation["source_sha256"]
            or type(operation["physical_page_1based"]) is not int or operation["physical_page_1based"] < 1
            or operation["storage_unit"] != "万元"
            or (Decimal(operation["source_value_yuan"]) / 10000).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP,
            ) != Decimal(operation["new_value"])
        ):
            raise ValueError("revision_source_or_unit_mismatch")
        row[field] = operation["new_value"]
    if projected != {table: index(after[table]) for table in TABLES}:
        raise ValueError("revision_unlisted_snapshot_change")
    manifest_path = bound_file("source_manifest")
    manifest_hash = file_sha256(manifest_path)
    manifest = load_financial_sources(SimpleNamespace(
        FINANCIAL_SOURCE_MANIFEST_PATH=str(manifest_path),
        FINANCIAL_SOURCE_MANIFEST_SHA256=manifest_hash,
    ))
    old_manifest_path = Path(baseline["selected_config"]["FINANCIAL_SOURCE_MANIFEST_PATH"])
    old_manifest = read_json(old_manifest_path)
    if (
        manifest is None or manifest["snapshot_sha256"] != file_sha256(snapshot)
        or (root / manifest["snapshot_path"]).resolve() != snapshot.resolve()
        or manifest["records"][:len(old_manifest["records"])] != old_manifest["records"]
        or manifest["cross_period_certifications"] != old_manifest["cross_period_certifications"]
    ):
        raise ValueError("revision_source_manifest_mismatch")
    for record in manifest["records"]:
        row = projected[record["table"]][tuple(record[name] for name in KEY_FIELDS)]
        if Decimal(row[record["field"]]) != Decimal(record["value"]):
            raise ValueError("revision_certified_value_mismatch")
    review = compare_sql_reference(after, read_json(reference_path), read_json(dataset))
    return {
        "snapshot_sha256": file_sha256(snapshot),
        "selected_config": {
            **baseline["selected_config"],
            "FINANCIAL_SOURCE_MANIFEST_PATH": str(manifest_path.resolve()),
            "FINANCIAL_SOURCE_MANIFEST_SHA256": manifest_hash,
        },
        "unresolved_task_ids": review["unresolved_task_ids"],
        "data_gap_task_ids": review["data_gap_task_ids"],
        "data_revision_sha256": file_sha256(path),
        "original_snapshot_sha256": baseline["snapshot_sha256"],
        "bound_files_sha256": {**files, str(path.relative_to(root)): file_sha256(path)},
    }


def cmd_pipeline_regression_prepare(args: argparse.Namespace) -> int:
    """统一eval入口冻结已暴露题的修复回归资格，不调用模型。"""
    root = Path(__file__).resolve().parents[2]
    record = prepare_regression_qualification(
        Path(args.baseline_qualification).resolve(), root, Path(args.dataset),
        Path(args.sql_snapshot), args.only,
        Path(args.data_revision).resolve() if getattr(args, "data_revision", "") else None,
    )
    from eval.pipeline.pipeline_benchmark import write_json

    write_json(Path(args.output), record)
    print(json.dumps({"output": str(Path(args.output).resolve()), "tasks": record["task_ids_by_arm"],
                      "scope": record["evaluation_scope"], "model_calls": 0}, ensure_ascii=False))
    return 0


def claim_execution(path: Path, arm: str, run_id: str, output: Path) -> None:
    """排他登记本组首次尝试，防止误操作重跑覆盖首轮失败。"""
    scope = read_json(path).get("evaluation_scope")
    prefix = {
        "exposed_task_repair_regression_not_unseen": "首次修复回归",
        "same_version_exposed_task_comparison_not_unseen": "首次统一比较",
    }.get(scope, "首次运行")
    claim = path.parent / f"{prefix}_{arm}.json"
    with claim.open("x", encoding="utf-8") as stream:
        json.dump({
            "arm": arm, "run_id": run_id, "output": str(output),
            "qualification_sha256": file_sha256(path),
            "started_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        }, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def cmd_pipeline_holdout_prepare(args: argparse.Namespace) -> int:
    """统一eval入口离线准备资格与差异报告，不调用模型或连接服务。"""
    root = Path(__file__).resolve().parents[2]
    qualification, comparison = prepare_qualification(
        root, *[
            Path(getattr(args, name)).resolve() for name in (
                "candidate", "dataset", "sources", "reference", "sql_snapshot",
                "comparison_manifest", "index_audit", "protocol",
            )
        ],
    )
    output = Path(args.out_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (("运行资格.json", qualification), ("SQL参考差异.json", comparison)):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# 留出SQL参考与当前快照只读对账", "",
        "单位：金额原值万元，差值及既定容差为元。原金标、数据库与问题均不修改。",
        "差异不自动改成新金标；冲突未独立裁定前保留未决及固定分母，缺行按数据覆盖失败评估。", "",
        "| 题目/事实 | 字段 | 原参考/万元 | 新快照/万元 | 差值/元 | 状态 |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for item in comparison["items"]:
        lines.append(
            f"| {item['task_id']}/{item['fact_id']} | {item['column']} | {item['snapshot_stored_value']} | "
            f"{item['live_stored_value']} | {item['delta_yuan']} | {item['status']} |"
        )
    lines.extend([
        "", f"统计：{comparison['status_counts']}。",
        f"参考未决题：{', '.join(comparison['unresolved_task_ids'])}。",
        f"数据缺口题：{', '.join(comparison['data_gap_task_ids'])}。",
        "资格仅允许固定任务的答案采集；SQL只读权限、服务配置、缓存关闭与在线索引还须实时预检。",
        "不得发布未闭合的最终正确率，不因冲突删除任务或重跑替换首轮。", "",
    ])
    (output / "参考对账说明.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "output": str(output), "status_counts": comparison["status_counts"],
        "unresolved_task_ids": comparison["unresolved_task_ids"],
        "data_gap_task_ids": comparison["data_gap_task_ids"], "model_calls": 0,
    }, ensure_ascii=False))
    return 0
