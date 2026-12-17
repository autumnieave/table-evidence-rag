"""求职专项评分协议：修订开发问法，分开原表覆盖、替代证据与跨表要求。"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Sequence

from core.source_tables import parse_source_tables
from eval.benchmark_assets import decode_markdown, dump_json, file_sha256, normalize, verify_corpus_sidecar
from eval.benchmark_gold_mapping import cell_value_matches
from eval.optimization.optimization_mapping import _bind_row_points
from eval.optimization.optimization_prepare import ROOT, table_ranking_metrics
from eval.pipeline.pipeline_benchmark import read_json


def revise_development_task(task: dict[str, Any], grid: Any) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """仅修订两道已发现歧义的旧开发题；返回副本和变更依据，不回写历史题。"""
    revised = deepcopy(task)
    identifier = task["qid"]
    if identifier not in {"BLIND|11", "BLIND|14"}:
        return revised, None
    before = {name: task[name] for name in ("question", "metric", "period")}
    if identifier == "BLIND|11":
        if (
            task["metric"] != "A市值" or task["period"] != "2024A"
            or task["value"] != "375.18" or task["unit"] != "亿元"
            or not grid.is_key_value or grid.has_header
        ):
            raise ValueError("unexpected_market_cap_revision_input")
        matching = [
            index for index, row in enumerate(grid.rows)
            if row[0] == "A市值(亿元)" and cell_value_matches(row[1], task["value"])
        ]
        if len(matching) != 1:
            raise ValueError("market_cap_cell_not_unique")
        revised.update({
            "question": (
                "根据《2024年净利YOY+35%，延续快速增长趋势》的“公司基本信息”原表，"
                "东阿阿胶列示的A市值是多少？请给出单位与来源，按报告基本信息快照口径回答。"
            ),
            "period": "report_snapshot",
        })
        basis = "两列基本信息卡没有2024年度列；只问原表快照，不由标题推断财务期间或市值测量日期。"
        cell = {
            "data_row_index": matching[0], "column_index": 1,
            "row_label": grid.rows[matching[0]][0], "column_header": grid.headers[1],
            "value_text": grid.rows[matching[0]][1], "period_basis": "report_snapshot_not_fiscal_year",
        }
    else:
        if (
            task["metric"] != "营业收入" or task["period"] != "2023A"
            or task["value"] != "7.6" or task["unit"] != "%"
            or "2023A" not in grid.headers
        ):
            raise ValueError("unexpected_growth_revision_input")
        column = grid.headers.index("2023A")
        matching = [
            index for index, row in enumerate(grid.rows)
            if row[0] == "营业收入(%)" and cell_value_matches(row[column], task["value"])
            and index > 0 and grid.rows[index - 1][0] == "成长能力"
        ]
        if len(matching) != 1:
            raise ValueError("growth_section_or_cell_not_verified")
        revised.update({
            "question": "研报“成长能力”分组中，佐力药业2023A营业收入增长率是多少？请给出单位与来源。",
            "metric": "营业收入增长率",
        })
        basis = "原表成长能力分组下营业收入(%)为增长率；7.6%不是收入金额，保持原值和原表集合。"
        cell = None
    change = {
        "task_id": identifier, "before": before,
        "after": {name: revised[name] for name in before},
        "reason": basis, "verified_snapshot_cell": cell,
        "applied_by": "Codex", "new_human_review_claimed": False,
        "historical_results_rewritten": False,
    }
    revised["scoring_revision"] = change
    return revised, change


def evidence_group_metrics(
    ranked_ids: Sequence[str], primary_gold_ids: Sequence[str],
    required_groups: Sequence[Sequence[str]], *, k: int = 10, status: str = "completed",
) -> dict[str, Any]:
    """原表分母不变；组内OR、组间AND；未运行为null，已失败保留分母计零。"""
    if (
        type(k) is not int or k <= 0 or not primary_gold_ids or not required_groups
        or any(not group for group in required_groups)
        or any(not isinstance(item, str) or not item for group in required_groups for item in group)
        or any(len(set(group)) != len(group) for group in required_groups)
    ):
        raise ValueError("invalid_evidence_groups")
    alternatives = [set(group) for group in required_groups]
    if (
        not set(primary_gold_ids) <= set().union(*alternatives)
        or any(left & right for index, left in enumerate(alternatives) for right in alternatives[index + 1:])
    ):
        raise ValueError("overlapping_or_dropped_gold_groups")
    if status not in {"completed", "failed", "not_run", "budget_not_started"}:
        raise ValueError("invalid_execution_status")
    if status != "completed" and ranked_ids:
        raise ValueError("ranking_without_completed_execution")
    primary = table_ranking_metrics(ranked_ids, primary_gold_ids, k)
    result: dict[str, Any] = {
        "status": status, "gold_tables": primary["gold_tables"], "required_groups": len(alternatives),
        "primary_table_metrics": None, "satisfied_groups": None, "group_recall": None,
        "all_required_groups_hit": None, "group_hit": None, "group_reciprocal_rank": None,
    }
    if status in {"not_run", "budget_not_started"}:
        return result
    ordered = list(dict.fromkeys(ranked_ids))[:k]
    satisfied = sum(bool(set(ordered) & group) for group in alternatives)
    first = next((rank for rank, identifier in enumerate(ordered, 1)
                  if any(identifier in group for group in alternatives)), None)
    result.update({
        "primary_table_metrics": primary, "satisfied_groups": satisfied,
        "group_recall": satisfied / len(alternatives),
        "all_required_groups_hit": satisfied == len(alternatives),
        "group_hit": int(satisfied > 0), "group_reciprocal_rank": 1 / first if first else 0.0,
    })
    return result


def verify_same_source_revenue_alternative(task: dict[str, Any], grid: Any, table_id: str) -> dict[str, Any]:
    """NEW02仅接受已核原PDF同报告的等价表，不跨来源按相同数字扩充金标。"""
    fact = task["facts_candidate"][0]
    notes = task["human_confirmation"].get("initial_review_notes", {})
    if (
        task["task_id"] != "NEW02" or task["human_confirmation"].get("approved") is not True
        or fact["source_sha256"] != table_id.rsplit("#t", 1)[0]
        or fact["metric_label"] != "营业收入" or fact["period_label"] != "2024A"
        or fact["unit_candidate"] != "百万元" or fact["actuality_candidate"] != "actual"
        or "第2页" not in json.dumps(notes, ensure_ascii=False)
        or "2024A" not in grid.headers
    ):
        raise ValueError("same_source_alternative_not_supported")
    column = grid.headers.index("2024A")
    matching = [
        index for index, row in enumerate(grid.rows)
        if normalize(row[0]) == "营业收入(百万元)" and cell_value_matches(row[column], fact["value_raw"])
    ]
    if len(matching) != 1:
        raise ValueError("alternative_metric_period_unit_or_value_mismatch")
    return {
        "data_row_index": matching[0], "column_index": column,
        "row_label": grid.rows[matching[0]][0], "column_header": grid.headers[column],
        "value_text": grid.rows[matching[0]][column], "unit": "百万元",
        "basis": "已接收复核的PDF第2页同值原表与第3页主表；只用于组内OR，原23表分母不变。",
        "new_human_review_claimed": False,
    }


def prepare_scoring_protocol(
    root: Path, prepared: Path, reviewed: Path, sidecar: Path, mapping_path: Path, output: Path,
) -> dict[str, Any]:
    """生成新评分副本及最小推理输入；核对输入哈希，保留缺行及全部原表分母。"""
    if output.exists():
        raise ValueError("output_already_exists")
    manifest = verify_corpus_sidecar(sidecar)
    accepted = read_json(reviewed / "manifest.json")
    for name, digest in accepted["files_sha256"].items():
        if file_sha256(reviewed / name) != digest:
            raise ValueError("accepted_review_files_changed")
    mapping_manifest = read_json(mapping_path.parent / "manifest.json")
    if mapping_manifest["files_sha256"].get(mapping_path.name) != file_sha256(mapping_path):
        raise ValueError("gold_mapping_changed")
    development_path = prepared / "retrieval_development_private.json"
    holdout_path = reviewed / "holdout_reviewed_private.json"
    gold_path = reviewed / "retrieval_gold_reviewed.json"
    inputs = [
        development_path, holdout_path, gold_path, reviewed / "manifest.json",
        sidecar / "manifest.json", mapping_path, mapping_path.parent / "manifest.json",
    ]
    before_hashes = {str(path.resolve()): file_sha256(path) for path in inputs}
    for path, digest in mapping_manifest["inputs_sha256"].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError("mapping_inputs_changed")
    sources = {source["sha256"]: source for source in manifest["sources"]}
    tables = {}
    with (sidecar / "tables.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            table = json.loads(line)
            tables[table["table_id"]] = table
    rows: dict[str, dict[int, list[Any]]] = defaultdict(lambda: defaultdict(list))
    with (sidecar / "points.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("table_id"):
                rows[record["table_id"]][record["raw_row_index"]].append(record["id"])
    parsed = {}
    source_hashes = {}

    def source_grid(identifier: str) -> Any:
        digest, ordinal = identifier.rsplit("#t", 1)
        if digest not in parsed:
            path = Path(sources[digest]["path"])
            if not path.is_absolute():
                path = root / path
            if file_sha256(path) != digest:
                raise ValueError("original_source_changed")
            source_hashes[str(path.resolve())] = digest
            parsed[digest] = parse_source_tables(decode_markdown(path.read_bytes()))
        table = parsed[digest][int(ordinal) - 1]
        if table["binding"]["table_text_sha256"] != tables[identifier]["raw_sha256"]:
            raise ValueError("original_table_changed")
        return table["grid"]

    original_dev = read_json(development_path)["items"]
    reviewed_tasks = {task["task_id"]: task for task in read_json(holdout_path)["items"]}
    gold = read_json(gold_path)["gold_tables"]
    records = deepcopy(read_json(mapping_path)["items"])
    lookup = {(record["split"], record["task_id"], record["table_id"]): record for record in records}
    if len(lookup) != len(records):
        raise ValueError("duplicate_mapping_records")
    revised_tasks, changes, protocols = [], [], []
    for task in original_dev:
        identifiers = [item["candidate_current_table_id"] for item in task["current_mapping"]]
        if len(identifiers) != len(task["gt_tables"]) or len(set(identifiers)) != len(identifiers):
            raise ValueError("development_gold_mapping_incomplete")
        grid = source_grid(identifiers[0])
        revised, change = revise_development_task(task, grid)
        revised_tasks.append(revised)
        if change:
            changes.append(change)
        for identifier in identifiers:
            source_grid(identifier)
            record = lookup[("development", task["qid"], identifier)]
            if task["qid"] == "BLIND|11":
                cell = deepcopy(change["verified_snapshot_cell"])
                cell.update(_bind_row_points(
                    tables[identifier], grid.rows[cell["data_row_index"]], cell["column_index"], rows[identifier],
                ))
                record.update({
                    "cells": [cell], "table_identity_and_cell_verified": True,
                    "status": "verified_cell_and_row_point" if cell["point_ids"] else "cell_or_row_point_missing",
                    "revision_basis": change["reason"],
                })
            if task["qid"] == "BLIND|14":
                revise_development_task(task, source_grid(identifier))
                record["scoring_wording_warnings"] = []
                record["revision_basis"] = change["reason"]
            if record.get("table_identity_and_cell_verified") is not True:
                raise ValueError("unverified_primary_gold_cell")
        protocols.append({
            "split": "development", "task_id": task["qid"], "primary_gold_table_ids": identifiers,
            "required_groups": [identifiers], "group_semantics": "any_original_alternative_source",
        })
    alternative_records = []
    for task_id, identifiers in gold.items():
        task = reviewed_tasks[task_id]
        groups = [[identifier] for identifier in identifiers]
        for identifier in identifiers:
            source_grid(identifier)
            record = lookup[("holdout", task_id, identifier)]
            if record.get("table_identity_and_cell_verified") is not True:
                raise ValueError("unverified_primary_gold_cell")
        if task_id == "NEW02":
            alternative_id = identifiers[0].rsplit("#t", 1)[0] + "#t2"
            grid = source_grid(alternative_id)
            cell = verify_same_source_revenue_alternative(task, grid, alternative_id)
            cell.update(_bind_row_points(
                tables[alternative_id], grid.rows[cell["data_row_index"]], cell["column_index"], rows[alternative_id],
            ))
            groups[0].append(alternative_id)
            alternative_records.append({"task_id": task_id, "table_id": alternative_id, "cell": cell})
        protocols.append({
            "split": "holdout", "task_id": task_id, "primary_gold_table_ids": identifiers,
            "required_groups": groups, "group_semantics": "all_groups_required_any_table_within_group",
        })
    expected_keys = {
        (protocol["split"], protocol["task_id"], identifier)
        for protocol in protocols for identifier in protocol["primary_gold_table_ids"]
    }
    if expected_keys != set(lookup):
        raise ValueError("unexpected_or_missing_gold_mapping_records")
    for protocol in protocols:
        evidence_group_metrics([], protocol["primary_gold_table_ids"], protocol["required_groups"], status="not_run")
    summary = {
        "status": "scoring_protocol_prepared_not_runtime_frozen",
        "revised_development_task_ids": [change["task_id"] for change in changes],
        "splits": {
            split: {
                "tasks": sum(item["split"] == split for item in protocols),
                "primary_gold_table_instances": sum(
                    len(item["primary_gold_table_ids"]) for item in protocols if item["split"] == split
                ),
                "required_evidence_groups": sum(
                    len(item["required_groups"]) for item in protocols if item["split"] == split
                ),
                "primary_cells_verified": sum(
                    record["split"] == split and record["table_identity_and_cell_verified"] for record in records
                ),
                "primary_target_rows_mapped": sum(
                    record["split"] == split and bool(record["cells"])
                    and all(cell["point_ids"] for cell in record["cells"]) for record in records
                ),
            } for split in ("development", "holdout")
        },
        "same_source_alternative_instances": len(alternative_records),
        "primary_gap_instances_preserved": sum(
            not record["cells"] or not all(cell["point_ids"] for cell in record["cells"]) for record in records
        ),
        "historical_gold_and_results_unchanged": True, "model_calls": 0, "index_mutations": 0,
        "runtime_frozen": False, "ready_for_paid_run": False,
        "recall_at_10": None, "business_success_rate": None,
    }
    if any(file_sha256(Path(path)) != digest for path, digest in {**before_hashes, **source_hashes}.items()):
        raise ValueError("input_changed_during_preparation")
    output.mkdir(parents=True)
    dump_json(output / "retrieval_development_revised_private.json", {"items": revised_tasks})
    dump_json(output / "retrieval_development_public.json", {
        "items": [{"task_id": task["qid"], "query": task["question"]} for task in revised_tasks],
    })
    dump_json(output / "development_wording_changes.json", {"changes": changes})
    dump_json(output / "retrieval_scoring_private.json", {
        "must_not_be_loaded_by_inference": True, "items": protocols,
        "primary_metric": "original_table_recall_at_10",
        "secondary_metric": "required_evidence_group_coverage_at_10",
        "missing_rows": "retain_all_primary_tables_and_groups_in_denominator",
        "answer_success": "not_inferred_from_retrieval_hits_requires_separate_answer_review",
        "unexecuted": "null_not_zero_or_success",
        "completed_failure": "retain_denominator_zero_hits",
    })
    dump_json(output / "revised_cell_mapping_private.json", {
        "must_not_be_loaded_by_inference": True, "items": records,
        "same_source_alternatives": alternative_records,
    })
    dump_json(output / "summary.json", summary)
    dump_json(output / "manifest.json", {
        "inputs_sha256": before_hashes, "source_sha256": source_hashes,
        "implementation_sha256": {
            str(Path(__file__).resolve()): file_sha256(Path(__file__)),
            str((ROOT / "eval/optimization/optimization_mapping.py").resolve()): file_sha256(ROOT / "eval/optimization/optimization_mapping.py"),
            str((ROOT / "eval/optimization/optimization_prepare.py").resolve()): file_sha256(ROOT / "eval/optimization/optimization_prepare.py"),
        },
        "files_sha256": {path.name: file_sha256(path) for path in output.glob("*.json")},
        "runtime_frozen": False,
    })
    return summary


def cmd_optimization_scoring(args: argparse.Namespace) -> int:
    """统一CLI只准备新评分副本，不重跑或改写历史实验。"""
    summary = prepare_scoring_protocol(
        ROOT, Path(args.prepared_dir), Path(args.reviewed_dir),
        Path(args.sidecar), Path(args.gold_mapping), Path(args.out_dir),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0
