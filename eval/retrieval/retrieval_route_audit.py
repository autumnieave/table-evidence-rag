"""正式检索完成后的离线证据审计；汇总代理语义标注，不生成答案。"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import hashlib
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from eval.retrieval.retrieval_routes import ROOT, deny_network, file_hash, load_runtime, read_json, write_json


STATUSES = {"covered", "partial", "missing", "ambiguous", "not_applicable"}


def verify_manifest(directory: Path, root: Path | None = None) -> int:
    """验证相对目录或项目根绑定的文件清单，禁止目录逃逸和重复项。"""
    manifest_path = directory / ("manifest.json" if root is None else "交付指纹.json")
    allowed = (root or directory).resolve()
    entries = read_json(manifest_path)["files"]
    seen = set()
    for entry in entries:
        path = (allowed / entry["path"]).resolve()
        if not path.is_relative_to(directory.resolve()) or path in seen:
            raise ValueError("audit_manifest_path_or_duplicate")
        if file_hash(path) != entry["sha256"]:
            raise ValueError("audit_manifest_hash_changed")
        seen.add(path)
    if not seen:
        raise ValueError("audit_empty_manifest")
    return len(seen)


def required_checks(reference: dict[str, Any]) -> dict[str, bool]:
    """保留原参考项身份，派生计算及无依据成因归属不算检索必需项。"""
    if not reference["answerable"]:
        return {}
    if reference.get("facts"):
        return {
            fact["fact_id"]: "前项减后项" not in fact["metric"]
            for fact in reference["facts"]
        }
    return {
        f"V{index:02d}": text != "错误来源尚不能确定"
        for index, text in enumerate(reference["image_required_facts"], 1)
    }


def assess_record(
    result: dict[str, Any], annotation: dict[str, Any], reference: dict[str, Any],
    expected_documents: set[str],
) -> dict[str, Any]:
    """将语义判断绑定到实际送入上下文的原文片段，缺失判断仍需人工或代理审查。"""
    required = required_checks(reference)
    checks = annotation["checks"]
    if len(checks) != len(required) or {check["id"] for check in checks} != set(required):
        raise ValueError("audit_reference_checks_incomplete")
    items = result["evidence"]["items"]
    context = result["evidence"]["context"]
    if any(item["payload"]["content"] not in context for item in items):
        raise ValueError("audit_payload_not_in_final_context")
    audited = []
    for check in checks:
        status = check["status"]
        if status not in STATUSES or not check.get("reason"):
            raise ValueError("audit_status_or_reason")
        if required[check["id"]] == (status == "not_applicable"):
            raise ValueError("audit_required_check_cannot_be_excluded")
        if not isinstance(check["raw_value_present"], bool):
            raise ValueError("audit_raw_value_must_be_boolean")
        citations = []
        for quote in check["quotes"]:
            if quote["document_id"] not in expected_documents or not quote["text"].strip():
                raise ValueError("audit_quote_source_or_empty")
            matching = [
                item for item in items
                if item["payload"]["document_id"] == quote["document_id"]
                and quote["text"] in item["payload"]["content"]
                and quote["text"] in context
            ]
            if not matching:
                raise ValueError("audit_quote_not_in_final_evidence")
            citations.extend({
                "candidate_id": item["candidate_id"],
                "document_id": quote["document_id"], "quote": quote["text"],
            } for item in matching)
        if status in {"covered", "partial", "ambiguous"} and not citations:
            raise ValueError("audit_positive_status_requires_quote")
        audited.append({**check, "required_for_retrieval": required[check["id"]], "citations": citations})
    scored = [check for check in audited if check["required_for_retrieval"]]
    counts = Counter(check["status"] for check in scored)
    complete = bool(scored) and counts["covered"] == len(scored)
    recoverable = bool(scored) and all(
        check["status"] == "covered"
        or check["status"] == "ambiguous" and check["raw_value_present"]
        for check in scored
    )
    target_crop = reference.get("page_mapping", {}).get("target_crop", {}).get("path")
    return {
        "task_id": result["task_id"], "group": result["group"], "slice": reference["slice"],
        "answerable": reference["answerable"], "checks": audited,
        "required_check_count": len(scored), "covered_checks": counts["covered"],
        "check_status_counts": dict(counts), "complete_unambiguous": complete,
        "complete_if_header_conflict_recovered": recoverable,
        "all_raw_values_located": all(check["raw_value_present"] for check in scored) if scored else None,
        "issue_ids": annotation["issue_ids"], "note": annotation["note"],
        "target_image_link_in_context": Path(target_crop).name in context if target_crop else None,
        "pixels_supplied": False,
        "context_sha256": hashlib.sha256(context.encode("utf-8")).hexdigest(),
        "not_answer_accuracy": True,
    }


def summarize_rows(rows: list[dict[str, Any]], common_tasks: set[str]) -> dict[str, Any]:
    """按共同可答题配对，缺证据题及非适用视觉题不进入同一分母。"""
    summaries = []
    for group in ("R0", "RQ", "T"):
        for scope in ("all_applicable", "common_T", "table_slice", "visual_slice"):
            selected = [
                row for row in rows if row["group"] == group and row["answerable"]
                and (
                    scope == "all_applicable" or scope == "common_T" and row["task_id"] in common_tasks
                    or scope == "table_slice" and row["slice"] == "T"
                    or scope == "visual_slice" and row["slice"] == "V"
                )
            ]
            if not selected:
                continue
            summaries.append({
                "group": group, "scope": scope, "answerable_tasks": len(selected),
                "complete_unambiguous": sum(row["complete_unambiguous"] for row in selected),
                "complete_if_header_conflict_recovered": sum(
                    row["complete_if_header_conflict_recovered"] for row in selected
                ),
                "required_checks": sum(row["required_check_count"] for row in selected),
                "covered_checks": sum(row["covered_checks"] for row in selected),
                "all_raw_values_located_tasks": sum(row["all_raw_values_located"] is True for row in selected),
            })
    lookup = {(row["group"], row["task_id"]): row for row in rows}
    pairs = []
    for group in ("RQ", "T"):
        task_ids = sorted(
            row["task_id"] for row in rows
            if row["group"] == group and row["task_id"] in common_tasks and row["answerable"]
        )
        for task_id in task_ids:
            baseline, candidate = lookup["R0", task_id], lookup[group, task_id]
            base_ids = {check["id"] for check in baseline["checks"] if check["status"] == "covered"}
            candidate_ids = {check["id"] for check in candidate["checks"] if check["status"] == "covered"}
            pairs.append({
                "group": group, "task_id": task_id,
                "new_covered_check_ids": sorted(candidate_ids - base_ids),
                "lost_covered_check_ids": sorted(base_ids - candidate_ids),
                "new_complete": candidate["complete_unambiguous"] and not baseline["complete_unambiguous"],
                "lost_complete": baseline["complete_unambiguous"] and not candidate["complete_unambiguous"],
                "new_issue_ids": sorted(set(candidate["issue_ids"]) - set(baseline["issue_ids"])),
                "identical_final_context": baseline["context_sha256"] == candidate["context_sha256"],
            })
    table_pairs = [pair for pair in pairs if pair["group"] == "T"]
    net_checks = sum(
        len(pair["new_covered_check_ids"]) - len(pair["lost_covered_check_ids"]) for pair in table_pairs
    )
    improved_tasks = [pair["task_id"] for pair in table_pairs if pair["new_covered_check_ids"]]
    return {
        "summaries": summaries, "paired_common_answerable": pairs,
        "T_admission": {
            "net_new_covered_checks": net_checks, "improved_tasks": improved_tasks,
            "new_issue_tasks": [pair["task_id"] for pair in table_pairs if pair["new_issue_ids"]],
            "decision": "not_admitted_no_positive_increment" if net_checks <= 0 else "pending_family_and_risk_review",
            "route_admitted_to_S3": False,
        },
    }


def audit_formal_run(
    run_dir: Path, protocol_path: Path, reference_path: Path, annotations_path: Path,
    source_dir: Path, output: Path, root: Path = ROOT,
) -> dict[str, Any]:
    """校验正式运行及冻结来源，离线汇总既有语义标注并写到独立新目录。"""
    if output.exists():
        raise ValueError("audit_output_already_exists")
    if output.resolve().is_relative_to(run_dir.resolve()) or output.resolve().is_relative_to(protocol_path.parent.resolve()):
        raise ValueError("audit_cannot_write_into_frozen_inputs")
    with deny_network() as attempts:
        run_manifest_count = verify_manifest(run_dir)
        frozen_manifest_count = verify_manifest(protocol_path.parent, root)
        run = read_json(run_dir / "run.json")
        protocol = read_json(run_dir / "protocol.json")
        if run.get("execution") != "live" or run.get("answer_generated") is not False:
            raise ValueError("audit_requires_live_retrieval_only")
        if (
            file_hash(run_dir / "protocol.json") != run["protocol_sha256"]
            or file_hash(protocol_path) != protocol["parent"]["parent_protocol_sha256"]
        ):
            raise ValueError("audit_protocol_hash_changed")
        parent, tasks, _ = load_runtime(protocol_path, root)
        if file_hash(reference_path) != parent["references"]["sha256"]:
            raise ValueError("audit_unbound_reference")
        implementation = protocol["parent"]["implementation"]
        for relative, digest in implementation.items():
            path = (source_dir / relative).resolve()
            if not path.is_relative_to(source_dir.resolve()) or file_hash(path) != digest:
                raise ValueError("audit_execution_snapshot_changed")
        annotations = read_json(annotations_path)
        if (
            annotations["run_sha256"] != file_hash(run_dir / "run.json")
            or annotations["reference_sha256"] != file_hash(reference_path)
            or annotations["review_kind"] != "agent_assisted_semantic_audit_not_human_signoff"
        ):
            raise ValueError("audit_annotation_binding_or_review_kind")
        references = {item["task_id"]: item for item in read_json(reference_path)["items"]}
        annotation_items = annotations["items"]
        annotation_map = {item["task_id"]: item for item in annotation_items}
        task_map = {task["task_id"]: task for task in tasks}
        if len(annotation_map) != len(annotation_items) or set(annotation_map) != set(task_map) or set(references) != set(task_map):
            raise ValueError("audit_task_annotations_incomplete")
        corpus = read_json(root / parent["corpus"]["path"])
        by_pdf = {document["pdf"]["sha256"]: document["document_id"] for document in corpus["documents"]}
        expected_pairs = {
            (group, task_id) for group, definition in protocol["groups"].items() for task_id in definition["tasks"]
        }
        rows, seen = [], set()
        for record in run["records"]:
            pair = record["group"], record["task_id"]
            path = (run_dir / record["path"]).resolve()
            if not path.is_relative_to(run_dir.resolve()) or file_hash(path) != record["sha256"]:
                raise ValueError("audit_result_hash_or_path")
            result = read_json(path)
            if pair in seen or pair not in expected_pairs or pair != (result["group"], result["task_id"]):
                raise ValueError("audit_duplicate_or_wrong_record")
            if result["question"] != task_map[pair[1]]["turns"][0]["question"]:
                raise ValueError("audit_question_changed")
            reference = references[pair[1]]
            documents = {
                by_pdf[support["source_sha256"]]
                for fact in reference.get("facts") or [] for support in fact["support"]
            }
            if reference.get("page_mapping"):
                documents.add(reference["page_mapping"]["document_id"])
            if not reference["answerable"]:
                documents = set(by_pdf.values())
            row = assess_record(result, annotation_map[pair[1]], reference, documents)
            rows.append({**row, "record_sha256": record["sha256"], "record_path": record["path"]})
            seen.add(pair)
        if seen != expected_pairs:
            raise ValueError("audit_group_records_incomplete")
        report = {
            "status": "independent_offline_evidence_audit_complete",
            "review_kind": annotations["review_kind"],
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "run_sha256": file_hash(run_dir / "run.json"),
            "reference_sha256": file_hash(reference_path),
            "annotations_sha256": file_hash(annotations_path),
            "auditor_sha256": file_hash(Path(__file__)),
            "execution_snapshot_files_verified": len(implementation),
            "run_manifest_files_verified": run_manifest_count,
            "S1_manifest_files_verified": frozen_manifest_count,
            "model_calls": 0, "network_attempts": len(attempts), "database_calls": 0,
            "provider_attempts_cumulative_unchanged": run["provider_attempts"],
            "answer_generated": False, "is_task_accuracy": False, "rows": rows,
            **summarize_rows(rows, set(protocol["groups"]["T"]["tasks"])),
        }
        output.mkdir(parents=True)
        write_json(output / "audit.json", report)
        write_json(output / "annotations.json", annotations)
        write_json(output / "manifest.json", {"files": [
            {"path": path.name, "sha256": file_hash(path)} for path in sorted(output.iterdir())
        ]})
    return report
