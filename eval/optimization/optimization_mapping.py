"""求职专项只读映射：先从全语料建旁路元数据，再独立核对评分金标。"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import pickle
import re
from typing import Any
from zoneinfo import ZoneInfo

from core.source_tables import parse_source_tables
from eval.benchmark_assets import (
    decode_markdown, dump_json, file_sha256, normalize, replay_legacy_rows,
    row_metadata, sha256, table_blocks, verify_corpus_sidecar,
)
from eval.benchmark_gold_mapping import cell_value_matches
from eval.optimization.optimization_prepare import ROOT
from eval.pipeline.pipeline_benchmark import read_json


def map_source_points(
    documents: list[dict[str, Any]], content: str, blocks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """将一个来源的行点机械映射到原表；歧义、失败保留，不用文件父ID替代。"""
    processed, rows = replay_legacy_rows(content, blocks)
    lookup: dict[str, dict[tuple[str, int], dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        lookup[normalize(row["text"])][(row["table_id"], row["raw_row_index"])] = row
    by_table = {block["table_id"]: block for block in blocks}
    records = []
    for document in documents:
        payload = document["payload"]
        record: dict[str, Any] = {
            "id": document["id"], "filename": payload["filename"],
            "payload_content_sha256": sha256(payload["content"].encode("utf-8")),
            "legacy_parent_id": payload.get("parent_id"),
            "legacy_row_index": payload.get("row_index"),
            "is_table_row": bool(payload.get("is_table_row")),
            "table_id": None, "mapping_status": "unresolved",
        }
        if record["is_table_row"]:
            index = payload.get("row_index")
            matched = None
            if type(index) is int and 0 <= index < len(rows) and rows[index]["text"] == payload["content"]:
                matched = rows[index]
                record["mapping_status"] = "exact_legacy_replay"
            else:
                alternatives = list(lookup.get(normalize(payload["content"]), {}).values())
                if len(alternatives) == 1:
                    matched = alternatives[0]
                    record["mapping_status"] = "unique_normalized_row_text"
                else:
                    record["mapping_status"] = "ambiguous_row_text" if alternatives else "row_content_or_index_mismatch"
            if matched is not None:
                record["table_id"] = matched["table_id"]
                record["raw_row_index"] = matched["raw_row_index"]
                record.update(row_metadata(by_table[matched["table_id"]], matched["raw_row_index"], payload))
        else:
            from eval.benchmark_assets import period_records

            record["mapping_status"] = (
                "exact_prose_substring" if payload["content"] in processed else "prose_content_mismatch"
            )
            periods = period_records(payload["content"])
            record.update({
                "entities": [str(payload["stockName"])] if payload.get("stockName") else [],
                "fiscal_periods": sorted({item["period"] for item in periods}),
                "period_records": periods, "period_basis": "unknown",
                "entity_status": "explicit" if payload.get("stockName") else "unresolved",
                "period_status": "explicit" if periods else "unresolved",
            })
        records.append(record)
    return records


def build_cached_corpus_sidecar(corpus: Path, cache_path: Path, output: Path, collection: str) -> dict[str, Any]:
    """读取受信本地BM25快照及全部原文建映射；不联网，不读取任何题集。"""
    if output.exists():
        raise ValueError("output_already_exists")
    before_hash = file_sha256(cache_path)
    with cache_path.open("rb") as stream:
        cache = pickle.load(stream)
    documents = cache.docs
    if not documents or len({str(item["id"]) for item in documents}) != len(documents):
        raise ValueError("invalid_or_duplicate_snapshot_points")
    paths: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(corpus.rglob("*.md")):
        paths[path.name].append(path)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for document in documents:
        grouped[document["payload"]["filename"]].append(document)
    output.mkdir(parents=True)
    counts: Counter[str] = Counter()
    sources = []
    table_count = 0
    with (output / "points.jsonl").open("x", encoding="utf-8") as point_stream, (
        output / "tables.jsonl"
    ).open("x", encoding="utf-8") as table_stream:
        for source_index, (filename, group) in enumerate(sorted(grouped.items()), 1):
            candidates = paths.get(filename, [])
            if len(candidates) != 1:
                raise ValueError(f"source_missing_or_ambiguous:{filename}")
            path = candidates[0]
            raw = path.read_bytes()
            digest = sha256(raw)
            content = decode_markdown(raw)
            blocks = table_blocks(content, digest)
            records = map_source_points(group, content, blocks)
            sources.append({
                "filename": filename, "path": str(path.resolve()), "sha256": digest,
                "table_count": len(blocks),
            })
            for block in blocks:
                table_stream.write(json.dumps(
                    {**block, "filename": filename, "source_sha256": digest}, ensure_ascii=False,
                ) + "\n")
                table_count += 1
            for record in records:
                record["source_sha256"] = digest
                counts["points"] += 1
                counts[record["mapping_status"]] += 1
                counts["table_rows"] += int(record["is_table_row"])
                counts["mapped_table_rows"] += int(bool(record["table_id"]))
                counts["unknown_entity_points"] += int(not record.get("entities"))
                counts["unknown_period_points"] += int(not record.get("fiscal_periods"))
                point_stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            if source_index % 100 == 0:
                print(f"离线行表映射：{source_index}/{len(grouped)}份来源", flush=True)
    if file_sha256(cache_path) != before_hash:
        raise ValueError("snapshot_changed_during_mapping")
    manifest = {
        "recorded_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "collection": collection, "snapshot_kind": "local_bm25_payload_snapshot_not_live_qdrant",
        "cache_path": str(cache_path.resolve()), "cache_sha256": before_hash,
        "reported_points_before": len(documents), "reported_points_after": len(documents),
        "counts": dict(counts), "indexed_source_count": len(sources), "table_count": table_count,
        "corpus_markdown_count": sum(map(len, paths.values())), "sources": sources,
        "builder_sha256": file_sha256(Path(__file__)),
        "dependency_sha256": {
            name: file_sha256(ROOT / "eval" / name)
            for name in ("benchmark_assets.py",)
        },
        "files_sha256": {
            name: file_sha256(output / name) for name in ("points.jsonl", "tables.jsonl")
        },
        "gold_or_task_dataset_read": False, "index_mutations": 0, "model_calls": 0,
        "live_index_alignment_verified": False,
        "strict_filter_ready": False,
        "note": "只认证本地快照与原文机械映射；不认证当前在线集合一致或全部期间元数据完整。",
    }
    dump_json(output / "manifest.json", manifest)
    verify_corpus_sidecar(output)
    return manifest


def _metric_key(text: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", re.sub(
        r"[（(][^()（）]*[）)]", "", text,
    ).casefold())


def _legacy_cells(task: dict[str, Any], grid: Any) -> list[dict[str, Any]]:
    column = int(task["anchor"]["col_index"])
    if column >= len(grid.headers):
        return []
    header, period = normalize(grid.headers[column]), normalize(task["period"])
    unmarked_actual_year = bool(re.fullmatch(r"20\d{2}", header) and period == header + "A")
    if header != period and not unmarked_actual_year:
        return []
    matches = []
    for row_index, row in enumerate(grid.rows):
        if column >= len(row) or not cell_value_matches(row[column], task["value"]):
            continue
        expected, actual = _metric_key(task["metric"]), _metric_key(row[0])
        if expected and (expected == actual or expected in actual):
            matches.append({
                "data_row_index": row_index, "column_index": column,
                "row_label": row[0], "column_header": grid.headers[column], "value_text": row[column],
                "legacy_row_anchor_matches": row_index == task["anchor"]["row_index"],
                "actuality_explicit_in_header": not unmarked_actual_year,
            })
    return matches


def _bind_row_points(
    table: dict[str, Any], row: list[str], column: int, rows: dict[int, list[Any]],
) -> dict[str, Any]:
    grid = table.get("expanded_cells") or [
        [{"text": text, "raw_row_index": index} for text in cells]
        for index, cells in enumerate(table["rows"])
    ]
    matching = [
        cells for cells in grid
        if [normalize(cell["text"]) for cell in cells] == [normalize(cell) for cell in row]
    ]
    raw_indices = sorted({cells[column]["raw_row_index"] for cells in matching if column < len(cells)})
    return {
        "raw_row_indices": raw_indices,
        "point_ids": list(dict.fromkeys(
            identifier for index in raw_indices for identifier in rows.get(index, [])
        )),
    }


def map_optimization_gold(
    root: Path, prepared: Path, reviewed: Path, sidecar: Path, output: Path,
) -> dict[str, Any]:
    """核对旧开发与已审新题的单元格及索引行；输出仅评分可读，不能用于检索。"""
    if output.exists():
        raise ValueError("output_already_exists")
    manifest = verify_corpus_sidecar(sidecar)
    accepted_manifest = read_json(reviewed / "manifest.json")
    for name, digest in accepted_manifest.get("files_sha256", {}).items():
        if file_sha256(reviewed / name) != digest:
            raise ValueError("accepted_review_files_changed")
    sources = {source["sha256"]: source for source in manifest["sources"]}
    tables = {}
    with (sidecar / "tables.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            table = json.loads(line)
            tables[table["table_id"]] = table
    point_rows: dict[str, dict[int, list[Any]]] = defaultdict(lambda: defaultdict(list))
    with (sidecar / "points.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("table_id"):
                point_rows[record["table_id"]][record["raw_row_index"]].append(record["id"])
    parsed = {}

    def source_table(identifier: str) -> tuple[dict[str, Any], Any]:
        if not isinstance(identifier, str) or "#t" not in identifier:
            raise ValueError("invalid_table_identifier")
        digest, ordinal = identifier.rsplit("#t", 1)
        source = sources.get(digest)
        if source is None or identifier not in tables:
            raise ValueError("table_not_in_snapshot_corpus")
        if digest not in parsed:
            parsed[digest] = parse_source_tables(decode_markdown(Path(source["path"]).read_bytes()))
        table = parsed[digest][int(ordinal) - 1]
        if table["binding"]["table_text_sha256"] != tables[identifier]["raw_sha256"]:
            raise ValueError("table_parser_hash_mismatch")
        return tables[identifier], table["grid"]

    development = read_json(prepared / "retrieval_development_private.json")
    holdout = read_json(reviewed / "holdout_reviewed_private.json")
    holdout_ids = read_json(reviewed / "retrieval_gold_reviewed.json")["gold_tables"]
    records = []
    for task in development["items"]:
        for mapping in task["current_mapping"]:
            identifier = mapping.get("candidate_current_table_id")
            result: dict[str, Any] = {
                "split": "development", "task_id": task["qid"],
                "historical_table_id": mapping["historical_table_id"],
                "table_id": identifier, "status": "unmapped", "cells": [],
            }
            try:
                table, grid = source_table(identifier)
                if (file_sha256(root / mapping["source_path"]) != mapping["source_sha256"]
                        or table["raw_sha256"] != mapping["table_raw_sha256"]):
                    raise ValueError("development_source_or_table_changed")
                cells = _legacy_cells(task, grid)
                result["cells"] = cells
                result["table_point_count"] = sum(map(len, point_rows[identifier].values()))
                for cell in cells:
                    cell.update(_bind_row_points(
                        table, grid.rows[cell["data_row_index"]], cell["column_index"], point_rows[identifier],
                    ))
                result["table_identity_and_cell_verified"] = len(cells) == 1
                result["table_retrievable_in_snapshot"] = bool(result["table_point_count"])
                result["scoring_wording_warnings"] = (
                    ["amount_question_but_percent_gold_requires_scope_resolution"]
                    if task["unit"] == "%" and "收入" in task["metric"]
                    and not any(term in task["question"] for term in ("增长", "增速", "同比", "占比", "率"))
                    else []
                )
                result["status"] = (
                    "verified_cell_and_row_point" if len(cells) == 1 and cells[0]["point_ids"]
                    else "ambiguous_cell" if len(cells) > 1 else "cell_or_row_point_missing"
                )
                result["unit_basis"] = "historical_gold_unchanged_not_new_pdf_certification"
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                result["status"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            records.append(result)
    for task in holdout["items"]:
        if task["task_id"] not in holdout_ids:
            continue
        for identifier in holdout_ids[task["task_id"]]:
            result = {
                "split": "holdout", "task_id": task["task_id"], "table_id": identifier,
                "status": "unmapped", "cells": [],
            }
            try:
                table, grid = source_table(identifier)
                facts = [fact for fact in task["facts_candidate"]
                         if fact["kind"] == "report_table" and fact["table_id"] == identifier]
                if not facts or task["human_confirmation"].get("approved") is not True:
                    raise ValueError("reviewed_fact_missing")
                for fact in facts:
                    row_index = fact["row_index_1based_in_expanded_data"] - 1
                    column = fact["column_index_1based"] - 1
                    row = grid.rows[row_index]
                    if (
                        fact["source_sha256"] != table["source_sha256"]
                        or fact["table_raw_sha256"] != table["raw_sha256"]
                        or normalize(row[0]) != normalize(fact["metric_label"])
                        or normalize(grid.headers[column]) != normalize(fact["period_label"])
                        or not cell_value_matches(row[column], fact["value_raw"])
                        or fact.get("pdf_verified") is not True
                    ):
                        raise ValueError("reviewed_cell_or_provenance_mismatch")
                    result["cells"].append({
                        "data_row_index": row_index, "column_index": column,
                        "row_label": row[0], "column_header": grid.headers[column],
                        "value_text": row[column], "unit": fact["unit_candidate"],
                        **_bind_row_points(table, row, column, point_rows[identifier]),
                    })
                result["table_point_count"] = sum(map(len, point_rows[identifier].values()))
                result["table_identity_and_cell_verified"] = True
                result["table_retrievable_in_snapshot"] = bool(result["table_point_count"])
                result["status"] = (
                    "verified_cell_and_row_point"
                    if all(cell["point_ids"] for cell in result["cells"]) else "cell_or_row_point_missing"
                )
            except (ValueError, KeyError, IndexError) as exc:
                result["status"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            records.append(result)
    expected = {
        "development": sum(len(task["current_mapping"]) for task in development["items"]),
        "holdout": sum(len(identifiers) for identifiers in holdout_ids.values()),
    }
    summary = {
        "counts": {
            split: {
                "tasks": len({record["task_id"] for record in records if record["split"] == split}),
                "gold_table_instances": sum(record["split"] == split for record in records),
                "verified_table_instances": sum(
                    record["split"] == split and record["status"] == "verified_cell_and_row_point"
                    for record in records
                ),
                "cell_verified_instances": sum(
                    record["split"] == split and record.get("table_identity_and_cell_verified", False)
                    for record in records
                ),
                "tables_with_any_mapped_row": sum(
                    record["split"] == split and record.get("table_retrievable_in_snapshot", False)
                    for record in records
                ),
            } for split in ("development", "holdout")
        },
        "statuses": dict(Counter(record["status"] for record in records)),
        "all_table_instances_verified": all(
            sum(record["split"] == split for record in records) == count for split, count in expected.items()
        ) and all(record["status"] == "verified_cell_and_row_point" for record in records),
        "scoring_wording_warning_instances": sum(bool(record.get("scoring_wording_warnings")) for record in records),
        "snapshot_kind": manifest["snapshot_kind"], "live_index_alignment_verified": False,
        "must_not_be_loaded_by_inference": True, "model_calls": 0, "index_mutations": 0,
        "runtime_frozen": False, "ready_for_paid_run": False,
    }
    output.mkdir(parents=True)
    dump_json(output / "gold_cell_point_mapping_private.json", {"items": records, **summary})
    dump_json(output / "mapping_summary.json", summary)
    dump_json(output / "manifest.json", {
        "inputs_sha256": {
            str(path.resolve()): file_sha256(path) for path in (
                prepared / "retrieval_development_private.json",
                reviewed / "holdout_reviewed_private.json", reviewed / "retrieval_gold_reviewed.json",
                reviewed / "manifest.json", sidecar / "manifest.json",
            )
        },
        "implementation_sha256": file_sha256(Path(__file__)),
        "files_sha256": {name: file_sha256(output / name) for name in (
            "gold_cell_point_mapping_private.json", "mapping_summary.json",
        )},
        "must_not_be_loaded_by_inference": True, "originals_mutated": False,
    })
    return summary


def diagnose_snapshot_gaps(sidecar: Path, gold_mapping: Path, output: Path) -> dict[str, Any]:
    """区分目标行缺失、未映射与异来源同文；异来源同文不补记成目标表命中。"""
    if output.exists():
        raise ValueError("output_already_exists")
    manifest = verify_corpus_sidecar(sidecar)
    cache_path = Path(manifest["cache_path"])
    if file_sha256(cache_path) != manifest["cache_sha256"]:
        raise ValueError("bound_snapshot_changed")
    mapping = read_json(gold_mapping)
    if mapping.get("must_not_be_loaded_by_inference") is not True:
        raise ValueError("private_mapping_required")
    with cache_path.open("rb") as stream:
        documents = pickle.load(stream).docs
    texts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_id = {}
    for document in documents:
        texts[normalize(document["payload"]["content"])].append(document)
    with (sidecar / "points.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            point = json.loads(line)
            by_id[str(point["id"])] = point
    source_by_sha = {source["sha256"]: source for source in manifest["sources"]}
    replayed = {}
    issues = []
    for record in mapping["items"]:
        if record["status"] == "verified_cell_and_row_point":
            continue
        source = source_by_sha[record["table_id"].rsplit("#t", 1)[0]]
        digest = source["sha256"]
        if digest not in replayed:
            content = decode_markdown(Path(source["path"]).read_bytes())
            blocks = table_blocks(content, digest)
            replayed[digest] = replay_legacy_rows(content, blocks)[1]
        issue = {
            "task_id": record["task_id"], "split": record["split"],
            "table_id": record["table_id"], "filename": source["filename"],
            "table_point_count": record["table_point_count"], "cells": [],
        }
        if not record["cells"]:
            issue["reason"] = "original_period_or_metric_not_verified"
        else:
            issue["reason"] = (
                "table_has_no_mapped_rows" if not record["table_point_count"]
                else "target_row_missing_or_unmapped"
            )
        for cell in record["cells"]:
            if cell["point_ids"]:
                continue
            expected_texts = {
                row["text"] for row in replayed[digest]
                if row["table_id"] == record["table_id"] and row["raw_row_index"] in cell["raw_row_indices"]
            }
            matches = {
                str(document["id"]): document
                for text in expected_texts for document in texts.get(normalize(text), [])
            }
            same_source = [item for item in matches.values() if item["payload"]["filename"] == source["filename"]]
            issue["cells"].append({
                "row_label": cell["row_label"], "column_header": cell["column_header"],
                "value_text": cell["value_text"],
                "same_source_equal_row_points": [{
                    "id": item["id"], "is_table_row": bool(item["payload"].get("is_table_row")),
                    "mapping_status": by_id[str(item["id"])]["mapping_status"],
                    "bound_table_id": by_id[str(item["id"])].get("table_id"),
                } for item in same_source],
                "other_source_equal_row_count": len(matches) - len(same_source),
                "other_source_equal_row_examples": [
                    {"id": item["id"], "filename": item["payload"]["filename"]}
                    for item in matches.values() if item["payload"]["filename"] != source["filename"]
                ][:5],
                "interpretation": (
                    "同来源存在同文行但表绑定未闭合，不能猜测归属。"
                    if same_source else "目标来源无此完整行；其他来源同文不能替代指定表，也不能单凭此证明历史去重原因。"
                ),
            })
        issues.append(issue)
    summary = {
        "gap_instances": len(issues), "reason_counts": dict(Counter(item["reason"] for item in issues)),
        "wording_warning_task_ids": sorted({
            record["task_id"] for record in mapping["items"] if record.get("scoring_wording_warnings")
        }),
        "all_gold_and_denominators_preserved": True,
        "must_not_be_loaded_by_inference": True, "model_calls": 0, "index_mutations": 0,
        "runtime_frozen": False,
    }
    output.mkdir(parents=True)
    dump_json(output / "gaps_private.json", {"summary": summary, "items": issues})
    dump_json(output / "summary.json", summary)
    dump_json(output / "manifest.json", {
        "inputs_sha256": {
            str(path.resolve()): file_sha256(path)
            for path in (sidecar / "manifest.json", gold_mapping, cache_path)
        },
        "implementation_sha256": file_sha256(Path(__file__)),
        "files_sha256": {path.name: file_sha256(path) for path in output.glob("*.json")},
    })
    return summary


def cmd_optimization_mapping(args: argparse.Namespace) -> int:
    """统一离线CLI，语料建映射与金标核验分开，禁止互相注入。"""
    if args.stage == "corpus":
        result = build_cached_corpus_sidecar(
            Path(args.corpus_root), Path(args.cache_path), Path(args.out_dir), args.collection,
        )
        result = {key: value for key, value in result.items() if key != "sources"}
    elif args.stage == "gold":
        result = map_optimization_gold(
            ROOT, Path(args.prepared_dir), Path(args.reviewed_dir),
            Path(args.sidecar), Path(args.out_dir),
        )
    else:
        result = diagnose_snapshot_gaps(
            Path(args.sidecar), Path(args.gold_mapping), Path(args.out_dir),
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
