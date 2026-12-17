"""检索路线的离线词面预检与独立原表审计，不执行正式R0或云端评测。"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import socket
import sys
import time
from typing import Any, Iterator
from unittest.mock import patch
from zoneinfo import ZoneInfo

import psutil


ROOT = Path(__file__).resolve().parents[2]


def file_hash(path: Path) -> str:
    """流式核对本地原件。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> Any:
    """读取UTF-8资产，不兼容修改过的冻结摘要。"""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    """创建新结果，拒绝覆盖既有批次。"""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def verified_path(record: dict[str, Any], root: Path, allowed: Path) -> Path:
    """先检查路径隔离再读取，避免评分文件进入检索进程。"""
    path = (root / record["path"]).resolve()
    if not path.is_relative_to(allowed.resolve()):
        raise ValueError("input_outside_frozen_runtime")
    if file_hash(path) != record["sha256"]:
        raise ValueError("frozen_input_hash_changed")
    return path


@contextmanager
def deny_network() -> Iterator[list[str]]:
    """在专用CLI执行期间阻断socket连接和DNS，退出后恢复。"""
    attempts: list[str] = []

    def blocked(*arguments: Any, **keywords: Any) -> None:
        attempts.append("blocked")
        raise RuntimeError("offline_route_probe_forbids_network")

    with patch.object(socket.socket, "connect", blocked), patch.object(
        socket.socket, "connect_ex", blocked,
    ), patch.object(socket, "create_connection", blocked), patch.object(socket, "getaddrinfo", blocked):
        yield attempts


def load_runtime(
    protocol_path: Path, root: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """只读取已绑定的公开问题和Markdown，不打开PDF、参考答案或历史回答。"""
    protocol = read_json(protocol_path)
    runtime = protocol_path.parent / "runtime"
    task_path = verified_path(protocol["tasks"], root, runtime)
    corpus_path = verified_path(protocol["corpus"], root, runtime)
    tasks = read_json(task_path)["tasks"]
    if len(tasks) != protocol["task_count"] or len({task["task_id"] for task in tasks}) != len(tasks):
        raise ValueError("task_count_or_identity_mismatch")
    for task in tasks:
        if not re.fullmatch(r"[A-Za-z0-9_]+", task["task_id"]):
            raise ValueError("invalid_task_identity")
        if set(task) != {"task_id", "turns"} or len(task["turns"]) != 1:
            raise ValueError("public_single_turn_inputs_only")
        turn = task["turns"][0]
        if set(turn) != {"question", "mode"} or turn["mode"] != "agent":
            raise ValueError("unexpected_inference_fields")
    manifest = read_json(corpus_path)
    sources = []
    if manifest["n_documents"] != len(manifest["documents"]):
        raise ValueError("incomplete_shared_corpus")
    for document in manifest["documents"]:
        path = verified_path(document["text"], root, runtime / "corpus")
        if path.suffix != ".md":
            raise ValueError("markdown_only_lexical_input")
        sources.append({
            "document_id": document["document_id"], "title": document["title"],
            "source": str(path), "content": path.read_text(encoding="utf-8"),
        })
    if len({source["document_id"] for source in sources}) != len(sources):
        raise ValueError("duplicate_document_identity")
    return protocol, tasks, sources


def resource_check(started: float, directory: Path) -> None:
    """检查阶段时间、进程内存及已写磁盘预算，超限即停止后续任务。"""
    if time.perf_counter() - started > 8 * 3600:
        raise RuntimeError("prototype_time_budget_exceeded")
    if psutil.Process().memory_info().rss > 4 * 1024 ** 3:
        raise RuntimeError("prototype_memory_budget_exceeded")
    if sum(path.stat().st_size for path in directory.rglob("*") if path.is_file()) > 2 * 1024 ** 3:
        raise RuntimeError("prototype_disk_budget_exceeded")


def run_lexical_probe(protocol_path: Path, output: Path, root: Path = ROOT) -> dict[str, Any]:
    """构建共享词面索引并采集排名；LEX组明确不代表正式R0/RQ/T。"""
    from core.structure_probe import (
        ScopedLexicalRetriever, build_probe_records, fuse_rankings,
        lexical_subqueries, question_body, shared_evidence,
    )

    if output.exists():
        raise FileExistsError("new_output_directory_required")
    if output.resolve().is_relative_to(protocol_path.parent.resolve()):
        raise ValueError("cannot_write_into_frozen_S1")
    started = time.perf_counter()
    with deny_network() as network_attempts:
        parent, tasks, sources = load_runtime(protocol_path, root)
        output.mkdir(parents=True)
        child = {
            "protocol_id": "retrieval_routes_S2_lexical_precheck_20261205_v2",
            "parent": {"path": str(protocol_path.resolve()), "sha256": file_hash(protocol_path)},
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "scope": "无模型词面预检；不是S1正式R0/RQ/T，不作路线准入结论",
            "groups": {
                "LEX0": "现有legacy行块BM25＋共同父表恢复",
                "LEXQ": "LEX0＋仅原问标点/显式报告拆分，最多三查询",
                "LEXT": "LEX0候选与全部表级BM25候选RRF融合＋相同证据处理",
            },
            "differences_from_S1": [
                "不调用Dense向量、云端Rerank或Agent/生成",
                "LEXQ是确定性拆分，不是模型拆解RQ",
                "cl100k词表未就绪，不下载；6000 UTF-8字节保守上界替代实际6000 Token计数",
                "不沿用旧成绩；正式R0及同题回答比较仍未执行",
            ],
            "changes_from_previous_probe": [
                "各组共享完整共同语料生成的报告主标题唯一别名，精确名优先；歧义或缺失不放宽来源",
                "报告书名号内容仅限定来源，不参与BM25内容相关性评分",
                "对候选证据共同执行原问正文BM25选择，再保留每来源最多2项；不放宽字节预算",
                "本版本是在已见v1结果后的开发性修正，不能作为独立验证",
            ],
            "candidate_k": 50, "final_items": 10, "final_utf8_byte_limit": 6000,
            "shared_parent_restore_candidate_limit": 20,
            "shared_table_projection_data_rows_max": 8,
            "section_rows_additional_when_needed": True, "max_evidence_per_source": 2,
            "no_gold_read_in_retrieval": True,
            "paid_calls_allowed": 0, "model_downloads_allowed": 0,
            "implementation": {
                str(path.relative_to(root)): file_hash(path) for path in (
                    root / "src/core/structure_probe.py", root / "eval/retrieval/retrieval_routes.py",
                    root / "eval/runner.py",
                ) if path.is_file()
            },
        }
        write_json(output / "offline_protocol.json", child)
        flat, tables = build_probe_records(sources)
        write_json(output / "table_index.json", {"tables": tables})
        with (output / "legacy_index.jsonl").open("x", encoding="utf-8") as stream:
            for item in flat:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        base, structured = ScopedLexicalRetriever(flat, sources), ScopedLexicalRetriever(tables, sources)
        build_seconds = time.perf_counter() - started
        resource_check(started, output)
        records = []
        for group in ("LEX0", "LEXQ", "LEXT"):
            allowed = set(parent["groups"]["T"]["tasks"]) if group == "LEXT" else None
            directory = output / group
            directory.mkdir()
            for task in tasks:
                if allowed is not None and task["task_id"] not in allowed:
                    continue
                question = task["turns"][0]["question"]
                tick = time.perf_counter()
                queries = lexical_subqueries(question) if group == "LEXQ" else [question]
                scope = base.scope.resolve(question)
                rankings = [base.retrieve(query, top_k=50) for query in queries] if scope["complete"] else []
                if group == "LEXT" and scope["complete"]:
                    rankings.append(structured.retrieve(question, top_k=50))
                candidates = fuse_rankings(rankings)
                evidence = shared_evidence(question, candidates, sources, tables)
                elapsed = time.perf_counter() - tick
                if elapsed > 300:
                    raise RuntimeError("prototype_query_timeout")
                result = {
                    "task_id": task["task_id"], "group": group, "question": question,
                    "report_scope": scope,
                    "scoring_queries": [question_body(query) for query in queries],
                    "queries": queries, "candidates": candidates, "evidence": evidence,
                    "query_seconds": elapsed,
                }
                path = directory / (task["task_id"] + ".json")
                write_json(path, result)
                records.append({
                    "task_id": task["task_id"], "group": group,
                    "path": str(path.relative_to(output)), "sha256": file_hash(path),
                    "query_seconds": elapsed,
                })
                resource_check(started, output)
        summary = {
            "status": "offline_precheck_complete_not_formal_admission",
            "offline_protocol_sha256": file_hash(output / "offline_protocol.json"),
            "parent_protocol_sha256": file_hash(protocol_path),
            "n_documents": len(sources), "legacy_records": len(flat), "table_records": len(tables),
            "build_seconds": build_seconds, "total_seconds": time.perf_counter() - started,
            "rss_at_completion_bytes": psutil.Process().memory_info().rss,
            "model_calls": 0, "network_attempts": len(network_attempts),
            "database_calls": 0, "records": records,
            "table_index_sha256": file_hash(output / "table_index.json"),
            "legacy_index_sha256": file_hash(output / "legacy_index.jsonl"),
            "source_manifest_sha256": parent["corpus"]["sha256"],
            "task_input_sha256": parent["tasks"]["sha256"],
            "no_answer_or_faithfulness_scores": True,
        }
        write_json(output / "run.json", summary)
    return summary


def normalized(text: str) -> str:
    """评分侧文字归一，不用于构建索引或扩写查询。"""
    return re.sub(r"\s+", "", text).casefold().replace("％", "%")


def cell_matches_value(cell: str, fact: dict[str, Any]) -> bool:
    """匹配原值或带已登记单位的原值，不进行近似估读或跨单位换算。"""
    value = normalized(str(fact["value"]))
    unit = normalized(str(fact.get("unit") or ""))
    forms = {value, value + unit}
    if unit in {"%", "百分比", "个百分点"}:
        forms.add(value + "%")
    if value.startswith("-"):
        forms.update({f"({value[1:]})", f"({value[1:]}%)", f"({value[1:]})%"})
    return normalized(cell).replace("（", "(").replace("）", ")") in forms


def table_bindings_for_review(
    references: list[dict[str, Any]], tables: list[dict[str, Any]], corpus: dict[str, Any],
) -> list[dict[str, Any]]:
    """评分进程独立用来源、实体及原值定位候选表；不认证完整语义支持。"""
    by_pdf = {document["pdf"]["sha256"]: document["document_id"] for document in corpus["documents"]}
    bindings = []
    for reference in references:
        if reference["slice"] != "T":
            continue
        facts = []
        for fact in reference["facts"]:
            if "前项减后项" in fact["metric"]:
                continue
            documents = {by_pdf[support["source_sha256"]] for support in fact["support"]}
            entity = normalized(fact["entity"]).removesuffix("板块")
            candidates = []
            for table in tables:
                payload = table["payload"]
                if payload["document_id"] not in documents:
                    continue
                cells = [*payload["headers"], *(cell for row in payload["rows"] for cell in row)]
                entity_found = any(entity in normalized(cell) for cell in cells)
                value_found = any(cell_matches_value(cell, fact) for cell in cells)
                if entity_found and value_found:
                    candidates.append({
                        "table_id": table["id"], "sha256": payload["table_text_sha256"],
                        "document_id": payload["document_id"],
                        "source": payload["source"], "offset": payload["source_char_start"],
                        "headers": payload["headers"],
                    })
            facts.append({"fact_id": fact["fact_id"], "candidates": candidates})
        bindings.append({
            "task_id": reference["task_id"], "facts": facts,
            "status": "mechanical_source_entity_value_binding_pending_semantic_review",
        })
    return bindings


def audit_lexical_probe(run_dir: Path, reference_path: Path, root: Path = ROOT) -> dict[str, Any]:
    """检索结束后审计原表关联排名；不把来源或字面命中当答案正确率。"""
    run = read_json(run_dir / "run.json")
    protocol = read_json(run_dir / "offline_protocol.json")
    if file_hash(run_dir / "offline_protocol.json") != run["offline_protocol_sha256"]:
        raise ValueError("offline_protocol_changed")
    parent_path = Path(protocol["parent"]["path"])
    if file_hash(parent_path) != run["parent_protocol_sha256"]:
        raise ValueError("parent_protocol_changed")
    parent, _, sources = load_runtime(parent_path, root)
    if file_hash(reference_path) != parent["references"]["sha256"]:
        raise ValueError("unbound_review_reference")
    for key, name in (("table_index_sha256", "table_index.json"), ("legacy_index_sha256", "legacy_index.jsonl")):
        if file_hash(run_dir / name) != run[key]:
            raise ValueError("probe_index_changed")
    tables = read_json(run_dir / "table_index.json")["tables"]
    source_map = {source["document_id"]: source for source in sources}
    for table in tables:
        payload = table["payload"]
        source = source_map[payload["document_id"]]
        raw = source["content"][payload["source_char_start"]:payload["source_char_end"]]
        if (
            hashlib.sha256(raw.encode("utf-8")).hexdigest() != payload["table_text_sha256"]
            or hashlib.sha256(source["content"].encode("utf-8")).hexdigest() != payload["source_text_sha256"]
        ):
            raise ValueError("table_not_bound_to_frozen_original")
    corpus_path = verified_path(parent["corpus"], root, parent_path.parent / "runtime")
    references = read_json(reference_path)["items"]
    bindings = table_bindings_for_review(references, tables, read_json(corpus_path))
    lookup = {item["task_id"]: item for item in bindings}
    by_id = {
        table["id"]: (table["payload"]["document_id"], table["payload"]["table_text_sha256"])
        for table in tables
    }
    rows = []
    for record in run["records"]:
        path = (run_dir / record["path"]).resolve()
        if not path.is_relative_to(run_dir.resolve()) or file_hash(path) != record["sha256"]:
            raise ValueError("probe_result_changed")
        if record["task_id"] not in lookup:
            continue
        result = read_json(path)
        target = lookup[record["task_id"]]
        available = bool(target["facts"]) and all(len(fact["candidates"]) == 1 for fact in target["facts"])
        required = {
            (fact["candidates"][0]["document_id"], fact["candidates"][0]["sha256"])
            for fact in target["facts"]
        } if available else set()
        ranked = [
            by_id.get(item["payload"].get("table_id") or item["payload"].get("bound_table_id"), "")
            for item in result["candidates"]
        ]
        evidence_tables = {
            (item["payload"]["document_id"], identity) for item in result["evidence"]["items"]
            for identity in item["payload"].get("table_bindings", [])
        }
        rows.append({
            "task_id": record["task_id"], "group": record["group"],
            "mapping_available": available,
            "all_target_tables_associated_at_5": required.issubset(set(ranked[:5])) if available else None,
            "all_target_tables_associated_at_10": required.issubset(set(ranked[:10])) if available else None,
            "all_target_tables_associated_at_50": required.issubset(set(ranked)) if available else None,
            "all_target_tables_associated_in_budgeted_evidence": required.issubset(evidence_tables) if available else None,
            "target_table_count": len(required) if available else None,
            "final_utf8_bytes": result["evidence"]["utf8_bytes_upper_bound"],
            "not_a_fact_coverage_or_answer_score": True,
        })
    output = {
        "bindings": bindings, "rows": rows,
        "status": "mechanical_table_association_only_not_semantic_gold",
        "original_source_offsets_and_raw_hashes_verified": True,
        "review_reference_sha256": file_hash(reference_path),
        "auditor_implementation_sha256": file_hash(Path(__file__)),
    }
    write_json(run_dir / "table_association_audit.json", output)
    return output


def cmd_retrieval_routes(args: argparse.Namespace) -> int:
    """统一CLI：参考审计分进程；正式比较默认Mock，真实执行须独立资格。"""
    try:
        if args.action == "compare":
            from eval.retrieval.retrieval_route_run import run_route_comparison

            result = run_route_comparison(
                Path(args.protocol), Path(args.probe_dir), Path(args.budget_file), Path(args.out_dir),
                execution=args.execution,
                tokenizer_file=Path(args.tokenizer_file) if args.tokenizer_file else None,
                reuse_run=Path(args.reuse_run) if args.reuse_run else None,
                schedule=args.schedule,
            )
            print(json.dumps({key: value for key, value in result.items() if key != "records"}, ensure_ascii=False))
        elif args.action == "prepare":
            from eval.retrieval.retrieval_route_prepare import prepare_retrieval_routes

            result = prepare_retrieval_routes(
                Path(args.protocol), Path(args.probe_dir), Path(args.pricing_file), Path(args.out_dir),
                Path(args.tokenizer_file) if args.tokenizer_file else None,
            )
            print(json.dumps(result, ensure_ascii=False))
        elif args.action == "probe":
            result = run_lexical_probe(Path(args.protocol), Path(args.out_dir))
            print(json.dumps({key: value for key, value in result.items() if key != "records"}, ensure_ascii=False))
        elif args.action == "audit-formal":
            from eval.retrieval.retrieval_route_audit import audit_formal_run

            result = audit_formal_run(
                Path(args.run_dir), Path(args.protocol), Path(args.reference),
                Path(args.annotations), Path(args.source_dir), Path(args.out_dir),
            )
            print(json.dumps({
                key: value for key, value in result.items()
                if key not in {"rows", "paired_common_answerable"}
            }, ensure_ascii=False))
        else:
            result = audit_lexical_probe(Path(args.run_dir), Path(args.reference))
            print(json.dumps({"status": result["status"], "table_tasks": len(result["bindings"])}, ensure_ascii=False))
        return 0
    except (ValueError, RuntimeError, OSError) as error:
        print(f"离线预检停止：{error}", file=sys.stderr)
        return 2
