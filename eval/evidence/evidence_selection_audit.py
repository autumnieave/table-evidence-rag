"""用已保存的真实精排输入离线验收表头恢复和证据选择，不调用供应商。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from core.rerankers import select_query_evidence
from core.source_tables import parse_source_tables, read_unique_source
from core.table_evidence import restore_table_evidence, table_requirement_coverage
from pipelines.citation_validator import CitationValidator


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _body(context: str) -> tuple[str, str]:
    prefix, separator, text = context.partition("\n")
    if prefix.startswith("[") and prefix.endswith("]") and separator:
        prefix, separator, text = text.partition("\n")
    return (prefix, text) if prefix.startswith("【") and separator else ("", context)


def audit_saved_inputs(
    run_dir: Path, corpus_root: Path, task_ids: list[str],
) -> dict[str, Any]:
    """读取指定题的实际供应商请求与生成输入，返回来源绑定和选择离线回放。

    回放使用原生成上下文在原候选中的顺序，精排分数未知一律保留空值。
    不预测新排序、模型回答、人评分或真实Token变化，不读取金标。
    """
    associations_path = run_dir / "供应商调用离线关联.json"
    associations = _read_json(associations_path)["items"]
    validator = CitationValidator(corpus_root=str(corpus_root))
    documents: dict[str, str] = {}
    row_keys: dict[str, set[str]] = {}
    captures: dict[str, list[dict[str, Any]]] = {}

    def read_source(source: str) -> str:
        if source not in documents:
            documents[source] = read_unique_source(source, validator)
            row_keys[source] = {
                re.sub(r"\s+", "", row) for table in parse_source_tables(documents[source])
                for row in table["legacy_rows"]
            } if documents[source] else set()
        return documents[source]

    results = []
    for item in associations:
        if item["task_id"] not in task_ids:
            continue
        request_path = run_dir / item["request_path"]
        request = _read_json(request_path)
        if request.get("model") != "qwen3-rerank":
            continue
        arm = item["arm"]
        if arm not in captures:
            captures[arm] = [
                _read_json(path) for path in (run_dir / arm / "capture").glob("*_input.json")
            ]
        inputs = request["request_json"]["input"]
        query, originals = inputs["query"], inputs["documents"]
        candidates, prefixes = [], []
        for index, original in enumerate(originals):
            prefix, content = _body(original)
            source_match = re.search(r"报告：([^】]+)", prefix)
            source = source_match[1] if source_match else ""
            read_source(source)
            first_line = content.split("\n", 1)[0]
            matched = re.sub(r"\s+", "", first_line) in row_keys[source]
            payload = {"source": source, "content": first_line if matched else content}
            if matched:
                payload.update({"is_table_row": True, "parent_id": source + "_tables"})
            candidates.append({"id": index, "payload": payload})
            prefixes.append(prefix)
        repaired = restore_table_evidence(candidates, read_source)
        generated = [
            capture for capture in captures[arm]
            if capture.get("stage") == "rag_generation"
            and capture.get("trace_id") == item["turn_trace_id"]
            and capture.get("kwargs", {}).get("query") == query
        ]
        replay: dict[str, Any] = {"status": "no_uniquely_matched_generation_input"}
        if len(generated) == 1:
            indices = []
            for context in generated[0]["kwargs"]["contexts"]:
                observed = context.partition("\n")[2] if context.startswith("[") else context
                matches = [index for index, original in enumerate(originals) if original == observed]
                if len(matches) != 1:
                    indices = []
                    break
                indices.append(matches[0])
            if indices:
                ranked = [{"index": index, "relevance_score": None} for index in indices]
                selected = select_query_evidence(
                    query, ranked, repaired, 10, 2, refine=True,
                )
                replay = {
                    "status": "observed_context_order_only",
                    "score_status": "unavailable_not_reconstructed",
                    "before_indices": indices,
                    "after_indices": [entry["index"] for entry in selected],
                    "after_selection": selected,
                    "generation_capture_call_id": generated[0]["call_id"],
                }
        results.append({
            "task_id": item["task_id"], "arm": arm, "query": query,
            "request_path": item["request_path"], "request_sha256": _sha256(request_path),
            "association_method": item["association_method"],
            "original_candidate_count": len(originals),
            "original_candidate_chars": sum(map(len, originals)),
            "prepared_candidate_chars": sum(
                len(prefix) + bool(prefix) + len(
                    hit["payload"].get("table_evidence", {}).get("rerank_content") or hit["payload"]["content"],
                )
                for prefix, hit in zip(prefixes, repaired)
            ),
            "prepared_candidate_role": "rerank_input_not_final_generation",
            "restored_candidate_count": sum(
                bool(hit["payload"].get("table_evidence")) for hit in repaired
            ),
            "original_rows_preserved": all(
                hit["payload"]["content"].startswith(
                    hit["payload"]["table_evidence"]["original_row"],
                ) for hit in repaired if hit["payload"].get("table_evidence")
            ),
            "candidates": [
                {
                    "index": index, "source": hit["payload"]["source"],
                    "original_document_sha256": hashlib.sha256(originals[index].encode("utf-8")).hexdigest(),
                    "content": hit["payload"]["content"],
                    "rerank_content": hit["payload"].get("table_evidence", {}).get("rerank_content"),
                    "source_table_binding": hit["payload"].get("source_table_binding"),
                    "projection": hit["payload"].get("table_evidence", {}).get("projection"),
                    "covered_requirements": list(table_requirement_coverage(query, hit["payload"])),
                } for index, hit in enumerate(repaired)
            ],
            "selection_replay": replay,
        })
    if not results or set(task_ids) - {item["task_id"] for item in results}:
        raise ValueError("requested_saved_rerank_inputs_missing")
    return {
        "schema": "evidence_selection_offline_audit_v1",
        "limitations": [
            "题目已暴露，仅验证现有输入的离线机制，不是新盲评。",
            "不新增检索、供应商请求、答案或人工成绩。",
            "精排响应分数缺失，回放只复用已观察到的生成上下文顺序。",
            "字符变化不是实际Token、费用或任务完成率变化。",
        ],
        "association_sha256": _sha256(associations_path),
        "requested_tasks": task_ids,
        "summary": {
            "request_count": len(results),
            "restored_candidates": sum(item["restored_candidate_count"] for item in results),
            "all_original_rows_preserved": all(item["original_rows_preserved"] for item in results),
            "matched_order_replays": sum(
                item["selection_replay"]["status"] == "observed_context_order_only" for item in results
            ),
        },
        "items": results,
    }


def cmd_evidence_selection_audit(args: argparse.Namespace) -> int:
    """统一评估入口：另存离线验收原件，拒绝覆盖已有输出或原运行目录。"""
    run_dir, out_dir = Path(args.run_dir).resolve(), Path(args.out_dir).resolve()
    if out_dir.exists() or out_dir.is_relative_to(run_dir) or run_dir.is_relative_to(out_dir):
        raise ValueError("audit_requires_new_separate_output_directory")
    result = audit_saved_inputs(run_dir, Path(args.corpus_root), args.only)
    result["implementation_sha256"] = {
        name: _sha256(Path(name)) for name in (
            "src/core/table_evidence.py", "src/core/rerankers.py",
            "src/pipelines/rag_pipeline.py", "src/config/rag_config.py",
            "eval/evidence/evidence_selection_audit.py",
        )
    }
    out_dir.mkdir(parents=True)
    target = out_dir / "离线证据选择验收.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False))
    print(str(target))
    return 0
