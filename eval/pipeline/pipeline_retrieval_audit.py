"""离线复算留出题的来源命中；表级真值未认证时保留指标缺口。"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

from eval.benchmark_assets import file_sha256, sha256, verify_corpus_sidecar
from eval.pipeline.pipeline_benchmark import write_json
from eval.pipeline.pipeline_holdout_review import load_verified_scores, read_json


STAGES = (
    "retrieval_candidates_before_filter",
    "post_filter_candidates_before_parent",
    "rerank_outputs",
)


def source_rank_metrics(
    ranked_sources: list[str] | None, required_sources: set[str], cutoff: int = 10,
) -> dict[str, Any]:
    """按真实候选位置计算来源任一命中、首命中倒数与全部来源覆盖，不去重。"""
    if not required_sources or cutoff < 1:
        raise ValueError("required_sources_and_positive_cutoff_required")
    if ranked_sources is None:
        return {"available": False, "hit": None, "reciprocal_rank": None, "all_sources": None}
    if any(not source for source in ranked_sources):
        raise ValueError("unresolved_candidate_source")
    top_sources = ranked_sources[:cutoff]
    first = next(
        (position for position, source in enumerate(top_sources, 1) if source in required_sources),
        None,
    )
    return {
        "available": True, "ranked_count": len(ranked_sources),
        "first_relevant_rank_within_cutoff": first,
        "hit": first is not None, "reciprocal_rank": 1 / first if first else 0.0,
        "all_sources": required_sources.issubset(top_sources),
        "required_source_count": len(required_sources),
        "covered_sources": sorted(required_sources.intersection(top_sources)),
    }


def context_source(document: str, known_sources: set[str]) -> str:
    """只解析实际生成的首行来源前缀，不从正文或回答引用猜测来源。"""
    prefix = document.partition("\n")[0]
    matched = re.fullmatch(r"【(?:[^】\r\n]*｜)?报告：([^】\r\n]+)】", prefix)
    if not matched or matched.group(1) not in known_sources:
        raise ValueError("unresolved_context_source_prefix")
    return matched.group(1)


def ranked_context_sources(record: dict[str, Any], known_sources: set[str]) -> list[str] | None:
    """核对精排输出索引与保存输入的逐字绑定，保留输出列表的真实排名。"""
    outputs = record.get("rerank_outputs")
    if outputs is None:
        return None
    inputs = record.get("parent_expanded_rerank_inputs")
    if not isinstance(outputs, list) or not isinstance(inputs, list):
        raise ValueError("invalid_rerank_capture")
    sources = []
    seen = set()
    for output in outputs:
        index = output["index"]
        if (
            type(index) is not int or not 0 <= index < len(inputs) or index in seen
            or output["document"] != inputs[index]
        ):
            raise ValueError("rerank_index_document_binding_mismatch")
        seen.add(index)
        sources.append(context_source(output["document"], known_sources))
    return sources


def verified_candidate_sources(
    record: dict[str, Any], points: dict[str, dict[str, Any]],
) -> tuple[dict[str, list[str] | None], Counter]:
    """原始点核对内容哈希；过滤后点只能继承已绑定原始点的来源身份。"""
    raw = record.get(STAGES[0])
    filtered = record.get(STAGES[1])
    if raw is None:
        if filtered is not None:
            raise ValueError("filtered_candidates_without_raw_capture")
        return {STAGES[0]: None, STAGES[1]: None}, Counter()
    if not isinstance(raw, list):
        raise ValueError("invalid_candidate_capture")
    identities = {}
    raw_sources = []
    counts: Counter = Counter()
    for candidate in raw:
        identifier = str(candidate["id"])
        payload = candidate["payload"]
        point = points.get(identifier)
        if (
            identifier in identities or point is None
            or point["filename"] != payload.get("filename")
            or point["payload_content_sha256"] != sha256(payload["content"].encode("utf-8"))
        ):
            raise ValueError("raw_candidate_point_binding_mismatch")
        identities[identifier] = point["filename"]
        raw_sources.append(point["filename"])
        counts[point["mapping_status"]] += 1
    filtered_sources = None
    if filtered is not None:
        if not isinstance(filtered, list):
            raise ValueError("invalid_filtered_capture")
        filtered_sources = []
        seen = set()
        for candidate in filtered:
            identifier = str(candidate["id"])
            filename = candidate["payload"].get("filename")
            if (
                identifier in seen or identifier not in identities
                or identities[identifier] != filename
            ):
                raise ValueError("filtered_candidate_source_binding_mismatch")
            seen.add(identifier)
            filtered_sources.append(filename)
    return {STAGES[0]: raw_sources, STAGES[1]: filtered_sources}, counts


def summarize_source_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """固定任务分母并显式列出缺失排名；缺失不是未命中。"""
    result = []
    for arm in ("A0", "A1", "A2", "A3"):
        for stage in STAGES:
            selected = [row for row in rows if row["arm"] == arm]
            available = [row[stage] for row in selected if row[stage]["available"]]
            denominator = len(available)
            result.append({
                "arm": arm, "stage": stage, "expected_tasks": len(selected),
                "available_tasks": denominator,
                "missing_task_ids": [row["task_id"] for row in selected if not row[stage]["available"]],
                "source_hit_count_at_10": sum(item["hit"] for item in available),
                "source_hit_at_10": sum(item["hit"] for item in available) / denominator if denominator else None,
                "source_mrr_at_10": sum(item["reciprocal_rank"] for item in available) / denominator if denominator else None,
                "all_required_sources_at_10_count": sum(item["all_sources"] for item in available),
                "ranking_unit": "captured_chunk" if stage != "rerank_outputs" else "captured_parent_expanded_context",
                "deduplicated": False,
            })
    return result


def gold_mapping_gaps(mapping: dict[str, Any], task_ids: set[str]) -> list[dict[str, Any]]:
    """列出评分映射尚未认证的事实，不把唯一候选或PDF数值存在当成正式表级真值。"""
    items = [item for item in mapping["items"] if item["task_id"] in task_ids]
    if len(items) != len(task_ids) or len({item["task_id"] for item in items}) != len(items):
        raise ValueError("gold_mapping_task_matrix_mismatch")
    return [
        {
            "task_id": item["task_id"], "fact_id": fact["fact_id"],
            "source_id": support["source_id"], "status": support["status"],
            "candidate_table_ids": [candidate["table_id"] for candidate in support.get("candidates", [])],
            "entity_metric_period_cell_verified": support.get("entity_metric_period_cell_verified") is True,
        }
        for item in items for fact in item["facts"] for support in fact["supports"]
        if support.get("support_role") not in {"period_context", "derived_input"}
        and support.get("entity_metric_period_cell_verified") is not True
    ]


def build_retrieval_audit(args: argparse.Namespace) -> dict[str, Any]:
    """复用首轮人评绑定核验，读取保存的真实排名，只生成新的离线审计结果。"""
    _, provenance = load_verified_scores(
        Path(args.review), Path(args.mapping), Path(args.dataset),
        Path(args.qualification), Path(args.run_dir),
    )
    dataset = read_json(Path(args.dataset))
    sources = read_json(Path(args.sources))
    gold_mapping = read_json(Path(args.gold_mapping))
    corpus = verify_corpus_sidecar(Path(args.sidecar))
    expected_hashes = {
        "dataset_sha256": Path(args.dataset),
        "review_sha256": Path(args.source_review),
        "source_manifest_sha256": Path(args.sources),
        "corpus_sidecar_manifest_sha256": Path(args.sidecar) / "manifest.json",
    }
    for name, path in expected_hashes.items():
        if gold_mapping[name] != file_sha256(path):
            raise ValueError(f"gold_mapping_binding_mismatch:{name}")
    points = {}
    with (Path(args.sidecar) / "points.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            point = json.loads(line)
            identifier = str(point["id"])
            if identifier in points:
                raise ValueError("duplicate_sidecar_point")
            points[identifier] = point
    if len(points) != corpus["counts"]["points"]:
        raise ValueError("incomplete_sidecar_points")
    corpus_sources = {source["filename"]: source["sha256"] for source in corpus["sources"]}
    by_pdf = {}
    for source in sources["sources"]:
        if source["pdf_sha256"] in by_pdf:
            raise ValueError("duplicate_gold_pdf_source")
        by_pdf[source["pdf_sha256"]] = source
    tasks = {task["task_id"]: task for task in dataset["items"]}
    paired_ids = provenance["paired_task_ids"]
    rows, raw_bindings = [], []
    checked_sources = set()
    mapping_counts: Counter = Counter()
    for arm in ("A0", "A1", "A2", "current"):
        manifest_path = Path(provenance["run_manifests"][arm]["file"])
        for task_id in paired_ids:
            task = tasks[task_id]
            required_sources = set()
            for fact in task["facts"]:
                for support in fact["support"]:
                    if support["kind"] != "document":
                        continue
                    source = by_pdf[support["source_sha256"]]
                    filename = Path(source["markdown_path"]).name
                    if filename not in checked_sources:
                        if (
                            source["human_review"] != "approved"
                            or file_sha256(Path(source["pdf_path"])) != source["pdf_sha256"]
                            or corpus_sources.get(filename) != source["markdown_sha256"]
                        ):
                            raise ValueError("gold_source_identity_mismatch")
                        checked_sources.add(filename)
                    required_sources.add(filename)
            record_path = manifest_path.parent / f"{task_id}.json"
            record = read_json(record_path)
            ranked, counts = verified_candidate_sources(record, points)
            ranked[STAGES[2]] = ranked_context_sources(record, set(corpus_sources))
            mapping_counts.update(counts)
            rows.append({
                "task_id": task_id, "arm": "A3" if arm == "current" else arm,
                "category": task["category"], "required_sources": sorted(required_sources),
                **{stage: source_rank_metrics(ranked[stage], required_sources) for stage in STAGES},
            })
            raw_bindings.append({"file": str(record_path.resolve()), "sha256": file_sha256(record_path)})
    gaps = gold_mapping_gaps(gold_mapping, set(paired_ids))
    return {
        "scope": "first_attempt_source_retrieval_diagnostic_not_table_metrics",
        "cutoff": 10, "paired_task_ids": paired_ids,
        "source_metrics": summarize_source_metrics(rows), "items": rows,
        "table_metrics": {"hit_at_10": None, "mrr_at_10": None, "ready": False},
        "table_mapping_unverified_supports": gaps,
        "table_mapping_unverified_task_ids": sorted({item["task_id"] for item in gaps}),
        "raw_candidate_mapping_status_counts": dict(mapping_counts),
        "provenance": provenance, "raw_record_bindings": raw_bindings,
        "input_bindings": {
            name: {"file": str(path.resolve()), "sha256": file_sha256(path)}
            for name, path in {
                **expected_hashes, "gold_mapping": Path(args.gold_mapping),
                "audit_implementation": Path(__file__),
            }.items()
        },
        "model_calls": 0, "service_requests": 0, "index_mutations": 0,
        "historical_answers_modified": False, "answer_references_used_as_ranking": False,
    }


def audit_markdown(result: dict[str, Any]) -> str:
    """生成可读来源指标表，说明真实排名缺失和表级评分未完成的边界。"""
    lines = [
        "# 新30题检索证据离线补证", "",
        "使用2026-11-30首轮保存的真实候选与精排输出，不重跑模型，不修改答案、人评或业务逻辑。",
        "本表是**来源级命中诊断**：指定报告是否出现在前10个候选位置；重复来源保留原位置，不去重。",
        "Hit是至少一个指定来源命中；MRR是前10内首次命中的倒数均值；全部来源覆盖要求指定报告均出现。",
        "即使报告命中，也不表示命中了正确表格、值格或完整证据，不能替代答案完整率或历史表级指标。", "",
        "| 组别 | 阶段 | 有记录/固定题数 | 来源Hit@10 | 来源MRR@10 | 全部指定来源覆盖@10 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for group in result["source_metrics"]:
        denominator = group["available_tasks"]
        hit = f'{group["source_hit_count_at_10"]}/{denominator}' if denominator else "缺记录"
        mrr = f'{group["source_mrr_at_10"]:.4f}' if denominator else "不可计算"
        all_sources = f'{group["all_required_sources_at_10_count"]}/{denominator}' if denominator else "不可计算"
        lines.append(
            f'| {group["arm"]} | {group["stage"]} | {denominator}/{group["expected_tasks"]} '
            f'| {hit} | {mrr} | {all_sources} |'
        )
    lines.extend([
        "", "过滤前后以原始chunk为排名单位；精排阶段以实际保存的父表展开上下文为单位。",
        "阶段间排名单位可能变化，不将其差值直接归因于精排；同阶段A0/A1/A2可作诊断对比。",
        "A3只保存HTTP回答，没有这三个阶段的真实排名；其指标为空，不记作0分，也不从回答引用反推。",
        "", "## 表级指标保留缺口", "",
        f'原评分映射中仍有{len(result["table_mapping_unverified_supports"])}项事实支持未完成在线表格/值格认证，'
        f'涉及{len(result["table_mapping_unverified_task_ids"])}道题。',
        "唯一表候选、数值存在及页码提示均不足以自动视为已认证表级金标；包含正文和混合证据的题也不能强塞进纯表格分母。",
        "因此新30题表级Hit@10/MRR@10继续留空。本轮完成可计算部分和缺口登记，不自动启动新一轮人工复核或模型补跑。",
        "", "原始记录哈希、逐题首命中位置及映射缺口见同目录audit.json。所有统计均是运行后离线补算，不声称预注册。",
        "",
    ])
    return "\n".join(lines)


def cmd_pipeline_retrieval_audit(args: argparse.Namespace) -> int:
    """统一评测入口：产物只能写入新目录，输入核验失败时不写报告。"""
    output = Path(args.out_dir)
    if output.exists():
        raise ValueError("new_output_directory_required")
    result = build_retrieval_audit(args)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "audit.json", result)
    with (output / "报告.md").open("x", encoding="utf-8") as stream:
        stream.write(audit_markdown(result))
    print(json.dumps({
        "source_metrics": result["source_metrics"],
        "table_metrics": result["table_metrics"], "out_dir": str(output.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0
