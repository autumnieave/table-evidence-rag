"""联合封存后独立计分检索、核算用量并导出两组Markdown复核，不再调用模型。"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from core.source_tables import parse_source_tables
from eval.benchmark_assets import dump_json, file_sha256, verify_corpus_sidecar
from eval.benchmark_gold_mapping import cell_value_matches
from eval.optimization.optimization_binding import implementation_hashes
from eval.optimization.optimization_holdout import build_protocol, read_json
from eval.optimization.optimization_results import parse_review_scores, verify_files
from eval.retrieval.retrieval_product_scores import TableCatalog, _candidate, percentile, rank_metrics, score_capture
from eval.retrieval.retrieval_routes import deny_network
from eval.evidence.review_markdown import _answer_markdown, _fenced


def grouped_ranking(ids: list[str | None], groups: list[list[str]], limit: int) -> dict[str, Any]:
    """先截取真实片段窗口，保留重复占位；组内OR、组间AND，不去重补满十表。"""
    if limit <= 0 or not groups or any(not group for group in groups):
        raise ValueError("invalid_holdout_evidence_groups")
    window = ids[:limit]
    covered = sum(bool(set(window) & set(group)) for group in groups)
    first = next((index for index, identifier in enumerate(window, 1)
                  if any(identifier in group for group in groups)), None)
    return {
        "required_groups": len(groups), "covered_groups": covered,
        "all_required_groups": covered == len(groups), "hit": bool(covered),
        "reciprocal_rank": 1 / first if first else 0.0,
    }


def grouped_delivery(
    visible_by_table: dict[str, list[bool]], groups: list[list[str]],
) -> bool:
    """同表所需单元格全部可见才覆盖该表；等价备选可替代，跨表必答不能相互替代。"""
    if not groups or any(not group for group in groups):
        raise ValueError("invalid_holdout_delivery_groups")
    return all(any(
        bool(visible_by_table.get(identifier)) and all(visible_by_table[identifier])
        for identifier in group
    ) for group in groups)


def capture_ranks(capture: dict[str, Any], catalog: TableCatalog) -> tuple[list[Any], list[Any]]:
    """从实际Hybrid输出和实际精排索引取原表，不用引用列表代替排名。"""
    for name in ("HybridRetriever.retrieve", "_select_evidence", "rerank"):
        if sum(row["stage"] == name for row in capture["stages"]) > 1:
            raise ValueError("ambiguous_holdout_ranking_stage")
    stages = {row["stage"]: row for row in capture["stages"]}
    raw = [catalog.resolve(hit) for hit in stages.get("HybridRetriever.retrieve", {}).get("output", [])]
    if "_select_evidence" not in stages:
        return raw, []
    hits, documents, metadata, mapping = stages["_select_evidence"]["arguments"]["args"][2:6]
    candidates = [_candidate(index, hits, documents, metadata, mapping, catalog) for index in range(len(documents))]
    ranked = [
        candidates[row["index"]]["frozen_table_id"]
        for row in stages["rerank"]["output"]
    ]
    return raw, ranked


def score_task_capture(
    capture: dict[str, Any], reference: dict[str, Any], rule: dict[str, Any],
    cells: list[dict[str, Any]], tables: dict[str, Any], sources: dict[str, Any],
    catalog: TableCatalog,
) -> dict[str, Any]:
    """逐格复用既有严格坐标与真实入参核验，再按冻结证据组汇总完整覆盖。"""
    raw, ranked = capture_ranks(capture, catalog)
    visible: dict[str, list[bool]] = defaultdict(list)
    details = []
    for entry in cells:
        table = tables[entry["table_id"]]
        source = sources[table["source_sha256"]]
        text = Path(source["path"]).read_text(encoding="utf-8")
        mappings = [{
            "candidate_current_table_id": table["table_id"], "source_path": source["path"],
            "source_sha256": source["sha256"], "decoded_source_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "ordinal": table["ordinal"], "table_raw_sha256": table["raw_sha256"],
        }]
        parsed = parse_source_tables(text)[table["ordinal"] - 1]
        if parsed["binding"]["table_text_sha256"] != table["raw_sha256"]:
            raise ValueError("holdout_target_table_changed")
        group = next(group for group in rule["required_groups"] if entry["table_id"] in group)
        for cell in entry["cells"]:
            facts = [
                fact for fact in reference["facts_candidate"]
                if fact.get("table_id") in group and fact.get("period_label") == cell["column_header"]
            ]
            if len(facts) != 1 or not cell_value_matches(cell["value_text"], facts[0]["value_raw"]):
                raise ValueError("holdout_cell_reference_not_unique_or_changed")
            grid = parsed["grid"]
            if (
                grid.rows[cell["data_row_index"]][cell["column_index"]] != cell["value_text"]
                or grid.rows[cell["data_row_index"]][0] != cell["row_label"]
                or grid.headers[cell["column_index"]] != cell["column_header"]
            ):
                raise ValueError("holdout_cell_coordinates_changed")
            task = {
                "qid": reference["task_id"], "question": capture["query"],
                "stock": facts[0]["entity"], "metric": facts[0]["metric_label"],
                "period": facts[0]["period_label"], "unit": facts[0]["unit_candidate"],
                "current_mapping": mappings,
            }
            scored = score_capture(capture, task, [{**entry, "cells": [cell]}], catalog)
            visible[entry["table_id"]].append(scored["final_cell_visible"])
            details.append({
                "table_id": entry["table_id"], "target": cell, "entity": facts[0]["entity"],
                "final_cell_visible": scored["final_cell_visible"],
                "actual_generator_cell_visible": scored["actual_generator_cell_visible"],
                "diagnosis": scored["diagnosis"], "material_stages": scored.get("material_stages"),
            })
    return {
        "primary_recall50": rank_metrics(raw, rule["primary_gold_table_ids"], 50),
        "primary_top10": rank_metrics(ranked, rule["primary_gold_table_ids"], 10),
        "required_recall50": grouped_ranking(raw, rule["required_groups"], 50),
        "required_top10": grouped_ranking(ranked, rule["required_groups"], 10),
        "all_required_cells_visible": grouped_delivery(visible, rule["required_groups"]),
        "any_registered_cell_visible": any(any(values) for values in visible.values()),
        "actual_generator_called": capture["generator_intercepted"],
        "actual_generator_all_required_cells_visible": (
            grouped_delivery(visible, rule["required_groups"]) if capture["generator_intercepted"] else None
        ),
        "before_generation_ms": capture["before_generation_ms"], "cells": details,
        "raw_table_ids": raw, "reranked_table_ids": ranked,
        "deterministic_contract": ((capture.get("deterministic_result") or {}).get("calculation_contract") or {}).get("version"),
        "scope": "只核冻结目标事实及原表绑定；不等于答案正确或所有返回材料均相关。",
    }


def aggregate_retrieval(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """分开主表、必需来源组、完整事实交付及实际生成分支，保留原始计数。"""
    scores = [row["scores"] for row in rows]
    latencies = [score["before_generation_ms"] for score in scores if score["before_generation_ms"] is not None]
    return {
        "tasks": len(rows),
        **{name: {
            "hit_tasks": sum(score[name]["hit"] for score in scores),
            "all_required_groups_tasks": sum(score[name]["all_required_groups"] for score in scores),
            "covered_groups": sum(score[name]["covered_groups"] for score in scores),
            "required_groups": sum(score[name]["required_groups"] for score in scores),
            "mrr": sum(score[name]["reciprocal_rank"] for score in scores) / len(scores),
        } for name in ("required_recall50", "required_top10")},
        **{name: {
            "hit_tables": sum(score[name]["hit_tables"] for score in scores),
            "gold_tables": sum(score[name]["gold_tables"] for score in scores),
            "hit_tasks": sum(score[name]["hit"] for score in scores),
            "mrr": sum(score[name]["reciprocal_rank"] for score in scores) / len(scores),
        } for name in ("primary_recall50", "primary_top10")},
        "all_required_cells_visible_tasks": sum(score["all_required_cells_visible"] for score in scores),
        "any_registered_cell_visible_tasks": sum(score["any_registered_cell_visible"] for score in scores),
        "actual_generator_tasks": sum(score["actual_generator_called"] for score in scores),
        "actual_generator_complete_cells_tasks": sum(
            score["actual_generator_all_required_cells_visible"] is True for score in scores
        ),
        "deterministic_tasks": sum(not score["actual_generator_called"] for score in scores),
        "latency_samples": len(latencies), "latency_missing": len(scores) - len(latencies),
        "before_generation_p50_ms": percentile(latencies, .5),
        "before_generation_p95_ms": percentile(latencies, .95),
    }


def provider_statistics(run: Path, prices: dict[str, Any]) -> dict[str, Any]:
    """按真实任务归属核算预留和供应商usage；最高阶梯估算不当作实际账单。"""
    groups: dict[str, Any] = {}
    missing = []
    for path in sorted((run / "provider_usage").glob("*.json")):
        usage = read_json(path)
        scope = usage["request_scope"]
        arm = "shared" if scope["phase"] == "shared" else scope["arm"]
        request = read_json(run / "provider_requests" / path.name)
        if request["call_id"] != usage["call_id"] or request.get("request_scope") != scope:
            raise ValueError("holdout_provider_request_scope_mismatch")
        response_path = run / "provider_responses" / path.name
        if response_path.exists():
            response = read_json(response_path)
            if (
                response["call_id"] != usage["call_id"] or response["http_status"] != usage["http_status"]
                or response["response_json"].get("usage") != usage.get("usage")
            ):
                raise ValueError("holdout_provider_response_usage_mismatch")
        elif not usage.get("error_type"):
            raise ValueError("holdout_provider_response_missing")
        group = groups.setdefault(arm, {
            "attempts": 0, "reserved_cny": Decimal(0), "usage_list_price_estimate_cny": Decimal(0),
            "usage_records": 0, "by_model": Counter(), "http_statuses": Counter(),
        })
        group["attempts"] += 1
        group["reserved_cny"] += Decimal(str(usage["reserved_cny"]))
        group["by_model"][usage["model"]] += 1
        group["http_statuses"][str(usage["http_status"])] += 1
        reported = usage.get("usage") or {}
        input_tokens = reported.get("input_tokens", reported.get("prompt_tokens"))
        output_tokens = reported.get("output_tokens", reported.get("completion_tokens"))
        if usage["model"] in {"text-embedding-v2", "qwen3-rerank"}:
            input_tokens = input_tokens if input_tokens is not None else reported.get("total_tokens")
            output_tokens = 0
        if type(input_tokens) is not int or type(output_tokens) is not int:
            missing.append(usage["call_id"])
            continue
        rates = prices["models"][usage["model"]]["conservative_per_million"]
        group["usage_list_price_estimate_cny"] += (
            Decimal(input_tokens) * Decimal(str(rates["input"]))
            + Decimal(output_tokens) * Decimal(str(rates["output"]))
        ) / 1_000_000
        group["usage_records"] += 1
    return {
        "by_arm": {
            arm: {key: str(value) if isinstance(value, Decimal) else dict(value) if isinstance(value, Counter) else value
                  for key, value in group.items()}
            for arm, group in groups.items()
        },
        "attempts": sum(group["attempts"] for group in groups.values()),
        "reserved_cny": str(sum((group["reserved_cny"] for group in groups.values()), Decimal(0))),
        "usage_list_price_estimate_cny": str(sum(
            (group["usage_list_price_estimate_cny"] for group in groups.values()), Decimal(0),
        )),
        "usage_missing_call_ids": missing, "not_invoice": True,
        "task_or_arm_unattributed_attempts": 0,
    }


def write_text(path: Path, text: str) -> None:
    """只新建UTF-8 Markdown产物，不覆盖原始回答、参考或评分。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text.rstrip() + "\n")


def reference_lines(reference: dict[str, Any]) -> list[str]:
    """展示已确认的参考事实、精度和边界，不重做金标或增加展示形式要求。"""
    lines = ["## 已确认参考（仅人评可见，未送入作答模型）", "",
             "完整目标可答：" + str(reference["answerable"]).lower(), ""]
    for index, fact in enumerate(reference["facts_candidate"], 1):
        period = fact.get("period_label") or f"{fact.get('year', '')} {fact.get('period', '')}"
        metric = fact.get("metric_label") or fact.get("field", "")
        lines += [
            f"{index}. {fact.get('entity', '')} · {period} · {metric}："
            f"{fact.get('value_raw', '')} {fact.get('unit_candidate', '')}"
            + (f"；换算元：{fact['converted_yuan_candidate']}" if fact.get("converted_yuan_candidate") else "")
            + (f"；实际／预测：{fact['actuality_candidate']}" if fact.get("actuality_candidate") else ""),
            "",
        ]
        if fact.get("source_path"):
            lines += ["来源：" + str(fact["source_path"]), ""]
        if fact.get("reference_sql"):
            lines += ["取数口径：", "", _fenced(fact["reference_sql"]), ""]
    lines += ["关系、计算与边界：", ""]
    lines.extend("- " + text for text in reference["required_relations_candidate"])
    return lines + [""]


def export_agent_review(
    output: Path, protocol: dict[str, Any], references: dict[str, Any],
    records: list[dict[str, Any]], run: Path,
) -> dict[str, Any]:
    """导出40题两回答和来源／真实请求入口，评分全部留空，逐题匿名不宣称严格盲评。"""
    order_map, templates = {}, {}
    usage = [read_json(path) for path in (run / "provider_usage").glob("*.json")]
    guide = [
        f"# 联合留出 · {len(protocol['tasks'])}题集中人工复核", "",
        f"只需核对本次{len(protocol['tasks']) * 2}份回答；既有参考已经确认，无需重复审核金标。每题两个匿名回答，"
        "不是严格独立盲评，也不是未见来源评测。", "",
        "只修改各题SCORE块中的三项填写值、失分标签与备注；不要改问题、参考或回答。", "",
        "- completion：complete / partial / incorrect / refused / bounded；多轮按整题。",
        "- evidence_compliant：true / false，检查已作断言的来源支持、公司、期间、单位、实际／预测。漏答不自动判false。",
        "- unsupported_core_claim：true / false；true表示有无依据核心断言，不与证据合规同向填写。",
        "- 缺证据题允许有边界拒答或部分回答；不靠少答冒充完整回答。",
        "- 文字、表格及等价单位均接受；保持冻结精度，不新增必须列表格等展示要求。",
        "- 失分标签可填事实错误／漏答计算／证据缺失／展示要求／参考争议，并具体备注。",
        "- 来源详情与工具返回不能替最终回答补答；实际模型输入入口单列。",
        "- 此包未代填Codex质量初审或人工结论。", "",
        "复核者：待填写", "", "复核日期：待填写", "", "## 题目入口", "",
    ]
    by_task: dict[str, Any] = {}
    for record in records:
        by_task.setdefault(record["task_id"], {})[record["arm"]] = record
    for task in protocol["tasks"]:
        task_id = task["task_id"]
        if set(by_task[task_id]) != {"A1", "A2"}:
            raise ValueError("holdout_review_pair_incomplete")
        arms = ["A1", "A2"]
        random.Random("joint-holdout-review-" + task_id).shuffle(arms)
        order_map[task_id] = dict(zip("AB", arms))
        lines = ["# " + task_id + " · 两组留出回答复核", "",
                 "[返回集中入口](../00_集中人工复核.md)", "", "## 问题", ""]
        for number, question in enumerate(task["turns"], 1):
            lines += [f"第{number}轮：{question}", ""]
        lines += reference_lines(references[task_id])
        for label, arm in zip("AB", arms):
            record = by_task[task_id][arm]
            capture_path = run / "agent" / record["folder"] / "capture.json"
            capture = read_json(capture_path)
            if len(capture["turns"]) != len(task["turns"]):
                raise ValueError("holdout_review_turn_count_mismatch")
            answer_text, refs = [], []
            for number, turn in enumerate(capture["turns"], 1):
                if turn["request"]["question"] != task["turns"][number - 1]:
                    raise ValueError("holdout_review_question_changed")
                result = turn["result"]
                answer_text += [f"**第{number}轮**", "", result.get("content") or "（未返回正文）", ""]
                refs.extend({**deepcopy(ref), "review_turn": number} for ref in result.get("references", []))
            answer = {"label": label, "answer": "\n".join(answer_text), "references": refs}
            evidence_name = f"{task_id}_{label}.md"
            evidence_link = "../核查材料/" + evidence_name
            lines += [
                "## 回答 " + label, "", _answer_markdown(answer, evidence_link), "",
                f"[本回答来源、工具返回与真实模型输入]({evidence_link})", "",
                f"<!-- SCORE {label} -->", "| 字段 | 填写值 |", "| --- | --- |",
                "| completion | 待填写 |", "| evidence_compliant | 待填写 |",
                "| unsupported_core_claim | 待填写 |", "", "失分标签：", "备注：",
                "<!-- END SCORE -->", "",
            ]
            material = [
                f"# {task_id} / {label} · 核查材料", "",
                f"[返回本题](../逐题复核/{task_id}.md)", "",
                "来源详情是接口返回材料，不能直接等同于实际生成材料；工具返回也不一定全部送入汇总。"
                "下方真实请求JSON可核对各次模型实际接收的完整messages，不以RAG生成器有无调用判断Agent有无证据。", "",
            ]
            for index, reference in enumerate(refs, 1):
                material += [
                    f"<a id=\"{label.lower()}-source-{index}\"></a>", "",
                    f"## 来源 {index} · 第{reference['review_turn']}轮", "", _fenced(reference), "",
                ]
            if not refs:
                material += ["接口没有来源条目，请继续核对工具返回及真实模型请求；不能仅凭空来源判无依据。", ""]
            material += ["## 实际工具返回与RAG生成器观测", "",
                         f"[完整运行采集原件]({capture_path.resolve().as_posix()})", ""]
            for event in capture["runtime_capture"]["events"]:
                if event["stage"] in {
                    "planner._run_financial", "planner._run_research", "planner._run_tool",
                    "planner._call_financial_chatflow",
                }:
                    material += ["### " + event["stage"], "", _fenced({
                        key: event.get(key) for key in ("stage", "input", "output", "status", "error_type")
                    }), ""]
            material += ["## 实际模型输入（原始完整请求，路径可能解盲）", "",
                         "按调用查看messages及工具结果；未发送给该次模型的来源不能作为其入模依据。", ""]
            calls = [
                row for row in usage
                if row["request_scope"].get("task_id") == task_id and row["request_scope"].get("arm") == arm
            ]
            calls.sort(key=lambda row: row["cumulative_reserved_cny"])
            for call in calls:
                request_path = run / "provider_requests" / (call["call_id"] + ".json")
                material += [
                    f"- 第{call['request_scope'].get('turn', '初始化')}轮 · {call['model']} · "
                    f"[完整真实请求]({request_path.resolve().as_posix()})",
                ]
            write_text(output / "核查材料" / evidence_name, "\n".join(material))
        rendered = "\n".join(lines)
        templates[task_id] = rendered
        write_text(output / "逐题复核" / (task_id + ".md"), rendered)
        guide.append(f"- [{task_id} · {task['category']}](逐题复核/{task_id}.md)")
    write_text(output / "00_集中人工复核.md", "\n".join(guide))
    dump_json(output / "review_templates.json", templates)
    dump_json(output / "review_mapping_private.json", order_map)
    dump_json(output / "approved_reference_copy.json", {"items": list(references.values())})
    return {
        "tasks": len(protocol["tasks"]), "answers": len(protocol["tasks"]) * 2,
        "pending_scores": len(protocol["tasks"]) * 2, "ai_quality_initial_review_done": False,
    }


def prepare_holdout_results(directory: Path, output: Path) -> dict[str, Any]:
    """必须共同封存且运行完整，才读取参考；保留执行实现与评分实现各自的指纹。"""
    if output.exists():
        raise ValueError("new_holdout_results_directory_required")
    with deny_network():
        run = directory / "collection"
        manifest = read_json(run / "manifest.json")
        terminal = read_json(run / "summary.json")
        verified = verify_files(run, manifest)
        verify_files(directory, read_json(directory / "manifest.json"))
        if (
            not manifest["collection_complete"] or not terminal["joint_collection_complete"] or terminal["errors"]
            or manifest["binding_sha256"] != file_sha256(directory / "binding.json")
            or manifest["approved_budget_sha256"] != file_sha256(directory / "approved_budget.json")
        ):
            raise ValueError("joint_complete_collection_seal_required")
        binding, protocol = read_json(directory / "binding.json"), read_json(directory / "protocol.json")
        if protocol != build_protocol(protocol["tasks"]):
            raise ValueError("holdout_scoring_protocol_changed")
        current_code = implementation_hashes()
        for name, digest in binding["implementation_sha256"].items():
            if name.startswith(("src/", "scripts/")) and current_code.get(name) != digest:
                raise ValueError("holdout_product_changed_before_scoring")
        for filename, digest in binding["inputs_sha256"].items():
            if file_sha256(Path(filename)) != digest:
                raise ValueError("holdout_frozen_input_changed")
        for filename, digest in binding["sealed_reference_sha256"].items():
            if file_sha256(Path(filename)) != digest:
                raise ValueError("holdout_sealed_reference_changed")
        reference_paths = {Path(name).name: Path(name) for name in binding["sealed_reference_sha256"]}
        references = {
            row["task_id"]: row for row in read_json(reference_paths["holdout_reviewed_private.json"])["items"]
        }
        if set(references) != {task["task_id"] for task in protocol["tasks"]}:
            raise ValueError("holdout_reference_denominator_changed")
        rules = {
            row["task_id"]: row for row in read_json(reference_paths["retrieval_scoring_private.json"])["items"]
            if row["split"] == "holdout"
        }
        cell_data = read_json(reference_paths["revised_cell_mapping_private.json"])
        cells = [row for row in cell_data["items"] if row["split"] == "holdout"]
        cells += [
            {"task_id": row["task_id"], "table_id": row["table_id"], "cells": [row["cell"]]}
            for row in cell_data["same_source_alternatives"]
        ]
        sidecar = Path(binding["locations"]["sidecar"])
        corpus = verify_corpus_sidecar(sidecar)
        sources = {row["sha256"]: row for row in corpus["sources"]}
        point_rows, table_rows = [
            [json.loads(line) for line in (sidecar / name).read_text(encoding="utf-8").splitlines() if line]
            for name in ("points.jsonl", "tables.jsonl")
        ]
        tables = {row["table_id"]: row for row in table_rows}
        catalog = TableCatalog(point_rows, table_rows, {
            row["filename"]: hashlib.sha256(Path(row["path"]).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            for row in sources.values()
        }, {row["filename"]: Path(row["path"]) for row in sources.values()})
        retrieval = read_json(run / "retrieval/records.json")["items"]
        agent = read_json(run / "agent/records.json")["items"]
        if len(retrieval) != 36 or len(agent) != 80 or any(row["status"] != "completed" for row in retrieval + agent):
            raise ValueError("holdout_runtime_denominator_changed")
        for record, planned in zip(agent, protocol["agent_schedule"]):
            if any(record.get(key) != value for key, value in planned.items() if key != "turns"):
                raise ValueError("holdout_agent_schedule_changed")
            if record["folder"] != f"case-{planned['sequence']:03d}":
                raise ValueError("holdout_agent_folder_changed")
            capture = read_json(run / "agent" / record["folder"] / "capture.json")
            if (
                capture["status"] != "completed" or capture["cache_hit"]
                or capture["runtime_capture"]["arm"] != planned["arm"]
                or len(capture["turns"]) != len(planned["turns"])
                or any(
                    turn["request"]["question"] != question
                    or turn["request"]["user_id"] != planned["user_id"]
                    or turn["request"]["mode"] != "agent"
                    for turn, question in zip(capture["turns"], planned["turns"])
                )
            ):
                raise ValueError("holdout_agent_capture_identity_changed")
        output.mkdir(parents=True)
        rows = []
        queries = {task["task_id"]: task["query"] for task in protocol["retrieval_tasks"]}
        for record, planned in zip(retrieval, protocol["retrieval_schedule"]):
            if any(record[key] != planned[key] for key in ("sequence", "task_id", "arm")):
                raise ValueError("holdout_retrieval_schedule_changed")
            capture = read_json(run / "retrieval" / record["folder"] / "capture.json")
            if capture["query"] != queries[record["task_id"]] or capture["case_id"] != record["case_id"]:
                raise ValueError("holdout_retrieval_capture_identity_changed")
            rows.append({**record, "scores": score_task_capture(
                capture, references[record["task_id"]], rules[record["task_id"]],
                [row for row in cells if row["task_id"] == record["task_id"]], tables, sources, catalog,
            )})
            print(json.dumps({"scored_retrieval_runs": len(rows), "planned": 36}), flush=True)
        groups = {arm: aggregate_retrieval([row for row in rows if row["arm"] == arm]) for arm in ("J0", "J2")}
        costs = provider_statistics(run, read_json(directory / "prices.json"))
        if costs["attempts"] != terminal["ledger"]["attempts"]:
            raise ValueError("holdout_cost_ledger_count_changed")
        if abs(Decimal(costs["reserved_cny"]) - Decimal(str(terminal["ledger"]["reserved_cny"]))) > Decimal("0.00000001"):
            raise ValueError("holdout_cost_ledger_reservation_changed")
        agent_runtime = {}
        for arm in ("A1", "A2"):
            selected = [row for row in agent if row["arm"] == arm]
            elapsed = [row["elapsed_seconds"] for row in selected]
            captures = [read_json(run / "agent" / row["folder"] / "capture.json") for row in selected]
            turns = sum(len(capture["turns"]) for capture in captures)
            if len(selected) != 40 or turns != 44:
                raise ValueError("holdout_agent_turn_denominator_changed")
            agent_runtime[arm] = {
                "tasks": 40, "turns": turns, "completed_executions": 40,
                "fresh_instance_task_p50_seconds": percentile(elapsed, .5),
                "fresh_instance_task_p95_seconds": percentile(elapsed, .95),
                "business_completion_rate": None,
            }
        review = export_agent_review(output / "人工复核", protocol, references, agent, run)
        dump_json(output / "retrieval_scores.json", {"items": rows})
        dump_json(output / "provider_costs.json", costs)
        dump_json(output / "source_and_fact_groups.json", read_json(reference_paths["source_and_fact_groups.json"]))
        summary = {
            "status": "holdout_scored_agent_human_review_pending", "retrieval": groups,
            "agent_runtime": agent_runtime, "review": review, "costs": costs,
            "verified_collection_files": verified, "new_provider_attempts": 0,
            "agent_quality_scored": False, "production_candidate_adopted": False,
            "limitations": [
                "医药行业、同源新问法、来源和事实复用；不认证未见来源或全行业泛化。",
                "检索只评冻结目标证据，不等于最终回答正确或全部材料相关。",
                "A1/A2含提示词及规划／汇总模型差异，不是只改变Agent数量的因果消融。",
                "8GB本机曾仅约116MB可用内存；耗时受资源压力影响，单次P95只作有限观察。",
                "合同约定预付款误当到账为保留的开发已知限制；本批未修复或逐题替换答案。",
            ],
        }
        dump_json(output / "summary.json", summary)
        dump_json(output / "manifest.json", {
            "collection_manifest_sha256": file_sha256(run / "manifest.json"),
            "execution_implementation_sha256": binding["implementation_sha256"],
            "scoring_implementation_sha256": current_code,
            "files_sha256": {
                path.relative_to(output).as_posix(): file_sha256(path)
                for path in output.rglob("*") if path.is_file()
            },
        })
        return summary


def cmd_optimization_holdout_results(args: argparse.Namespace) -> int:
    """通过统一eval入口离线计分及导出复核，不修改采集原件。"""
    result = prepare_holdout_results(Path(args.binding_dir), Path(args.out_dir))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def approved_task_success(row: dict[str, Any]) -> bool:
    """按冻结规则区分可答完整与缺证据边界成功，不把人工认可评分当作答案全对。"""
    return (
        row["execution_status"] == "completed"
        and row["completion"] == ("complete" if row["answerable"] else "bounded")
        and row["evidence_compliant"] and not row["unsupported_core_claim"]
    )


def summarize_agent_reviews(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """保留整题分母、原始标签和证据约束；多轮仍只算一个任务。"""
    answerable = [row for row in rows if row["answerable"]]
    missing = [row for row in rows if not row["answerable"]]
    complete = sum(approved_task_success(row) for row in answerable)
    bounded = sum(approved_task_success(row) for row in missing)
    return {
        "tasks": len(rows), "answerable": len(answerable), "insufficient_evidence": len(missing),
        "complete_label_answerable": sum(row["completion"] == "complete" for row in answerable),
        "complete_and_supported": complete,
        "complete_and_supported_rate": complete / len(answerable) if answerable else None,
        "insufficient_evidence_compliant": bounded,
        "insufficient_evidence_compliant_rate": bounded / len(missing) if missing else None,
        "successful_tasks": complete + bounded,
        "success_rate": (complete + bounded) / len(rows) if rows else None,
        "evidence_compliant_tasks": sum(row["evidence_compliant"] for row in rows),
        "unsupported_core_claims": sum(row["unsupported_core_claim"] for row in rows),
        "completion_distribution": dict(Counter(row["completion"] for row in rows)),
        "success_task_ids": [row["task_id"] for row in rows if approved_task_success(row)],
    }


def paired_agent_changes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """同题比较新增与退化，并保留新增无据断言身份，不能只比较总量。"""
    arms = {arm: {row["task_id"]: row for row in rows if row["arm"] == arm} for arm in ("A1", "A2")}
    if (
        len(arms["A1"]) + len(arms["A2"]) != len(rows)
        or arms["A1"].keys() != arms["A2"].keys()
    ):
        raise ValueError("holdout_review_pairs_changed")
    improvements, regressions, new_claims, resolved_claims = [], [], [], []
    for task_id in sorted(arms["A1"]):
        previous, current = arms["A1"][task_id], arms["A2"][task_id]
        if approved_task_success(current) and not approved_task_success(previous):
            improvements.append(task_id)
        if approved_task_success(previous) and not approved_task_success(current):
            regressions.append(task_id)
        if current["unsupported_core_claim"] and not previous["unsupported_core_claim"]:
            new_claims.append(task_id)
        if previous["unsupported_core_claim"] and not current["unsupported_core_claim"]:
            resolved_claims.append(task_id)
    return {
        "direction": "A2_minus_A1", "improvements": improvements, "regressions": regressions,
        "net_success_tasks": len(improvements) - len(regressions),
        "new_unsupported_core_claim_tasks": new_claims, "resolved_unsupported_core_claim_tasks": resolved_claims,
    }


def import_holdout_review(
    directory: Path, binding_directory: Path, output: Path,
    reviewer: str, reviewed_at: str, confirmation_text: str,
) -> dict[str, Any]:
    """只接收已确认的80份评分，验证不可变材料与采集原件，不修改评分或调用模型。"""
    if output.exists():
        raise ValueError("new_holdout_review_import_directory_required")
    if not reviewer.strip() or not confirmation_text.strip():
        raise ValueError("holdout_human_confirmation_required")
    datetime.fromisoformat(reviewed_at)
    with deny_network():
        manifest = read_json(directory / "manifest.json")
        protocol = read_json(binding_directory / "protocol.json")
        if protocol != build_protocol(protocol["tasks"]):
            raise ValueError("holdout_review_protocol_changed")
        run = binding_directory / "collection"
        verified_collection_files = verify_files(run, read_json(run / "manifest.json"))
        verify_files(binding_directory, read_json(binding_directory / "manifest.json"))
        if manifest["collection_manifest_sha256"] != file_sha256(run / "manifest.json"):
            raise ValueError("holdout_review_collection_binding_changed")
        editable = {
            f"人工复核/逐题复核/{task['task_id']}.md" for task in protocol["tasks"]
        }
        if not editable.issubset(manifest["files_sha256"]):
            raise ValueError("holdout_review_editable_set_changed")
        static_files = {
            name: digest for name, digest in manifest["files_sha256"].items() if name not in editable
        }
        verified_static_files = verify_files(directory, {"files_sha256": static_files})
        binding = read_json(binding_directory / "binding.json")
        for filename, digest in {**binding["inputs_sha256"], **binding["sealed_reference_sha256"]}.items():
            if file_sha256(Path(filename)) != digest:
                raise ValueError("holdout_review_original_input_changed")
        terminal = read_json(run / "summary.json")
        if not terminal["joint_collection_complete"] or terminal["errors"]:
            raise ValueError("holdout_review_complete_collection_required")
        review_dir = directory / "人工复核"
        templates = read_json(review_dir / "review_templates.json")
        mapping = read_json(review_dir / "review_mapping_private.json")
        references = {
            row["task_id"]: row for row in read_json(review_dir / "approved_reference_copy.json")["items"]
        }
        identities = {task["task_id"] for task in protocol["tasks"]}
        if any(set(data) != identities for data in (templates, mapping, references)):
            raise ValueError("holdout_review_task_set_changed")
        records = read_json(run / "agent/records.json")["items"]
        if len(records) != 80:
            raise ValueError("holdout_review_execution_denominator_changed")
        record_map = {(row["task_id"], row["arm"]): row for row in records}
        if len(record_map) != 80:
            raise ValueError("holdout_review_duplicate_execution")
        rows = []
        for task in protocol["tasks"]:
            task_id = task["task_id"]
            if set(mapping[task_id]) != {"A", "B"} or set(mapping[task_id].values()) != {"A1", "A2"}:
                raise ValueError("holdout_review_arm_mapping_changed")
            source = review_dir / "逐题复核" / (task_id + ".md")
            parsed = parse_review_scores(source.read_text(encoding="utf-8"), templates[task_id], labels="AB")
            for score in parsed:
                arm = mapping[task_id][score["label"]]
                record = record_map[(task_id, arm)]
                if record["status"] != "completed" and score["completion"] in {"complete", "bounded"}:
                    raise ValueError("failed_holdout_execution_cannot_be_success")
                rows.append({
                    **score, "task_id": task_id, "arm": arm, "category": task["category"],
                    "answerable": references[task_id]["answerable"], "turns": len(task["turns"]),
                    "execution_status": record["status"], "case_id": record["case_id"],
                })
        arms = {
            arm: summarize_agent_reviews([row for row in rows if row["arm"] == arm])
            for arm in ("A1", "A2")
        }
        if len(rows) != 80 or any(
            (value["tasks"], value["answerable"], value["insufficient_evidence"]) != (40, 34, 6)
            for value in arms.values()
        ):
            raise ValueError("holdout_review_scoring_denominator_changed")
        changes = paired_agent_changes(rows)
        slices = {
            category: {
                arm: summarize_agent_reviews([
                    row for row in rows if row["arm"] == arm and row["category"] == category
                ]) for arm in ("A1", "A2")
            } for category in sorted({task["category"] for task in protocol["tasks"]})
        }
        source_groups = read_json(directory / "source_and_fact_groups.json")
        source_slices = {
            kind: {
                key: {
                    arm: summarize_agent_reviews([
                        row for row in rows if row["arm"] == arm and row["task_id"] in task_ids
                    ]) for arm in ("A1", "A2")
                } for key, task_ids in source_groups[kind].items()
            } for kind in ("company_source_groups", "shared_report_groups")
        }
        previous = read_json(directory / "summary.json")
        costs = previous["costs"]["by_arm"]
        cost_ratio = float(Decimal(costs["A2"]["reserved_cny"]) / Decimal(costs["A1"]["reserved_cny"]))
        usage_ratio = float(
            Decimal(costs["A2"]["usage_list_price_estimate_cny"])
            / Decimal(costs["A1"]["usage_list_price_estimate_cny"])
        )
        p95_ratio = (
            previous["agent_runtime"]["A2"]["fresh_instance_task_p95_seconds"]
            / previous["agent_runtime"]["A1"]["fresh_instance_task_p95_seconds"]
        )
        screen = {
            "answerable_net_gain": arms["A2"]["complete_and_supported"] > arms["A1"]["complete_and_supported"],
            "missing_compliance_non_decreasing": (
                arms["A2"]["insufficient_evidence_compliant"] >= arms["A1"]["insufficient_evidence_compliant"]
            ),
            "no_new_unsupported_core_claim_tasks": not changes["new_unsupported_core_claim_tasks"],
            "reserved_cost_ratio": cost_ratio, "usage_price_estimate_ratio": usage_ratio,
            "p95_ratio": p95_ratio, "cost_and_latency_within_20_percent": max(cost_ratio, usage_ratio, p95_ratio) <= 1.2,
        }
        passed = all(screen[key] for key in (
            "answerable_net_gain", "missing_compliance_non_decreasing",
            "no_new_unsupported_core_claim_tasks", "cost_and_latency_within_20_percent",
        ))
        summary = {
            "status": "holdout_human_confirmed_scores_imported",
            "reviewer": reviewer, "reviewed_at": reviewed_at, "confirmation_text": confirmation_text,
            "review_method": "Codex辅助初审，用户确认全部评分；非独立人工盲评，不表示全部答案正确。",
            "arms": arms, "paired_changes": changes, "category_slices": slices,
            "source_slices": source_slices, "source_independence": source_groups["scope"],
            "adoption_screen_A2_over_A1": screen, "A2_passes_frozen_screen": passed,
            "decision": "仅扩大验证候选，不自动发布" if passed else "保留A1比较基线，不采用A2替换",
            "decision_scope": "A1/A2共同J2；检索J0/J2实验独立，未验证A1+J0组合，不能拼接为最优配置。",
            "verified_collection_files": verified_collection_files, "verified_immutable_review_files": verified_static_files,
            "imported_answers": len(rows), "imported_score_fields": len(rows) * 3,
            "new_provider_attempts": 0, "production_defaults_changed": False,
        }
        output.mkdir(parents=True)
        dump_json(output / "人工确认评分逐项.json", {
            "reviewer": reviewer, "reviewed_at": reviewed_at, "confirmation_text": confirmation_text, "items": rows,
        })
        dump_json(output / "summary.json", summary)
        dump_json(output / "source_and_fact_groups.json", source_groups)
        dump_json(output / "manifest.json", {
            "original_review_manifest_sha256": file_sha256(directory / "manifest.json"),
            "collection_manifest_sha256": file_sha256(run / "manifest.json"),
            "confirmation": {"reviewer": reviewer, "reviewed_at": reviewed_at, "text": confirmation_text},
            "review_files_sha256": {name: file_sha256(directory / name) for name in sorted(editable)},
            "import_implementation_sha256": implementation_hashes(),
            "files_sha256": {
                path.relative_to(output).as_posix(): file_sha256(path)
                for path in output.rglob("*") if path.is_file()
            },
        })
        return summary


def cmd_optimization_holdout_review(args: argparse.Namespace) -> int:
    """通过统一eval入口导入本次已确认的两组留出评分，禁止网络和评分覆盖。"""
    result = import_holdout_review(
        Path(args.review_dir), Path(args.binding_dir), Path(args.out_dir),
        args.reviewer, args.reviewed_at, args.confirmation_text,
    )
    print(json.dumps({key: value for key, value in result.items() if key != "source_slices"},
                     ensure_ascii=False, indent=2))
    return 0
