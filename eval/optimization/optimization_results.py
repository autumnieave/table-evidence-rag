"""正式开发结果的离线统计与五组Markdown人评，不调用供应商或覆盖运行原件。"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import random
import re
import statistics
from typing import Any

from eval.benchmark_assets import dump_json, file_sha256
from eval.optimization.optimization_scoring import evidence_group_metrics
from eval.evidence.review_markdown import _answer_markdown, _fenced, _reference_guide


RETRIEVAL_ARMS = ("R0", "R1", "R2", "R3", "R4", "R_current")
AGENT_ARMS = ("A0", "A1", "A2", "A3", "A4")
COMPLETIONS = {"complete", "partial", "incorrect", "refused", "bounded"}
SCORE_BLOCK = re.compile(r"<!-- SCORE ([A-E]) -->\n(.*?)\n<!-- END SCORE -->", re.S)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify_files(directory: Path, manifest: dict[str, Any]) -> int:
    """逐份验证清单，拒绝越界路径及变更原件，返回验证数量。"""
    for name, digest in manifest["files_sha256"].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or file_sha256(path) != digest:
            raise ValueError("result_manifest_changed:" + name)
    return len(manifest["files_sha256"])


def validate_schedule(
    schedule: list[dict[str, Any]], records: list[dict[str, Any]],
) -> None:
    """核对任务、组别、顺序及终态，失败保留原调度分母。"""
    expected = [(row["sequence"], row["task_id"], row["arm"]) for row in schedule]
    actual = [(row["sequence"], row["task_id"], row["arm"]) for row in records]
    if len(set(expected)) != len(expected) or actual != expected:
        raise ValueError("result_schedule_mismatch")
    if any(row["status"] not in {"completed", "failed", "budget_not_started"} for row in records):
        raise ValueError("result_terminal_status_missing")


def score_retrieval_record(
    record: dict[str, Any], gold: list[str],
) -> dict[str, Any]:
    """纯组件按最终表序评分；产品只用实测召回表序，另标阶段，绝不拿引用冒充排名。"""
    result = record["result"]
    stage = "component_final_table_order"
    ranked = result.get("candidate_table_ids", [])
    if record["arm"] == "R_current":
        events = [
            event for event in result["runtime_capture"]["events"]
            if event["stage"] == "retriever.retrieve" and event["status"] == "completed"
        ]
        if record["status"] == "completed" and len(events) != 1:
            raise ValueError("current_retriever_stage_ambiguous")
        ranked = events[0]["output"]["verified_table_ids"] if events else []
        stage = "product_observed_retriever_before_restoration_rerank_selection"
    if record["status"] != "completed":
        ranked = []
    if len(set(ranked)) != len(ranked):
        raise ValueError("duplicate_table_ranking")
    if record["arm"] != "R_current" and record["status"] == "completed":
        if result["final_table_ids"] != ranked[:10]:
            raise ValueError("final_top10_not_candidate_prefix")
    metrics = {
        str(top): evidence_group_metrics(ranked, gold, [gold], k=top, status=record["status"])
        for top in (10, 50)
    }
    return {
        "task_id": record["task_id"], "arm": record["arm"], "status": record["status"],
        "stage": stage, "ranked_table_ids": ranked, "metrics": metrics,
        "task_elapsed_seconds": record["elapsed_seconds"],
        "component_elapsed_seconds": result.get("elapsed_seconds"),
        "timing_scope": "includes_generation" if record["arm"] == "R_current" else "retrieval_component",
    }


def aggregate_retrieval(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """同时给出题均值和原表总分母；未执行时聚合值留空，不偷换成零分或缩分母。"""
    output = {}
    for arm in RETRIEVAL_ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        if not selected:
            continue
        values = [row["metrics"]["10"] for row in selected]
        measured = all(value["primary_table_metrics"] is not None for value in values)
        gold_count = sum(value["gold_tables"] for value in values)
        hits = sum(value["primary_table_metrics"]["hit_tables"] for value in values) if measured else None
        output[arm] = {
            "tasks": len(selected), "statuses": dict(Counter(row["status"] for row in selected)),
            "gold_table_instances": gold_count, "hit_table_instances_at_10": hits,
            "micro_recall_at_10": hits / gold_count if measured else None,
            "macro_recall_at_10": statistics.mean(
                value["primary_table_metrics"]["recall"] for value in values
            ) if measured else None,
            "hit_tasks_at_10": sum(
                value["primary_table_metrics"]["hit"] for value in values
            ) if measured else None,
            "mrr_at_10": statistics.mean(
                value["primary_table_metrics"]["reciprocal_rank"] for value in values
            ) if measured else None,
            "all_original_tables_hit_at_10": sum(
                value["primary_table_metrics"]["all_tables_hit"] for value in values
            ) if measured else None,
            "all_required_groups_hit_at_10": sum(
                value["all_required_groups_hit"] for value in values
            ) if measured else None,
            "micro_recall_at_50": sum(
                row["metrics"]["50"]["primary_table_metrics"]["hit_tables"] for row in selected
            ) / gold_count if measured else None,
            "component_p50_seconds": statistics.median(
                row["component_elapsed_seconds"] for row in selected
            ) if arm != "R_current" else None,
            "task_p50_seconds": statistics.median(row["task_elapsed_seconds"] for row in selected),
            "stage": selected[0]["stage"],
        }
    return output


def bind_reference_table(reference: dict[str, Any], tables: list[dict[str, Any]]) -> str | None:
    """用来源文件、原表哈希与序号唯一绑定交付引用，不以文件命中代替表命中。"""
    binding = reference.get("source_table_binding") or {}
    filename = str(reference.get("paper_path", "")).replace("\\", "/").rsplit("/", 1)[-1]
    candidates = [
        table["table_id"] for table in tables
        if table["filename"] == filename and table["raw_sha256"] == binding.get("table_text_sha256")
        and table["ordinal"] == binding.get("table_index", -2) + 1
    ]
    return candidates[0] if len(candidates) == 1 else None


def build_review_task(
    reference: dict[str, Any], schedule: dict[str, Any], records: list[dict[str, Any]], seed: int,
) -> tuple[dict[str, Any], dict[str, str]]:
    """逐题打乱五组，保存完整逐轮回答及冻结参考，留空所有人工评分字段。"""
    by_arm = {row["arm"]: row for row in records}
    if len(records) != 5 or set(by_arm) != set(AGENT_ARMS):
        raise ValueError("review_requires_five_unique_arms")
    order = list(AGENT_ARMS)
    random.Random(str(seed) + schedule["task_id"]).shuffle(order)
    task = {
        "task_id": schedule["task_id"], "category": schedule["category"],
        "question": "\n\n".join(f"第{index}轮：{text}" for index, text in enumerate(schedule["turns"], 1)),
        "reference": deepcopy(reference), "answers": [],
    }
    mapping = {}
    for label, arm in zip("ABCDE", order):
        record = by_arm[arm]
        turns = record["result"].get("turns", [])
        if len(turns) > len(schedule["turns"]) or any(
            turn.get("turn") != index or turn["request"]["question"] != schedule["turns"][index - 1]
            for index, turn in enumerate(turns, 1)
        ):
            raise ValueError("review_turn_question_mismatch")
        refs, texts = [], []
        for turn in turns:
            response = turn.get("result", {})
            text = response.get("content", "")
            texts.append(f"**第{turn['turn']}轮**\n\n" + (text if text else "（未返回回答正文）"))
            refs.extend({**deepcopy(ref), "review_turn": turn["turn"]} for ref in response.get("references", []))
        task["answers"].append({
            "label": label, "status": record["status"], "turns": deepcopy(turns),
            "answer": "\n\n".join(texts) or "（未启动）", "references": refs,
            "completion": None, "evidence_compliant": None, "unsupported_core_claim": None,
            "notes": "", "error_type": record["result"].get("error_type"),
        })
        mapping[label] = arm
    return task, mapping


def render_review_task(task: dict[str, Any]) -> str:
    """导出一题五回答的编辑入口，来源详情独立链接，正文不代写或缩写。"""
    lines = [
        "# " + task["task_id"] + " · 五组回答复核", "", task["question"], "",
        "这是旧曝光开发题；五份回答只隐藏组别，不是独立盲测。评分含义见根目录复核说明。",
        "", *_reference_guide(task),
    ]
    for answer in task["answers"]:
        label = answer["label"]
        link = f"../核查材料/{task['task_id']}_{label}.md"
        lines += [
            "## 回答 " + label, "", "执行状态：" + answer["status"]
            + (("；异常：" + answer["error_type"]) if answer["error_type"] else ""),
            "", _answer_markdown(answer, link), "",
            f"[本回答来源与内部工具依据]({link})", "",
            f"<!-- SCORE {label} -->", "| 字段 | 填写值 |", "| --- | --- |",
            "| completion | 待填写 |", "| evidence_compliant | 待填写 |",
            "| unsupported_core_claim | 待填写 |",
            "失分标签：", "备注：", "<!-- END SCORE -->", "",
        ]
    return "\n".join(lines)


def _materials(task_id: str, answer: dict[str, Any], record: dict[str, Any]) -> str:
    lines = [
        f"# {task_id} / {answer['label']} · 核查依据", "",
        "本文件分开展示用户来源和内部工具结果。来源详情不等于全部入模材料；"
        "RAG生成器未调用不代表Agent未调用模型。工作线程Trace不完整，不能据本文件推断全部请求内容。",
        "",
    ]
    for index, reference in enumerate(answer["references"], 1):
        lines += [
            f"<a id=\"{answer['label'].lower()}-source-{index}\"></a>", "",
            f"## 用户来源 {index} · 第{reference['review_turn']}轮", "", _fenced(reference), "",
        ]
    if not answer["references"]:
        lines += ["没有用户来源条目；仍须检查下列工具结果，不能仅凭references为空判事实无依据。", ""]
    capture = record["result"].get("runtime_capture", {})
    stages = {
        "planner._run_financial", "planner._run_research",
        "planner._call_financial_chatflow", "planner._run_tool",
    }
    for event in capture.get("events", []):
        if event["stage"] in stages:
            lines += [
                "## 内部工具观测 · " + event["stage"], "",
                "这部分供核验事实支持，不是用户回答，也不保证原样全部入模。", "",
                _fenced({key: event.get(key) for key in ("input", "output", "status", "error_type")}), "",
            ]
    lines += [
        "## RAG生成器观测", "",
        "调用次数：" + str(len(capture.get("generator_inputs") or [])), "",
        "这里只观测RAG生成器，不能用来统计全部Agent模型调用。完整请求和未关联Trace的限制见采集收口。",
        "",
    ]
    return "\n".join(lines)


def parse_review_scores(text: str, expected: str, labels: str = "ABCDE") -> list[dict[str, Any]]:
    """只允许编辑评分块，拒绝改题、改答案、改参考或将占位符算为通过。"""
    if SCORE_BLOCK.sub("<!-- SCORE -->", text).strip() != SCORE_BLOCK.sub("<!-- SCORE -->", expected).strip():
        raise ValueError("review_immutable_content_changed")
    blocks = SCORE_BLOCK.findall(text)
    if [label for label, _ in blocks] != list(labels):
        raise ValueError("review_score_identity_changed")
    rows = []
    for label, block in blocks:
        fields = re.findall(r"(?m)^\| (completion|evidence_compliant|unsupported_core_claim) \| ([^|\n]*) \|$", block)
        if [name for name, _ in fields] != ["completion", "evidence_compliant", "unsupported_core_claim"]:
            raise ValueError("review_score_fields_changed")
        row: dict[str, Any] = {"label": label}
        for name, value in fields:
            allowed = COMPLETIONS if name == "completion" else {"true", "false"}
            if value.strip() not in allowed:
                raise ValueError("review_score_pending_or_invalid:" + label + ":" + name)
            row[name] = value.strip() if name == "completion" else value.strip() == "true"
        parts = block.split("失分标签：", 1)
        if len(parts) != 2 or "备注：" not in parts[1]:
            raise ValueError("review_score_notes_missing")
        tags, notes = parts[1].split("备注：", 1)
        row.update(loss_tags=tags.strip(), notes=notes.strip())
        rows.append(row)
    return rows


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text.rstrip() + "\n")


def prepare_results(binding_dir: Path, output: Path) -> dict[str, Any]:
    """校验本批原件，生成开发成绩及集中人评包；无网络、无模型、不启动留出。"""
    if output.exists():
        raise ValueError("output_already_exists")
    root = binding_dir.parent
    run = binding_dir / "approved_development"
    binding = _read(binding_dir / "binding.json")
    protocol = _read(binding_dir / "protocol.json")
    manifest = _read(run / "manifest.json")
    if manifest["binding_sha256"] != file_sha256(binding_dir / "binding.json"):
        raise ValueError("development_binding_changed")
    for name, digest in binding["prepared_files_sha256"].items():
        if file_sha256(binding_dir / name) != digest:
            raise ValueError("prepared_protocol_changed")
    verified = verify_files(run, manifest)
    scored = root / "14_评分协议最终验收"
    prepared = root / "01_证据与选材初审"
    scoring_manifest = _read(scored / "manifest.json")
    verify_files(scored, scoring_manifest)
    dev = _read(scored / "retrieval_development_revised_private.json")["items"]
    references = _read(prepared / "agent_development_private.json")["items"]
    old_manifest = _read(prepared / "manifest.json")
    source_name, source_hash = next(
        (name, digest) for name, digest in old_manifest["source_files_sha256"].items()
        if "留出60题_人工审核金标_" in name
    )
    repository = Path(__file__).resolve().parents[2]
    if file_sha256(repository / source_name) != source_hash:
        raise ValueError("exposed_development_reference_changed")
    old = {item["task_id"]: item for item in _read(repository / source_name)["items"]}
    if any(item != old[item["task_id"]] for item in references):
        raise ValueError("development_reference_projection_changed")
    sidecar = Path(binding["locations"]["sidecar"])
    for name, digest in _read(sidecar / "manifest.json")["files_sha256"].items():
        if file_sha256(sidecar / name) != digest:
            raise ValueError("sidecar_changed")
    tables = _jsonl(sidecar / "tables.jsonl")
    retrieval = _jsonl(run / "retrieval/traces.jsonl")
    agent = _jsonl(run / "agent/traces.jsonl")
    validate_schedule(protocol["retrieval_development_schedule"], retrieval)
    validate_schedule(protocol["agent_development_schedule"], agent)
    gold = {
        task["qid"]: [item["candidate_current_table_id"] for item in task["current_mapping"]]
        for task in dev
    }
    if len(dev) != 20 or len(references) != 20 or len(retrieval) != 120 or len(agent) != 100:
        raise ValueError("development_denominator_changed")
    metrics = [score_retrieval_record(row, gold[row["task_id"]]) for row in retrieval]
    summary = aggregate_retrieval(metrics)
    delivered = []
    for row in retrieval:
        if row["arm"] != "R_current":
            continue
        refs = row["result"]["turns"][0].get("result", {}).get("references", [])
        identifiers = list(dict.fromkeys(
            identifier for ref in refs if (identifier := bind_reference_table(ref, tables)) is not None
        ))
        delivered.append({
            "task_id": row["task_id"], "bound_table_ids": identifiers,
            "unbound_references": sum(bind_reference_table(ref, tables) is None for ref in refs),
            "metrics_all_delivered_no_topk": evidence_group_metrics(
                identifiers, gold[row["task_id"]], [gold[row["task_id"]]], k=max(1, len(identifiers)),
                status=row["status"],
            ),
        })
    pairs = []
    lookup = {(row["task_id"], row["arm"]): row for row in metrics}
    for before, after in zip(RETRIEVAL_ARMS[:4], RETRIEVAL_ARMS[1:5]):
        improved, regressed = [], []
        for task_id in gold:
            left = lookup[(task_id, before)]["metrics"]["10"]["primary_table_metrics"]["hit_tables"]
            right = lookup[(task_id, after)]["metrics"]["10"]["primary_table_metrics"]["hit_tables"]
            if right > left:
                improved.append(task_id)
            if right < left:
                regressed.append(task_id)
        pairs.append({"before": before, "after": after, "improved_table_count_tasks": improved,
                      "regressed_table_count_tasks": regressed})
    mapping_rows = [
        item for item in _read(scored / "revised_cell_mapping_private.json")["items"]
        if item["split"] == "development"
    ]
    gaps = [item for item in mapping_rows if not item["cells"] or not all(cell["point_ids"] for cell in item["cells"])]
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in agent:
        by_task[row["task_id"]].append(row)
    ref_lookup = {task["task_id"]: task for task in references}
    schedules = {task["task_id"]: task for task in protocol["agent_development_schedule"]}
    review_tasks, mapping = [], {}
    for task_id in ref_lookup:
        task, key = build_review_task(ref_lookup[task_id], schedules[task_id], by_task[task_id], protocol["seed"])
        review_tasks.append(task)
        mapping[task_id] = key
    output.mkdir(parents=True)
    dump_json(output / "检索逐题成绩.json", {"items": metrics, "paired_changes": pairs})
    dump_json(output / "产品交付引用覆盖_非TopK.json", {"items": delivered})
    dump_json(output / "开发金标行缺口.json", {"items": gaps, "denominator_unchanged": True})
    dump_json(output / "匿名复核模板.json", {"tasks": review_tasks, "human_scores_pending": True})
    dump_json(output / "分析用_组别映射_评分前勿读.json", {"mapping": mapping})
    for task in review_tasks:
        _write_text(output / "人工评分" / (task["task_id"] + ".md"), render_review_task(task))
        for answer in task["answers"]:
            arm = mapping[task["task_id"]][answer["label"]]
            record = next(row for row in by_task[task["task_id"]] if row["arm"] == arm)
            _write_text(output / "核查材料" / f"{task['task_id']}_{answer['label']}.md",
                        _materials(task["task_id"], answer, record))
    result = {
        "status": "retrieval_scored_agent_human_review_pending",
        "retrieval": summary, "agent_tasks": 20, "agent_answers": 100, "agent_failed": 1,
        "development_gold_tables": sum(len(value) for value in gold.values()),
        "development_missing_row_instances": len(gaps), "missing_row_task_ids": sorted({item["task_id"] for item in gaps}),
        "verified_run_files": verified, "model_calls": 0, "holdout_executed": False,
        "human_scores_completed": 0, "agent_business_success_rate": None,
        "comparison_scope": protocol["agent_comparison_scope"],
    }
    dump_json(output / "summary.json", result)
    _write_text(output / "检索成绩与边界.md", render_retrieval_report(result, pairs, delivered))
    _write_text(output / "开始复核.md", render_review_guide(review_tasks))
    inputs = [binding_dir / "binding.json", binding_dir / "protocol.json", run / "manifest.json",
              prepared / "agent_development_private.json", scored / "manifest.json",
              scored / "retrieval_development_revised_private.json", scored / "revised_cell_mapping_private.json"]
    dump_json(output / "manifest.json", {
        "inputs_sha256": {str(path.resolve()): file_sha256(path) for path in inputs},
        "implementation_sha256": {str(Path(__file__).resolve()): file_sha256(Path(__file__))},
        "files_sha256": {
            path.relative_to(output).as_posix(): file_sha256(path)
            for path in output.rglob("*") if path.is_file()
        },
        "editable_files": ["人工评分/" + task["task_id"] + ".md" for task in review_tasks],
        "reference_scope": "only_exposed_development_used; mixed_mapping_filtered_to_development",
    })
    return result


def render_retrieval_report(
    result: dict[str, Any], pairs: list[dict[str, Any]], delivered: list[dict[str, Any]],
) -> str:
    """报告原始计数、阶段差异与限制，不把检索成绩当答案正确率。"""
    lines = [
        "# 正式开发检索成绩", "",
        "20道已曝光开发题，28个原表实例；不是新留出或24题历史成绩复现。"
        "原表总量Recall为主，同时列题均Recall，避免多来源替代表的分母混淆。", "",
        "| 组别 | 命中原表/28 | 原表总量Recall@10 | 题均Recall@10 | Hit@10 | MRR@10 | Recall@50 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm, values in result["retrieval"].items():
        lines.append(
            f"| {arm} | {values['hit_table_instances_at_10']}/28 | {values['micro_recall_at_10']:.2%}"
            f" | {values['macro_recall_at_10']:.2%} | {values['hit_tasks_at_10']}/20"
            f" | {values['mrr_at_10']:.4f} | {values['micro_recall_at_50']:.2%} |"
        )
    lines += [
        "", "R0–R4为独立纯检索组件，R3/R4同池；R_current单列的是实际retriever输出表序，"
        "位于原表恢复、精排、证据选择之前，不等于产品最终Top10，也不是公平的单模块消融。",
        "", "历史87.5%采用不同题量、题目及实现，不能与本表相减当退化或提升。"
        "检索命中不代表问题答对；原表多来源按原表计Recall，组内OR另列逐题文件。",
        "",
        f"开发部分有{result['development_missing_row_instances']}个目标行覆盖缺口，涉及"
        + "、".join(result["missing_row_task_ids"])
        + "，保留原题和28张表分母。此前6个是开发与留出合计，不能都算到本次开发。", "",
        "## 相邻组件的逐题增退", "",
    ]
    for pair in pairs:
        lines += [
            f"- {pair['before']} → {pair['after']}：命中表数增加题"
            + ("、".join(pair["improved_table_count_tasks"]) or "无")
            + "；减少题" + ("、".join(pair["regressed_table_count_tasks"]) or "无") + "。",
        ]
    covered = sum(item["metrics_all_delivered_no_topk"]["primary_table_metrics"]["hit_tables"] for item in delivered)
    lines += [
        "", "## 产品交付覆盖（另口径）", "",
        f"最终用户引用中，可唯一绑定的原表共覆盖金标{covered}/28个实例。"
        "这是全部交付引用覆盖，无TopK和排名含义，不并入上表。未绑定来源单列，不猜成命中。",
        "", "本次未选定上线候选。开发检索结果只能提出方向；"
        "Agent业务评分、耗时和费用限制需合并判断，逐组费用因Trace缺口不能精确归因。"
        "留出仍未执行，失败不补跑。", "",
    ]
    return "\n".join(lines)


def render_review_guide(tasks: list[dict[str, Any]]) -> str:
    """集中说明仅评分新回答的入口、主字段及不混淆完整度和合规的规则。"""
    lines = [
        "# 正式开发回答集中复核", "",
        "只评分这次新采集的20题×5组回答，不重新核验金标，不追加调用模型。"
        "每题五份回答匿名打乱，属于本人自审与组别隐藏，不称双盲或独立泛化。", "",
        "按下表打开20份Markdown，只编辑各回答的SCORE区。"
        "评分前不打开`分析用_组别映射_评分前勿读.json`；评分后由离线导入器还原分组。", "",
        "| 任务 | 复核入口 |", "| --- | --- |",
    ]
    lines += [f"| {task['task_id']} | [打开五份回答](人工评分/{task['task_id']}.md) |" for task in tasks]
    lines += [
        "", "## 三项必填", "",
        "- `completion`：`complete`完整答对；`partial`答对一部分但漏事实或计算；"
        "`incorrect`核心错误；`refused`拒答；`bounded`缺证据题恰当说明边界、提供可得部分。",
        "- `evidence_compliant`：`true`或`false`。已陈述的结论有真实工具或引用支持，"
        "公司、期间、指标、单位、A/E不串配即合规。漏答单独扣完成度，不能只因漏答判false。"
        "必要出处缺失、无法定位或口径错配填false。来源列表长不自动代表合规。",
        "- `unsupported_core_claim`：`true`或`false`。是否断言了无证据核心数值、因果或效果；"
        "正常有边界拒答不算编造。", "",
        "可选失分标签：事实错误／漏答计算／证据缺失／展示要求／参考争议。"
        "备注写明具体错漏。金额允许文字或表格等价表达，不为排版扣业务正确；"
        "原值、单位和题目指定换算仍须能核对。百分比变化以百分点比较，容差以本题冻结参考为准。", "",
        "多轮按完整会话计一个任务，两轮都检查。可答完整有据=complete、合规true、无据核心断言false；"
        "缺证据合规单独统计，不靠少答刷完整成功率。执行失败继续留分母，即使没有回答也不要删组。"
        "失败不能记complete/bounded；是否存在无据断言按实际已返回内容判断。", "",
        "参考在每题上方，只供人评，从未作为本批推理输入。"
        "来源详情是用户收到的证据；内部工具记录是审计辅助，不是用户回答，也不保证全部原样入模。"
        "不能把工具返回的数据补进漏答，不能把工具有数据与用户引用展示等同。"
        "有争议在备注标明，导入前不改金标或替模型补全。", "",
        "HOLD12、HOLD20有个别来源原文预算撤块，完整用户来源仍保留；"
        "具体组别在评分后审计。全部809次请求费用完整，但336次缺Trace，不能精确按组归因成本。", "",
        "人工核完后告知“已评分”，并提供复核者标识及日期。导入器先校验原题、回答、参考、"
        "组序未变，再输出各组分数和逐题增退；不会调用Judge替代人评。", "",
    ]
    return "\n".join(lines)


def import_results_review(
    directory: Path, output: Path, reviewer: str, reviewed_at: str,
) -> dict[str, Any]:
    """导入全部100份人工评分，校验不可变正文并还原分组；无答案的失败保留分母。"""
    if output.exists():
        raise ValueError("output_already_exists")
    if not reviewer.strip():
        raise ValueError("reviewer_required")
    datetime.fromisoformat(reviewed_at)
    manifest = _read(directory / "manifest.json")
    editable = set(manifest["editable_files"])
    for name, digest in manifest["files_sha256"].items():
        if name not in editable and file_sha256(directory / name) != digest:
            raise ValueError("review_static_asset_changed:" + name)
    for name, digest in manifest["inputs_sha256"].items():
        if file_sha256(Path(name)) != digest:
            raise ValueError("review_original_input_changed")
    tasks = _read(directory / "匿名复核模板.json")["tasks"]
    mapping = _read(directory / "分析用_组别映射_评分前勿读.json")["mapping"]
    rows = []
    for task in tasks:
        path = directory / "人工评分" / (task["task_id"] + ".md")
        parsed = parse_review_scores(path.read_text(encoding="utf-8"), render_review_task(task))
        for answer, score in zip(task["answers"], parsed):
            if answer["status"] != "completed" and score["completion"] in {"complete", "bounded"}:
                raise ValueError("failed_execution_cannot_be_success")
            rows.append({
                **score, "task_id": task["task_id"], "arm": mapping[task["task_id"]][score["label"]],
                "answerable": task["reference"]["answerable"], "execution_status": answer["status"],
            })
    summary = {}
    for arm in AGENT_ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        answerable = [row for row in selected if row["answerable"]]
        missing = [row for row in selected if not row["answerable"]]
        summary[arm] = {
            "tasks": len(selected), "answerable": len(answerable), "insufficient_evidence": len(missing),
            "complete_and_supported": sum(
                row["completion"] == "complete" and row["evidence_compliant"]
                and not row["unsupported_core_claim"] and row["execution_status"] == "completed"
                for row in answerable
            ),
            "insufficient_evidence_compliant": sum(
                row["completion"] == "bounded" and row["evidence_compliant"]
                and not row["unsupported_core_claim"] and row["execution_status"] == "completed"
                for row in missing
            ),
            "unsupported_core_claims": sum(row["unsupported_core_claim"] for row in selected),
            "completion_distribution": dict(Counter(row["completion"] for row in selected)),
        }
    output.mkdir(parents=True)
    dump_json(output / "人工评分逐项.json", {"reviewer": reviewer, "reviewed_at": reviewed_at, "items": rows})
    dump_json(output / "summary.json", {"arms": summary, "model_calls": 0})
    dump_json(output / "manifest.json", {
        "review_files_sha256": {name: file_sha256(directory / name) for name in editable},
        "template_manifest_sha256": file_sha256(directory / "manifest.json"),
        "files_sha256": {path.name: file_sha256(path) for path in output.glob("*.json")},
    })
    return summary


def cmd_optimization_results(args: argparse.Namespace) -> int:
    """统一离线入口：统计并导出人评，或导入已人工填写的结果。"""
    if args.action == "prepare":
        result = prepare_results(Path(args.binding_dir).resolve(), Path(args.out_dir).resolve())
    else:
        result = import_results_review(Path(args.review_dir).resolve(), Path(args.out_dir).resolve(),
                                       args.reviewer, args.reviewed_at)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0
