"""金标定位到原表及在线点；产物仅供评分，禁止传给推理。"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from eval.benchmark_assets import (
    NUMBER, ROOT, decode_markdown, dump_json, normalize, sha256, table_blocks,
    verify_corpus_sidecar,
)


def read_lines(path: Path) -> list[dict[str, Any]]:
    """读取较小表目录，不把原始向量载入内存。"""
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def contains_value(text: str, value: str) -> bool:
    """数值完整匹配且保留负号；文本仅做空白归一。"""
    try:
        target = Decimal(value.replace(",", "").rstrip("%％"))
    except InvalidOperation:
        return normalize(value).lower() in normalize(text).lower()
    for match in NUMBER.finditer(text):
        try:
            if Decimal(match.group(0).replace(",", "").rstrip("%％")) == target:
                return True
        except InvalidOperation:
            continue
    return False


def entity_terms(entity: str) -> list[str]:
    """从已标注主体取定位词，只用于评分定位，不用于检索过滤。"""
    tokens = re.findall(r"\d{2,}-[A-Za-z]+|[A-Za-z][A-Za-z0-9-]{2,}", entity)
    identifiers = [token for token in tokens if any(character.isdigit() for character in token)]
    if identifiers:
        return identifiers
    parts = [part for part in re.split(r"[（）()，,、/]+", entity) if part]
    values = []
    for part in parts:
        part = part.removeprefix("报告简称").removeprefix("简称")
        values.append(part)
        if part.endswith(("板块", "指数")):
            values.append(part[:-2])
    return [part for part in values if len(part) >= 2]


def locate_fact_tables(
    fact: dict[str, Any], tables: list[dict[str, Any]],
    table_entities: dict[str, set[str]],
) -> list[dict[str, Any]]:
    """定位同一展开行或主体列中的值格；整表其他行有主体不能作为匹配。"""
    terms = entity_terms(fact["entity"])
    matches = []
    for table in tables:
        identifier = table["table_id"]
        grid = table.get("expanded_cells") or [
            [
                {"text": text, "raw_row_index": row, "raw_cell_index": column}
                for column, text in enumerate(cells)
            ]
            for row, cells in enumerate(table["rows"])
        ]
        matching_cells = []
        headers = table.get("semantic_headers") or []
        for row_index, row in enumerate(grid):
            row_text = normalize(" ".join(cell["text"] for cell in row)).lower()
            identifiers = [term for term in terms if re.search(r"[A-Za-z]", term) and re.search(r"\d", term)]
            row_entity = (
                all(normalize(term).lower() in row_text for term in identifiers)
                if identifiers else any(normalize(term).lower() in row_text for term in terms)
            )
            for column, cell in enumerate(row):
                if not cell_value_matches(cell["text"], str(fact["value"])):
                    continue
                header = headers[column] if column < len(headers) else ""
                column_entity = any(normalize(term).lower() in normalize(header).lower() for term in terms)
                if not row_entity and not column_entity:
                    continue
                matching_cells.append({
                    "grid_row_index": row_index, "grid_column_index": column,
                    "raw_row_index": cell["raw_row_index"], "raw_cell_index": cell["raw_cell_index"],
                    "value_text": cell["text"], "column_header": header,
                    "expanded_row": [item["text"] for item in row],
                    "entity_axis": "row" if row_entity else "column",
                    "metric_period_unit_verified": False,
                })
        if matching_cells:
            matches.append({
                "table_id": identifier, "ordinal": table["ordinal"],
                "matching_raw_row_indices": sorted({cell["raw_row_index"] for cell in matching_cells}),
                "matching_cells": matching_cells,
                "source_entity_from_point_metadata": False,
            })
    return matches


def cell_value_matches(text: str, value: str) -> bool:
    """完整值格匹配；括号负数保留符号，不把数值子串或其他列当命中。"""
    text = normalize(text).replace(",", "")
    target = normalize(value).replace(",", "")
    if re.fullmatch(r"[（(]\d+(?:\.\d+)?[)）]%?", text):
        text = "-" + text.strip("()（）%") + ("%" if text.endswith("%") else "")
    try:
        expected = Decimal(target.rstrip("%％"))
    except InvalidOperation:
        return text.casefold() == target.casefold()
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?[%％]?", text):
        return False
    return Decimal(text.rstrip("%％")) == expected


def locator_page(locator: str) -> int | None:
    """提取已核实的PDF物理页码，不把印刷页码当物理页。"""
    match = re.search(r"PDF物理(?:第|页[=:：]?)(\d+)", locator)
    return int(match.group(1)) if match else None


def derived_input_facts(fact: dict[str, Any], facts: list[dict[str, Any]]) -> list[str]:
    """按已登记来源定位关联计算输入；不把差值当原表单元格。"""
    if fact.get("period_type") != "not_applicable" or len(fact["support"]) < 2:
        return []
    inputs = []
    for support in fact["support"]:
        candidates = [
            other["fact_id"] for other in facts if other["fact_id"] != fact["fact_id"]
            and any(
                evidence["kind"] == support["kind"]
                and evidence.get("source_sha256") == support.get("source_sha256")
                and evidence["locator"] == support["locator"]
                for evidence in other["support"]
            )
        ]
        if len(candidates) != 1:
            return []
        inputs.extend(candidates)
    return list(dict.fromkeys(inputs))


def verify_derived_relation(
    fact: dict[str, Any], facts: list[dict[str, Any]], relations: list[str],
) -> dict[str, Any]:
    """仅复算评分规则显式登记的减法或自然日差，不猜测运算方向。"""
    dependencies = derived_input_facts(fact, facts)
    if len(dependencies) != 2:
        return {"status": "not_registered_binary_derivation"}
    by_id = {item["fact_id"]: item for item in facts}
    first, second = [by_id[identifier] for identifier in dependencies]
    expression = f"{dependencies[0]} - {dependencies[1]}"
    try:
        if any(expression in relation for relation in relations):
            if first["unit"] != second["unit"]:
                return {"status": "input_units_differ"}
            calculated = Decimal(first["value"]) - Decimal(second["value"])
            operation = "first_minus_second"
        elif fact["metric"] == "相隔天数" and any(
            "后日期减前日期" in relation for relation in relations
        ):
            calculated = Decimal((date.fromisoformat(second["value"]) - date.fromisoformat(first["value"])).days)
            operation = "second_date_minus_first_date"
        elif fact["metric"] == "金额变化" and any(
            "后年减前年" in relation for relation in relations
        ):
            if first["unit"] != second["unit"] or first["unit"] != fact["unit"]:
                return {"status": "input_units_differ"}
            calculated = Decimal(second["value"]) - Decimal(first["value"])
            operation = "second_minus_first"
        else:
            return {"status": "operation_not_explicitly_registered"}
        difference = abs(calculated - Decimal(fact["value"]))
        return {
            "status": "verified" if difference <= Decimal(str(fact["absolute_tolerance"])) else "value_mismatch",
            "input_fact_ids": dependencies, "operation": operation,
            "calculated_value": str(calculated), "expected_value": fact["value"],
            "input_source_cells_verified": False,
        }
    except (ValueError, InvalidOperation):
        return {"status": "invalid_derivation_inputs"}


def build_gold_mapping(dataset_path: Path, review_path: Path, sources_path: Path, sidecar: Path, out: Path) -> dict[str, Any]:
    """交叉核对已审核定位、原表与在线点，输出评分专用映射及缺口。"""
    import pymupdf

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    review = json.loads(review_path.read_text(encoding="utf-8"))
    sources = json.loads(sources_path.read_text(encoding="utf-8"))
    manifest = verify_corpus_sidecar(sidecar)
    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for table in read_lines(sidecar / "tables.jsonl"):
        by_file[table["filename"]].append(table)
    point_ids: dict[str, list[Any]] = defaultdict(list)
    row_ids: dict[tuple[str, int], list[Any]] = defaultdict(list)
    table_entities: dict[str, set[str]] = defaultdict(set)
    with (sidecar / "points.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            point = json.loads(line)
            if point.get("table_id"):
                identifier = point["table_id"]
                point_ids[identifier].append(point["id"])
                row_ids[(identifier, point["raw_row_index"])].append(point["id"])
                table_entities[identifier].update(point.get("entities", []))
    review_by_id = {item["task_id"]: item for item in review["items"]}
    source_by_pdf_sha = {source["pdf_sha256"]: source for source in sources["sources"]}
    corpus_by_name = {source["filename"]: source for source in manifest["sources"]}
    for source in sources["sources"]:
        filename = Path(source["markdown_path"]).name
        corpus_source = corpus_by_name.get(filename)
        if not corpus_source or corpus_source["sha256"] != source["markdown_sha256"]:
            raise ValueError("approved_markdown_and_corpus_hash_mismatch")
        content = decode_markdown((ROOT / source["markdown_path"]).read_bytes())
        rebuilt = table_blocks(content, source["markdown_sha256"])
        if [table["table_id"] for table in rebuilt] != [table["table_id"] for table in by_file[filename]]:
            raise ValueError("source_table_catalog_changed")
        by_file[filename] = rebuilt
    page_cache: dict[tuple[str, int], str] = {}
    records = []
    counters: Counter[str] = Counter()

    def page_text(source: dict[str, Any], page: int | None) -> str | None:
        if page is None:
            return None
        path = ROOT / source["pdf_path"]
        key = (str(path), page)
        if key not in page_cache:
            if sha256(path.read_bytes()) != source["pdf_sha256"]:
                raise ValueError("approved_pdf_hash_changed")
            with pymupdf.open(path) as document:
                if page < 1 or page > len(document):
                    raise ValueError("invalid_physical_page")
                page_cache[key] = document[page - 1].get_text()
        return page_cache[key]

    for task in dataset["items"]:
        task_record: dict[str, Any] = {"task_id": task["task_id"], "facts": []}
        accepted_review = review_by_id[task["task_id"]]
        for fact in task["facts"]:
            dependencies = derived_input_facts(fact, task["facts"])
            fact_record: dict[str, Any] = {
                "fact_id": fact["fact_id"], "supports": [],
                "derived_input_fact_ids": dependencies,
            }
            if dependencies:
                fact_record["derived_relation_check"] = verify_derived_relation(
                    fact, task["facts"], task["required_relations"],
                )
                counters["derived_relations_" + fact_record["derived_relation_check"]["status"]] += 1
            for support in fact["support"]:
                if support["kind"] != "document":
                    continue
                counters["document_supports"] += 1
                source = source_by_pdf_sha[support["source_sha256"]]
                filename = Path(source["markdown_path"]).name
                corpus_source = corpus_by_name.get(filename)
                if not corpus_source or corpus_source["sha256"] != source["markdown_sha256"]:
                    raise ValueError("approved_markdown_and_corpus_hash_mismatch")
                page = locator_page(support["locator"])
                pdf_text = page_text(source, page)
                expected_in_pdf = bool(pdf_text and contains_value(pdf_text, str(fact["value"])))
                period_context = "市场表现/上周统计区间" in support["locator"]
                candidates = [] if dependencies or period_context else locate_fact_tables(fact, by_file[filename], table_entities)
                locations = [
                    location for location in accepted_review.get("locations", [])
                    if Path(location.get("pdf_path", "")).name == Path(source["pdf_path"]).name
                ]
                hints = {
                    int(match.group(1))
                    for location in locations
                    for match in re.finditer(r"#t(\d+)", location.get("markdown_table_hint_not_online_gt", ""))
                    if location.get("physical_page_1based") == page
                }
                for candidate in candidates:
                    identifier = candidate["table_id"]
                    candidate["online_table_point_ids"] = point_ids[identifier]
                    candidate["online_fact_row_point_ids"] = [
                        point_id for row in candidate["matching_raw_row_indices"]
                        for point_id in row_ids[(identifier, row)]
                    ]
                    candidate["agrees_with_unverified_hint"] = candidate["ordinal"] in hints
                status = "unresolved"
                if dependencies:
                    status = "derived_fact_inputs_linked_relation_not_rejudged"
                elif period_context:
                    status = "period_context_registered_not_value_cell"
                elif len(candidates) == 1:
                    status = (
                        "unique_table_candidate_pdf_value_present" if expected_in_pdf
                        else "unique_table_candidate_pdf_visual_check_required"
                    )
                    if not candidates[0]["online_fact_row_point_ids"]:
                        status = "candidate_fact_row_not_indexed"
                elif len(candidates) > 1:
                    status = "ambiguous_source_tables"
                elif pdf_text and expected_in_pdf and not candidates:
                    status = "pdf_fact_not_resolved_to_table"
                result = {
                    "source_id": source["source_id"], "pdf_sha256": source["pdf_sha256"],
                    "markdown_sha256": source["markdown_sha256"], "physical_page_1based": page,
                    "locator": support["locator"], "pdf_value_present": expected_in_pdf,
                    "support_role": "period_context" if period_context else (
                        "derived_input" if dependencies else "fact_value"
                    ),
                    "status": status, "candidates": candidates,
                    "new_human_approval_claimed": False,
                    "entity_metric_period_cell_verified": False,
                }
                fact_record["supports"].append(result)
                counters[status] += 1
            task_record["facts"].append(fact_record)
        records.append(task_record)
    result = {
        "artifact_kind": "gold_scoring_only",
        "must_not_be_loaded_by_inference": True,
        "dataset_sha256": sha256(dataset_path.read_bytes()),
        "review_sha256": sha256(review_path.read_bytes()),
        "source_manifest_sha256": sha256(sources_path.read_bytes()),
        "corpus_sidecar_manifest_sha256": sha256((sidecar / "manifest.json").read_bytes()),
        "builder_sha256": sha256(Path(__file__).read_bytes()),
        "counts": dict(counters), "items": records,
        "table_level_metrics_ready": False,
        "mapping_review_required": True,
        "model_calls": 0, "holdout_questions_executed": 0,
        "limitations": [
            "自动匹配是技术对账，不伪造新的人审通过。",
            "差值/天数等计算事实须关联已登记输入事实，不能在原表寻找计算结果冒充原始证据。",
            "跨页期间与正文支持不强行映成表；不能用整份文件的parent_id计作表命中。",
            "同主体同数值及PDF页内出现只生成候选，尚未逐格验证指标与期间；不能据候选直接计算Hit/MRR。",
        ],
    }
    dump_json(out / "gold_table_mapping.json", result)
    lines = [
        "# 金标原表映射待核清单",
        "",
        "这是已审核事实的技术定位复核，不要求重审原金标。计算事实检查输入事实与运算；"
        "直接事实需核对公司、指标行、期间列、单位和在线点。候选成功不等于逐格校验通过。",
        "",
        "| 任务 | 事实 | 来源 | PDF物理页 | 状态 | 原表候选 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for task in records:
        for fact in task["facts"]:
            for support in fact["supports"]:
                ordinals = ", ".join(f"t{candidate['ordinal']}" for candidate in support["candidates"])
                lines.append(
                    f"| {task['task_id']} | {fact['fact_id']} | {support['source_id']} | "
                    f"{support['physical_page_1based']} | {support['status']} | {ordinals or '—'} |"
                )
    with (out / "mapping_review.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    return result
