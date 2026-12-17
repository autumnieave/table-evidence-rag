"""评测资产只读补齐：整库行表映射、显式元数据与MySQL权限检查。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator
from zoneinfo import ZoneInfo

import httpx
from bs4 import BeautifulSoup

from data.splitter import extract_tables_and_text, parse_html_table, parse_markdown_table
from data.table_struct import parse_html_table_grid


ROOT = Path(__file__).resolve().parents[1]
HTML = re.compile(r"<table>.*?</table>", re.S)
PERIOD = re.compile(
    r"(?<!\d)((?:20\d{2}|[12]\d))\s*年?\s*"
    r"(?:(Q[1-4]|H[12])|第?([一二三四1234])季度|(年度|全年|年报))?\s*([AE])?(?!\d)",
    re.I,
)
NUMBER = re.compile(r"(?<![\d.])[+-]?\d[\d,]*(?:\.\d+)?(?:%|％)?(?![\d.])")


def sha256(data: bytes) -> str:
    """返回字节哈希。"""
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    """流式校验大文件，避免在小内存主机同时复制整库映射。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_corpus_sidecar(directory: Path) -> dict[str, Any]:
    """验证整库来源与哈希；拒绝将金标评分产物当检索元数据。"""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("gold_or_task_dataset_read") is not False
        or manifest.get("must_not_be_loaded_by_inference")
        or manifest.get("index_mutations") != 0
    ):
        raise ValueError("corpus_only_provenance_required")
    if set(manifest.get("files_sha256", {})) != {"points.jsonl", "tables.jsonl"}:
        raise ValueError("unexpected_corpus_sidecar_files")
    for name, digest in manifest["files_sha256"].items():
        if file_sha256(directory / name) != digest:
            raise ValueError("corpus_sidecar_hash_changed")
    for source in manifest["sources"]:
        if file_sha256(Path(source["path"])) != source["sha256"]:
            raise ValueError("corpus_source_changed")
    if (
        manifest["counts"]["points"] != manifest["reported_points_before"]
        or manifest["reported_points_before"] != manifest["reported_points_after"]
    ):
        raise ValueError("incomplete_corpus_sidecar")
    return manifest


def overlay_corpus_metadata(docs: list[dict[str, Any]], directory: Path) -> dict[str, Any]:
    """只给评测实例复制元数据，逐点核对ID及内容，不改原payload或缓存文件。"""
    manifest = verify_corpus_sidecar(directory)
    by_id = {str(item["id"]): item for item in docs}
    if len(by_id) != len(docs) or len(docs) != manifest["counts"]["points"]:
        raise ValueError("bm25_and_corpus_sidecar_count_mismatch")
    updates = []
    seen = set()
    with (directory / "points.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            identifier = str(record["id"])
            if identifier in seen or identifier not in by_id:
                raise ValueError("bm25_and_corpus_sidecar_id_mismatch")
            seen.add(identifier)
            item = by_id[identifier]
            payload = item["payload"]
            if (
                sha256(payload["content"].encode("utf-8")) != record["payload_content_sha256"]
                or payload.get("filename") != record["filename"]
            ):
                raise ValueError("bm25_and_corpus_sidecar_content_mismatch")
            metadata = {
                key: record.get(key) for key in (
                    "entities", "fiscal_periods", "period_records", "period_basis",
                    "entity_status", "period_status", "table_id", "mapping_status",
                    "source_sha256",
                )
            }
            updates.append((item, {**payload, "benchmark_metadata": metadata}))
    if len(seen) != len(by_id):
        raise ValueError("corpus_sidecar_point_missing")
    for item, payload in updates:
        item["payload"] = payload
    return manifest


def dump_json(path: Path, value: Any) -> None:
    """创建新产物，拒绝覆盖旧记录。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2)
        output.write("\n")


def normalize(text: str) -> str:
    """移除版面空白，不改变数字、符号或字符内容。"""
    return re.sub(r"\s+", "", text).replace("\u200b", "")


def decode_markdown(raw: bytes) -> str:
    """与原加载器文本模式一致地处理BOM和通用换行，源哈希仍取原字节。"""
    return raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")


def period_records(text: str, bare_year: bool = False) -> list[dict[str, str]]:
    """解析显式期间标签，不从发布时间推断财务期间。"""
    records = []
    for match in PERIOD.finditer(text):
        year, latin, chinese, annual, flag = match.groups()
        if not (latin or chinese or annual or flag or bare_year):
            continue
        if not (latin or chinese or annual or flag) and not re.fullmatch(r"\s*20\d{2}\s*年?\s*", text):
            continue
        if len(year) == 2:
            if not (latin or chinese or flag):
                continue
            year = "20" + year
        suffix = (latin or "").upper()
        if chinese:
            suffix = "Q" + (str("一二三四".index(chinese) + 1) if chinese in "一二三四" else chinese)
        status = {"A": "actual", "E": "forecast"}.get((flag or "").upper(), "unknown")
        record = {"period": year + suffix, "period_type": status, "evidence": match.group(0).strip()}
        if record not in records:
            records.append(record)
    return records


def expanded_cells(raw: str) -> list[list[dict[str, Any]]]:
    """展开HTML合并格并保留原始行、格坐标，供只读定位而非重新入库。"""
    soup = BeautifulSoup(raw, "html.parser")
    source_rows = soup.find_all("tr")
    occupied: dict[tuple[int, int], dict[str, Any]] = {}
    for row_index, row in enumerate(source_rows):
        column = 0
        for cell_index, cell in enumerate(row.find_all(["th", "td"], recursive=False)):
            while (row_index, column) in occupied:
                column += 1
            rowspan = int(cell.get("rowspan", 1))
            colspan = int(cell.get("colspan", 1))
            if rowspan < 1 or colspan < 1 or rowspan > len(source_rows) or colspan > 256:
                raise ValueError("unsupported_table_span")
            origin = {
                "text": cell.get_text(strip=True), "raw_row_index": row_index,
                "raw_cell_index": cell_index,
            }
            for row_offset in range(rowspan):
                for col_offset in range(colspan):
                    key = (row_index + row_offset, column + col_offset)
                    if key in occupied:
                        raise ValueError("overlapping_table_span")
                    occupied[key] = origin
            column += colspan
    width = max((column + 1 for _, column in occupied), default=0)
    return [
        [
            occupied.get((row, column), {
                "text": "", "raw_row_index": row, "raw_cell_index": None,
            })
            for column in range(width)
        ]
        for row in range(len(source_rows))
    ]


def table_blocks(content: str, source_sha: str) -> list[dict[str, Any]]:
    """按旧HTML优先编号登记原表位置，稳定ID包含源字节哈希。"""
    blocks = []
    for match in HTML.finditer(content):
        raw = match.group(0)
        rows = [
            [cell.get_text(strip=True) for cell in row.find_all(["th", "td"])]
            for row in BeautifulSoup(raw, "html.parser").find_all("tr")
        ]
        before = content[:match.start()].splitlines()
        caption = next((line.strip() for line in reversed(before[-4:]) if line.strip()), "")
        grid = parse_html_table_grid(raw)
        blocks.append({
            "table_id": f"{source_sha}#t{len(blocks) + 1}",
            "ordinal": len(blocks) + 1, "format": "html",
            "start": match.start(), "end": match.end(), "raw_sha256": sha256(raw.encode("utf-8")),
            "rows": rows, "caption": caption,
            "semantic_headers": list(grid.headers) if grid is not None else (rows[0] if rows else []),
            "expanded_cells": expanded_cells(raw),
        })
    substituted = HTML.sub("\n", content)
    pattern = re.compile(r"(?m)^[ \t]*\|[^\n]*\|[ \t]*$")
    pending = []
    previous_end = -2
    for match in pattern.finditer(substituted):
        if pending and (
            substituted[previous_end:match.start()].strip()
            or substituted[previous_end:match.start()].count("\n") > 1
        ):
            raw = "\n".join(pending)
            if len(pending) >= 2:
                blocks.append({
                    "table_id": f"{source_sha}#t{len(blocks) + 1}", "ordinal": len(blocks) + 1,
                    "format": "markdown", "raw_sha256": sha256(raw.encode("utf-8")),
                    "rows": [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in pending],
                    "caption": "", "raw": raw,
                })
            pending = []
        pending.append(match.group(0).strip())
        previous_end = match.end()
    if len(pending) >= 2:
        raw = "\n".join(pending)
        blocks.append({
            "table_id": f"{source_sha}#t{len(blocks) + 1}", "ordinal": len(blocks) + 1,
            "format": "markdown", "raw_sha256": sha256(raw.encode("utf-8")),
            "rows": [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in pending],
            "caption": "", "raw": raw,
        })
    return blocks


def replay_legacy_rows(content: str, blocks: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """忠实重放旧序列化和重复展开行为，不修正原入库逻辑。"""
    html_blocks = [block for block in blocks if block["format"] == "html"]
    html_rows = []
    for block, match in zip(html_blocks, HTML.finditer(content)):
        expected = parse_html_table(match.group(0))
        raw_rows = block["rows"]
        matched = []
        headers = raw_rows[0] if raw_rows else []
        for row_index, cells in enumerate(raw_rows[1:], 1):
            text = "; ".join(f"{header}: {cell}" for header, cell in zip(headers, cells)) if len(cells) == len(headers) else "".join(cells)
            if text:
                matched.append({"text": text, "table_id": block["table_id"], "raw_row_index": row_index})
        if [item["text"] for item in matched] != expected:
            raise ValueError("legacy_html_replay_mismatch")
        html_rows.extend(matched)
    lines = HTML.sub("__HTML_TABLE_PLACEHOLDER__", content).split("\n")
    markdown = [block for block in blocks if block["format"] == "markdown"]
    markdown_index = 0
    buffer = []
    results = []
    processed_lines = []

    def flush() -> None:
        nonlocal markdown_index
        if len(buffer) >= 2:
            block = markdown[markdown_index]
            markdown_index += 1
            for index, text in enumerate(parse_markdown_table(buffer)):
                results.append({
                    "text": text, "table_id": block["table_id"], "raw_row_index": index + 2,
                })
        buffer.clear()

    for line in lines:
        stripped = line.strip()
        if "__HTML_TABLE_PLACEHOLDER__" in line:
            results.extend(html_rows)
            processed_lines.append(f"[TABLE_PLACEHOLDER_{len(results)}]")
        elif stripped.startswith("|") and stripped.endswith("|"):
            buffer.append(stripped)
        else:
            if buffer:
                flush()
                processed_lines.append(f"[TABLE_PLACEHOLDER_{len(results)}]")
            processed_lines.append(line)
    if len(buffer) >= 2:
        flush()
        processed_lines.append(f"[TABLE_PLACEHOLDER_{len(results)}]")
    else:
        buffer.clear()
    return "\n".join(processed_lines), results


def row_metadata(block: dict[str, Any], row_index: int, payload: dict[str, Any]) -> dict[str, Any]:
    """从原表头、数据行和既有公司标签提取可追踪元数据。"""
    rows = block["rows"]
    expanded = block.get("expanded_cells", [])
    cells = (
        [cell["text"] for cell in expanded[row_index]]
        if row_index < len(expanded) else (rows[row_index] if row_index < len(rows) else [])
    )
    headers = block.get("semantic_headers") or (rows[0] if rows else [])
    records = []
    for header in headers:
        records.extend(period_records(header, bare_year=True))
    if cells:
        records.extend(period_records(cells[0], bare_year=True))
    unique = {(item["period"], item["period_type"]): item for item in records}
    records = list(unique.values())
    entities = set()
    if payload.get("stockName"):
        entities.add(str(payload["stockName"]))
    if payload.get("stockCode") is not None:
        entities.add(str(payload["stockCode"]).split(".")[0].zfill(6))
    code_column = next((index for index, cell in enumerate(headers) if "代码" in cell), None)
    name_columns = [
        index for index, cell in enumerate(headers)
        if any(word in cell for word in ("简称", "公司名称", "证券名称", "股票名称", "药品名称", "治疗方案"))
        or cell in {"药物", "器械名称", "产品名称"}
    ]
    explicit_entities = set()
    if code_column is not None and code_column < len(cells):
        code = re.search(r"(?<!\d)(\d{6})(?!\d)", cells[code_column])
        if code:
            explicit_entities.add(code.group(1))
    for name_column in name_columns:
        if name_column < len(cells) and cells[name_column]:
            explicit_entities.add(cells[name_column])
    if explicit_entities:
        entities = explicit_entities
    if records:
        period_status = "explicit"
    else:
        period_status = "unresolved"
    basis = "unknown"
    period_text = " ".join(headers + cells[:1])
    single = "单季" in period_text or "单季度" in period_text
    cumulative = "累计" in period_text or "前三季度" in period_text
    if single and cumulative:
        basis = "mixed"
    elif single:
        basis = "single_quarter"
    elif cumulative:
        basis = "cumulative"
    return {
        "entities": sorted(entities), "entity_status": "explicit" if entities else "unresolved",
        "fiscal_periods": sorted({record["period"] for record in records}),
        "period_records": records, "period_status": period_status, "period_basis": basis,
        "metadata_evidence": {
            "header_cells": headers, "row_label": cells[0] if cells else "",
            "expanded_row_cells": cells,
            "entity_source": "explicit_row_cells" if explicit_entities else (
                "existing_source_payload" if entities else "unresolved"
            ),
        },
    }


def scroll_points(client: httpx.Client, collection: str) -> Iterator[dict[str, Any]]:
    """逐批只读遍历原集合，不读取向量或请求Embedding。"""
    offset = None
    while True:
        body: dict[str, Any] = {"limit": 128, "with_payload": True, "with_vector": False}
        if offset is not None:
            body["offset"] = offset
        result = client.post(f"/collections/{collection}/points/scroll", json=body).raise_for_status().json()["result"]
        yield from result["points"]
        offset = result["next_page_offset"]
        if offset is None:
            return


def build_corpus_sidecar(corpus: Path, out: Path, host: str, collection: str) -> dict[str, Any]:
    """遍历完整语料与原索引，生成不读题库的行表映射及元数据。"""
    out.mkdir(parents=True, exist_ok=False)
    files: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(corpus.rglob("*.md")):
        files[path.name].append(path)
    counters: Counter[str] = Counter()
    source_records = {}
    catalog_written = set()
    builder_hash = sha256(Path(__file__).read_bytes())

    @lru_cache(maxsize=4)
    def load_source(filename: str) -> tuple[str, list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any], dict[str, list[dict[str, Any]]]]:
        paths = files.get(filename, [])
        if len(paths) != 1:
            raise ValueError("source_missing_or_ambiguous")
        path = paths[0]
        raw = path.read_bytes()
        content = decode_markdown(raw)
        digest = sha256(raw)
        blocks = table_blocks(content, digest)
        processed, rows = replay_legacy_rows(content, blocks)
        lookup: dict[str, dict[tuple[str, int], dict[str, Any]]] = defaultdict(dict)
        for row in rows:
            lookup[normalize(row["text"])][(row["table_id"], row["raw_row_index"])] = row
        source = {"filename": filename, "path": str(path.resolve()), "sha256": digest, "table_count": len(blocks)}
        return processed, rows, {block["table_id"]: block for block in blocks}, source, {
            key: list(matches.values()) for key, matches in lookup.items()
        }

    with httpx.Client(base_url=host, timeout=60, trust_env=False) as client:
        info = client.get(f"/collections/{collection}").raise_for_status().json()["result"]
        with (out / "points.jsonl").open("x", encoding="utf-8") as point_stream, (out / "tables.jsonl").open("x", encoding="utf-8") as table_stream:
            for point in scroll_points(client, collection):
                payload = point["payload"]
                filename = payload.get("filename", "")
                record: dict[str, Any] = {
                    "id": point["id"], "filename": filename,
                    "payload_content_sha256": sha256(payload["content"].encode("utf-8")),
                    "legacy_parent_id": payload.get("parent_id"),
                    "legacy_row_index": payload.get("row_index"),
                    "is_table_row": bool(payload.get("is_table_row")),
                    "table_id": None, "mapping_status": "unresolved",
                }
                try:
                    processed, rows, blocks, source, lookup = load_source(filename)
                    source_records[filename] = source
                    record["source_sha256"] = source["sha256"]
                    for identifier, block in blocks.items():
                        if identifier not in catalog_written:
                            catalog_written.add(identifier)
                            table_stream.write(json.dumps({**block, "filename": filename, "source_sha256": source["sha256"]}, ensure_ascii=False) + "\n")
                    if record["is_table_row"]:
                        index = payload.get("row_index")
                        matched = None
                        if isinstance(index, int) and 0 <= index < len(rows) and rows[index]["text"] == payload["content"]:
                            matched = rows[index]
                            record["mapping_status"] = "exact_legacy_replay"
                        else:
                            alternatives = lookup.get(normalize(payload["content"]), [])
                            if len(alternatives) == 1:
                                matched = alternatives[0]
                                record["mapping_status"] = "unique_normalized_row_text"
                            elif len(alternatives) > 1:
                                record["mapping_status"] = "ambiguous_row_text"
                            else:
                                record["mapping_status"] = "row_content_or_index_mismatch"
                        if matched is not None:
                            record.update({
                                "table_id": matched["table_id"],
                                "raw_row_index": matched["raw_row_index"],
                            })
                            record.update(row_metadata(blocks[matched["table_id"]], matched["raw_row_index"], payload))
                    elif payload["content"] in processed:
                        record["mapping_status"] = "exact_prose_substring"
                        record["entities"] = [str(payload["stockName"])] if payload.get("stockName") else []
                        records = period_records(payload["content"])
                        record["period_records"] = records
                        record["fiscal_periods"] = sorted({item["period"] for item in records})
                        record["period_status"] = "explicit" if records else "unresolved"
                        record["entity_status"] = "explicit" if record["entities"] else "unresolved"
                        record["period_basis"] = "unknown"
                        record["metadata_evidence"] = {"source": "prose_explicit_period_expression"}
                    else:
                        record["mapping_status"] = "prose_content_mismatch"
                except (ValueError, UnicodeError, IndexError) as exc:
                    record["mapping_status"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                counters["points"] += 1
                counters[record["mapping_status"]] += 1
                counters["table_rows"] += int(record["is_table_row"])
                counters["explicit_period_points"] += int(bool(record.get("fiscal_periods")))
                counters["explicit_entity_points"] += int(bool(record.get("entities")))
                counters["unknown_entity_points"] += int(not record.get("entities"))
                counters["unknown_period_points"] += int(not record.get("fiscal_periods"))
                counters["unknown_period_type_points"] += int(
                    not record.get("period_records")
                    or any(item["period_type"] == "unknown" for item in record["period_records"])
                )
                counters["unknown_quarter_basis_points"] += int(
                    record.get("period_basis") not in {"single_quarter", "cumulative"}
                )
                point_stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                if counters["points"] % 10000 == 0:
                    print(f"只读映射 {counters['points']}/{info['points_count']} 点", flush=True)
        after = client.get(f"/collections/{collection}").raise_for_status().json()["result"]
    manifest = {
        "recorded_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "collection": collection, "reported_points_before": info["points_count"],
        "reported_points_after": after["points_count"], "counts": dict(counters),
        "corpus_markdown_count": sum(map(len, files.values())),
        "indexed_source_count": len(source_records), "table_count": len(catalog_written),
        "sources": list(source_records.values()),
        "builder_sha256": builder_hash,
        "files_sha256": {name: sha256((out / name).read_bytes()) for name in ("points.jsonl", "tables.jsonl")},
        "gold_or_task_dataset_read": False, "index_mutations": 0, "model_calls": 0,
        "text_decoding": "utf-8-sig_and_universal_newlines_like_original_loader",
        "strict_filter_ready": False,
        "note": "映射成功不表示所有维度均已恢复；未知实体、期间和单季/累计口径明确保留，不能默认匹配。",
    }
    dump_json(out / "manifest.json", manifest)
    return manifest


def grants_are_readonly(grants: list[str], current_role: str | None = None) -> bool:
    """只接受无角色继承、无授权转授的SELECT/SHOW VIEW/USAGE权限。"""
    if current_role and current_role.upper() not in {"NONE", "NULL"}:
        return False
    selected = False
    for statement in grants:
        match = re.match(r"GRANT (.+?) ON .+? TO .+", statement, re.I)
        if not match or "WITH GRANT OPTION" in statement.upper():
            return False
        privileges = {part.strip().upper() for part in match.group(1).split(",")}
        if privileges - {"SELECT", "SHOW VIEW", "USAGE"}:
            return False
        selected |= "SELECT" in privileges
    return selected


def inspect_mysql(
    config: Any, connect: Any = None,
    snapshot: dict[str, list[dict[str, Any]]] | None = None,
    reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """只使用显式非占位凭证，先核验权限，再读取参考快照所需数据。"""
    password = os.getenv("MYSQL_PASSWORD")
    if not password or password in {"change_me", "123456", "<set-your-strong-password>"}:
        return {"available": False, "reason": "explicit_readonly_password_missing", "connection_attempts": 0}
    if not os.getenv("MYSQL_USER"):
        return {"available": False, "reason": "explicit_readonly_user_missing", "connection_attempts": 0}
    if config.MYSQL_USER.lower() == "root":
        return {"available": False, "reason": "root_not_allowed", "connection_attempts": 0}
    import pymysql

    connect = connect or pymysql.connect
    connection = None
    try:
        connection = connect(
            host=config.MYSQL_HOST, port=config.MYSQL_PORT,
            user=config.MYSQL_USER, password=password, database=config.MYSQL_DATABASE,
            connect_timeout=5, read_timeout=15, write_timeout=5, autocommit=False,
        )
        with connection.cursor() as cursor:
            cursor.execute("SHOW GRANTS")
            grants = [row[0] for row in cursor.fetchall()]
            cursor.execute("SELECT CURRENT_ROLE()")
            role = cursor.fetchone()[0]
            readonly = grants_are_readonly(grants, role)
            if not readonly:
                return {"available": True, "readonly_verified": False, "reason": "privileges_not_certified_readonly", "connection_attempts": 1}
            cursor.execute("START TRANSACTION WITH CONSISTENT SNAPSHOT, READ ONLY")
            from eval.benchmark_snapshot import compare_reference_cells, compare_table

            tables = {}
            live_data = {}
            for table in ("income_sheet", "cash_flow_sheet", "balance_sheet", "core_performance_indicators_sheet"):
                cursor.execute(f"SELECT * FROM `{table}`")
                columns = [column[0] for column in cursor.description]
                rows = cursor.fetchall()
                live_data[table] = [dict(zip(columns, row)) for row in rows]
                fingerprint = sha256(json.dumps(
                    sorted([dict(zip(columns, row)) for row in rows], key=lambda row: json.dumps(row, sort_keys=True, default=str)),
                    sort_keys=True, default=str, ensure_ascii=False,
                ).encode("utf-8"))
                tables[table] = {"row_count": len(rows), "sha256": fingerprint, "columns": columns}
                if snapshot is not None:
                    tables[table]["snapshot_comparison"] = compare_table(snapshot[table], live_data[table], list(snapshot[table][0]) if snapshot[table] else columns)
            cells = compare_reference_cells(live_data, reference) if reference is not None else None
            return {
                "available": True, "readonly_verified": True, "tables": tables,
                "reference_cells_comparison": cells,
                "snapshot_reference_alignment_verified": (
                    snapshot is not None and reference is not None
                    and all(table["snapshot_comparison"]["matches"] for table in tables.values())
                    and cells["all_match"]
                ),
                "connection_attempts": 1, "data_mutations": 0,
            }
    except Exception as exc:
        return {"available": False, "reason": type(exc).__name__, "connection_attempts": 1}
    finally:
        if connection is not None:
            connection.rollback()
            connection.close()


def cmd_pipeline_assets(args: argparse.Namespace) -> int:
    """资产准备统一入口，默认只预览，实际执行仍只读业务数据。"""
    if not args.run:
        print(json.dumps({"stage": args.stage, "business_data_mutations": 0, "model_calls": 0, "executed": False}))
        return 0
    from config.rag_config import RAGConfig

    out = Path(args.out_dir)
    if args.stage == "mysql":
        from dotenv import load_dotenv
        from eval.benchmark_snapshot import compare_reference_cells, load_snapshot

        load_dotenv(ROOT / ".env", override=False)
        snapshot, snapshot_manifest = load_snapshot(Path(args.sql_dump))
        reference = json.loads(Path(args.sql_reference).read_text(encoding="utf-8")) if args.sql_reference else None
        if reference is not None and reference["source_sha256"] != snapshot_manifest["sha256"]:
            raise ValueError("reference_snapshot_hash_mismatch")
        result = inspect_mysql(RAGConfig(), snapshot=snapshot, reference=reference)
        result["static_snapshot"] = snapshot_manifest
        result["checker_sha256"] = {
            name: file_sha256(Path(__file__).with_name(name))
            for name in ("benchmark_assets.py", "benchmark_snapshot.py")
        }
        result["static_reference_comparison"] = compare_reference_cells(snapshot, reference) if reference else None
        result["snapshot_reference_alignment_verified"] = result.get("snapshot_reference_alignment_verified", False)
        dump_json(out / "mysql_readonly_probe.json", result)
    elif args.stage == "corpus":
        result = build_corpus_sidecar(Path(args.corpus_root), out, args.qdrant_host, args.collection)
    else:
        from eval.benchmark_gold_mapping import build_gold_mapping

        result = build_gold_mapping(
            Path(args.dataset), Path(args.review), Path(args.sources),
            Path(args.sidecar), out,
        )
    print(json.dumps(result if args.stage == "mysql" else {key: value for key, value in result.items() if key not in {"sources", "items"}}, ensure_ascii=False, indent=2))
    return 0
