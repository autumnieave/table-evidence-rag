"""主索引只读体检：比较缓存、来源资产与父表，不调用供应商或修改索引。"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import pickle
import re
from typing import Any, Iterable
from zoneinfo import ZoneInfo

import httpx

from eval.retrieval.retrieval_routes import file_hash, write_json


ROOT = Path(__file__).resolve().parents[1]


def write_file_manifest(directory: Path) -> None:
    """给本批次全部输出生成相对路径清单，拒绝覆盖。"""
    write_json(directory / "manifest.json", {"files": [
        {"path": path.relative_to(directory).as_posix(), "sha256": file_hash(path)}
        for path in sorted(directory.rglob("*")) if path.is_file()
    ]})


def digest_payload(payload: dict[str, Any]) -> str:
    """计算完整payload指纹，包含来源及表格元数据，避免只比较正文。"""
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def compare_points(
    cached: list[dict[str, Any]], pages: Iterable[list[dict[str, Any]]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """逐页比较ID、正文与元数据；点数相同也不能掩盖内容变化或ID替换。"""
    by_id = {str(row["id"]): row["payload"] for row in cached}
    if len(by_id) != len(cached):
        raise ValueError("duplicate_cached_point_ids")
    seen: set[str] = set()
    mismatches: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    live: list[dict[str, Any]] = []
    for page in pages:
        for row in page:
            identifier = str(row["id"])
            if identifier in seen:
                raise ValueError("duplicate_live_point_ids")
            seen.add(identifier)
            live.append(row)
            previous = by_id.get(identifier)
            payload = row.get("payload") or {}
            reason = None
            if previous is None:
                reason = "live_id_not_in_cache"
            elif previous.get("content") != payload.get("content"):
                reason = "content_changed"
            elif digest_payload(previous) != digest_payload(payload):
                reason = "metadata_changed"
            if reason:
                mismatches[reason] += 1
                if len(examples) < 10:
                    examples.append({"id": identifier, "reason": reason})
    missing = sorted(set(by_id) - seen)
    mismatches["cached_id_not_in_live"] = len(missing)
    fingerprints = {}
    for name, rows in (("cache", cached), ("live", live)):
        ordered = sorted(
            (str(row["id"]), digest_payload(row.get("payload") or {})) for row in rows
        )
        fingerprints[name] = hashlib.sha256(
            json.dumps(ordered, separators=(",", ":")).encode("utf-8"),
        ).hexdigest()
    return {
        "cached_points": len(cached), "live_points": len(live),
        "mismatch_counts": dict(mismatches), "examples": examples,
        "missing_cache_ids_examples": missing[:10],
        "fingerprints": fingerprints,
        "all_ids_and_payloads_match": not any(mismatches.values()),
    }, live


def inspect_sources(
    documents: list[dict[str, Any]], corpus: Path, build_roots: list[Path],
) -> dict[str, Any]:
    """核验索引来源在主语料的唯一定位、重建目录覆盖及图片链接可用性。"""
    from core.source_tables import read_unique_source
    from pipelines.citation_validator import CitationValidator, _norm_key

    corpus = corpus.resolve()
    files = sorted(corpus.rglob("*.md"))
    names: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        names[_norm_key(path.name)].append(path)
    validator = CitationValidator(corpus_root=str(corpus))
    build_files = {path.resolve() for directory in build_roots for path in directory.rglob("*.md")}
    build_hashes = {file_hash(path) for path in build_files}
    sources = Counter(str((row.get("payload") or {}).get("source") or "") for row in documents)
    rows, referenced_paths = [], set()
    for source, points in sorted(sources.items()):
        status, located = validator.locate(source)
        document = read_unique_source(source, validator)
        path = Path(located).resolve() if located else None
        basename = source.replace("\\", "/").rsplit("/", 1)[-1]
        candidates = names.get(_norm_key(basename), [])
        images = re.findall(r"!\[[^\]]*\]\(([^)\n]+)\)", document)
        local_images = [image.strip().strip("<>") for image in images if not re.match(r"https?://", image)]
        present = sum((path.parent / image).is_file() for image in local_images) if path else 0
        if document and path:
            referenced_paths.add(path)
        rows.append({
            "indexed_source": source, "indexed_points": points, "locate_status": status,
            "resolved_path": str(path) if path else None,
            "in_corpus_root": bool(path and path.is_relative_to(corpus)),
            "read_unique_source_succeeded": bool(document),
            "same_basename_candidates": len(candidates),
            "source_sha256": file_hash(path) if document and path else None,
            "same_bytes_in_configured_build_roots": bool(document and path and file_hash(path) in build_hashes),
            "local_image_links": len(local_images), "local_image_links_present": present,
            "local_image_links_missing": len(local_images) - present,
        })
    return {
        "corpus_markdown_files": len(files), "indexed_source_strings": len(rows),
        "resolved_unique_files": len(referenced_paths),
        "unindexed_corpus_files": [str(path) for path in files if path.resolve() not in referenced_paths],
        "unreadable_or_ambiguous_sources": sum(not row["read_unique_source_succeeded"] for row in rows),
        "duplicate_basename_groups": [[str(path) for path in group] for group in names.values() if len(group) > 1],
        "configured_build_markdown_files": len(build_files),
        "indexed_sources_without_same_bytes_in_build_roots": sum(
            not row["same_bytes_in_configured_build_roots"] for row in rows
        ),
        "local_image_links": sum(row["local_image_links"] for row in rows),
        "local_image_links_missing": sum(row["local_image_links_missing"] for row in rows),
        "image_scope": "仅核对主Markdown相对路径，不把其他资产目录的存在或缺失当作视觉检索能力",
        "records": rows,
    }


def inspect_parent_samples(documents: list[dict[str, Any]], corpus: Path) -> dict[str, Any]:
    """按来源固定抽取首尾表行检查原表恢复；抽样结果不外推全库表格质量。"""
    from core.source_tables import parse_source_tables, read_unique_source, recover_legacy_parent
    from pipelines.citation_validator import CitationValidator

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    legacy = 0
    for row in documents:
        payload = row.get("payload") or {}
        if payload.get("is_table_row"):
            groups[str(payload.get("source") or "")].append(row)
            legacy += bool(str(payload.get("parent_id") or "").endswith("_tables") and not payload.get("table_id"))
    validator = CitationValidator(corpus_root=str(corpus))
    chosen = sorted(groups, key=lambda source: hashlib.sha256(source.encode("utf-8")).hexdigest())[:12]
    samples = []
    for source in chosen:
        document = read_unique_source(source, validator)
        tables = parse_source_tables(document) if document else []
        selected = [groups[source][0], groups[source][-1]]
        for row in {str(item["id"]): item for item in selected}.values():
            recovered = recover_legacy_parent(row["payload"], tables)
            samples.append({
                "id": str(row["id"]), "source": source, "source_tables": len(tables),
                "parent_recovered": recovered is not None,
                "parent_chars": len(recovered["content"]) if recovered else 0,
                "binding": recovered["binding"] if recovered else None,
            })
    return {
        "table_rows": sum(map(len, groups.values())), "legacy_parent_rows": legacy,
        "sampled_sources": len(chosen), "sampled_rows": len(samples),
        "recovered_rows": sum(row["parent_recovered"] for row in samples),
        "selection": "来源字符串SHA256排序前12份，各取索引顺序首尾表行；无问题或金标参与",
        "records": samples,
    }


def run_health(config: Any, output: Path, root: Path = ROOT) -> dict[str, Any]:
    """通过集合信息与scroll执行只读体检，另存本地结果，禁止覆盖原件。"""
    output, root = output.resolve(), root.resolve()
    if output.exists() or not output.is_relative_to(root):
        raise ValueError("new_workspace_audit_directory_required")
    cache = (root / config.BM25_INDEX_PATH).resolve()
    collection = config.QDRANT_COLLECTION_NAME
    base_url = f"http://{config.QDRANT_HOST}:{config.QDRANT_PORT}"
    with httpx.Client(base_url=base_url, timeout=30, trust_env=False) as client:
        def info() -> dict[str, Any]:
            """仅获取既有集合信息，集合不存在时失败，不自动创建。"""
            response = client.get(f"/collections/{collection}")
            response.raise_for_status()
            return response.json()["result"]

        before = info()
        cache = cache.with_name(f"{cache.stem}.{collection}.{before['points_count']}.pkl")
        if not cache.is_relative_to(root) or not cache.is_file():
            raise ValueError("existing_workspace_bm25_cache_required")
        with cache.open("rb") as stream:
            bm25 = pickle.load(stream)

        def pages() -> Iterable[list[dict[str, Any]]]:
            """遍历payload，不读取向量，不调用检索／嵌入，不执行写操作。"""
            offset, seen = None, set()
            while True:
                request = {"limit": 512, "with_payload": True, "with_vector": False}
                if offset is not None:
                    request["offset"] = offset
                response = client.post(f"/collections/{collection}/points/scroll", json=request)
                response.raise_for_status()
                page = response.json()["result"]
                yield page["points"]
                offset = page.get("next_page_offset")
                if offset is None:
                    break
                if str(offset) in seen:
                    raise ValueError("repeated_scroll_offset")
                seen.add(str(offset))

        comparison, documents = compare_points(bm25.docs, pages())
        after = info()
    if comparison["live_points"] != before["points_count"] or before["points_count"] != after["points_count"]:
        raise ValueError("incomplete_or_count_changed_live_scan")
    corpus = (root / config.CITATION_CORPUS_ROOT).resolve()
    sources = inspect_sources(documents, corpus, [
        root / config.MARKDOWN_DIR, root / config.INDUSTRY_MARKDOWN_DIR,
    ])
    parents = inspect_parent_samples(documents, corpus)
    summary = {
        "status": "readonly_audit_completed",
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "collection": collection, "collection_status": after["status"],
        "vector_schema": before["config"]["params"]["vectors"],
        "configured_vector_dimension": config.VECTOR_DIMENSION,
        "configured_embedding_model": config.EMBEDDING_MODEL,
        "embedding_model_provenance": "维度匹配不能证明历史全部向量由该模型产生",
        "chunk_config": {key: getattr(config, key) for key in (
            "CHUNK_SIZE", "CHUNK_OVERLAP", "CHUNK_MIN_CHARS", "TABLE_CHUNK_MODE",
        )},
        "cache_path": str(cache), "cache_sha256": file_hash(cache),
        "cache_comparison": comparison,
        "source_assets": {key: value for key, value in sources.items() if key != "records"},
        "parent_samples": {key: value for key, value in parents.items() if key != "records"},
        "read_consistency": "完整分页及前后点数检查；非事务快照，不能排除扫描期间同点数更新",
        "model_calls": 0, "vendor_calls": 0, "index_mutations": 0,
        "implementation_sha256": file_hash(Path(__file__)),
    }
    output.mkdir(parents=True)
    write_json(output / "summary.json", summary)
    write_json(output / "source_assets.json", sources)
    write_json(output / "parent_samples.json", parents)
    write_file_manifest(output)
    return summary


def cmd_index_health(args: argparse.Namespace) -> int:
    """统一评测入口的索引体检命令，不自动修复或重建。"""
    from config.rag_config import RAGConfig

    try:
        result = run_health(RAGConfig(), Path(args.out_dir))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, httpx.HTTPError) as error:
        print(f"索引体检停止：{type(error).__name__}")
        return 2
