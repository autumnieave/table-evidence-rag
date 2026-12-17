"""本批在线只读预检：绑定整库旁路快照与修正后SQL四表，不调用模型或修改数据。"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch
from zoneinfo import ZoneInfo

from eval.benchmark_assets import dump_json, file_sha256, verify_corpus_sidecar
from eval.benchmark_runtime import verify_live_snapshot
from eval.index_health import run_health
from eval.optimization.optimization_prepare import ROOT


def index_alignment(
    health: dict[str, Any], mapping: dict[str, Any], config: Any,
) -> dict[str, Any]:
    """完整ID与payload、绑定缓存及向量维度均相符才通过；不认证历史向量模型来源。"""
    comparison = health.get("cache_comparison", {})
    schema = health.get("vector_schema", {})
    expected_count = mapping["counts"]["points"]
    dimensions = [schema.get("size")] if "size" in schema else [
        value.get("size") for value in schema.values() if isinstance(value, dict)
    ]
    checks = {
        "collection_matches": health.get("collection") == mapping["collection"] == config.QDRANT_COLLECTION_NAME,
        "collection_green": health.get("collection_status") == "green",
        "cache_path_matches": Path(health.get("cache_path", "")).resolve() == Path(mapping["cache_path"]).resolve(),
        "cache_sha256_matches": health.get("cache_sha256") == mapping["cache_sha256"],
        "all_ids_and_payloads_match": comparison.get("all_ids_and_payloads_match") is True,
        "complete_bound_point_count": (
            comparison.get("cached_points") == comparison.get("live_points") == expected_count
        ),
        "configured_dense_dimension_matches": dimensions == [config.VECTOR_DIMENSION],
        "sources_resolved": health.get("source_assets", {}).get("unreadable_or_ambiguous_sources") == 0,
    }
    return {
        "verified": all(checks.values()), "checks": checks,
        "points_compared": comparison.get("live_points"),
        "payload_fingerprints": comparison.get("fingerprints"),
        "read_consistency": health.get("read_consistency"),
        "vector_values_compared": False,
        "embedding_model_provenance_verified": False,
    }


def run_optimization_preflight(
    config: Any, sidecar: Path, sql_snapshot: Path, output: Path, *, root: Path = ROOT,
) -> dict[str, Any]:
    """先校验本批输入身份，再分别核对在线索引与只读四表；任一失败也保存另一项结果。"""
    root, output = root.resolve(), output.resolve()
    if output.exists() or not output.is_relative_to(root):
        raise ValueError("new_workspace_preflight_directory_required")
    if config.QDRANT_HOST not in {"localhost", "127.0.0.1", "::1"} or config.MYSQL_HOST not in {
        "localhost", "127.0.0.1", "::1",
    }:
        raise ValueError("preflight_requires_local_services")
    mapping = verify_corpus_sidecar(sidecar)
    if (
        mapping["collection"] != config.QDRANT_COLLECTION_NAME
        or file_sha256(Path(mapping["cache_path"])) != mapping["cache_sha256"]
    ):
        raise ValueError("preflight_bound_index_input_changed")
    source_manifest = Path(config.FINANCIAL_SOURCE_MANIFEST_PATH)
    if not source_manifest.is_absolute():
        source_manifest = root / source_manifest
    if file_sha256(source_manifest) != config.FINANCIAL_SOURCE_MANIFEST_SHA256:
        raise ValueError("preflight_financial_source_manifest_changed")
    financial = json.loads(source_manifest.read_text(encoding="utf-8"))
    bound_sql = Path(financial["snapshot_path"])
    if not bound_sql.is_absolute():
        bound_sql = root / bound_sql
    if (
        sql_snapshot.resolve() != bound_sql.resolve()
        or file_sha256(sql_snapshot) != financial["snapshot_sha256"]
    ):
        raise ValueError("preflight_sql_snapshot_not_bound")
    inputs = {
        str(path.resolve()): file_sha256(path)
        for path in (sidecar / "manifest.json", Path(mapping["cache_path"]), sql_snapshot, source_manifest)
    }
    output.mkdir(parents=True)
    errors = []
    try:
        health = run_health(config, output / "qdrant", root=root)
        index = index_alignment(health, mapping, config)
        if not index["verified"]:
            errors.append("online_index_not_aligned")
    except Exception as exc:
        index = {"verified": False, "error_type": type(exc).__name__}
        errors.append("online_index_probe_failed")
    dump_json(output / "index_alignment.json", index)
    try:
        mysql = verify_live_snapshot(config, sql_snapshot)
        if not mysql["verified"]:
            errors.append("online_sql_not_aligned_or_readonly")
    except Exception as exc:
        mysql = {"verified": False, "error_type": type(exc).__name__}
        errors.append("online_sql_probe_failed")
    dump_json(output / "mysql_alignment.json", mysql)
    if any(file_sha256(Path(filename)) != expected for filename, expected in inputs.items()):
        errors.append("bound_input_changed_during_preflight")
    try:
        verify_corpus_sidecar(sidecar)
    except Exception:
        errors.append("corpus_changed_during_preflight")
    summary = {
        "status": "online_readonly_preflight_passed" if not errors else "online_readonly_preflight_failed",
        "checked_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "index_alignment_verified": index["verified"],
        "sql_four_tables_verified": mysql["verified"],
        "errors": errors, "real_provider_attempts": 0, "index_business_database_mutations": 0,
        "question_or_gold_dataset_read": False, "business_success_rate": None,
        "ready_for_paid_run": False,
        "remaining": [
            "真实持久化专用实例工厂及供应商链路预检",
            "公开输入与实现协议联合绑定、模型价格及本批新双预算批准",
            "真实开发比较与候选联合冻结后再开留出",
        ],
    }
    dump_json(output / "summary.json", summary)
    dump_json(output / "manifest.json", {
        "inputs_sha256": inputs,
        "implementation_sha256": {
            str(path): file_sha256(path) for path in (
                Path(__file__), Path("eval/index_health.py"), Path("eval/benchmark_runtime.py"),
                Path("eval/benchmark_assets.py"), Path("eval/benchmark_snapshot.py"),
                Path("eval/runner.py"), Path("src/config/local_profile.py"),
                Path("src/config/local_profiles.json"),
            )
        },
        "files_sha256": {
            str(path.relative_to(output)): file_sha256(path)
            for path in output.rglob("*") if path.is_file()
        },
        "read_consistency": "Qdrant为完整分页与前后点数检查，非事务快照；MySQL为一致性只读事务。",
        "ready_for_paid_run": False,
    })
    return summary


def cmd_optimization_preflight(args: argparse.Namespace) -> int:
    """使用本机已验收配置执行零模型调用预检，不修改.env或全局默认。"""
    from config.local_profile import build_local_launch
    from config.rag_config import RAGConfig

    launch = build_local_launch(ROOT, "reliable")
    with patch.dict(os.environ, launch.environment):
        config = RAGConfig()
        summary = run_optimization_preflight(
            config, Path(args.corpus_sidecar), Path(args.sql_snapshot), Path(args.out_dir),
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(bool(summary["errors"]))
