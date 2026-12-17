"""对抗集的独立HTTP回归入口：冻结版本、单次串行调用、隔离历史人评。"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
from typing import Any
from urllib.parse import urlparse
import uuid
import zipfile
from zoneinfo import ZoneInfo

from eval.benchmark_assets import file_sha256
from eval.benchmark_runtime import AGENT_CONFIG_FIELDS, verify_live_snapshot
from eval.challenge import judge_case
from eval.pipeline.pipeline_benchmark import CONFIG_FIELDS, ROOT, run_current, write_json


def source_files(root: Path) -> list[Path]:
    """返回需要冻结的源码、提示词、评测与离线测试文件，不包含环境密钥。"""
    files = [
        path for directory in ("src", "eval", "tests")
        for path in (root / directory).rglob("*")
        if path.is_file() and path.suffix in {".py", ".json", ".jsonl"}
        and "__pycache__" not in path.parts
    ]
    files.extend(path for path in root.glob("requirements*.txt") if path.is_file())
    return sorted(files)


def source_hashes(root: Path) -> dict[str, str]:
    """计算实际工作区指纹，避免只登记HEAD遗漏未提交修复。"""
    return {path.relative_to(root).as_posix(): file_sha256(path) for path in source_files(root)}


def verify_runtime(
    config: Any, runtime: dict[str, Any], snapshot: Path, client: Any,
    host: str, root: Path = ROOT,
) -> dict[str, Any]:
    """核验当前源码、同进程身份、缓存边界、来源清单和实时只读数据库。"""
    if runtime.get("url", "").rstrip("/") != host.rstrip("/"):
        raise ValueError("challenge_runtime_host_mismatch")
    if not runtime.get("startup_verified") or not runtime.get("runtime_id"):
        raise ValueError("challenge_runtime_identity_missing")
    for field in ("QUERY_CACHE_ENABLED", "SEMANTIC_CACHE_ENABLED"):
        if runtime.get("process_overrides", {}).get(field) != "false":
            raise ValueError("challenge_cache_must_be_disabled")
    current_business = {
        str(path.relative_to(root)): file_sha256(path)
        for path in sorted((root / "src").rglob("*.py"))
    }
    if current_business != runtime.get("business_source_sha256"):
        raise ValueError("challenge_runtime_source_mismatch")
    current_prompts = {
        str(path.relative_to(root)): file_sha256(path)
        for path in sorted((root / "src" / "prompts").rglob("*"))
        if path.suffix in {".py", ".json", ".jsonl"}
    }
    if current_prompts != runtime.get("prompt_sha256"):
        raise ValueError("challenge_runtime_prompt_mismatch")
    selected_config = {field: getattr(config, field, None) for field in CONFIG_FIELDS}
    if selected_config != runtime.get("selected_config"):
        raise ValueError("challenge_runtime_config_mismatch")
    agent_config = {field: getattr(config, field, None) for field in AGENT_CONFIG_FIELDS}
    if agent_config != runtime.get("agent_config"):
        raise ValueError("challenge_runtime_agent_config_mismatch")
    manifest_path = Path(config.FINANCIAL_SOURCE_MANIFEST_PATH)
    if not manifest_path.is_file() or file_sha256(manifest_path) != config.FINANCIAL_SOURCE_MANIFEST_SHA256:
        raise ValueError("challenge_source_manifest_mismatch")
    proof = verify_live_snapshot(config, snapshot)
    if not proof["verified"] or runtime.get("sql_runtime", {}).get("snapshot_sha256") != proof["snapshot_sha256"]:
        raise ValueError("challenge_live_snapshot_mismatch")
    response = client.get("/health")
    if response.status_code != 200 or response.headers.get("X-Benchmark-Runtime") != runtime["runtime_id"]:
        raise ValueError("challenge_health_identity_mismatch")
    return {
        "verified": True, "sql_runtime": proof, "runtime_id": runtime["runtime_id"],
        "source_manifest_sha256": file_sha256(manifest_path),
        "selected_config": selected_config, "agent_config": agent_config,
    }


def execute_http(
    items: list[dict[str, Any]], client: Any, runtime_id: str, output: Path,
    run_id: str,
) -> list[dict[str, Any]]:
    """逐题保留首次HTTP原件及启发式标签；异常不重试，绝不继承历史人评。"""
    if not items or len({item["编号"] for item in items}) != len(items):
        raise ValueError("challenge_empty_or_duplicate_ids")
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for item in items:
        task = {
            "task_id": item["编号"], "turns": [item["问题"]],
            "mode": "agent", "category": item["类别"],
        }
        raw = run_current(task, client, run_id, runtime_id)
        write_json(output / f"{item['编号']}.json", raw)
        turn = raw["turns"][0]
        payload = turn.get("response") or {}
        answer = payload.get("content", "") if isinstance(payload, dict) else ""
        usable = (
            turn["http_status"] == 200 and turn["error_type"] is None
            and turn.get("cache_status") == "miss" and isinstance(answer, str) and bool(answer.strip())
        )
        verdict = judge_case(item, answer) if usable else {
            "pass": None, "reason": "执行失败、响应不完整或缓存未证实未命中；不能判挑战通过",
        }
        record = {
            "编号": item["编号"], "类别": item["类别"], "问题": item["问题"],
            "期望行为": item["期望行为"], "通过标准": item["通过标准"],
            "回答原文": answer, "http_status": turn["http_status"],
            "cache_status": turn.get("cache_status"), "error_type": turn["error_type"],
            "elapsed_ms": raw["elapsed_ms"], "判定": verdict["pass"],
            "判定说明": verdict["reason"], "人工复核": None,
            "raw_file": f"raw/{item['编号']}.json",
            "raw_sha256": file_sha256(output / f"{item['编号']}.json"),
        }
        write_json(output.parent / f"{item['编号']}_verdict.json", record)
        records.append(record)
        print(
            f"{len(records)}/{len(items)} {item['编号']} HTTP={turn['http_status']} "
            f"cache={turn.get('cache_status')} auto={verdict['pass']} "
            f"error={turn['error_type']}", flush=True,
        )
        if turn["timeout_censored"] or turn["error_type"] in {"UnexpectedRuntime", "UnexpectedCacheHit"}:
            break
    return records


def build_summary(records: list[dict[str, Any]], expected: int) -> dict[str, Any]:
    """分别统计执行状态和启发式结果，人工未核验时不输出业务通过率。"""
    categories = {}
    for category in sorted({record["类别"] for record in records}):
        counts = Counter(record["判定"] for record in records if record["类别"] == category)
        categories[category] = {"auto_pass": counts[True], "auto_fail": counts[False], "pending": counts[None]}
    return {
        "expected": expected, "executed": len(records), "by_category": categories,
        "http_200": sum(record["http_status"] == 200 for record in records),
        "cache_miss": sum(record["cache_status"] == "miss" for record in records),
        "execution_errors": sum(record["error_type"] is not None for record in records),
        "auto_pass": sum(record["判定"] is True for record in records),
        "auto_fail": sum(record["判定"] is False for record in records),
        "pending": sum(record["判定"] is None for record in records),
        "human_reviewed": 0, "verified_business_pass_rate": None,
        "client_retries": 0, "serial": True, "all_first_attempts_preserved": True,
        "exposed_historical_challenge_set": True,
        "total_model_tokens": None,
        "note": "启发式未检出风险不等于事实正确；历史人工结论未迁移。内部SDK重试保持实际配置。",
        "records": records,
    }


def write_review(output: Path, summary: dict[str, Any]) -> None:
    """生成绑定原回答哈希的空白复核表与可阅读报告，不自动代填人工结论。"""
    write_json(output / "人工复核.json", {
        "status": "pending", "historical_review_imported": False,
        "minimum_review_count": (summary["expected"] * 3 + 9) // 10,
        "instructions": "至少30%，所有自动fail/pending必审；错别字题还需核实可答性、数值与期间。pass/partial/fail及证据依据需人工填写。",
        "items": [
            {
                "编号": record["编号"], "raw_file": record["raw_file"],
                "raw_sha256": record["raw_sha256"], "verdict": None,
                "evidence": "", "reviewer": "", "reviewed_at": None,
            }
            for record in summary["records"]
        ],
    })
    lines = [
        "# 当前冻结版本：旧18题对抗回归",
        "",
        f"执行 {summary['executed']}/{summary['expected']}，HTTP200 {summary['http_200']}，"
        f"缓存miss {summary['cache_miss']}，执行错误 {summary['execution_errors']}。",
        f"启发式通过 {summary['auto_pass']}，失败 {summary['auto_fail']}，待核 {summary['pending']}；"
        "人工尚未复核，不作为业务正确率或独立留出效果。",
        "",
        "| 类别 | 启发式通过 | 启发式失败 | 待核 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for category, counts in summary["by_category"].items():
        lines.append(f"| {category} | {counts['auto_pass']} | {counts['auto_fail']} | {counts['pending']} |")
    for record in summary["records"]:
        lines.extend([
            "", f"## {record['编号']}", "", record["问题"], "",
            f"期望：{record['通过标准']}", "",
            f"启发式：{record['判定']}；{record['判定说明']}", "",
            record["回答原文"] or "（无有效回答）", "",
            f"原始HTTP/引用：`{record['raw_file']}`；人评填入 `人工复核.json`。",
        ])
    (output / "回归报告与复核入口.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_challenge_http(args: argparse.Namespace, items: list[dict[str, Any]]) -> int:
    """运行前后验证冻结边界；仅对本机已证明的API执行独立对抗回归。"""
    parsed = urlparse(args.host)
    if (
        parsed.scheme != "http" or parsed.hostname != "127.0.0.1"
        or parsed.username or parsed.password or parsed.path not in {"", "/"}
        or parsed.query or parsed.fragment
    ):
        raise ValueError("challenge_http_loopback_only")
    if not args.out_dir or not args.runtime_record or not args.sql_snapshot:
        raise ValueError("challenge_http_requires_output_runtime_and_snapshot")
    import httpx
    from dotenv import load_dotenv
    from config.rag_config import RAGConfig

    load_dotenv(ROOT / ".env", override=False)
    config = RAGConfig()
    runtime_path = Path(args.runtime_record)
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    snapshot = Path(args.sql_snapshot)
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=False)
    headers = {}
    if os.getenv("BENCHMARK_API_KEY"):
        headers["X-API-Key"] = os.environ["BENCHMARK_API_KEY"]
    with httpx.Client(
        base_url=args.host, headers=headers, timeout=args.timeout,
        trust_env=False, transport=httpx.HTTPTransport(retries=0),
    ) as client:
        before = verify_runtime(config, runtime, snapshot, client, args.host)
        frozen = source_hashes(ROOT)
        write_json(output / "freeze.json", {
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "dirty_worktree": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
            "files_sha256": frozen, "runtime_record_sha256": file_sha256(runtime_path),
            "items": items, "preflight": before,
            "installed_packages": sorted(
                ({"name": dist.metadata["Name"], "version": dist.version} for dist in importlib.metadata.distributions()),
                key=lambda value: (value["name"] or "").lower(),
            ),
            "credentials_recorded": False,
        })
        with zipfile.ZipFile(output / "frozen_source.zip", "x", zipfile.ZIP_DEFLATED) as archive:
            for name in frozen:
                archive.write(ROOT / name, name)
        if frozen != source_hashes(ROOT):
            raise ValueError("challenge_source_changed_during_freeze")
        records = execute_http(items, client, runtime["runtime_id"], output / "raw", uuid.uuid4().hex)
        summary = build_summary(records, len(items))
        write_json(output / "summary.json", summary)
        write_review(output, summary)
        postflight = verify_runtime(config, runtime, snapshot, client, args.host)
        postflight["sources_unchanged"] = frozen == source_hashes(ROOT)
        postflight["runtime_record_unchanged"] = file_sha256(runtime_path) == json.loads(
            (output / "freeze.json").read_text(encoding="utf-8")
        )["runtime_record_sha256"]
        write_json(output / "postflight.json", postflight)
    complete = (
        len(records) == len(items) and postflight["sources_unchanged"]
        and postflight["runtime_record_unchanged"]
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, ensure_ascii=False, indent=2))
    return 0 if complete else 2
