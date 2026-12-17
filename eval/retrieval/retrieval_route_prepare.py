"""正式检索比较的离线运行准备；不下载词表，不建立云端索引或发出模型请求。"""

from __future__ import annotations

import base64
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any
from zoneinfo import ZoneInfo

from eval.benchmark_budget import S2_AUTHORIZATION, input_token_upper_estimate
from eval.retrieval.retrieval_routes import ROOT, deny_network, file_hash, load_runtime, read_json, write_json


CL100K_URL = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
CL100K_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
CL100K_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""


def local_tokenizer_path(explicit: Path | None = None) -> Path:
    """只定位显式词表或tiktoken既有缓存，不触发自动下载。"""
    if explicit is not None:
        return explicit.resolve()
    directory = os.environ.get("TIKTOKEN_CACHE_DIR", os.environ.get("DATA_GYM_CACHE_DIR"))
    cache = Path(directory) if directory else Path(tempfile.gettempdir()) / "data-gym-cache"
    return cache / hashlib.sha1(CL100K_URL.encode("utf-8")).hexdigest()


class LocalTokenCounter:
    """使用校验通过的官方cl100k词表计数，特殊标记按普通证据文本处理。"""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError("local_cl100k_vocabulary_missing_no_download_attempted")
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != CL100K_SHA256:
            raise ValueError("local_cl100k_vocabulary_hash_mismatch")
        import tiktoken

        ranks = {}
        for line in content.splitlines():
            token, rank = line.split()
            ranks[base64.b64decode(token, validate=True)] = int(rank)
        self.encoding = tiktoken.Encoding(
            name="cl100k_base", pat_str=CL100K_PATTERN, mergeable_ranks=ranks,
            special_tokens={
                "<|endoftext|>": 100257, "<|fim_prefix|>": 100258,
                "<|fim_middle|>": 100259, "<|fim_suffix|>": 100260, "<|endofprompt|>": 100276,
            },
        )

    def count(self, text: str) -> int:
        """返回统一证据预算的代理Token数，不当作DashScope计费量。"""
        return len(self.encoding.encode_ordinary(text))


def request_forecast(
    raw_count: int, unique_count: int, groups: dict[str, Any], batch_size: int = 25,
) -> dict[str, Any]:
    """估算共享精确文本向量后的整轮尝试数；所有组仍独立检索和精排。"""
    if not 0 < unique_count <= raw_count or not 1 <= batch_size <= 25:
        raise ValueError("invalid_embedding_inventory_or_batch")
    counts = {group: len(groups[group]["tasks"]) for group in ("R0", "RQ", "T")}
    if counts != {"R0": 18, "RQ": 18, "T": 12}:
        raise ValueError("unexpected_S2_group_sizes")
    original_tasks = set(groups["R0"]["tasks"]) | set(groups["RQ"]["tasks"]) | set(groups["T"]["tasks"])
    query_texts = len(original_tasks) + 2 * counts["RQ"]
    calls = {
        "corpus_embedding": math.ceil(unique_count / batch_size),
        "query_embedding": math.ceil(query_texts / batch_size),
        "rerank": sum(counts.values()),
        "query_decomposition": counts["RQ"],
    }
    return {
        "groups": counts, "raw_embedding_texts": raw_count, "unique_embedding_texts": unique_count,
        "embedding_batch_size": batch_size, "query_texts_max": query_texts,
        "first_attempts_by_component": calls, "first_attempts_total": sum(calls.values()),
        "max_attempts_per_call": 2, "including_one_retry": 2 * sum(calls.values()),
        "exact_embedding_reuse_only": True, "answer_or_retrieval_cache_reuse": False,
        "table_index": "共同表级BM25；本草案不新增表格Dense向量或模型摘要",
    }


def cost_forecast(texts: list[str], forecast: dict[str, Any], prices: dict[str, Any]) -> dict[str, Any]:
    """用最坏候选字节和逐文档query预留费用，非实际Token或账单。"""
    unique = list(dict.fromkeys(texts))
    batch = forecast["embedding_batch_size"]
    embedding_bound = sum(input_token_upper_estimate({
        "model": "text-embedding-v2", "input": {"texts": unique[offset:offset + batch]},
        "parameters": {"text_type": "document"},
    }) for offset in range(0, len(unique), batch))
    query_slots = forecast["query_texts_max"]
    query_bound = sum(input_token_upper_estimate({
        "model": "text-embedding-v2",
        "input": {"texts": ["\x00" * 512] * min(batch, query_slots - offset)},
        "parameters": {"text_type": "query"},
    }) for offset in range(0, query_slots, batch))
    longest = max(unique, key=lambda text: len(json.dumps(text, ensure_ascii=False).encode("utf-8")))
    rerank_bound = input_token_upper_estimate({
        "model": "qwen3-rerank", "input": {"query": "\x00" * 512, "documents": [longest] * 50},
        "parameters": {"top_n": 10, "return_documents": True},
    }, repeat_rerank_query=True)
    calls = forecast["first_attempts_by_component"]
    costs = {
        "corpus_embedding": embedding_bound * prices["text-embedding-v2"]["input"] / 1_000_000,
        "query_embedding": query_bound * prices["text-embedding-v2"]["input"] / 1_000_000,
        "rerank": calls["rerank"] * rerank_bound * prices["qwen3-rerank"]["input"] / 1_000_000,
        "query_decomposition": calls["query_decomposition"] * (
            12288 * prices["qwen-flash"]["input"] + 512 * prices["qwen-flash"]["output"]
        ) / 1_000_000,
    }
    return {
        "basis": "UTF8_serialized_bytes_plus_margin_not_provider_tokens_or_invoice",
        "first_attempt_reserved_cny_by_component": costs,
        "first_attempt_reserved_cny": sum(costs.values()),
        "including_one_retry_reserved_cny": 2 * sum(costs.values()),
        "conditions": {
            "query_utf8_bytes_max": 512, "rq_payload_utf8_bytes_max": 8192,
            "rq_output_tokens_max": 512, "rerank_documents_max": 50,
            "document_texts_unchanged": True,
            "runtime_must_check_conditions_before_transport": True,
        },
    }


def prepare_retrieval_routes(
    protocol_path: Path, probe_dir: Path, pricing_path: Path, output: Path,
    tokenizer_path: Path | None = None, root: Path = ROOT,
) -> dict[str, Any]:
    """绑定公开输入与已冻结索引，保存不可执行预算草案；不读取参考答案。"""
    if output.exists():
        raise FileExistsError("new_output_directory_required")
    if output.resolve().is_relative_to(protocol_path.parent.resolve()) or output.resolve().is_relative_to(probe_dir.resolve()):
        raise ValueError("cannot_write_into_frozen_inputs_or_probe")
    with deny_network() as network_attempts:
        protocol, tasks, sources = load_runtime(protocol_path, root)
        run = read_json(probe_dir / "run.json")
        child_path = probe_dir / "offline_protocol.json"
        if (
            run["parent_protocol_sha256"] != file_hash(protocol_path)
            or run["offline_protocol_sha256"] != file_hash(child_path)
            or read_json(child_path)["parent"]["sha256"] != file_hash(protocol_path)
            or run["legacy_index_sha256"] != file_hash(probe_dir / "legacy_index.jsonl")
            or run["table_index_sha256"] != file_hash(probe_dir / "table_index.json")
        ):
            raise ValueError("unbound_or_changed_probe_inputs")
        rows = [
            json.loads(line) for line in (probe_dir / "legacy_index.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        document_ids = {source["document_id"] for source in sources}
        if len(rows) != run["legacy_records"] or any(
            row["payload"]["document_id"] not in document_ids for row in rows
        ):
            raise ValueError("unexpected_probe_inventory")
        texts = [row["payload"]["content"] for row in rows]
        pricing = read_json(pricing_path)
        draft = {
            "authorization": S2_AUTHORIZATION, "approved": False,
            "answer_generation_allowed": False, "protocol_sha256": file_hash(protocol_path),
            "region": pricing["region"], "provider_host": pricing["provider_host"],
            "max_cost_cny": 20, "max_provider_requests": 400,
            "groups": {"R0": 18, "RQ": 18, "T": 12},
            "price_source": pricing["price_source"], "checked_at": pricing["checked_at"],
            "prices_per_million": pricing["prices_per_million"],
            "approval_note": "S1只允许离线准备；本文件不能由程序自动改为已授权",
        }
        from eval.benchmark_budget import validate_s2_budget

        validate_s2_budget({**draft, "approved": True})
        forecast = request_forecast(len(texts), len(set(texts)), protocol["groups"])
        costs = cost_forecast(texts, forecast, draft["prices_per_million"])
        path = local_tokenizer_path(tokenizer_path)
        token_status: dict[str, Any] = {"path": str(path), "download_attempted": False}
        try:
            counter = LocalTokenCounter(path)
        except (ImportError, ValueError, OSError) as error:
            token_status.update({"ready": False, "error": str(error), "evidence_tokens": None})
        else:
            token_status.update({
                "ready": True, "sha256": file_hash(path), "counter": "cl100k_base_proxy_not_invoice",
                "corpus_chunk_tokens": sum(counter.count(text) for text in texts),
                "query_tokens": sum(counter.count(task["turns"][0]["question"]) for task in tasks),
            })
        blockers = [
            "S2_paid_execution_not_authorized", "formal_hybrid_runner_not_implemented",
            "S2_formal_transport_adapter_not_ready",
        ]
        if not token_status["ready"]:
            blockers.append("local_cl100k_vocabulary_not_ready")
        if costs["including_one_retry_reserved_cny"] > draft["max_cost_cny"]:
            blockers.append("conservative_cost_forecast_exceeds_proposed_cap")
        inventory = {
            "documents": len(sources), "chunks": len(texts), "tables": run["table_records"],
            "unique_chunk_texts": len(set(texts)),
            "chunk_utf8_bytes": sum(len(text.encode("utf-8")) for text in texts),
            "longest_chunk_utf8_bytes": max(len(text.encode("utf-8")) for text in texts),
            "longest_question_utf8_bytes": max(len(task["turns"][0]["question"].encode("utf-8")) for task in tasks),
            "embedding_texts_over_2048_utf8_bytes": sum(len(text.encode("utf-8")) > 2048 for text in texts),
            "provider_per_text_token_validation": "pending_provider_tokenizer_not_cl100k_equivalence",
        }
        result = {
            "status": "prepared_not_executable", "ready_to_execute": False,
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "parent_protocol_sha256": file_hash(protocol_path),
            "probe_protocol_sha256": file_hash(child_path),
            "inventory": inventory, "tokenizer": token_status,
            "request_forecast": forecast, "cost_forecast": costs,
            "original_150_attempt_draft_sufficient": forecast["including_one_retry"] <= 150,
            "blockers": blockers, "network_attempts": len(network_attempts),
            "paid_calls": 0, "model_downloads": 0, "database_calls": 0,
            "review_reference_read": False,
            "implementation": {
                str(source.relative_to(root)): file_hash(source) for source in (
                    root / "eval/retrieval/retrieval_route_prepare.py", root / "eval/benchmark_budget.py",
                    root / "eval/retrieval/retrieval_routes.py", root / "eval/runner.py",
                ) if source.is_file()
            },
        }
        output.mkdir(parents=True)
        write_json(output / "official_pricing.json", pricing)
        write_json(output / "budget_draft.json", draft)
        write_json(output / "readiness.json", result)
        write_json(output / "manifest.json", {
            "files": [
                {"name": name, "sha256": file_hash(output / name)}
                for name in ("official_pricing.json", "budget_draft.json", "readiness.json")
            ],
        })
        return result
