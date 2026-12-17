"""评测专用最终HTTP JSON采集；不读取凭据，不记录请求头。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any


PRIVATE_KEYS = {"api_key", "apikey", "authorization", "access_token", "secret_key", "headers"}
KEY_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")


def sanitize_request(value: Any) -> Any:
    """保持消息结构与普通内容；防御性遮盖密钥字段和密钥形文本。"""
    if isinstance(value, dict):
        return {
            key: "[REDACTED]" if key.lower() in PRIVATE_KEYS else sanitize_request(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [sanitize_request(item) for item in value]
    if isinstance(value, str):
        return KEY_PATTERN.sub("[REDACTED_API_KEY]", value)
    return value


def write_provider_request(directory: Path, payload: dict[str, Any], record: dict[str, Any]) -> None:
    """在实际HTTP出口记录解析后的正文，用供应商调用ID与Trace连接用量原件。"""
    sanitized = sanitize_request(payload)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    value = {
        "version": "provider_final_http_json_capture_v1", "call_id": record["call_id"],
        "trace_id": record.get("trace_id"), "model": payload.get("model"),
        "request_scope": record.get("request_scope"),
        "capture_point": "actual_sync_http_transport_before_dispatch",
        "request_json": sanitized, "canonical_original_json_sha256": hashlib.sha256(encoded).hexdigest(),
        "redacted": sanitized != payload, "headers_recorded": False,
        "raw_http_bytes_recorded": False, "not_generator_argument_reconstruction": True,
    }
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{record['call_id']}.json").open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
