"""重建前核对来源覆盖，防止旧目录配置让现有索引静默缩小。"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Sequence


def validate_rebuild_coverage(
    existing: Sequence[dict[str, Any]], incoming: Sequence[dict[str, Any]],
) -> dict[str, int]:
    """校验已有来源均包含在待重建文档中，缺失或同名歧义时拒绝清库。

    参数为既有索引点及加载后的文档；允许来源目录重定位，不以块数衡量覆盖。
    返回两侧来源数，不更改任何输入或数据库。
    """
    def identity(record: dict[str, Any]) -> tuple[str, str]:
        """提取来源全路径及规范文件名，缺身份时不能认证覆盖。"""
        payload = record.get("payload") or record.get("metadata") or {}
        source = str(payload.get("source") or payload.get("filename") or "").strip()
        if not source or re.search(r"[;；]", source):
            raise ValueError("rebuild_source_identity_missing_or_ambiguous")
        normalized = unicodedata.normalize("NFC", source.replace("\\", "/"))
        name = re.sub(r"\s+", "", normalized.rsplit("/", 1)[-1]).casefold()
        return normalized, name

    previous: dict[str, set[str]] = {}
    for record in existing:
        source, name = identity(record)
        previous.setdefault(name, set()).add(source)
    if any(len(paths) != 1 for paths in previous.values()):
        raise ValueError("rebuild_existing_same_name_sources_ambiguous")
    names = [identity(record)[1] for record in incoming]
    if len(set(names)) != len(names):
        raise ValueError("rebuild_incoming_same_name_sources_ambiguous")
    missing = set(previous) - set(names)
    if missing:
        raise ValueError(
            f"重建已阻止：待加载文档缺少{len(missing)}份已有来源，请修正入库目录或使用独立集合。"
        )
    return {"existing_sources": len(previous), "incoming_sources": len(names)}
