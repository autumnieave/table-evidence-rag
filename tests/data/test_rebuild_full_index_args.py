"""使用临时语料目录验证重建索引时的分块参数。"""

from pathlib import Path

import pytest

from tools.data_scripts import rebuild_full_index


@pytest.fixture(autouse=True)
def _temporary_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """配置构造只要求语料根目录存在，无需加载真实研报。"""
    monkeypatch.setattr(rebuild_full_index, "CORPUS_ROOT", tmp_path)


def test_min_chars_default_takes_config() -> None:
    """min_chars=-1 时取配置默认 200（开启碎片合并）。"""
    assert rebuild_full_index.build_config_with_split("t", min_chars=-1).CHUNK_MIN_CHARS == 200


def test_min_chars_zero_disables_merge() -> None:
    """min_chars=0 时显式关闭合并（对照旧行为）。"""
    assert rebuild_full_index.build_config_with_split("t", min_chars=0).CHUNK_MIN_CHARS == 0


def test_min_chars_other_value_overrides() -> None:
    """min_chars>=0 时按传入值覆盖。"""
    assert rebuild_full_index.build_config_with_split("t", min_chars=300).CHUNK_MIN_CHARS == 300


def test_chunk_size_and_overlap_still_passthrough() -> None:
    """原有 --chunk-size / --chunk-overlap 语义不变。"""
    cfg = rebuild_full_index.build_config_with_split("t", chunk_size=512, chunk_overlap=150)
    assert cfg.CHUNK_SIZE == 512
    assert cfg.CHUNK_OVERLAP == 150
    assert rebuild_full_index.build_config_with_split("t", chunk_size=0).CHUNK_SIZE == 1024
