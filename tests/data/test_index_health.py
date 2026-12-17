"""索引体检验证：点数相同的漂移、ID替换与重复不能被当作缓存一致。"""

from copy import deepcopy
from pathlib import Path

import pytest

from eval.index_health import compare_points, inspect_sources, run_health


def point(identifier: int, content: str, source: str = "a.md") -> dict:
    """构造独立的离线索引点。"""
    return {"id": identifier, "payload": {"content": content, "source": source}}


@pytest.mark.parametrize("change,reason", [
    ("content", "content_changed"), ("source", "metadata_changed"),
])
def test_same_count_drift_is_not_hidden(change: str, reason: str) -> None:
    """同ID同点数的正文与来源变化都必须被检出。"""
    cached = [point(1, "旧内容"), point(2, "正常")]
    live = deepcopy(cached)
    live[0]["payload"][change] = "新内容"
    result, _ = compare_points(cached, [live])
    assert result["all_ids_and_payloads_match"] is False
    assert result["mismatch_counts"][reason] == 1
    assert cached[0]["payload"]["content"] == "旧内容"


def test_same_count_id_replacement_and_paging() -> None:
    """一删一增仍保持点数时要同时报告缺失与新增。"""
    result, _ = compare_points([point(1, "甲"), point(2, "乙")], [[point(1, "甲")], [point(3, "乙")]])
    assert result["mismatch_counts"]["live_id_not_in_cache"] == 1
    assert result["mismatch_counts"]["cached_id_not_in_live"] == 1


def test_order_does_not_change_snapshot_fingerprint() -> None:
    """分页和遍历顺序差异不应被当作内容漂移。"""
    cached = [point(2, "乙"), point(1, "甲")]
    result, _ = compare_points(cached, [[cached[1]], [cached[0]]])
    assert result["all_ids_and_payloads_match"] is True
    assert result["fingerprints"]["cache"] == result["fingerprints"]["live"]


@pytest.mark.parametrize("cached,live", [
    ([point(1, "甲"), point(1, "甲")], [point(1, "甲")]),
    ([point(1, "甲")], [point(1, "甲"), point(1, "甲")]),
])
def test_duplicate_ids_cannot_pass(cached: list[dict], live: list[dict]) -> None:
    """重复ID不能由字典覆盖后掩盖。"""
    with pytest.raises(ValueError, match="duplicate_"):
        compare_points(cached, [live])


def test_source_ambiguity_and_incomplete_rebuild_scope(tmp_path: Path) -> None:
    """同名来源不得任取一个，重建目录缺少语料应显式报告。"""
    corpus = tmp_path / "corpus"
    for folder in ["one", "two"]:
        path = corpus / folder / "同名.md"
        path.parent.mkdir(parents=True)
        path.write_text("正文", encoding="utf-8")
    result = inspect_sources([point(1, "正文", "外部/同名.md")], corpus, [tmp_path / "missing"])
    assert result["unreadable_or_ambiguous_sources"] == 1
    assert len(result["duplicate_basename_groups"]) == 1
    assert result["configured_build_markdown_files"] == 0
    assert result["indexed_sources_without_same_bytes_in_build_roots"] == 1


def test_existing_output_refused_before_network(tmp_path: Path) -> None:
    """不得覆盖历史体检目录，也不应为参数错误连接服务。"""
    with pytest.raises(ValueError, match="new_workspace"):
        run_health(None, tmp_path, root=tmp_path)
