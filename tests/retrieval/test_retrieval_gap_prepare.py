"""同池输入只能来自原候选和完整语料，源表变化须中止。"""

import hashlib

import pytest

from eval.retrieval.retrieval_gap_prepare import representation_views


def test_three_views_keep_actual_hit_row_and_verify_raw_table() -> None:
    raw = "| 指标 | 2024A | 2025E |\n| 利润 | 10 | 12 |"
    table = {
        "start": 2, "end": 2 + len(raw),
        "raw_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "semantic_headers": ["指标", "2024A", "2025E"], "rows": [["指标", "2024A", "2025E"]],
    }
    views = representation_views("利润 | 10 | 12", table, f"前言{raw}后记")
    assert views["representative"] == "利润 | 10 | 12"
    assert "2025E" in views["header_and_hit_row"]
    assert views["whole_table"] == raw
    with pytest.raises(ValueError, match="source_table_changed"):
        representation_views("利润 | 10 | 12", table, f"前言{raw.replace('10', '99')}后记")
