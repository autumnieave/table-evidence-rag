"""精确候选池表示准备：官方合并表格、完整行限长与所有组同池约束。"""

import hashlib
from unittest.mock import Mock

import pytest

from eval.retrieval.retrieval_representation_inputs import (
    bounded_case_views, bounded_table_text, parse_rerank_limits, prepare_exact_representation_inputs,
)


def _official_html() -> bytes:
    return (
        '<table><tr><td>qwen3-vl-rerank</td><td>100</td><td>8,000</td>'
        '<td rowspan="2">120,000</td><td>多模态</td></tr>'
        '<tr><td>qwen3-rerank</td><td rowspan="2">500</td>'
        '<td rowspan="2">4,000</td><td>文本</td></tr>'
        '<tr><td>gte-rerank-v2</td><td>30,000</td><td>文本</td></tr></table>'
        '<p>超限返回HTTP 400，不会截断输入内容。</p>'
    ).encode("utf-8")


def _table(raw: str) -> dict:
    return {
        "start": 0, "end": len(raw), "raw_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "semantic_headers": ["指标", "2024A"], "rows": [["指标", "2024A"]], "format": "html",
        "filename": "report.md",
    }


def test_official_limits_resolve_inherited_request_cell_without_stealing_next_model() -> None:
    limits = parse_rerank_limits(_official_html())
    assert limits["max_documents"] == 500
    assert limits["max_item_tokens"] == 4000
    assert limits["max_request_tokens"] == 120000
    assert limits["over_limit_behavior"] == "HTTP_400_no_automatic_truncation"


@pytest.mark.parametrize("old,new", [
    (b'120,000', b'unknown'),
    ("不会截断输入内容".encode(), "会截断".encode()),
    (b'qwen3-rerank', b'qwen3.7-text-rerank'),
])
def test_ambiguous_or_changed_limits_fail_closed(old: bytes, new: bytes) -> None:
    with pytest.raises(ValueError):
        parse_rerank_limits(_official_html().replace(old, new))


def test_small_table_preserves_original_bytes_exactly() -> None:
    raw = "<table><tr><td>净利润</td><td>-123.456</td></tr></table>"
    effective, audit = bounded_table_text(raw, "html", 500)
    assert effective == raw
    assert audit["truncated"] is False
    assert audit["omitted_units"] == 0


def test_html_trimming_preserves_number_and_closes_container_at_whole_rows() -> None:
    raw = "<table><tbody>" + "".join(
        f"<tr><td>指标{index}</td><td>-123.456789</td></tr>" for index in range(20)
    ) + "</tbody></table>"
    effective, audit = bounded_table_text(raw, "html", 280)
    assert len(effective.encode("utf-8")) <= 280
    assert "-123.456789</td>" in effective
    assert effective.count("<tr>") == effective.count("</tr>") == audit["retained_units"]
    assert "</tbody></table>\n[限长" in effective
    assert audit["retained_units"] + audit["omitted_units"] == 20
    assert audit["truncated"] is True


def test_markdown_trimming_never_cuts_a_numeric_line() -> None:
    raw = "| 指标 | 数值 |\n| --- | --- |\n" + "| 经营现金流净额 | -123.456789 |\n" * 20
    effective, audit = bounded_table_text(raw, "markdown", 260)
    assert len(effective.encode("utf-8")) <= 260
    assert "| --- | --- |" in effective
    assert "| 经营现金流净额 | -123.456789 |" in effective
    assert audit["boundary_unit"] == "complete_markdown_lines"


@pytest.mark.parametrize(("raw", "table_format"), [
    ("<table><table><tr><td>1</td></tr></table></table>", "html"),
    ("not a table", "html"),
    ("anything", "unknown"),
])
def test_unsupported_or_nested_table_never_silently_character_truncates(raw: str, table_format: str) -> None:
    with pytest.raises(ValueError):
        bounded_table_text(raw, table_format, 100)


def test_three_views_keep_table_ids_order_and_real_representative() -> None:
    raw = "<table><tr><td>指标</td><td>2024A</td></tr><tr><td>利润</td><td>10</td></tr></table>"
    pool = [
        {"table_id": "s#t2", "content": "市盈率：20.0"},
        {"table_id": "s#t1", "content": "归母净利润：10"},
    ]
    tables = {identity: _table(raw) for identity in ("s#t1", "s#t2")}
    result = bounded_case_views("2024年利润是多少？", pool, tables, {"report.md": raw})
    for view in result["views"].values():
        assert view["table_ids"] == ["s#t2", "s#t1"]
    assert result["views"]["representative"]["documents"] == ["市盈率：20.0", "归母净利润：10"]
    assert all("表头：" in document for document in result["views"]["header_and_hit_row"]["documents"])
    assert result["views"]["whole_table"]["documents"] == [raw, raw]


def test_request_budget_reduces_prefixes_without_dropping_candidates() -> None:
    raw = "<table>" + "<tr><td>经营现金流净额</td><td>-123.456789</td></tr>" * 25 + "</table>"
    pool = [{"table_id": f"s#t{index}", "content": "利润：1"} for index in range(4)]
    tables = {item["table_id"]: _table(raw) for item in pool}
    result = bounded_case_views(
        "利润是多少", pool, tables, {"report.md": raw},
        document_byte_limit=1500, request_byte_proxy_limit=6500,
    )
    assert result["effective_document_byte_limit"] < 1500
    for view in result["views"].values():
        assert len(view["table_ids"]) == 4
        assert view["input_token_proxy_upper"] <= 6500


def test_changed_source_table_rejected_before_preparing_representations() -> None:
    raw = "<table><tr><td>1</td></tr></table>"
    with pytest.raises(ValueError, match="source_table_changed"):
        bounded_case_views(
            "利润", [{"table_id": "s#t1", "content": "利润：1"}],
            {"s#t1": _table(raw)}, {"report.md": raw.replace("1", "9")},
        )


def test_duplicate_pool_and_oversized_atomic_view_are_not_silently_rewritten() -> None:
    raw = "<table><tr><td>1</td></tr></table>"
    tables, sources = {"s#t1": _table(raw)}, {"report.md": raw}
    repeated = [{"table_id": "s#t1", "content": "利润：1"}] * 2
    with pytest.raises(ValueError, match="unique_fixed_pool"):
        bounded_case_views("利润", repeated, tables, sources)
    with pytest.raises(ValueError, match="atomic_view"):
        bounded_case_views(
            "利润", [{"table_id": "s#t1", "content": "利润" * 100}],
            tables, sources, document_byte_limit=100,
        )


def test_preparation_refuses_existing_directory_before_any_network(tmp_path, monkeypatch) -> None:
    network = Mock()
    monkeypatch.setattr("eval.retrieval.retrieval_representation_inputs.requests.get", network)
    with pytest.raises(ValueError, match="new_representation_output"):
        prepare_exact_representation_inputs(tmp_path / "source", tmp_path)
    network.assert_not_called()
