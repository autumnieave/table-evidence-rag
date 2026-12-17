"""唯一原表恢复、紧凑表头及选择覆盖的离线边界测试。"""

from copy import deepcopy
from unittest.mock import Mock

from core.table_evidence import restore_table_evidence, table_requirement_coverage


def _hit(content: str, source: str = "合成估值.md") -> dict:
    return {
        "id": content, "score": 0.5,
        "payload": {
            "source": source, "parent_id": source + "_tables",
            "is_table_row": True, "content": content,
        },
    }


def _document() -> str:
    return (
        "图表1：板块估值\n"
        "<table><tr><td>板块</td><td>2025PE</td><td>2026PE</td></tr>"
        "<tr><td>合成甲</td><td>20.04</td><td>17.41</td></tr>"
        "<tr><td>合成乙</td><td>30.5</td><td>28</td></tr></table>"
    )


def test_all_recalled_rows_restore_headers_beyond_first_twenty_without_mutating_hits() -> None:
    hits = [_hit("无法唯一匹配" + str(index)) for index in range(25)]
    hits.append(_hit("板块: 合成甲; 2025PE: 20.04; 2026PE: 17.41"))
    original = deepcopy(hits)
    reader = Mock(return_value=_document())
    restored = restore_table_evidence(hits, reader)
    assert reader.call_count == 1 and hits == original and len(restored) == len(hits)
    payload = restored[25]["payload"]
    assert "| 板块 | 2025PE | 2026PE |" in payload["content"]
    assert "| 合成甲 | 20.04 | 17.41 |" in payload["content"]
    assert "合成乙" not in payload["content"]
    assert "合成乙" in payload["table_evidence"]["parent_markdown"]
    assert payload["source_table_binding"]["source_char_start"] == _document().index("<table>")
    assert table_requirement_coverage("《合成估值》合成甲2025PE与2026PE", payload) == (
        "合成甲:pe:2025", "合成甲:pe:2026",
    )


def test_duplicate_tables_and_repeated_rows_do_not_get_an_arbitrary_projection() -> None:
    hit = _hit("板块: 合成甲; 2025PE: 20.04; 2026PE: 17.41")
    assert restore_table_evidence([hit], lambda source: _document() * 2) == [hit]
    repeated = _document().replace(
        "</table>", "<tr><td>合成甲</td><td>20.04</td><td>17.41</td></tr></table>",
    )
    restored = restore_table_evidence([hit], lambda source: repeated)[0]
    assert restored["payload"]["table_evidence"]["projection"] == "whole_parent_preserved"
    assert not table_requirement_coverage("合成甲2025PE", restored["payload"])


def test_header_only_colspan_is_preserved_and_data_rowspan_is_not_compacted() -> None:
    document = (
        "<table><tr><td>板块</td><td colspan='2'>2025PE</td><td>2026PE</td></tr>"
        "<tr><td>合成甲</td><td>20</td><td>21</td><td>17</td></tr></table>"
    )
    hit = _hit("合成甲20" + "21" + "17")
    restored = restore_table_evidence([hit], lambda source: document)[0]["payload"]
    assert restored["table_evidence"]["projection"] == "original_row_with_headers"
    assert restored["table_evidence"]["headers"] == ["板块", "2025PE", "2025PE", "2026PE"]
    merged_data = _document().replace("<td>合成甲</td>", "<td rowspan='2'>合成甲</td>")
    ordinary = _hit("板块: 合成甲; 2025PE: 20.04; 2026PE: 17.41")
    restored = restore_table_evidence([ordinary], lambda source: merged_data)[0]["payload"]
    assert restored["table_evidence"]["projection"] == "whole_parent_preserved"


def test_specialized_recovery_missing_sources_and_long_parents_are_preserved() -> None:
    hit = _hit("板块: 合成甲; 2025PE: 20.04; 2026PE: 17.41")
    assert restore_table_evidence([hit], lambda source: "") == [hit]
    assert restore_table_evidence([hit], lambda source: _document(), max_chars=5) == [hit]
    hit["payload"]["revenue_growth_binding"] = {"binding": "unique_original_table_adjacent_row"}
    reader = Mock()
    assert restore_table_evidence([hit], reader) == [hit]
    reader.assert_not_called()


def test_coverage_never_confuses_peg_with_pe_or_treats_missing_year_as_complete() -> None:
    payload = restore_table_evidence(
        [_hit("板块: 合成甲; 2025PE: 20.04; 2026PE: 17.41")],
        lambda source: _document(),
    )[0]["payload"]
    assert table_requirement_coverage("合成甲2025年市盈率", payload)
    assert not table_requirement_coverage("合成乙2025年市盈率", payload)
    assert not table_requirement_coverage("合成甲2025PE与2027PE", payload)
    assert not table_requirement_coverage("合成甲2025年毛利率", payload)
    assert not table_requirement_coverage("排除合成甲以外板块2025PE", payload)
    payload["table_evidence"]["headers"] = ["板块", "2025PEG", "2026PEG"]
    assert not table_requirement_coverage("合成甲2025PE", payload)
    payload["table_evidence"]["headers"] = ["板块", "2025PE", "2026PE"]
    payload["table_evidence"]["cells"][1] = "--"
    assert not table_requirement_coverage("合成甲2025PE", payload)
