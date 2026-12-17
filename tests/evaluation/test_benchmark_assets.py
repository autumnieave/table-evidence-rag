"""评测侧映射与只读权限的离线回归。"""

import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from data.splitter import extract_tables_and_text
from eval.benchmark_assets import (
    grants_are_readonly,
    inspect_mysql,
    period_records,
    replay_legacy_rows,
    row_metadata,
    table_blocks,
    overlay_corpus_metadata,
    sha256,
    verify_corpus_sidecar,
    decode_markdown,
)
from eval.benchmark_gold_mapping import (
    cell_value_matches, contains_value, derived_input_facts, locate_fact_tables, locator_page,
    verify_derived_relation,
)
from eval.benchmark_snapshot import compare_reference_cells, compare_table, parse_literals


@pytest.mark.parametrize("content", [
    "正文\n<table><tr><td>项目</td><td>2024A</td></tr><tr><td>利润</td><td>10</td></tr></table>\n尾部",
    "<table><tr><td>项目</td><td>值</td></tr><tr><td>A</td><td>1</td></tr></table>\n"
    "<table><tr><td>项目</td><td>值</td></tr><tr><td>B</td><td>2</td></tr></table>",
    "| 项目 | 2024A |\n| --- | --- |\n| 利润 | 1 |\n\n| 项目 | 2025E |\n| --- | --- |\n| 利润 | 2 |",
    "正文\n| 项目 | 值 |\n| --- | --- |\n| A | 1 |\n结尾",
    "正文\n| 项目 | 值 |\n| --- | --- |\n| A | 1 |",
])
def test_cached_replay_matches_existing_legacy_function(content: str) -> None:
    """缓存优化必须逐字保留旧函数输出，包括历史重复展开。"""
    processed, rows = replay_legacy_rows(content, table_blocks(content, "source"))
    expected_processed, expected_rows = extract_tables_and_text(content)
    assert processed == expected_processed
    assert [row["text"] for row in rows] == expected_rows


def test_old_parent_is_not_a_table_identifier() -> None:
    """同文件两表必须生成不同ID，即使旧parent完全相同。"""
    content = (
        "<table><tr><td>指标</td><td>2024A</td></tr><tr><td>利润</td><td>1</td></tr></table>\n"
        "<table><tr><td>指标</td><td>2024A</td></tr><tr><td>利润</td><td>2</td></tr></table>"
    )
    blocks = table_blocks(content, "source")
    _, rows = replay_legacy_rows(content, blocks)
    assert blocks[0]["table_id"] != blocks[1]["table_id"]
    assert rows[0]["table_id"] != rows[1]["table_id"]
    assert rows[0]["table_id"] == rows[2]["table_id"]


def test_periods_keep_actual_forecast_bindings_and_ignore_dates() -> None:
    """实际/预测绑定到各期间，日期不能悄悄降成年份。"""
    assert period_records("2025-06-27", bare_year=True) == []
    assert period_records("2025年06月27日", bare_year=True) == []
    assert period_records("2024A")[0]["period_type"] == "actual"
    assert period_records("2025E")[0]["period_type"] == "forecast"
    assert period_records("2024", bare_year=True)[0]["period"] == "2024"


def test_merged_title_uses_semantic_header_and_preserves_unknown_basis() -> None:
    """跨列表标题不能吞掉真正年度表头，也不能凭季度猜单季。"""
    content = '<table><tr><td colspan="3">盈利预测</td></tr><tr><td>指标</td><td>2024A</td><td>2025E</td></tr><tr><td>利润</td><td>1</td><td>2</td></tr></table>'
    block = table_blocks(content, "source")[0]
    metadata = row_metadata(block, 2, {"stockName": "公司A"})
    assert metadata["fiscal_periods"] == ["2024", "2025"]
    assert metadata["period_records"][0]["period_type"] == "actual"
    assert metadata["period_basis"] == "unknown"


@pytest.mark.parametrize("grants,role,expected", [
    (["GRANT USAGE ON *.* TO reader", "GRANT SELECT ON db.* TO reader"], "NONE", True),
    (["GRANT ALL PRIVILEGES ON db.* TO reader"], "NONE", False),
    (["GRANT SELECT, INSERT ON db.* TO reader"], "NONE", False),
    (["GRANT SELECT ON db.* TO reader WITH GRANT OPTION"], "NONE", False),
    (["GRANT SELECT ON db.* TO reader"], "writer_role", False),
])
def test_grants_gate(grants: list[str], role: str, expected: bool) -> None:
    """账户不能靠事务只读掩盖本身可写或未解析的角色权限。"""
    assert grants_are_readonly(grants, role) is expected


def test_missing_password_never_attempts_login(monkeypatch: pytest.MonkeyPatch) -> None:
    """没提供显式密码时不试默认值。"""
    monkeypatch.delenv("MYSQL_PASSWORD", raising=False)
    connect = Mock()
    result = inspect_mysql(SimpleNamespace(MYSQL_USER="reader"), connect)
    assert result["connection_attempts"] == 0
    connect.assert_not_called()


def make_sidecar(directory: Path) -> list[dict]:
    """构造不含金标的整库映射样本。"""
    source = directory / "source.md"
    source.write_text("公司甲2024年利润", encoding="utf-8")
    point = {
        "id": 1, "filename": "source.md", "payload_content_sha256": sha256(b"content"),
        "entities": ["公司甲"], "fiscal_periods": ["2024"],
        "period_records": [{"period": "2024", "period_type": "actual"}],
    }
    (directory / "points.jsonl").write_text(json.dumps(point) + "\n", encoding="utf-8")
    (directory / "tables.jsonl").write_text("", encoding="utf-8")
    manifest = {
        "gold_or_task_dataset_read": False, "index_mutations": 0,
        "counts": {"points": 1}, "reported_points_before": 1, "reported_points_after": 1,
        "sources": [{"path": str(source), "sha256": sha256(source.read_bytes())}],
        "files_sha256": {
            name: sha256((directory / name).read_bytes()) for name in ("points.jsonl", "tables.jsonl")
        },
    }
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return [{"id": 1, "payload": {"content": "content", "filename": "source.md", "stockName": "旧标签"}}]


def test_sidecar_overlay_does_not_mutate_original_payload(tmp_path: Path) -> None:
    """评测元数据复制到实例，原缓存对象及磁盘文件保持原样。"""
    docs = make_sidecar(tmp_path)
    original = docs[0]["payload"]
    overlay_corpus_metadata(docs, tmp_path)
    assert "benchmark_metadata" not in original
    assert docs[0]["payload"]["benchmark_metadata"]["entities"] == ["公司甲"]
    assert "benchmark_metadata" not in (tmp_path / "points.jsonl").read_text(encoding="utf-8")


def test_sidecar_rejects_gold_and_tampering(tmp_path: Path) -> None:
    """评分产物不能用作过滤，源字节变更也会使映射失效。"""
    make_sidecar(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["must_not_be_loaded_by_inference"] = True
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="corpus_only"):
        verify_corpus_sidecar(tmp_path)
    del manifest["must_not_be_loaded_by_inference"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "source.md").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="corpus_source_changed"):
        verify_corpus_sidecar(tmp_path)


def test_overlay_rejects_same_ids_with_changed_content(tmp_path: Path) -> None:
    """点数和ID相同仍要核对内容，失败不得部分覆盖。"""
    docs = make_sidecar(tmp_path)
    docs[0]["payload"]["content"] = "modified"
    with pytest.raises(ValueError, match="content_mismatch"):
        overlay_corpus_metadata(docs, tmp_path)
    assert "benchmark_metadata" not in docs[0]["payload"]


def test_snapshot_parser_never_evaluates_expressions() -> None:
    """只支持转储字面量，函数及嵌套表达式不能执行。"""
    assert parse_literals("('600000', 2024, 'FY', -1.20, NULL)") == [
        ["600000", Decimal(2024), "FY", Decimal("-1.20"), None],
    ]
    with pytest.raises(ValueError, match="unsupported"):
        parse_literals("(SLEEP(5))")


def test_snapshot_comparison_rejects_duplicates_and_numeric_difference() -> None:
    """重复业务键不能靠字典覆盖被掩盖，精确值变化也必须暴露。"""
    row = {"stock_code": "600000", "report_year": Decimal(2024), "report_period": "FY", "value": Decimal("1.20")}
    actual = {**row, "report_year": 2024, "value": 1.2}
    assert compare_table([row], [actual], list(row))["matches"]
    assert not compare_table([row], [actual, actual], list(row))["matches"]
    assert not compare_table([row], [{**actual, "value": 1.21}], list(row))["matches"]


def test_reference_cells_ignore_reference_sql() -> None:
    """只按独立标注的表列键查内存数据，不执行参考SQL文本。"""
    data = {"income_sheet": [{
        "stock_code": "600000", "report_year": 2024, "report_period": "FY", "net_profit": Decimal("-1.20"),
    }]}
    reference = {"records": [{
        "task_id": "TASK", "fact_id": "F1", "table": "income_sheet", "column": "net_profit",
        "stock_code": "600000", "report_year": 2024, "report_period": "FY",
        "stored_value": "-1.20", "reference_sql": "DELETE FROM anything",
    }]}
    result = compare_reference_cells(data, reference)
    assert result["all_match"]
    assert result["reference_sql_executed"] == 0


def test_derived_facts_link_inputs_without_searching_result_in_table() -> None:
    """计算值只关联冻结输入定位，不冒充原表现成单元格。"""
    first = {"kind": "document", "source_sha256": "source", "locator": "PDF物理第2页 A"}
    second = {**first, "locator": "PDF物理第3页 B"}
    facts = [
        {"fact_id": "F1", "support": [first]},
        {"fact_id": "F2", "support": [second]},
        {"fact_id": "F3", "period_type": "not_applicable", "support": [first, second]},
    ]
    assert derived_input_facts(facts[-1], facts) == ["F1", "F2"]
    assert locator_page("PDF物理第2页") == 2
    assert locator_page("PDF物理页=3") == 3
    assert not contains_value("-63", "63")
    assert not contains_value("13.4601", "13.46")


def test_corpus_decoding_matches_original_text_loader(tmp_path: Path) -> None:
    """Windows换行不应使真实存在的正文块被误报为源内容不一致。"""
    path = tmp_path / "source.md"
    path.write_bytes(b"\xef\xbb\xbfline1\r\nline2\rline3\n")
    assert decode_markdown(path.read_bytes()) == path.read_text(encoding="utf-8-sig")


def test_mysql_write_privilege_stops_before_table_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """账号可写时在授权检查处退出，不读取业务表。"""
    monkeypatch.setenv("MYSQL_PASSWORD", "unit-test-placeholder")
    monkeypatch.setenv("MYSQL_USER", "reader")
    cursor = Mock()
    cursor.fetchall.return_value = [("GRANT SELECT, INSERT ON db.* TO reader",)]
    cursor.fetchone.return_value = ("NONE",)
    connection = Mock()
    connection.cursor.return_value.__enter__ = Mock(return_value=cursor)
    connection.cursor.return_value.__exit__ = Mock(return_value=False)
    result = inspect_mysql(SimpleNamespace(
        MYSQL_USER="reader", MYSQL_HOST="local", MYSQL_PORT=3306, MYSQL_DATABASE="db",
    ), Mock(return_value=connection))
    assert result["readonly_verified"] is False
    assert [call.args[0] for call in cursor.execute.call_args_list] == ["SHOW GRANTS", "SELECT CURRENT_ROLE()"]
    connection.rollback.assert_called_once()


def test_mysql_default_username_is_never_tried(monkeypatch: pytest.MonkeyPatch) -> None:
    """即使有密码，未显式提供用户名也不能试配置默认账号。"""
    monkeypatch.setenv("MYSQL_PASSWORD", "unit-test-placeholder")
    monkeypatch.delenv("MYSQL_USER", raising=False)
    connect = Mock()
    result = inspect_mysql(SimpleNamespace(MYSQL_USER="rag_reader"), connect)
    assert result["reason"] == "explicit_readonly_user_missing"
    connect.assert_not_called()


def test_snapshot_diagnostics_separate_business_fields_and_missing_keys() -> None:
    """流水号变化和业务值变化分别记数，缺失公司必须具体列出。"""
    first = {
        "stock_code": "600000", "report_year": 2024, "report_period": "FY",
        "serial_number": 1, "net_profit": Decimal("1.20"),
    }
    missing = {**first, "stock_code": "600001"}
    actual = {**first, "serial_number": 2, "net_profit": Decimal("1.21")}
    result = compare_table([first, missing], [actual], list(first))
    assert not result["matches"]
    assert result["business_differing_field_count"] == 1
    assert result["field_difference_counts"] == {"serial_number": 1, "net_profit": 1}
    assert result["missing_keys"] == [["600001", "2024", "FY"]]
    assert result["difference_examples"][0]["snapshot_value"] == "1.20"


def test_reference_diagnostics_do_not_mask_missing_or_changed_values() -> None:
    """参考值诊断保留精确旧值和实时值，不自动放宽容差。"""
    reference = {"records": [{
        "task_id": "TASK", "fact_id": "F1", "table": "income_sheet", "column": "net_profit",
        "stock_code": "600000", "report_year": 2024, "report_period": "FY", "stored_value": "1.20",
    }]}
    missing = compare_reference_cells({}, reference)["items"][0]
    assert missing["reason"] == "missing_or_duplicate_business_key"
    assert missing["live_stored_value"] is None
    row = {
        "stock_code": "600000", "report_year": 2024, "report_period": "FY", "net_profit": Decimal("1.21"),
    }
    changed = compare_reference_cells({"income_sheet": [row]}, reference)["items"][0]
    assert changed["reason"] == "stored_value_differs"
    assert changed["snapshot_stored_value"] == "1.20"
    assert changed["live_stored_value"] == "1.21"


def test_gold_candidate_cannot_borrow_entity_from_another_row() -> None:
    """整表元数据有目标公司也不能把其他公司的同值格定位给目标。"""
    block = table_blocks(
        "<table><tr><td>公司</td><td>利润</td></tr>"
        "<tr><td>公司甲</td><td>1</td></tr><tr><td>公司乙</td><td>2</td></tr></table>", "source",
    )[0]
    matches = locate_fact_tables(
        {"entity": "公司甲", "value": "2"}, [block], {block["table_id"]: {"公司甲"}},
    )
    assert matches == []


def test_gold_horizontal_entity_and_cell_coordinates() -> None:
    """主体在列表头时定位交叉格，不能借同一行另一主体的值。"""
    block = table_blocks(
        "<table><tr><td>项目</td><td>行业甲</td><td>行业乙</td></tr>"
        "<tr><td>月涨跌</td><td>4.12%</td><td>9%</td></tr></table>", "source",
    )[0]
    matches = locate_fact_tables({"entity": "行业甲", "value": "4.12"}, [block], {})
    cell = matches[0]["matching_cells"][0]
    assert (cell["raw_row_index"], cell["raw_cell_index"]) == (1, 1)
    assert cell["entity_axis"] == "column"
    assert locate_fact_tables({"entity": "行业甲", "value": "9"}, [block], {}) == []


def test_gold_merged_entity_inherits_but_value_keeps_raw_origin() -> None:
    """跨行主体可恢复，值格仍回溯到原始行而非合并格首行。"""
    block = table_blocks(
        '<table><tr><td>药物</td><td>适应症</td><td>日期</td></tr>'
        '<tr><td rowspan="2">药物甲</td><td>病种甲</td><td>2022-05-13</td></tr>'
        '<tr><td>病种乙</td><td>2023-11-08</td></tr></table>', "source",
    )[0]
    cell = locate_fact_tables({"entity": "药物甲", "value": "2023-11-08"}, [block], {})[0]["matching_cells"][0]
    assert (cell["raw_row_index"], cell["raw_cell_index"], cell["grid_column_index"]) == (2, 1, 2)
    assert row_metadata(block, 2, {})["entities"] == ["药物甲"]
    assert block["rows"][2] == ["病种乙", "2023-11-08"]


def test_gold_compound_identifiers_must_match_same_row() -> None:
    """摘要号与药物号共同约束，不能只因公司相同就误配到别的研究。"""
    block = table_blocks(
        "<table><tr><td>摘要号</td><td>治疗方案</td><td>公司</td></tr>"
        "<tr><td>737-P</td><td>HDM1002</td><td>公司甲</td></tr>"
        "<tr><td>142-OR</td><td>HDM1005</td><td>公司甲</td></tr></table>", "source",
    )[0]
    candidate = locate_fact_tables({"entity": "摘要737-P的HDM1002研究", "value": "公司甲"}, [block], {})
    assert candidate[0]["matching_raw_row_indices"] == [1]


def test_gold_value_cell_preserves_accounting_negative_and_rejects_substrings() -> None:
    """括号负号不丢失，完整值格不能靠子串匹配通过。"""
    assert cell_value_matches("(9.36)", "-9.36")
    assert not cell_value_matches("(9.36)", "9.36")
    assert not cell_value_matches("13.4601", "13.46")
    assert not cell_value_matches("2024年利润13.46", "13.46")


def test_mixed_quarter_headers_remain_ambiguous() -> None:
    """一表兼有单季与累计不能给整行强加单季口径。"""
    block = table_blocks(
        "<table><tr><td>指标</td><td>2024Q3单季</td><td>2024Q3累计</td></tr>"
        "<tr><td>利润</td><td>1</td><td>3</td></tr></table>", "source",
    )[0]
    assert row_metadata(block, 1, {})["period_basis"] == "mixed"


@pytest.mark.parametrize("values,metric,relations,unit,expected", [
    (("4.12", "1.78", "2.34"), "百分点差", ["F01 - F02 = 2.34个百分点"], "%", "verified"),
    (("4.12", "1.78", "-2.34"), "百分点差", ["F01 - F02 = -2.34个百分点"], "%", "value_mismatch"),
    (("4.12", "1.78", "2.34"), "百分点差", [], "%", "operation_not_explicitly_registered"),
    (("2022-05-13", "2023-11-08", "544"), "相隔天数", ["后日期减前日期"], "", "verified"),
])
def test_derived_relation_uses_registered_direction(
    values: tuple[str, str, str], metric: str, relations: list[str], unit: str, expected: str,
) -> None:
    """只复算有规则的方向，数学通过不冒充输入来源已经验证。"""
    first = {"kind": "document", "source_sha256": "source", "locator": "input1"}
    second = {**first, "locator": "input2"}
    facts = [
        {"fact_id": "F01", "value": values[0], "unit": unit, "support": [first]},
        {"fact_id": "F02", "value": values[1], "unit": unit, "support": [second]},
        {
            "fact_id": "F03", "value": values[2], "unit": unit, "metric": metric,
            "absolute_tolerance": 0, "period_type": "not_applicable", "support": [first, second],
        },
    ]
    result = verify_derived_relation(facts[-1], facts, relations)
    assert result["status"] == expected
    if expected == "verified":
        assert result["input_source_cells_verified"] is False
