# -*- coding: utf-8 -*-
"""tests/finance/test_native_financial_chart.py —— 原生财务链路图表纯函数单测（零外部依赖）。

覆盖 tools/native_financial.py 的 _to_num / _sanitize_chart / _parse_chart_json_text：
- _to_num：数据点数值归一（字符串数字转 float，非数值原样保留）
- _sanitize_chart：ECharts option 校验（必须含非空 series[].data、超限截断、数值归一）
- _parse_chart_json_text：LLM 图表输出容错解析（Markdown 围栏/解释前缀/尾部逗号）
"""

import json

from tools.native_financial import (
    _dump_chart_failure, _parse_chart_json_text, _sanitize_chart, _to_num,
)


class TestToNum:
    """_to_num 数值归一。"""

    def test_int_passthrough(self):
        assert _to_num(42) == 42

    def test_float_passthrough(self):
        assert _to_num(42.5) == 42.5

    def test_numeric_string(self):
        assert _to_num("9387.75") == 9387.75

    def test_bool_not_coerced(self):
        assert _to_num(True) is True

    def test_non_numeric_string_kept(self):
        assert _to_num("abc") == "abc"

    def test_none_kept(self):
        assert _to_num(None) is None


class TestSanitizeChart:
    """_sanitize_chart ECharts option 校验与收敛。"""

    def test_valid_option_passthrough(self):
        option = {"title": {"text": "t"}, "series": [{"name": "净利润", "data": [1, 2, 3]}]}
        out = _sanitize_chart(option)
        assert out is not None
        assert out["series"][0]["data"] == [1, 2, 3]

    def test_missing_series_rejected(self):
        assert _sanitize_chart({"title": {"text": "t"}}) is None

    def test_empty_series_rejected(self):
        assert _sanitize_chart({"series": []}) is None

    def test_series_without_data_rejected(self):
        assert _sanitize_chart({"series": [{"name": "x"}]}) is None

    def test_empty_data_rejected(self):
        assert _sanitize_chart({"series": [{"name": "x", "data": []}]}) is None

    def test_not_dict_rejected(self):
        assert _sanitize_chart("nope") is None

    def test_numeric_string_coerced(self):
        option = {"series": [{"name": "x", "data": ["1.5", 2, "3"]}]}
        out = _sanitize_chart(option)
        assert out["series"][0]["data"] == [1.5, 2, 3]

    def test_data_capped_at_200(self):
        option = {"series": [{"name": "x", "data": list(range(300))}]}
        out = _sanitize_chart(option)
        assert len(out["series"][0]["data"]) == 200


class TestParseChartJsonText:
    """_parse_chart_json_text LLM 图表输出容错解析。"""

    VALID = '{"need_chart": true, "chart_type": "line", "chart": {"series": [{"name": "x", "data": [1, 2]}]}}'

    def test_plain_json(self):
        obj = _parse_chart_json_text(self.VALID)
        assert obj is not None
        assert obj["need_chart"] is True

    def test_markdown_fence_json(self):
        text = "```json\n" + self.VALID + "\n```"
        assert _parse_chart_json_text(text) == _parse_chart_json_text(self.VALID)

    def test_explanation_prefix(self):
        text = "以下是生成的图表配置：\n" + self.VALID
        obj = _parse_chart_json_text(text)
        assert obj is not None
        assert obj["need_chart"] is True

    def test_trailing_comma_tolerated(self):
        text = self.VALID[:-1] + "," + self.VALID[-1]
        obj = _parse_chart_json_text(text)
        assert obj is not None
        assert obj["need_chart"] is True

    def test_empty_rejected(self):
        assert _parse_chart_json_text("") is None
        assert _parse_chart_json_text("   ") is None

    def test_non_json_rejected(self):
        assert _parse_chart_json_text("很抱歉，无法生成图表。") is None


def test_dump_chart_failure_writes_metadata_without_raw_content(tmp_path, monkeypatch) -> None:
    """图表失败记录可用于计数和排查长度，但不持久化问题或模型原文。"""
    import tools.native_financial as module

    monkeypatch.setattr(
        module,
        "__file__",
        str(tmp_path / "repo" / "src" / "tools" / "native_financial.py"),
    )
    question = "私密查询内容"
    response = "私密模型输出"
    _dump_chart_failure(question, response, "length")

    path = tmp_path / "repo" / "训练结果数据" / "chart_parse_failures.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row["question_chars"] == len(question)
    assert row["response_chars"] == len(response)
    assert row["finish_reason"] == "length"
    assert question not in path.read_text(encoding="utf-8")
    assert response not in path.read_text(encoding="utf-8")
