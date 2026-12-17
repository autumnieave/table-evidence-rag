"""表聚合 top-K 收敛单测（零外部依赖：桩 Qdrant，验证仅 top-K 表格行触发父表 scroll）。

对应 _aggregate_parent_table 的 TABLE_AGG_TOPK 配置：低相关表格行不再拉父表，
直接保持片段原样，降低首查多表 scroll 耗时。
"""

import threading
from types import SimpleNamespace

from pipelines.rag_pipeline import RAGPipeline


class _QdrantStub:
    """最小 Qdrant 桩：models 静态构造 + client.scroll 按 parent_id 返回行点"""

    class models:
        @staticmethod
        def Filter(**kwargs):
            return kwargs

        @staticmethod
        def FieldCondition(**kwargs):
            return kwargs

        @staticmethod
        def MatchValue(**kwargs):
            return kwargs

    def __init__(self, tables):
        # tables: parent_id -> [payload dict, ...]（行点）
        self.tables = tables
        self.scroll_calls = []

    @property
    def client(self):
        return self

    def scroll(self, collection_name, scroll_filter, limit, with_payload, with_vectors):
        pid = scroll_filter["must"][0]["match"]["value"]
        self.scroll_calls.append(pid)
        points = self.tables.get(pid, [])
        return (
            [SimpleNamespace(payload=pl) for pl in points],
            None,
        )


def _row(pid, idx, text):
    # 返回裸 payload（搜索结果的 payload 由调用方包裹）
    return {"is_table_row": True, "parent_id": pid, "row_index": idx, "content": text, "source": "a.md"}


def _doc(text):
    return {"is_table_row": False, "content": text, "source": "b.md"}


def _wrap(entries):
    return [{"payload": e} for e in entries]


def _pipeline(topk, tables):
    p = RAGPipeline.__new__(RAGPipeline)
    p.config = SimpleNamespace(TABLE_AGG_TOPK=topk, QDRANT_COLLECTION_NAME="test_col")
    p.qdrant_client = _QdrantStub(tables)
    p._table_agg_cache = {}
    p._table_agg_lock = threading.Lock()
    return p


def test_only_topk_rows_trigger_scroll():
    tables = {
        1: [_row(1, 0, "表A行1"), _row(1, 1, "表A行2")],
        2: [_row(2, 0, "表B行1")],
        3: [_row(3, 0, "表C行1")],
    }
    p = _pipeline(topk=2, tables=tables)
    search_results = _wrap([_row(1, 0, "表A行1"), _row(2, 0, "表B行1"), _doc("正文1"), _doc("正文2"), _row(3, 0, "表C行1")])
    candidate_docs = [r["payload"]["content"] for r in search_results]

    new_docs, _, _, index_map = p._aggregate_parent_table(search_results, candidate_docs)

    # 仅 top-2 内的表格行（表A/表B）触发 scroll；表C（第5位）不拉父表
    assert set(p.qdrant_client.scroll_calls) == {1, 2}
    # 表A/表B 被聚合为完整表格，表C 行保持片段原样
    joined = "\n".join(new_docs)
    assert "表A行2" in joined and "表B行1" in joined
    assert "表C行1" in joined
    assert new_docs[0] == "表A行1\n表A行2"
    # index_map：新候选位置 -> 原始 search_results 索引（0=聚合表A←原0，1=聚合表B←原1，2=正文1←原2，3=正文2←原3，4=表C行←原4）
    assert index_map == {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}


def test_topk_zero_means_no_limit():
    tables = {1: [_row(1, 0, "行A")], 2: [_row(2, 0, "行B")]}
    p = _pipeline(topk=0, tables=tables)
    search_results = _wrap([_row(1, 0, "行A"), _row(2, 0, "行B")])
    candidate_docs = [r["payload"]["content"] for r in search_results]
    _, _, _, index_map = p._aggregate_parent_table(search_results, candidate_docs)
    assert set(p.qdrant_client.scroll_calls) == {1, 2}
    assert index_map == {0: 0, 1: 1}


def test_cache_prevents_repeat_scroll():
    tables = {1: [_row(1, 0, "行A")]}
    p = _pipeline(topk=1, tables=tables)
    search_results = _wrap([_row(1, 0, "行A")])
    candidate_docs = [r["payload"]["content"] for r in search_results]
    p._aggregate_parent_table(search_results, candidate_docs)
    p._aggregate_parent_table(search_results, candidate_docs)
    assert p.qdrant_client.scroll_calls == [1]


def test_legacy_report_parent_does_not_merge_different_tables_or_drop_target_row() -> None:
    parent = "合成报告.md_tables"
    target = _row(parent, 11, "指标: 净利率(%); 2023A: 27.8")
    unrelated = _row(parent, 100, "产品: 合成乙; 2023A: 999")
    pipeline = _pipeline(topk=20, tables={parent: [target, unrelated]})
    hits = _wrap([target, unrelated])
    documents, _, metadata, mapping = pipeline._aggregate_parent_table(
        hits, [item["payload"]["content"] for item in hits],
    )
    assert documents == [target["content"], unrelated["content"]]
    assert metadata == {} and mapping == {}
    assert pipeline.qdrant_client.scroll_calls == []


def test_explicit_table_id_allows_parent_pullback_even_with_legacy_named_parent() -> None:
    parent = "合成报告.md_tables"
    target = {**_row(parent, 1, "表行一"), "table_id": "合成报告.md#t1"}
    sibling = {**_row(parent, 2, "表行二"), "table_id": target["table_id"]}
    other_table = {**_row(parent, 3, "不可混入的表二"), "table_id": "合成报告.md#t2"}
    other_source = {**target, "source": "另一来源.md", "content": "不可混入的其他来源"}
    pipeline = _pipeline(topk=20, tables={parent: [target, sibling, other_table, other_source]})
    documents, _, _, _ = pipeline._aggregate_parent_table(_wrap([target]), [target["content"]])
    assert pipeline.qdrant_client.scroll_calls == [parent]
    assert documents == ["表行一\n表行二"]


def test_legacy_unique_original_table_is_restored_without_report_wide_scroll(tmp_path) -> None:
    source = tmp_path / "合成原表.md"
    source.write_text(
        "图表1：行情表\n<table><tr><th>名称</th><th>本周表现</th></tr>"
        "<tr><td>合成甲</td><td>12%</td></tr>"
        "<tr><td>合成乙</td><td>-3%</td></tr></table>\n"
        "图表2：其他表\n<table><tr><th>名称</th><th>指标</th></tr>"
        "<tr><td>合成丙</td><td>999</td></tr></table>", encoding="utf-8",
    )
    target = {
        **_row("合成原表.md_tables", 1, "名称: 合成甲; 本周表现: 12%"),
        "source": str(source),
    }
    pipeline = _pipeline(topk=20, tables={})
    documents, _, metadata, _ = pipeline._aggregate_parent_table(_wrap([target]), [target["content"]])
    assert "合成乙" in documents[0] and "999" not in documents[0]
    assert pipeline.qdrant_client.scroll_calls == []
    assert metadata[0]["source_table_binding"]["table_index"] == 0
    ref = pipeline._build_reference_for_doc(0, _wrap([target]), documents, metadata)
    assert ref["source_table_binding"] == metadata[0]["source_table_binding"]
    assert "合成乙" in ref["markdown"]


def test_parent_cache_isolated_by_source_even_when_parent_id_collides() -> None:
    first = _row(1, 1, "来源甲")
    second = {**_row(1, 1, "来源乙"), "source": "另一来源.md"}
    pipeline = _pipeline(topk=20, tables={1: [first, second]})
    for payload in (first, second):
        documents, _, _, _ = pipeline._aggregate_parent_table(_wrap([payload]), [payload["content"]])
        assert documents == [payload["content"]]
    assert pipeline.qdrant_client.scroll_calls == [1, 1]


def test_parent_pullback_keeps_existing_weekly_values_and_excludes_monthly_column(tmp_path) -> None:
    from core.percentage_comparison import build_weekly_result

    source = tmp_path / "合成周报.md"
    source.write_text(
        "图表1：本周行情\n<table>"
        "<tr><th>名称</th><th>本周表现</th><th>本月至今表现</th></tr>"
        "<tr><td>合成甲</td><td>-12.36%</td><td>99%</td></tr>"
        "<tr><td>合成乙</td><td>1.23%</td><td>88%</td></tr></table>",
        encoding="utf-8",
    )
    hits = _wrap([{
        **_row("合成周报.md_tables", index, f"名称: 合成{name}; 本周表现: {value}%; 本月至今表现: 99%"),
        "source": str(source),
    } for index, name, value in ((1, "甲", "-12.36"), (2, "乙", "1.23"))])
    hits[1]["payload"]["content"] = hits[1]["payload"]["content"].replace("99%", "88%")
    pipeline = _pipeline(topk=20, tables={})
    documents, _, metadata, mapping = pipeline._aggregate_parent_table(hits, [
        hit["payload"]["content"] for hit in hits
    ])
    assert len(documents) == 1
    reference = pipeline._build_reference_for_doc(0, hits, documents, metadata, mapping)
    reference["evidence_id"] = "E1"
    result = build_weekly_result("《合成周报》合成甲与合成乙当周涨跌幅", [reference])
    assert {fact["value"] for fact in result["calculation_contract"]["facts"]} == {"-12.36", "1.23"}
    assert "99%" not in result["content"] and "88%" not in result["content"]


def test_parent_scroll_reads_all_pages_in_row_order() -> None:
    pipeline = _pipeline(topk=20, tables={})
    target = _row(1, 1, "原表行一")
    offsets = []

    def scroll(**kwargs):
        offset = kwargs.get("offset")
        offsets.append(offset)
        payload = _row(1, 2, "原表行二") if offset is None else target
        return [SimpleNamespace(payload=payload)], (123 if offset is None else None)

    pipeline.qdrant_client.scroll = scroll
    documents, _, _, _ = pipeline._aggregate_parent_table(_wrap([target]), [target["content"]])
    assert offsets == [None, 123]
    assert documents == ["原表行一\n原表行二"]


def test_original_parent_markdown_uses_table_header_and_marks_display_truncation() -> None:
    from pipelines.rag_pipeline import _table_text_to_markdown

    content = (
        "本周统计区间：2025年2月24日至2025年2月28日\n"
        "名称: 合成甲; 本周表现: 12%\n"
        "| 名称 | 本周表现 |\n| --- | --- |\n"
        + "\n".join(f"| 合成{index} | {index}% |" for index in range(45))
    )
    markdown, truncated = _table_text_to_markdown(content)
    assert markdown.startswith("| 名称 | 本周表现 |\n| --- | --- |")
    assert markdown.count("| --- | --- |") == 1
    assert "本周统计区间" not in markdown
    assert truncated and "共 45 行" in markdown


def test_build_reference_uses_index_map():
    """引用构建必须按 index_map 回映射原始 search_results，避免聚合后 paper_path 取错文件"""
    p = _pipeline(topk=2, tables={1: [_row(1, 0, "表A行1"), _row(1, 1, "表A行2")]})
    search_results = [
        {"payload": {"is_table_row": True, "parent_id": 1, "content": "表A行1", "source": "a.md"}},
        {"payload": {"is_table_row": False, "content": "正文来自 b", "source": "b.md", "summary": "b 摘要"}},
    ]
    candidate_docs = [r["payload"]["content"] for r in search_results]
    new_docs, _, aggregated_meta, index_map = p._aggregate_parent_table(search_results, candidate_docs)
    # 聚合后：位置0=聚合表A（原索引0），位置1=正文（原索引1）
    ref = p._build_reference_for_doc(1, search_results, new_docs, aggregated_meta, index_map)
    assert ref["paper_path"] == "b.md"
    assert ref["text"] == "正文来自 b"
    # 若不传 index_map（旧行为），会错取 search_results[1] 的 payload（正文在位置1恰好对齐）；
    # 关键回归：聚合表位置0 回映射到原索引0
    ref0 = p._build_reference_for_doc(0, search_results, new_docs, aggregated_meta, index_map)
    assert ref0["paper_path"] == "a.md"


def test_table_html_to_text_converts_rows():
    from pipelines.rag_pipeline import _table_html_to_text
    html = (
        "<tr><td>云南白药</td><td>400.33</td><td>2.36%</td></tr>"
        "<tr><td>归母净利润</td><td>47.49</td><td>16.02%</td></tr>"
    )
    out = _table_html_to_text(html)
    assert "云南白药 | 400.33 | 2.36%" in out
    assert "归母净利润 | 47.49 | 16.02%" in out
    assert "<td>" not in out and "<tr>" not in out


def test_table_html_to_text_keeps_plain_text():
    from pipelines.rag_pipeline import _table_html_to_text
    plain = "行业研报观点：2024 年医药行业整体平稳。"
    assert _table_html_to_text(plain) == plain
    assert _table_html_to_text("") == ""


def test_build_reference_agg_table_uses_content():
    # 聚合表格引用应展示表格纯文本，而不是"这是一个表格"占位文案
    from pipelines.rag_pipeline import RAGPipeline
    pipe = RAGPipeline.__new__(RAGPipeline)
    pipe._extract_image_title_with_llm = lambda full_text: ""
    aggregated_meta = {0: {"paper_path": "测试研报.md"}}
    candidate_docs = [
        "<tr><td>云南白药</td><td>400.33</td><td>2.36%</td></tr>"
        "<tr><td>归母净利润</td><td>47.49</td><td>16.02%</td></tr>"
    ]
    ref = pipe._build_reference_for_doc(0, [], candidate_docs, aggregated_meta)
    assert "云南白药 | 400.33 | 2.36%" in ref["text"]
    assert "归母净利润 | 47.49 | 16.02%" in ref["text"]
    assert "这是一个表格" not in ref["text"]


def test_build_reference_placeholder_replaced():
    # 普通片段中的 [TABLE_PLACEHOLDER_N] 应替换为明确提示，保留表说明文字
    from pipelines.rag_pipeline import RAGPipeline
    pipe = RAGPipeline.__new__(RAGPipeline)
    pipe._extract_image_title_with_llm = lambda full_text: ""
    search_results = [{
        "payload": {
            "source": "测试研报.md",
            "content": "表 1：收入及毛利拆分\n[TABLE_PLACEHOLDER_459]\n**表说明** 该表格展示公司2024年收入结构。",
            "summary": "自动摘要不作为引用原文。",
        }
    }]
    ref = pipe._build_reference_for_doc(0, search_results, [search_results[0]["payload"]["content"]])
    assert "表格数据详见研报原文" in ref["text"]
    assert "TABLE_PLACEHOLDER" not in ref["text"]
    assert "表说明" in ref["text"]
