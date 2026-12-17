"""core.retrievers 的 BM25 / 混合检索（RRF 融合）纯逻辑单测（#8 实验链路）。

不依赖外部服务：直接用小语料构造 BM25 索引与伪向量检索器。
"""

import pytest

from core.retrievers import BM25Retriever, HybridRetriever, exact_metric_row_indices, explicit_report_indices


def _sample_docs():
    return [
        {"id": 1, "payload": {"content": "贵州茅台2024年营收增长15%，每股收益eps大幅提升"}},
        {"id": 2, "payload": {"content": "五粮液2023年净利润下降，eps承压，白酒行业分化"}},
        {"id": 3, "payload": {"content": "半导体行业景气度回升，龙头公司订单饱满"}},
    ]


def test_bm25_relevant_first():
    bm25 = BM25Retriever(docs=_sample_docs())
    hits = bm25.retrieve("贵州茅台 eps", top_k=2)
    assert len(hits) == 2
    assert hits[0]["id"] == 1
    assert hits[0]["score"] > hits[1]["score"]


def test_bm25_no_overlap_returns_empty():
    bm25 = BM25Retriever(docs=_sample_docs())
    assert bm25.retrieve("完全不相关的词汇xyz", top_k=3) == []


def test_weekly_anchors_survive_vector_floor_without_reading_other_sources() -> None:
    docs = [{"id": index, "payload": {"source": source, "content": text}} for index, (source, text) in enumerate([
        ("合成周报.md", "本周3月3日至3月7日。"),
        ("合成周报.md", "名称: 合成甲; 本周表现: -12.34%"),
        ("合成周报.md", "hyzqdatemark2025年03月09日"),
        ("其他报告.md", "名称: 合成甲; 本周表现: 999%"),
    ])]
    class Vector:
        def retrieve(self, *args, **kwargs):
            return docs[3:]

    retriever = HybridRetriever(
        vector_retriever=Vector(), bm25_retriever=BM25Retriever(docs=docs),
        top_k=3, vector_floor_ratio=0.95,
    )
    hits = retriever.retrieve("《合成周报》合成甲当周涨跌幅及统计区间？")
    assert [hit["id"] for hit in hits] == [1, 0, 2]
    assert all(hit["payload"]["source"] == "合成周报.md" for hit in hits)


def test_bm25_tokenize_mixed():
    tokens = BM25Retriever.tokenize("贵州茅台2024年报")
    assert "2024" in tokens
    assert "贵" in tokens


class _FakeVectorRetriever:
    """固定返回顺序的伪向量检索器（模拟 HandwrittenRetriever 的返回结构）。"""

    def __init__(self, ids):
        self.ids = ids

    def retrieve(self, query, query_filter=None, top_k=None):
        return [
            {"id": idx, "score": 0.9 - rank * 0.1, "payload": {"content": f"doc{idx}"}}
            for rank, idx in enumerate(self.ids[: (top_k or len(self.ids))])
        ]


def test_hybrid_rrf_intersection_first_and_dedup():
    vector = _FakeVectorRetriever([1, 2, 3])
    bm25 = BM25Retriever(docs=_sample_docs())
    hybrid = HybridRetriever(
        vector_retriever=vector,
        bm25_retriever=bm25,
        top_k=5,
        rrf_k=60,
        topk_vector=50,
        topk_bm25=50,
    )
    hits = hybrid.retrieve("贵州茅台 eps")
    ids = [h["id"] for h in hits]
    # 两路都命中的 doc1/doc2 排在前，且按 id 去重不重复
    assert ids[0] == 1 and ids[1] == 2 and ids[2] == 3
    assert len(ids) == len(set(ids))
    assert hits[0]["score"] > hits[2]["score"]


def test_hybrid_falls_back_to_vector_when_bm25_empty():
    vector = _FakeVectorRetriever([3])
    bm25 = BM25Retriever(docs=_sample_docs())
    hybrid = HybridRetriever(vector_retriever=vector, bm25_retriever=bm25, top_k=5)
    hits = hybrid.retrieve("完全不相关的词汇xyz")
    assert [h["id"] for h in hits] == [3]

class _RecordingRetriever:
    """记录每次 retrieve 收到的 top_k（验证双腿随 limit 缩放）。"""

    def __init__(self, ids):
        self.ids = ids
        self.seen_top_k = []

    def retrieve(self, query, query_filter=None, top_k=None):
        self.seen_top_k.append(top_k)
        return [
            {"id": idx, "score": 1.0, "payload": {"content": f"doc{idx}"}}
            for idx in self.ids[: (top_k or len(self.ids))]
        ]


def test_hybrid_legs_scale_with_top_k():
    vec = _RecordingRetriever([1, 2, 3])
    bm = _RecordingRetriever([4, 5, 6])
    hybrid = HybridRetriever(
        vector_retriever=vec,
        bm25_retriever=bm,
        top_k=5,
        topk_vector=3,
        topk_bm25=4,
    )
    hybrid.retrieve("q", top_k=10)
    assert vec.seen_top_k == [10]
    assert bm.seen_top_k == [10]


def test_explicit_report_matching_uses_complete_normalized_filename_not_body_mentions() -> None:
    documents = [
        {"payload": {"source": r"D:\reports\合成甲：半年报解读.md", "content": "正文"}},
        {"payload": {"source": "reports/合成甲：半年报解读（更新）.md", "content": "正文"}},
        {"payload": {"source": "其他.md", "content": "提到了合成甲：半年报解读"}},
        {"payload": {"paper_path": "reports/合成乙.pdf", "content": "正文"}},
    ]
    assert explicit_report_indices("根据《合成甲: 半年报解读》", documents) == [0]
    assert explicit_report_indices("比较《合成甲：半年报解读》和《合成乙》", documents) == [0, 3]
    assert explicit_report_indices("根据《未收录报告》", documents) == []
    assert explicit_report_indices("讨论合成甲经营情况", documents) is None


def test_named_report_hybrid_recalls_body_even_when_global_vector_only_has_header() -> None:
    documents = [
        {"id": 1, "payload": {"source": "合成甲半年报.md", "content": "合成甲半年报 标题 股票行情"}},
        {"id": 2, "payload": {"source": "合成甲半年报.md", "content": "成本下降改善利润，属于未来展望，不证明当季实际原因"}},
        {"id": 3, "payload": {"source": "行业报告.md", "content": "成本下降改善利润 销售毛利率"}},
    ]
    hybrid = HybridRetriever(
        vector_retriever=_FakeVectorRetriever([3, 1]), bm25_retriever=BM25Retriever(documents),
        top_k=10, vector_floor_ratio=0.95,
    )
    hits = hybrid.retrieve("根据《合成甲半年报》解释成本下降改善利润")
    assert {hit["id"] for hit in hits} == {1, 2}
    body = next(hit for hit in hits if hit["id"] == 2)
    assert "未来展望" in body["payload"]["content"]
    assert all(hit["id"] != 3 for hit in hits)


def test_missing_named_report_never_returns_other_documents_or_calls_vector_service() -> None:
    vector = _RecordingRetriever([1])
    bm25 = BM25Retriever([{"id": 1, "payload": {"source": "其他报告.md", "content": "合成信息"}}])
    hybrid = HybridRetriever(vector_retriever=vector, bm25_retriever=bm25)
    assert hybrid.retrieve("根据《未收录报告》查询合成信息") == []
    assert vector.seen_top_k == []


def test_exact_metric_rows_require_matching_entity_metric_and_year_column() -> None:
    documents = [
        {"id": 1, "payload": {
            "stockName": "合成甲", "is_table_row": True,
            "content": "指标: 净利率(%); 2023A: 27.8; 2024E: 29.1",
        }},
        {"id": 2, "payload": {
            "stockName": "合成乙", "is_table_row": True,
            "content": "指标: 净利率(%); 2023A: 48.2",
        }},
        {"id": 3, "payload": {
            "stockName": "合成甲", "is_table_row": True,
            "content": "指标: 净利率(%); 2022A: 2023; 2024A: 29.1",
        }},
        {"id": 4, "payload": {
            "stockName": "合成甲", "is_table_row": True,
            "content": "指标: 毛利率(%); 2023A: 70.1",
        }},
        {"id": 5, "payload": {
            "stockName": "合成甲", "content": "2023年净利率描述，未提供对应表行",
        }},
    ]
    assert exact_metric_row_indices("合成甲2023年净利率是多少", documents) == [0]
    assert exact_metric_row_indices("合成甲净利率如何变化", documents) == []
    assert exact_metric_row_indices("2023年行业净利率", documents) == []
    assert exact_metric_row_indices("合成甲2023年同比", documents) == []


def test_exact_metric_row_code_matches_leading_zero_and_keeps_forecast_label() -> None:
    documents = [{"payload": {
        "stockCode": 1234, "is_table_row": True,
        "content": "指标: ROE; 2025E: 18.7",
    }}]
    assert exact_metric_row_indices("001234的2025年ROE预测", documents) == [0]


@pytest.mark.parametrize(("metric", "label"), [
    ("归母净利润", "归属母公司净利润（百万元）"),
    ("市盈率", "P/E（倍）"),
    ("市净率", "P／B（倍）"),
    ("净负债比率", "净负债比率（%）"),
    ("ROIC", "ROIC（%）"),
])
def test_exact_metric_aliases_preserve_entity_year_and_metric_boundaries(metric: str, label: str) -> None:
    documents = [
        {"payload": {"stockName": "合成甲", "is_table_row": True,
                     "content": f"财务指标：{label}; 2024A: 12.3"}},
        {"payload": {"stockName": "合成乙", "is_table_row": True,
                     "content": f"财务指标：{label}; 2024A: 12.3"}},
        {"payload": {"stockName": "合成甲", "is_table_row": True,
                     "content": f"财务指标：{label}; 2023A: 2024"}},
        {"payload": {"stockName": "合成甲", "is_table_row": True,
                     "content": "财务指标：研发费用; 2024A: 12.3"}},
    ]
    assert exact_metric_row_indices(f"合成甲2024年的{metric}是多少", documents) == [0]


def test_exact_metric_row_survives_vector_floor_but_unrelated_row_does_not() -> None:
    documents = [
        {"id": 1, "payload": {"stockName": "合成甲", "content": "合成甲2023年净利率讨论"}},
        {"id": 2, "payload": {
            "stockName": "合成甲", "is_table_row": True,
            "content": "指标: 净利率(%); 2023A: 27.8; 2024E: 29.1",
        }},
        {"id": 3, "payload": {
            "stockName": "合成乙", "is_table_row": True,
            "content": "指标: 净利率(%); 2023A: 48.2",
        }},
    ]
    hybrid = HybridRetriever(
        vector_retriever=_FakeVectorRetriever([1]), bm25_retriever=BM25Retriever(documents),
        top_k=1, vector_floor_ratio=1.0,
    )
    hits = hybrid.retrieve("合成甲2023年净利率是多少")
    assert [hit["id"] for hit in hits] == [2]
    assert "2024E" in hits[0]["payload"]["content"]


def test_exact_metric_row_cannot_escape_named_report_scope() -> None:
    documents = [
        {"id": 1, "payload": {
            "source": "指定报告.md", "stockName": "合成甲", "content": "正文缺少目标表行",
        }},
        {"id": 2, "payload": {
            "source": "其他报告.md", "stockName": "合成甲", "is_table_row": True,
            "content": "指标: 净利率(%); 2023A: 27.8",
        }},
    ]
    hybrid = HybridRetriever(
        vector_retriever=_FakeVectorRetriever([1, 2]), bm25_retriever=BM25Retriever(documents),
    )
    assert [hit["id"] for hit in hybrid.retrieve("《指定报告》中合成甲2023年净利率")] == [1]


def test_exact_margin_recall_keeps_ratio_and_rejects_profit_amount_and_growth() -> None:
    documents = [
        {"payload": {"stockName": "合成甲", "is_table_row": True,
                     "content": f"利润表(百万元): {label}; 2026E: {value}"}}
        for label, value in [
            ("归母净利率(%)", "13.13"), ("归母净利润增长率(%)", "19.01"), ("净利润", "388"),
        ]
    ]
    assert exact_metric_row_indices("合成甲2026年的归母净利率是多少", documents) == [0]
