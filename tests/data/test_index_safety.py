"""重建安全回归：覆盖缩小、加载失败或供应商失败时禁止清空既有索引。"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core.index_safety import validate_rebuild_coverage
from pipelines.rag_pipeline import RAGPipeline
import pipelines.rag_pipeline as pipeline_module


def document(source: str) -> dict:
    """构造待加载来源。"""
    return {"content": "财务正文", "metadata": {"source": source}}


def test_source_relocation_preserves_coverage_despite_different_chunk_counts() -> None:
    """同来源可重定位，不能要求新旧块数相同。"""
    existing = [{"payload": {"source": "旧目录/甲.md"}}] * 3
    assert validate_rebuild_coverage(existing, [document("新目录/甲.md")]) == {
        "existing_sources": 1, "incoming_sources": 1,
    }


@pytest.mark.parametrize("existing,incoming", [
    ([{"payload": {"source": "旧/甲.md"}}, {"payload": {"source": "旧/乙.md"}}], [document("新/甲.md")]),
    ([{"payload": {"source": "旧/甲.md"}}, {"payload": {"source": "另一处/甲.md"}}], [document("新/甲.md")]),
    ([{"payload": {"source": "旧/甲.md"}}], [document("新/甲.md"), document("另一处/甲.md")]),
    ([{"payload": {}}], [document("新/甲.md")]),
])
def test_missing_or_ambiguous_sources_rejected(existing: list[dict], incoming: list[dict]) -> None:
    """缺来源或同名歧义都不能静默按文件数通过。"""
    with pytest.raises(ValueError):
        validate_rebuild_coverage(existing, incoming)


def prepared_pipeline(monkeypatch: pytest.MonkeyPatch) -> RAGPipeline:
    """绕过外部组件初始化，只注入离线替身验证操作顺序。"""
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = SimpleNamespace(
        MARKDOWN_DIR="stock", EXCEL_METADATA_PATH="stock.xlsx",
        INDUSTRY_MARKDOWN_DIR="industry", INDUSTRY_EXCEL_PATH="industry.xlsx",
        CHUNK_SIZE=1024, CHUNK_OVERLAP=100, CHUNK_MIN_CHARS=200,
        TABLE_CHUNK_MODE="legacy", TABLE_SLICE_ROWS=20,
    )
    pipeline.qdrant_client = Mock()
    pipeline.qdrant_client.scroll_all.return_value = [{"payload": {"source": "旧/甲.md"}}]
    pipeline.embedding_client = Mock()
    pipeline._generate_summaries = Mock(return_value=["摘要"])
    monkeypatch.setattr(pipeline_module, "load_markdown_documents", Mock(return_value=[document("新/甲.md")]))
    monkeypatch.setattr(pipeline_module, "load_industry_documents", Mock(return_value=[]))
    monkeypatch.setattr(pipeline_module, "split_documents", Mock(return_value=[document("新/甲.md")]))
    return pipeline


@pytest.mark.parametrize("failure", ["load", "coverage", "embedding", "empty_chunks", "short_embedding"])
def test_preparation_failure_never_clears_existing_index(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """不完整输入和调用失败不能先清库再报错。"""
    pipeline = prepared_pipeline(monkeypatch)
    pipeline.embedding_client.generate_embeddings.return_value = [[0.1]]
    if failure == "load":
        monkeypatch.setattr(pipeline_module, "load_markdown_documents", Mock(side_effect=FileNotFoundError))
    elif failure == "coverage":
        pipeline.qdrant_client.scroll_all.return_value = [{"payload": {"source": "旧/缺失.md"}}]
    elif failure == "embedding":
        pipeline.embedding_client.generate_embeddings.side_effect = RuntimeError("offline failure")
    elif failure == "empty_chunks":
        monkeypatch.setattr(pipeline_module, "split_documents", Mock(return_value=[]))
    else:
        pipeline.embedding_client.generate_embeddings.return_value = []
    with pytest.raises((FileNotFoundError, ValueError, RuntimeError)):
        pipeline.build_index(force_rebuild=True)
    pipeline.qdrant_client.clear_collection.assert_not_called()
    pipeline.qdrant_client.insert_vectors.assert_not_called()


def test_clear_occurs_only_after_embedding_preparation(monkeypatch: pytest.MonkeyPatch) -> None:
    """准备成功后才允许clear再insert；不执行真实数据库操作。"""
    pipeline = prepared_pipeline(monkeypatch)
    timeline = Mock()
    timeline.attach_mock(pipeline.embedding_client.generate_embeddings, "embed")
    timeline.attach_mock(pipeline.qdrant_client.clear_collection, "clear")
    timeline.attach_mock(pipeline.qdrant_client.insert_vectors, "insert")
    pipeline.embedding_client.generate_embeddings.return_value = [[0.1]]
    pipeline.build_index(force_rebuild=True)
    assert [call[0] for call in timeline.mock_calls] == ["embed", "clear", "insert"]
