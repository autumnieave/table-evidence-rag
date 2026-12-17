"""冻结子库的精确向量适配；复用产品混合检索，不写入产品集合。"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from core.interfaces import IRetriever
from core.retrievers import BM25Retriever, HybridRetriever
from core.structure_probe import ReportScopeResolver, question_body


class ScopedBM25(BM25Retriever):
    """保留全库词频统计，仅在原问允许的来源下召回。"""

    def __init__(self, index: BM25Retriever, allowed: set[int]) -> None:
        self.__dict__ = dict(index.__dict__)
        self.allowed = allowed

    def retrieve(
        self, query: str, query_filter: Any = None, top_k: int | None = None,
        candidate_indices: Sequence[int] | None = None,
    ) -> list[dict[str, Any]]:
        """将组件内部的行筛选与原问来源取交集，不扩大范围。"""
        indices = self.allowed if candidate_indices is None else self.allowed.intersection(candidate_indices)
        return super().retrieve(query, query_filter, top_k, candidate_indices=sorted(indices))


class ExactVectorRetriever(IRetriever):
    """小规模共同子库使用精确余弦排序，全部向量来自同一冻结输入。"""

    def __init__(
        self, records: list[dict[str, Any]], matrix: np.ndarray,
        queries: dict[str, np.ndarray], allowed: set[int],
    ) -> None:
        self.records, self.matrix, self.queries, self.allowed = records, matrix, queries, allowed

    def retrieve(
        self, query: str, query_filter: Any = None, top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """先限定来源再精确排序；无向量时拒绝悄悄降为纯词面。"""
        if query_filter is not None or query not in self.queries:
            raise ValueError("missing_query_vector_or_unsupported_filter")
        indices = np.array(sorted(self.allowed), dtype=np.int64)
        if not len(indices):
            return []
        scores = self.matrix[indices] @ self.queries[query]
        ordered = sorted(zip(indices.tolist(), scores.tolist()), key=lambda item: (-item[1], str(self.records[item[0]]["id"])))
        return [
            {**self.records[index], "score": float(score)}
            for index, score in ordered[:top_k if top_k is not None else 200]
        ]


def normalized_vectors(values: Sequence[Sequence[float]]) -> np.ndarray:
    """校验同维有限非零向量后归一化，避免坏响应污染整轮排名。"""
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or not matrix.shape[0] or not matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("invalid_embedding_matrix")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("zero_or_invalid_embedding_norm")
    return matrix / norms


class FrozenHybridRetriever(IRetriever):
    """复用既有RRF与0.95向量保底；来源和别名统一使用共同目录。"""

    def __init__(
        self, records: list[dict[str, Any]], sources: Sequence[dict[str, Any]],
        document_vectors: Sequence[Sequence[float]], query_vectors: dict[str, Sequence[float]],
    ) -> None:
        self.records, self.scope = records, ReportScopeResolver(sources)
        self.matrix = normalized_vectors(document_vectors)
        if len(self.matrix) != len(records):
            raise ValueError("document_embedding_count_mismatch")
        names = list(query_vectors)
        values = normalized_vectors([query_vectors[name] for name in names])
        if values.shape[1] != self.matrix.shape[1]:
            raise ValueError("query_embedding_dimension_mismatch")
        self.queries = dict(zip(names, values))
        self.bm25 = BM25Retriever(records)

    def retrieve(
        self, query: str, query_filter: Any = None, top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """子查询只改变检索内容，始终继承原问题的来源上界。"""
        if query_filter is not None and (
            not isinstance(query_filter, dict) or set(query_filter) != {"original_question"}
        ):
            raise ValueError("original_question_scope_only")
        original = query_filter["original_question"] if query_filter else query
        scope = self.scope.resolve(original)
        documents = set(scope["document_ids"])
        allowed = {
            index for index, record in enumerate(self.records)
            if not scope["explicit"] or record["payload"]["document_id"] in documents
        }
        if not allowed:
            return []
        hybrid = HybridRetriever(
            ExactVectorRetriever(self.records, self.matrix, self.queries, allowed),
            ScopedBM25(self.bm25, allowed),
            top_k=50, rrf_k=60, topk_vector=200, topk_bm25=200, vector_floor_ratio=0.95,
        )
        return hybrid.retrieve(question_body(query), top_k=top_k)
