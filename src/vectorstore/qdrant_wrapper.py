"""vectorstore/qdrant_wrapper.py"""
import logging
from typing import List, Dict, Any, Optional, Tuple
from config.rag_config import RAGConfig
from qdrant_client import QdrantClient
from qdrant_client.http import models

logger = logging.getLogger(__name__)


class QdrantCollectionSchemaError(RuntimeError):
    """Qdrant 集合的向量维度或距离度量与配置不匹配。"""


_DISTANCE_ALIASES = {
    "EUCLIDEAN": "EUCLID",
    "L2": "EUCLID",
    "COSINE": "COSINE",
    "DOT": "DOT",
    "MANHATTAN": "MANHATTAN",
}


def _distance_name(value: Any) -> str:
    """把 Qdrant Distance 枚举或配置字符串归一化为大写名称。"""
    raw = getattr(value, "value", value)
    name = str(raw or "").strip().upper()
    if "." in name:
        name = name.rsplit(".", 1)[-1]
    return _DISTANCE_ALIASES.get(name, name)

class QdrantClientWrapper:
    """
    Qdrant向量数据库客户端封装

    支持本地持久化存储和远程服务两种模式
    """

    def __init__(self, config: RAGConfig):
        """
        初始化Qdrant客户端

        Args:
            config: RAG配置对象
        """
        self.config = config
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.http import models
            self.models = models
            self.QdrantClient = QdrantClient
        except ImportError:
            logger.error("请先安装qdrant-client: pip install qdrant-client")
            raise


        # 远程服务模式
        logger.info(f"连接远程Qdrant服务: {config.QDRANT_HOST}:{config.QDRANT_PORT}")
        self.client = self.QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT, timeout=10.0)

        # 确保集合存在
        self._ensure_collection_exists()

    def _ensure_collection_exists(self):
        """检查并创建集合；已存在时必须通过维度与距离校验。"""
        collections = self.client.get_collections().collections
        collection_names = [c.name for c in collections]

        if self.config.QDRANT_COLLECTION_NAME not in collection_names:
            logger.info(f"创建Qdrant集合: {self.config.QDRANT_COLLECTION_NAME}")

            expected_distance = _distance_name(self.config.DISTANCE_METRIC)
            distance_map = {
                "COSINE": self.models.Distance.COSINE,
                "DOT": self.models.Distance.DOT,
                "EUCLID": self.models.Distance.EUCLID,
                "MANHATTAN": self.models.Distance.MANHATTAN,
            }
            if expected_distance not in distance_map:
                raise QdrantCollectionSchemaError(
                    f"不支持的 DISTANCE_METRIC={self.config.DISTANCE_METRIC!r}；"
                    f"可选：{', '.join(sorted(distance_map))}"
                )

            self.client.create_collection(
                collection_name=self.config.QDRANT_COLLECTION_NAME,
                vectors_config=self.models.VectorParams(
                    size=self.config.VECTOR_DIMENSION,
                    distance=distance_map[expected_distance],
                )
            )
            logger.info("集合创建成功")
        else:
            info = self.client.get_collection(self.config.QDRANT_COLLECTION_NAME)
            self._validate_collection_schema(info)
            logger.info(
                "集合 %s 已存在，schema 校验通过：dim=%s distance=%s",
                self.config.QDRANT_COLLECTION_NAME,
                self.config.VECTOR_DIMENSION,
                _distance_name(self.config.DISTANCE_METRIC),
            )

    def _validate_collection_schema(self, info: Any) -> None:
        """校验已存在集合的向量维度与距离，不匹配立即失败。"""
        try:
            vectors = info.config.params.vectors
        except AttributeError as exc:
            raise QdrantCollectionSchemaError(
                f"无法读取集合 {self.config.QDRANT_COLLECTION_NAME} 的向量配置"
            ) from exc

        if hasattr(vectors, "size"):
            vector_configs = [("", vectors)]
        elif isinstance(vectors, dict):
            vector_configs = list(vectors.items())
        else:
            vector_configs = []
        if not vector_configs:
            raise QdrantCollectionSchemaError(
                f"集合 {self.config.QDRANT_COLLECTION_NAME} 没有可校验的向量配置"
            )

        expected_dim = int(self.config.VECTOR_DIMENSION)
        expected_distance = _distance_name(self.config.DISTANCE_METRIC)
        for vector_name, params in vector_configs:
            label = vector_name or "<default>"
            actual_dim = getattr(params, "size", None)
            actual_distance = _distance_name(getattr(params, "distance", None))
            if actual_dim != expected_dim:
                raise QdrantCollectionSchemaError(
                    f"Qdrant 集合 {self.config.QDRANT_COLLECTION_NAME} 向量 {label} "
                    f"维度不匹配：实际 {actual_dim}，配置 {expected_dim}"
                )
            if actual_distance != expected_distance:
                raise QdrantCollectionSchemaError(
                    f"Qdrant 集合 {self.config.QDRANT_COLLECTION_NAME} 向量 {label} "
                    f"距离度量不匹配：实际 {actual_distance}，配置 {expected_distance}"
                )

    def insert_vectors(
        self,
        vectors: List[List[float]],
        payloads: List[Dict[str, Any]],
        ids: Optional[List[int]] = None
    ) -> None:
        """
        批量插入向量及对应的元数据

        Args:
            vectors: 向量列表
            payloads: 每个向量对应的payload（元数据与文本内容）
            ids: 自定义ID列表，若不提供则自动生成
        """
        if ids is None:
            # 获取当前最大ID
            try:
                count_resp = self.client.count(collection_name=self.config.QDRANT_COLLECTION_NAME)
                start_id = count_resp.count
            except:
                start_id = 0
            ids = list(range(start_id, start_id + len(vectors)))

        points = [
            self.models.PointStruct(
                id=idx,
                vector=vec,
                payload=payload
            )
            for idx, vec, payload in zip(ids, vectors, payloads)
        ]

        # 分批上传（避免单次请求过大）
        batch_size = 50
        for i in range(0, len(points), batch_size):
            batch = points[i:i+batch_size]
            self.client.upsert(
                collection_name=self.config.QDRANT_COLLECTION_NAME,
                points=batch,
                wait=True
            )
            logger.info(f"已插入向量批次 {i//batch_size + 1}/{(len(points)-1)//batch_size + 1}")

        logger.info(f"成功插入 {len(vectors)} 个向量")

    def search_similar(
        self,
        query_vector: List[float],
        limit: int = 10,
        query_filter: Optional[Any] = None   # 新增参数
    ) -> List[Dict[str, Any]]:
        """
        检索与查询向量最相似的Top-K个点

        Args:
            query_vector: 查询向量
            limit: 返回结果数量

        Returns:
            检索结果列表，每项包含id、score、payload
        """
        options = {}
        if getattr(self.config, "VECTOR_SEARCH_EXACT", False):
            options["search_params"] = models.SearchParams(exact=True)
        results = self.client.query_points(
            collection_name=self.config.QDRANT_COLLECTION_NAME,
            query=query_vector,  # 参数名从 query_vector 变为 query
            limit=limit,
            with_payload=True,
            query_filter=query_filter,
            **options,
        )

        formatted_results = []
        for res in results.points:
            formatted_results.append({
                "id": res.id,
                "score": res.score,
                "payload": res.payload
            })

        logger.info(f"检索返回 {len(formatted_results)} 个结果")
        return formatted_results

    def clear_collection(self):
        """清空集合数据（用于重建索引）"""
        self.client.delete_collection(self.config.QDRANT_COLLECTION_NAME)
        self._ensure_collection_exists()
        logger.info("集合已清空并重建")

    def count(self) -> int:
        """返回集合当前文档块总数（用于 BM25 索引一致性校验）"""
        return self.client.count(collection_name=self.config.QDRANT_COLLECTION_NAME).count

    def ensure_payload_indexes(self, fields: Dict[str, str]) -> None:
        """为常用过滤字段建 payload index（阶段 2/3：chunk_type / table_id / row 坐标）。

        Args:
            fields: ``{字段名: "keyword"|"integer"|"float"|"bool"}``

        已存在的索引会报错，忽略即可；本地 Qdrant 对 10 万级点建索引通常在秒级。
        """
        for field, schema in fields.items():
            try:
                self.client.create_payload_index(
                    collection_name=self.config.QDRANT_COLLECTION_NAME,
                    field_name=field,
                    field_schema=schema,
                    wait=True,
                )
                logger.info("payload index 已创建：%s (%s)", field, schema)
            except Exception as exc:  # 已存在 / 旧版本不支持：不阻塞重建
                logger.warning(
                    "payload index 跳过（field=%s schema_type=%s error_type=%s）",
                    field, type(schema).__name__, type(exc).__name__,
                )

    def scroll_all(self, batch_size: int = 1000) -> List[Dict[str, Any]]:
        """滚动读取集合全部点（id + payload），用于构建 BM25 等非向量索引。

        Args:
            batch_size: 每次滚动拉取的点数

        Returns:
            [{"id": ..., "payload": {...}}, ...]
        """
        results: List[Dict[str, Any]] = []
        offset: Optional[Any] = None
        while True:
            resp = self.client.scroll(
                collection_name=self.config.QDRANT_COLLECTION_NAME,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points = resp.points if hasattr(resp, "points") else resp[0]
            next_offset = resp.next_page_offset if hasattr(resp, "next_page_offset") else resp[1]
            for point in points:
                results.append({"id": point.id, "payload": point.payload})
            if next_offset is None or not points:
                break
            offset = next_offset
        logger.info("scroll_all 拉取全部点：%d 个", len(results))
        return results

    def distinct_stock_names(self, batch_size: int = 2000) -> set:
        """滚动读取集合内**去重后的非空股票简称**（闭词表，供实体闸门归一使用）。

        只取 ``stockName`` 字段（不拉正文与向量），比 :meth:`scroll_all` 轻得多；
        行业研报等无该字段的点会被跳过，因此返回的是**个股语料词表**。

        Args:
            batch_size: 每次滚动拉取的点数

        Returns:
            非空股票简称集合
        """
        names: set = set()
        offset: Optional[Any] = None
        while True:
            resp = self.client.scroll(
                collection_name=self.config.QDRANT_COLLECTION_NAME,
                limit=batch_size,
                offset=offset,
                with_payload=["stockName"],
                with_vectors=False,
            )
            points = resp.points if hasattr(resp, "points") else resp[0]
            next_offset = resp.next_page_offset if hasattr(resp, "next_page_offset") else resp[1]
            for point in points:
                name = str((point.payload or {}).get("stockName") or "").strip()
                if name:
                    names.add(name)
            if next_offset is None or not points:
                break
            offset = next_offset
        logger.info("distinct_stock_names 拉取完成：%d 家公司", len(names))
        return names

# ==================== 元数据过滤模块 ====================
