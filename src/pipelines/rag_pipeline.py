"""
pipelines/rag_pipeline.py
RAG 主流程管线 - 整合文档处理、索引构建、检索与生成
"""

import os
import time
import json
import re
import datetime
import hashlib
import pickle
import random
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import Any, Callable, Dict, List, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum

from config.rag_config import get_config
from config.rag_config import RAGConfig
from prompts.pipeline import (
    FILTER_EXTRACT_PROMPT_TEMPLATE,
    IMAGE_DETECT_PROMPT_TEMPLATE,
    SUMMARY_PROMPT_TEMPLATE,
)
from prompts.rag import VERIFIED_PERCENTAGE_CONTEXT_TEMPLATE
from pipelines.citation_validator import CitationValidator
from agents.planner import AgentPlanner
from chains.rag_chain import LangChainRAGChain
from filters import QueryFilters, apply_entity_gate, apply_row_gate
from filters.entity_gate import query_entities
from memory import ClarifyStatus, ConversationState, MemoryStore, create_memory_store
from memory.runtime import ConversationOwner, conversation_turn, runtime_for
from prompts.fallback import build_suggest_missing, log_fallback as _log_fallback
from tools.claim_evidence_locator import attach_full_text, locate_claims_per_reference
from tools.tools_registry import get_agent_tools
from tools.research_scope import report_scope_spec, select_report_scope_hits
from tools.financial_context import resolve_financial_context
from core.interfaces import IGenerator, IReranker, IRetriever
from core.index_safety import validate_rebuild_coverage
from core.retrievers import BM25Retriever, HandwrittenRetriever, HybridRetriever, LangChainRetriever, explicit_report_indices
from core.rerankers import RerankerAdapter, evidence_filter_reason, select_query_evidence
from core.generators import GeneratorAdapter
from core.adaptive_evidence import (
    AdaptiveEvidenceRetriever, EvidenceBudget, bounded_generation_question, evidence_prompt,
)
from core.evidence_context import build_evidence_context, prepare_evidence_hits
from core.table_point_facts import (
    build_table_point_result, is_revenue_growth_question, recover_revenue_growth_pair,
)
from core.percentage_comparison import build_percentage_comparison, build_weekly_result
from core.period_percentage import build_period_result
from core.source_tables import (
    parse_source_tables, read_unique_source, recover_legacy_parent,
    recover_period_parent, recover_weekly_parent,
)
from core.weekly_evidence import is_weekly_question
from core.table_evidence import restore_table_evidence
from core.table_rerank import build_table_rerank_contexts
from core.table_delivery import project_selected_rows
from core.period_percentage import is_period_question
from utils.observability import get_trace


# === Missing imports from refactored modules ===
from embeddings import EmbeddingClient
from vectorstore import QdrantClientWrapper
from chains.rerank import RerankClient
from llm import LLMGenerator
from data import (
    load_markdown_documents,
    load_industry_documents,
    load_stock_vocabulary,
    load_excel_metadata_by_title,
    get_best_metadata_for_title,
    split_documents,
)

logger = logging.getLogger(__name__)


def _chat_create_with_retry(client: Any, *, attempts: int = 3, base_sleep: float = 1.0, **kwargs: Any) -> Any:
    """带指数退避的 chat.completions.create（D4，2026-10-15）。

    轻量辅助调用（过滤条件提取 / 摘要生成）原先裸调 SDK，遇 429 限流立即降级；
    这里复用主生成的重试口径（最多 attempts 次 + 指数退避 + 抖动），
    与 tools/native_financial._chat_create_with_retry（D1）语义一致。

    Args:
        client: OpenAI 兼容客户端
        attempts: 最多尝试次数
        base_sleep: 退避基数秒（第 n 次失败后等待 base_sleep * 2**(n-1) + 抖动）
        **kwargs: 透传给 chat.completions.create

    Returns:
        原始响应对象；全部失败时抛出最后一次异常
    """
    last_exc: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt >= attempts:
                break
            sleep_s = base_sleep * (2 ** (attempt - 1)) + random.uniform(0.0, 0.5)
            logger.warning(
                "轻量 LLM 调用失败（%s，第 %d/%d 次），%.1fs 后重试: %s",
                type(exc).__name__, attempt, attempts, sleep_s, type(exc).__name__,
            )
            time.sleep(sleep_s)
    raise last_exc  # type: ignore[misc]


def _table_html_to_text(html: str) -> str:
    """将聚合表格的 HTML 行文本转为可读纯文本。

    研报表格行以 HTML 形式存储（``<tr><td>a</td><td>b</td></tr>``），
    转为 ``a | b`` 形式的纯文本便于前端直接展示。

    Args:
        html: 聚合表格文本（可能混有非 HTML 行）

    Returns:
        单元格用 `` | `` 分隔的纯文本行；非 HTML 行原样保留。
    """
    if not html:
        return ""
    lines = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.S):
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, flags=re.S)
        if cells:
            cleaned = [re.sub(r"<[^>]+>", "", c).replace("\n", " ").strip() for c in cells]
            lines.append(" | ".join(cleaned))
    if lines:
        return "\n".join(lines)
    return html


def _resolve_chunk_type(payload: Dict[str, Any]) -> str:
    """把 payload 中的分块类型归一为 ``text`` / ``table``。

    结构化索引写 ``chunk_type``（prose / table / row_fact / boilerplate）；
    旧索引只有 ``is_table_row`` / ``parent_id``，按行级锚点回退判定为表格，
    避免为了补字段而重建索引。
    """
    raw = str(payload.get("chunk_type") or "").strip().lower()
    if raw in ("table", "row_fact"):
        return "table"
    if raw in ("prose", "text", "boilerplate"):
        return "text"
    if payload.get("is_table_row") or payload.get("parent_id"):
        return "table"
    return "text"


def _table_text_to_markdown(text: str, max_rows: int = 40) -> tuple[str, bool]:
    """把表格块内容还原为 Markdown 表格，供前端直接渲染。

    支持三种存量格式：HTML ``<tr><td>``、``a | b`` 行、行级事实
    ``表头: 值; 表头2: 值2``。只做结构还原，不新增或推算任何数值。
    """
    if not text:
        return "", False

    if "<tr" in text.lower():
        rows = [
            [c.strip() for c in ln.split("|")]
            for ln in _table_html_to_text(text).splitlines()
            if ln.strip()
        ]
    else:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        markdown_lines = [line for line in lines if line.startswith("|") and line.endswith("|")]
        if markdown_lines:
            rows = [
                [cell.strip().replace("\\|", "|") for cell in re.split(r"(?<!\\)\|", line[1:-1])]
                for line in markdown_lines
                if not re.fullmatch(r"\|(?:\s*:?-+:?\s*\|)+", line)
            ]
        elif any("|" in ln for ln in lines):
            rows = [[c.strip() for c in ln.split("|")] for ln in lines]
        else:
            # 行级事实形如 ``表头: 值; 表头2: 值2``。只有「键非纯数字、值非空」时才
            # 还原成两列；否则（如扁平表格行、冒号错位）退回单列，绝不臆造列关系。
            pairs = []
            parseable = True
            for ln in lines:
                for part in re.split(r"[;；]", ln):
                    part = part.strip()
                    if not part:
                        continue
                    match = re.match(r"^([^:：]{1,60})[:：]\s*(.+)$", part)
                    if not match:
                        parseable = False
                        break
                    key, value = match.group(1).strip(), match.group(2).strip()
                    if not key or not value or re.fullmatch(r"[\d.,%\-/]+", key):
                        parseable = False
                        break
                    pairs.append([key, value])
                if not parseable:
                    break
            if parseable and pairs:
                rows = [["字段", "值"]] + pairs
            else:
                rows = [["表格行内容"]] + [[ln] for ln in lines]

    if not rows:
        return "", False

    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    truncated = len(rows) > max_rows + 1
    shown = rows[: max_rows + 1]

    def esc(cell: str) -> str:
        return cell.replace("|", "\\|").replace("\n", " ").strip()

    header = shown[0]
    body = shown[1:]
    out = [
        "| " + " | ".join(esc(c) for c in header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    out.extend("| " + " | ".join(esc(c) for c in row) + " |" for row in body)
    if truncated:
        out.append("")
        out.append(f"（共 {len(rows) - 1} 行，此处展示前 {max_rows} 行）")
    return "\n".join(out), truncated


class RAGPipeline(ConversationOwner):
    """
    RAG完整流程编排类

    整合文档处理、索引构建、检索与生成
    """

    def __init__(self, config: RAGConfig):
        self.config = config
        self.embedding_client = EmbeddingClient(config)
        self.qdrant_client = QdrantClientWrapper(config)
        self.rerank_client = RerankClient(config)
        self.llm_generator = LLMGenerator(config)
        self.conversation_state = ConversationState()
        # #6 记忆持久化：按 user_id 存取会话快照（SQLite 默认 / Redis 可选；none 降级纯内存）
        self.memory_store: Optional[MemoryStore] = None
        if getattr(config, "MEMORY_BACKEND", "sqlite").lower() != "none":
            self.memory_store = create_memory_store(
                backend=config.MEMORY_BACKEND,
                db_path=config.MEMORY_DB_PATH,
                redis_url=config.MEMORY_REDIS_URL,
                ttl=config.MEMORY_TTL_SECONDS,
            )
            if self.memory_store is not None:
                logger.info("会话记忆持久化已启用（backend=%s, ttl=%ss）", config.MEMORY_BACKEND, config.MEMORY_TTL_SECONDS)
        self.agent_planner = AgentPlanner(
            llm_client=self.llm_generator.client,
            config=config,
            rag_pipeline=self,
        )
        self._langgraph_planner = None  # 实验：LangGraph 版 Agent 规划器（懒加载）
        self._langgraph_multi_planner = None  # 实验：LangGraph 多 Agent 协作规划器（懒加载）
        self.agent_mode_enabled = False  # Agent 模式开关
        self.enable_multy_turn = False # 是否启用多轮对话
        self.use_langchain_retriever = False  # 实验：LangChain 检索器开关
        self.use_hybrid_retriever = bool(getattr(config, "HYBRID_ENABLED", False))  # 实验：混合检索（向量 + BM25）开关
        self.use_langchain_chain = False    # 实验：LCEL 完整链路开关
        self.langchain_rag_chain = None
        # #3 链路收敛：query() 只依赖接口（IRetriever/IReranker/IGenerator）
        self._retriever: Optional[IRetriever] = None   # 检索器（接口），惰性构建
        self._retriever_flag: Tuple[bool, bool] = (False, False)  # 记录构建时的开关组合（langchain, hybrid）
        self._bm25_retriever: Optional[BM25Retriever] = None  # BM25 索引（#8 实验），惰性构建
        self.reranker: IReranker = RerankerAdapter(self.rerank_client)
        self.generator: IGenerator = GeneratorAdapter(self.llm_generator)
        self.citation_validator: Optional[CitationValidator] = None  # 引用核验器（L1），惰性初始化

        self._table_agg_cache: Dict[Tuple[Any, str, str], Dict[str, str]] = {}
        self._img_title_cache: Dict[str, str] = {}  # text-hash -> 图片标题（避免重复 LLM 调用）
        self._img_title_lock = threading.Lock()

        self._table_agg_lock = threading.Lock()
        # 路线 1：查询缓存（SQLite KV，缓解重复查询耗时）+ 会话状态并发写锁
        self.query_cache = None
        if getattr(config, "QUERY_CACHE_ENABLED", True):
            try:
                from utils.query_cache import SQLiteQueryCache
                self.query_cache = SQLiteQueryCache(
                    db_path=config.QUERY_CACHE_DB,
                    ttl=config.QUERY_CACHE_TTL,
                )
                logger.info("查询缓存已启用（db=%s, ttl=%ss）", config.QUERY_CACHE_DB, config.QUERY_CACHE_TTL)
            except Exception as exc:  # noqa: BLE001
                logger.warning("查询缓存初始化失败（降级为不缓存，error_type=%s）", type(exc).__name__)
                self.query_cache = None
        self._conversation_lock = threading.Lock()  # 保护 conversation_state（Agent 并行写 sql 等）
    
    def _get_agent_tools(self) -> List[Dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_reports",
                    "description": "从研报知识库中检索信息，用于回答归因分析、公司评价、政策解读等问题。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "检索查询语句，应包含关键主体、具体时间和服务问题焦点"
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "query_financial_and_visualize",
                    "description": """当问题不完整（缺少主体、时间、查询指标）时，返回反问，让用户补充。当问题完整时，根据需求生成sql查询语句，从数据库中查询结构化财务数据，并根据数据自动生成图表（如折线图、柱状图）。
                        用于回答需要财务数值、公司排名或趋势分析的问题，返回包含文字分析和图片链接的完整回答。该工具可以查询如下表格中的字段：### 1. 核心业绩指标表 (`core_performance_indicators_sheet`)
                        - `eps`: 每股收益(元)
                        - `total_operating_revenue`: 营业总收入(万元)
                        - `operating_revenue_yoy_growth`: 营业总收入-同比增长(%)
                        - `operating_revenue_qoq_growth`: 营业总收入-季度环比增长(%)
                        - `net_profit_10k_yuan`: 净利润(万元)
                        - `net_profit_yoy_growth`: 净利润-同比增长(%)
                        - `net_profit_qoq_growth`: 净利润-季度环比增长(%)
                        - `net_asset_per_share`: 每股净资产(元)
                        - `roe`: 净资产收益率(%)
                        - `operating_cf_per_share`: 每股经营现金流量(元)
                        - `net_profit_excl_non_recurring`: 扣非净利润（万元）
                        - `net_profit_excl_non_recurring_yoy`: 扣非净利润同比增长（%）
                        - `gross_profit_margin`: 销售毛利率(%)
                        - `net_profit_margin`: 销售净利率（%）
                        - `roe_weighted_excl_non_recurring`: 加权平均净资产收益率（扣非）（%）

                        ### 2. 资产负债表 (`balance_sheet`)
                        - `asset_cash_and_cash_equivalents`: 资产-货币资金(万元)
                        - `asset_accounts_receivable`: 资产-应收账款(万元)
                        - `asset_inventory`: 资产-存货(万元)
                        - `asset_trading_financial_assets`: 资产-交易性金融资产（万元）
                        - `asset_construction_in_progress`: 资产-在建工程（万元）
                        - `asset_total_assets`: 资产-总资产(万元)
                        - `asset_total_assets_yoy_growth`: 资产-总资产同比(%)
                        - `liability_accounts_payable`: 负债-应付账款(万元)
                        - `liability_advance_from_customers`: 负债-预收账款(万元)
                        - `liability_total_liabilities`: 负债-总负债(万元)
                        - `liability_total_liabilities_yoy_growth`: 负债-总负债同比(%)
                        - `liability_contract_liabilities`: 负债-合同负债（万元）
                        - `liability_short_term_loans`: 负债-短期借款（万元）
                        - `asset_liability_ratio`: 资产负债率(%)
                        - `equity_unappropriated_profit`: 股东权益-未分配利润（万元）
                        - `equity_total_equity`: 股东权益合计(万元)

                        ### 3. 现金流量表 (`cash_flow_sheet`)
                        - `net_cash_flow`: 净现金流(元) - 注意单位是元
                        - `net_cash_flow_yoy_growth`: 净现金流-同比增长(%)
                        - `operating_cf_net_amount`: 经营性现金流-现金流量净额(万元)
                        - `operating_cf_ratio_of_net_cf`: 经营性现金流-净现金流占比(%)
                        - `operating_cf_cash_from_sales`: 经营性现金流-销售商品收到的现金（万元）
                        - `investing_cf_net_amount`: 投资性现金流-现金流量净额(万元)
                        - `investing_cf_ratio_of_net_cf`: 投资性现金流-净现金流占比(%)
                        - `investing_cf_cash_for_investments`: 投资性现金流-投资支付的现金（万元）
                        - `investing_cf_cash_from_investment_recovery`: 投资性现金流-收回投资收到的现金（万元）
                        - `financing_cf_cash_from_borrowing`: 融资性现金流-取得借款收到的现金（万元）
                        - `financing_cf_cash_for_debt_repayment`: 融资性现金流-偿还债务支付的现金（万元）
                        - `financing_cf_net_amount`: 融资性现金流-现金流量净额(万元)
                        - `financing_cf_ratio_of_net_cf`: 融资性现金流-净现金流占比(%)

                        ### 4. 利润表 (`income_sheet`)
                        - `net_profit`: 净利润(万元)
                        - `net_profit_yoy_growth`: 净利润同比(%)
                        - `other_income`: 其他收益（万元）
                        - `total_operating_revenue`: 营业总收入(万元)
                        - `operating_revenue_yoy_growth`: 营业总收入同比(%)
                        - `operating_expense_cost_of_sales`: 营业总支出-营业支出(万元)
                        - `operating_expense_selling_expenses`: 营业总支出-销售费用(万元)
                        - `operating_expense_administrative_expenses`: 营业总支出-管理费用(万元)
                        - `operating_expense_financial_expenses`: 营业总支出-财务费用(万元)
                        - `operating_expense_rnd_expenses`: 营业总支出-研发费用（万元）
                        - `operating_expense_taxes_and_surcharges`: 营业总支出-税金及附加（万元）
                        - `total_operating_expenses`: 营业总支出(万元)
                        - `operating_profit`: 营业利润(万元)
                        - `total_profit`: 利润总额(万元)
                        - `asset_impairment_loss`: 资产减值损失（万元）
                        - `credit_impairment_loss`: 信用减值损失（万元）
                        """,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "用户的自然语言问题，例如'云南白药2024年第三季度营收和净利润是多少'或'近三年片仔癀利润趋势'"
                            }
                        },
                        "required": ["query"]
                    }
                }
            }
        ]

    def get_langchain_retriever(self):
        """
        使用 LangChain QdrantVectorStore 构建检索器。

        通过 self.get_vectorstore() 获取带适配器的向量存储，
        返回 as_retriever() 以便在 query() 中替代原有 search_similar 逻辑。
        """
        vectorstore = self.get_vectorstore()
        retriever = vectorstore.as_retriever(
            search_kwargs={"k": self.config.RETRIEVAL_K}
        )
        logger.info("LangChain 检索器已初始化 (k=%d)", self.config.RETRIEVAL_K)
        return retriever

    def get_vectorstore(self):
        """
        获取 LangChain 的 QdrantVectorStore 实例（使用 get_vector_store_direct，跳过维度验证）。

        通过 config.rag_config.get_config().get_vector_store_direct() 获取，
        返回 QdrantVectorStore 以供 similarity_search_with_score 使用。
        """
        if not hasattr(self, '_vectorstore'):
            cfg = get_config()
            embedding = cfg.get_embedding_adapter()  # 使用适配器
            client = self.qdrant_client.client  # QdrantClientWrapper 中的 self.client
            self._vectorstore = cfg.get_vector_store_direct(
                client=client,
                collection_name=self.config.QDRANT_COLLECTION_NAME,
                embedding=embedding,
            )
            logger.info("LangChain 向量存储已初始化 (collection=%s)", self.config.QDRANT_COLLECTION_NAME)
        return self._vectorstore

    def _get_stock_vocabulary(self) -> set:
        """语料规范股票简称闭词表（L5-B 实体闸门归一用；懒加载 + 单例缓存）。

        来源优先级：
        1. **向量库内实际语料**（``QdrantClientWrapper.distinct_stock_names``）——与检索集合自洽；
           实测 ``config.EXCEL_METADATA_PATH`` 默认指向 10 家的测试数据，而线上集合是 30 家正式语料，
           直接用配置路径会把「三金 → 桂林三金」这类归一做空；
        2. 向量库不可用/无个股语料时，降级到 ``config.EXCEL_METADATA_PATH``；
        3. 都失败则返回空集合，闸门退化为「前缀匹配」而非报错。
        """
        cached = getattr(self, "_stock_vocabulary", None)
        if cached is not None:
            return cached
        vocab: set = set()
        if getattr(self.config, "ENTITY_GATE_VOCAB_ENABLED", False):
            try:
                vocab = set(self.qdrant_client.distinct_stock_names())
            except Exception as exc:  # noqa: BLE001
                logger.warning("从向量库读取股票简称闭词表失败，降级到元数据 Excel（error_type=%s）", type(exc).__name__)
            if not vocab:
                try:
                    vocab = load_stock_vocabulary(self.config.EXCEL_METADATA_PATH)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("加载股票简称闭词表失败（闸门退化为前缀匹配，error_type=%s）", type(exc).__name__)
        self._stock_vocabulary = vocab
        return vocab

    def _gate_query_entities(
        self, question: str, candidates: List[Dict[str, Any]], filters: QueryFilters,
        inherited: Optional[QueryFilters] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """按问题显式主体并集过滤候选；代词追问才允许沿用已存会话主体。"""
        if not getattr(self.config, "ENTITY_GATE_ENABLED", False):
            return candidates, {"applied": False, "reason": "实体闸门关闭"}
        vocabulary = self._get_stock_vocabulary()
        names, codes = query_entities(question, vocabulary, filters.stock_name)
        if not names and not codes and inherited and re.search(
            r"该公司|这家公司|它|上述公司|其(?:营收|利润|收入|现金流|毛利|负债|ROIC|ROE)", question,
        ):
            names = [inherited.stock_name] if inherited.stock_name else []
            codes = [inherited.stock_code] if inherited.stock_code else []
        kept, meta = apply_entity_gate(
            candidates, stock_names=names, stock_codes=codes,
            min_keep=self.config.ENTITY_GATE_MIN_KEEP,
            keep_unknown_entity=self.config.ENTITY_GATE_KEEP_UNKNOWN,
            known_names=vocabulary,
        )
        meta["query_names"], meta["query_codes"] = names, codes
        return kept, meta

    def _get_retriever(self) -> IRetriever:
        """返回当前检索器（IRetriever 接口）。
        默认手写实现（HandwrittenRetriever）；use_langchain_retriever / use_hybrid_retriever 为实验开关，
        打开时分别切换到 LangChainRetriever / 混合检索（向量 + BM25），开关变化后自动重建。
        """
        if (
            getattr(self.config, "VECTOR_SEARCH_EXACT", False)
            and self.use_langchain_retriever and not self.use_hybrid_retriever
        ):
            raise ValueError("exact_search_requires_handwritten_vector_retriever")
        flag = (self.use_langchain_retriever, self.use_hybrid_retriever)
        if self._retriever is None or self._retriever_flag != flag:
            if self.use_hybrid_retriever:
                logger.info("实验链路：混合检索（向量 + BM25，RRF 融合）")
                self._retriever = HybridRetriever(
                    vector_retriever=HandwrittenRetriever(
                        embedding_client=self.embedding_client,
                        qdrant_client=self.qdrant_client,
                        top_k=self.config.HYBRID_TOPK_VECTOR,
                    ),
                    bm25_retriever=self.build_bm25_index(),
                    top_k=self.config.RETRIEVAL_K,
                    rrf_k=self.config.HYBRID_RRF_K,
                    topk_vector=self.config.HYBRID_TOPK_VECTOR,
                    topk_bm25=self.config.HYBRID_TOPK_BM25,
                    vector_floor_ratio=self.config.HYBRID_VECTOR_FLOOR_RATIO,
                )
            elif flag[0]:
                logger.info("实验链路：LangChain 检索器")
                self._retriever = LangChainRetriever(
                    vectorstore=self.get_vectorstore(),
                    top_k=self.config.RETRIEVAL_K,
                )
            else:
                self._retriever = HandwrittenRetriever(
                    embedding_client=self.embedding_client,
                    qdrant_client=self.qdrant_client,
                    top_k=self.config.RETRIEVAL_K,
                )
            self._retriever_flag = flag
        return self._retriever

    def build_bm25_index(self, force: bool = False) -> BM25Retriever:
        """从 Qdrant 全量点构建 BM25 索引（#8 混合检索实验）。

        首次调用时滚动拉取集合全部点构建并缓存；索引文件按
        "集合名+点数" 命名落盘，增量插入后点数变化会自动重建；
        force=True 时强制重建。

        Returns:
            BM25Retriever 实例（内部缓存，重复调用返回同一实例）
        """
        if self._bm25_retriever is not None and not force:
            return self._bm25_retriever
        count = self.qdrant_client.count()
        index_path = Path(self.config.BM25_INDEX_PATH)
        index_path.parent.mkdir(parents=True, exist_ok=True)
        target = index_path.with_name(
            f"{index_path.stem}.{self.config.QDRANT_COLLECTION_NAME}.{count}.pkl"
        )
        if not force and target.exists():
            with open(target, "rb") as fh:
                self._bm25_retriever = pickle.load(fh)
            logger.info("BM25 索引从缓存加载：%s（%d 个文档块）", target.name, count)
            return self._bm25_retriever
        docs = self.qdrant_client.scroll_all()
        if not docs:
            raise RuntimeError("Qdrant 集合为空，无法构建 BM25 索引，请先 build_index")
        self._bm25_retriever = BM25Retriever(docs=docs)
        with open(target, "wb") as fh:
            pickle.dump(self._bm25_retriever, fh)
        logger.info("BM25 索引构建完成：%d 个文档块 → %s", len(docs), target.name)
        return self._bm25_retriever

    def validate_citations(self, references: List[Dict[str, Any]], match_mode: Optional[str] = None) -> Dict[str, Any]:
        """对引用列表执行 L1 核验（文件可溯源 + 数字可溯源）。

        Args:
            references: 引用列表，元素须含 paper_path / text 字段
                        （如 {paper_path, text, paper_image}）
            match_mode: 数字匹配口径（raw / comma / loose），默认取配置 CITATION_MATCH_MODE

        Returns:
            包含逐条核验记录与汇总统计的字典：{"records": [...], "summary": {...}}
        """
        if self.citation_validator is None:
            self.citation_validator = CitationValidator(
                corpus_root=self.config.CITATION_CORPUS_ROOT,
                match_mode=match_mode or self.config.CITATION_MATCH_MODE,
            )
        elif match_mode is not None:
            self.citation_validator.match_mode = match_mode
        records = self.citation_validator.check_references(references)
        summary = self.citation_validator.summarize(records)
        return {"records": records, "summary": summary}

    def _filter_citations(self, references: List[Dict[str, Any]], verbose: bool = True) -> List[Dict[str, Any]]:
        """对引用执行 L1 核验并按配置过滤。

        用于在线查询返回前拦截文件缺失等高风险引用（如 B2049 / B2063 类模型生成式引用）。

        Args:
            references: 引用列表（{paper_path, text, paper_image}）
            verbose: 是否打印核验日志

        Returns:
            过滤后的引用列表
        """
        if not references or not self.config.CITATION_CHECK_ON_QUERY:
            return references
        result = self.validate_citations(references)
        records = result["records"]
        summary = result["summary"]
        dropped = []
        kept = []
        for ref, rec in zip(references, records):
            if self.config.CITATION_FILTER_MISSING and rec["status"] == "missing":
                dropped.append(("missing", ref.get("paper_path", "")))
                continue
            if (
                self.config.CITATION_FILTER_ZERO_HIT
                and rec["status"] != "missing"
                and rec["nums"] > 0
                and rec["num_hit"] == 0
            ):
                dropped.append(("zero_hit", ref.get("paper_path", "")))
                continue
            # 附带核验状态，供前端展示引用可信度
            ref["citation"] = {
                "status": rec["status"],
                "located": rec["located"],
                "nums": rec["nums"],
                "num_hit": rec["num_hit"],
                "num_ratio": rec["num_ratio"],
                "unhit": rec["unhit"],
                "hits_context": rec.get("hits_context") or [],
            }
            kept.append(ref)
        if dropped and verbose:
            print(f"[引用核验] {len(references)} 条引用，过滤 {len(dropped)} 条：{dropped}")
        elif verbose and summary.get("total"):
            print(f"[引用核验] {len(references)} 条引用全部通过（文件可溯源 {summary['traceable']}/{summary['total']}）")
        return kept

    def _generate_clarify_question(self, missing_fields: List[str]) -> str:
        """根据缺失字段生成自然语言提问"""
        field_prompts = {
            "stock_name": "请问您想查询哪家公司的信息？",
            "start_date": "请问您想查询哪个时间段的研报？（例如：2024年、近三个月）",
        }
        questions = [field_prompts.get(f, f"请提供 {f}") for f in missing_fields]
        return "；".join(questions)

    def _parse_filters_with_llm(self, question: str, history: List[Dict] = None) -> QueryFilters:
        """使用 LLM 从问题中提取过滤条件"""
        # 构造历史对话文本
        history_text = ""
        if history:
            history_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in history[-4:]])  # 最近4轮
        # 获取并格式化当前日期，作为LLM的计算基准
        today = datetime.datetime.now().strftime("%Y-%m-%d")
        # 获取当前年份，辅助LLM理解“今年”、“明年”等概念
        current_year = datetime.datetime.now().year
        history_section = ("对话历史：" + history_text) if history_text else ""
        prompt = FILTER_EXTRACT_PROMPT_TEMPLATE.format(
            history_section=history_section,
            today=today,
            current_year=current_year,
            question=question,
        )

        try:
            # 使用已有的 LLM 客户端进行单次调用（非流式）
            # D4（2026-10-15）：qwen-turbo 在本账号配额耗尽（恒 429 limit_requests），换 qwen-flash + 退避重试
            response = _chat_create_with_retry(
                self.llm_generator.client,
                model="qwen-flash",  # 轻量模型，速度快
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=256
            )
            content = response.choices[0].message.content.strip()
            # 清理可能的 markdown 代码块标记
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            data = json.loads(content)
            return QueryFilters(**data)
        except Exception as e:
            logger.warning("LLM 解析过滤条件失败，将不使用过滤（error_type=%s）", type(e).__name__)
            return QueryFilters()
    
    def _should_aggregate_table(self, query: str) -> bool:
        """根据查询关键词判断是否需要将表格行合并为完整表格"""
        keywords = ["趋势", "变化", "对比", "历年", "过去", "逐年", "增长趋势", "下降趋势", "近三年", "近五年"]
        query_lower = query.lower()
        return True #if any(kw in query_lower for kw in keywords) else False

    def _restore_revenue_growth_rows(
        self, question: str, hits: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """只从命中文档的唯一原表恢复营收增速行，随后仍走精排与引用核验。"""
        if not is_revenue_growth_question(question):
            return hits
        validator = getattr(self, "citation_validator", None) or CitationValidator(
            corpus_root=getattr(self.config, "CITATION_CORPUS_ROOT", None),
        )
        documents = {}
        restored = []
        for hit in hits:
            payload = hit.get("payload") or {}
            source = str(payload.get("source") or "")
            if source not in documents:
                _, located = validator.locate(source)
                try:
                    documents[source] = Path(located).read_text(encoding="utf-8") if located else ""
                except (OSError, UnicodeError):
                    documents[source] = ""
            pair = recover_revenue_growth_pair(question, payload, documents[source])
            if pair is None:
                restored.append(hit)
                continue
            restored.append({**hit, "payload": {
                **payload, "content": pair["content"],
                "revenue_growth_binding": {
                    **{key: value for key, value in pair.items() if key != "content"},
                    "source_text_sha256": hashlib.sha256(documents[source].encode("utf-8")).hexdigest(),
                },
            }})
        return restored

    def _restore_weekly_table_rows(
        self, question: str, hits: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """在既有候选预算内，用指定报告的唯一原表替换一个候选并保留来源定位。"""
        weekly = is_weekly_question(question)
        period_like = is_period_question(question)
        if not (weekly or period_like):
            return hits
        scoped = explicit_report_indices(question, hits) or []
        validator = getattr(self, "citation_validator", None) or CitationValidator(
            corpus_root=getattr(self.config, "CITATION_CORPUS_ROOT", None),
        )
        restored, visited = list(hits), set()
        for index in scoped:
            payload = hits[index].get("payload") or {}
            source = str(payload.get("source") or "")
            if source in visited:
                continue
            visited.add(source)
            document = read_unique_source(source, validator)
            if not document:
                continue
            tables = parse_source_tables(document)
            parent = (
                recover_weekly_parent(question, tables)
                if weekly else recover_period_parent(question, tables)
            )
            if parent is not None:
                restored[index] = {**hits[index], "payload": {
                    **payload, "content": parent["content"], "is_table_row": True,
                    "source_table_binding": parent["binding"],
                }}
        return restored

    def _aggregate_parent_table(
        self,
        search_results: List[Dict[str, Any]],
        candidate_docs: List[str],
        max_table_len: int = 25000
    ) -> Tuple[List[str], List[Dict[str, Any]], Dict[int, Dict[str, Any]], Dict[int, int]]:
        """
        聚合检索结果中的表格行：命中任意一行，则拉取整个表格。
        返回：新的文档内容列表、新的元数据列表（用于后续可能追溯）
        """
        table_metadata = {}  # key: 聚合表格在 new_candidate_docs 中的索引，value: 元数据字典
        # 收集需要聚合的 parent_id（仅限排序后 top-K 候选，低相关表格行保持原样，避免首查多表 scroll 拖慢）
        top_k = getattr(self.config, "TABLE_AGG_TOPK", 20)
        scope = search_results[:top_k] if top_k and 0 < top_k < len(search_results) else search_results
        parent_ids = set()
        local_tables, local_keys, source_tables = {}, {}, {}
        validator = getattr(self, "citation_validator", None) or CitationValidator(
            corpus_root=getattr(self.config, "CITATION_CORPUS_ROOT", None),
        )

        def table_key(payload: Dict[str, Any]) -> Tuple[Any, str, str]:
            return (
                payload.get("parent_id"), str(payload.get("source") or ""),
                str(payload.get("table_id") or ""),
            )

        row_indices_map = {}  # parent_id -> 列表，记录在 search_results 中出现的位置
        for i, res in enumerate(scope):
            payload = res["payload"]
            if payload.get("table_evidence"):
                continue
            source = str(payload.get("source") or "")
            binding = payload.get("source_table_binding")
            recovered = {"content": payload["content"], "binding": binding} if binding else None
            if str(payload.get("parent_id") or "").endswith("_tables") and not payload.get("table_id"):
                if source not in source_tables:
                    document = read_unique_source(source, validator)
                    source_tables[source] = parse_source_tables(document) if document else []
                recovered = recovered or recover_legacy_parent(payload, source_tables[source], max_table_len)
                if recovered is None:
                    continue
            if recovered is not None:
                binding = recovered["binding"]
                key = ("original", source, binding["source_text_sha256"], binding["table_index"])
                if key not in local_tables or binding["method"] == "original_weekly_ranking_cells":
                    local_tables[key] = {
                        "text": recovered["content"], "paper_path": source,
                        "source_table_binding": binding,
                    }
                elif local_tables[key]["source_table_binding"]["method"] == "unique_original_table_row":
                    anchor = str(payload.get("content") or "")
                    if anchor not in local_tables[key]["text"].splitlines():
                        merged = anchor + "\n" + local_tables[key]["text"]
                        if len(merged) > max_table_len:
                            continue
                        local_tables[key]["text"] = merged
                local_keys[i] = key
                continue
            if payload.get("is_table_row") and payload.get("parent_id"):
                pid = table_key(payload)
                parent_ids.add(pid)
                if pid not in row_indices_map:
                    row_indices_map[pid] = []
                row_indices_map[pid].append(i)

        if not parent_ids and not local_tables:
            return candidate_docs, search_results, table_metadata, {}  # 无表格行，直接返回原样（空 index_map）

        # 从 Qdrant 中按 parent_id 拉取所有子块（内存缓存 + 并发 scroll，降低重复/多父表耗时）
        aggregated_tables = {key: value["text"] for key, value in local_tables.items()}
        table_metadata.update({
            key: {name: value for name, value in table.items() if name != "text"}
            for key, table in local_tables.items()
        })
        with self._table_agg_lock:
            cached = {pid: val for pid, val in self._table_agg_cache.items() if pid in parent_ids}
        miss_ids = [pid for pid in parent_ids if pid not in cached]

        def _scroll_table(key: Tuple[Any, str, str]) -> Optional[Dict[str, str]]:
            pid, source, table_id = key
            conditions = [
                self.qdrant_client.models.FieldCondition(
                    key="parent_id", match=self.qdrant_client.models.MatchValue(value=pid),
                )
            ]
            for field_name, value in (("source", source), ("table_id", table_id)):
                if value:
                    conditions.append(self.qdrant_client.models.FieldCondition(
                        key=field_name, match=self.qdrant_client.models.MatchValue(value=value),
                    ))
            points, offset, seen_offsets = [], None, set()
            while True:
                options = {"offset": offset} if offset is not None else {}
                batch, next_offset = self.qdrant_client.client.scroll(
                    collection_name=self.config.QDRANT_COLLECTION_NAME,
                    scroll_filter=self.qdrant_client.models.Filter(must=conditions),
                    limit=200, with_payload=True, with_vectors=False, **options,
                )
                points.extend(batch)
                if next_offset is None:
                    break
                if str(next_offset) in seen_offsets:
                    logger.warning("父表分页游标重复，保留原候选，不使用不完整父表")
                    return None
                seen_offsets.add(str(next_offset))
                offset = next_offset
            points = [
                point for point in points
                if point.payload.get("parent_id") == pid
                and (not source or point.payload.get("source") == source)
                and (not table_id or point.payload.get("table_id") == table_id)
            ]
            if not points:
                return None
            # 按 row_index 排序
            sorted_points = sorted(points, key=lambda p: p.payload.get("row_index", 0))
            table_text = "\n".join([p.payload["content"] for p in sorted_points])
            if len(table_text) > max_table_len:
                table_text = table_text[:max_table_len] + "\n...(表格内容过长，已截断)"
            sources = list(set(p.payload.get("source", "") for p in points))
            return {
                "text": table_text,
                "paper_path": "; ".join(sources) if sources else "聚合表格/多源",
            }

        if miss_ids:
            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = [executor.submit(copy_context().run, _scroll_table, pid) for pid in miss_ids]
                for pid, future in zip(miss_ids, futures):
                    table = future.result()
                    if table is None:
                        continue
                    aggregated_tables[pid] = table["text"]
                    table_metadata[pid] = {"paper_path": table["paper_path"]}
            with self._table_agg_lock:
                self._table_agg_cache.update(
                    {pid: {"text": aggregated_tables[pid], "paper_path": table_metadata[pid]["paper_path"]} for pid in miss_ids if pid in aggregated_tables}
                )
                if len(self._table_agg_cache) > 5000:
                    self._table_agg_cache.clear()
        for pid, val in cached.items():
            aggregated_tables[pid] = val["text"]
            table_metadata[pid] = {"paper_path": val["paper_path"]}

        # 构建新的候选文档列表：用聚合后的表格替换原有的零散行。
        # index_map 记录 新候选位置 -> 原始 search_results 索引，供引用构建/文件多样性对齐（聚合后两列表索引不再一一对应）
        new_candidate_docs = []
        used_parents = set()
        aggregated_meta = {}
        index_map: Dict[int, int] = {}
        for i, doc in enumerate(candidate_docs):
            payload = search_results[i]["payload"]
            pid = local_keys.get(i, table_key(payload))
            if pid and pid in aggregated_tables:
                if pid not in used_parents:
                    new_idx = len(new_candidate_docs)
                    new_candidate_docs.append(aggregated_tables[pid])
                    aggregated_meta[new_idx] = table_metadata[pid]  # 保存元数据
                    index_map[new_idx] = i
                    used_parents.add(pid)
                # 已添加过聚合表格，跳过当前行
            else:
                new_idx = len(new_candidate_docs)
                new_candidate_docs.append(doc)
                index_map[new_idx] = i

        return new_candidate_docs, search_results, aggregated_meta, index_map

    def _validate_retrieval_candidate(self) -> None:
        """在外部调用前拒绝未覆盖的候选模式，默认配置不改变原链路。"""
        mode = getattr(self.config, "TABLE_RERANK_REPRESENTATION", "current")
        exact = getattr(self.config, "VECTOR_SEARCH_EXACT", False)
        delivery = (
            getattr(self.config, "TABLE_REQUIRED_FACTS_ENABLED", False)
            or getattr(self.config, "TABLE_QUERY_ROWS_ENABLED", False)
        )
        if mode not in {"current", "header_and_hit_row", "whole_table"}:
            raise ValueError("unknown_table_rerank_representation")
        if (exact or mode != "current" or delivery) and getattr(self, "use_langchain_chain", False):
            raise ValueError("retrieval_candidate_requires_product_handwritten_pipeline")
        if delivery and getattr(self.config, "ADAPTIVE_EVIDENCE_ENABLED", False):
            raise ValueError("table_delivery_candidate_not_validated_with_adaptive_evidence")
        if getattr(self.config, "TABLE_QUERY_ROWS_ENABLED", False):
            if not getattr(self.config, "TABLE_EVIDENCE_REPAIR_ENABLED", True):
                raise ValueError("table_query_rows_requires_table_evidence_repair")
            if any(
                type(value) is not int or value <= 0 for value in (
                    getattr(self.config, "TABLE_QUERY_ROWS_MAX_ADDED_CHARS", 2000),
                    getattr(self.config, "TABLE_QUERY_ROWS_TOTAL_ADDED_CHARS", 6000),
                    getattr(self.config, "TABLE_QUERY_ROWS_MAX_CONTEXT_CHARS", 20000),
                )
            ):
                raise ValueError("invalid_table_delivery_budget")
        if exact and getattr(self, "use_langchain_retriever", False) and not getattr(self, "use_hybrid_retriever", False):
            raise ValueError("exact_search_requires_handwritten_vector_retriever")
        if mode != "current" and (
            getattr(self.config, "RERANK_MODEL", "") != "qwen3-rerank"
            or not 0 < getattr(self.config, "TABLE_RERANK_DOCUMENT_BYTES", 3800) <= 3800
            or not 0 < getattr(self.config, "TABLE_RERANK_REQUEST_BYTES", 110000) <= 110000
        ):
            raise ValueError("invalid_table_rerank_candidate_configuration")

    def _restore_candidate_table_evidence(
        self, hits: List[Dict[str, Any]], question: str = "",
    ) -> List[Dict[str, Any]]:
        """为候选旧表行补齐唯一原表上下文，复用可溯源读取且不改索引。"""
        if not getattr(self.config, "TABLE_EVIDENCE_REPAIR_ENABLED", True):
            return hits
        validator = getattr(self, "citation_validator", None) or CitationValidator(
            corpus_root=getattr(self.config, "CITATION_CORPUS_ROOT", None),
        )
        return restore_table_evidence(
            hits, lambda source: read_unique_source(source, validator),
            question=question if getattr(self.config, "EVIDENCE_SELECTION_ENABLED", True) else "",
            include_rerank_table=getattr(self.config, "TABLE_RERANK_REPRESENTATION", "current") != "current",
        )

    def _select_evidence(
        self, question: str, ranked: List[Dict[str, Any]],
        hits: List[Dict[str, Any]], documents: List[str],
        metadata: Dict[int, Dict[str, Any]], mapping: Dict[int, int],
        rerank_contexts: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """按实际候选正文选择证据，并将原始分数与选择理由写入请求Trace。"""
        candidates = []
        for index, document in enumerate(documents):
            original = hits[mapping.get(index, index) if mapping else index]
            candidates.append({
                **original, "payload": {
                    **original["payload"], **metadata.get(index, {}), "content": document,
                },
            })
        refine = getattr(self.config, "EVIDENCE_SELECTION_ENABLED", True)
        limit = self.config.RERANK_TOP_N
        context_limit = getattr(self.config, "GENERATOR_CONTEXT_TOP_N", 10)
        if context_limit and context_limit > 0:
            limit = min(limit, context_limit)
        selected = select_query_evidence(
            question, ranked, candidates, limit, self.config.RERANK_MAX_PER_FILE,
            refine=refine, min_score=getattr(self.config, "EVIDENCE_MIN_RERANK_SCORE", None),
            required_facts=getattr(self.config, "TABLE_REQUIRED_FACTS_ENABLED", False),
        )
        trace = get_trace()
        if trace is not None:
            scores = {item["index"]: item.get("relevance_score") for item in ranked}
            selected_by_index = {item["index"]: item for item in selected}
            trace.extra.setdefault("evidence_selection_runs", []).append({
                "query_sha256": hashlib.sha256(question.encode("utf-8")).hexdigest(),
                "refine_enabled": refine,
                "required_facts_enabled": getattr(self.config, "TABLE_REQUIRED_FACTS_ENABLED", False),
                "selection_phase": "adaptive_input_priority" if getattr(self.config, "ADAPTIVE_EVIDENCE_ENABLED", False) else "generation_candidates",
                "min_score": getattr(self.config, "EVIDENCE_MIN_RERANK_SCORE", None),
                "context_limit": limit,
                "candidates": [
                    {
                        "index": index,
                        "source": candidate["payload"].get("source") or candidate["payload"].get("paper_path"),
                        "content_sha256": hashlib.sha256(documents[index].encode("utf-8")).hexdigest(),
                        "rerank_input_sha256": (
                            hashlib.sha256(rerank_contexts[index].encode("utf-8")).hexdigest()
                            if rerank_contexts is not None else None
                        ),
                        "reranked": index in scores, "relevance_score": scores.get(index),
                        "selected": index in selected_by_index,
                        "selection_reason": selected_by_index.get(index, {}).get("evidence_selection", "rerank") if index in selected_by_index else evidence_filter_reason(question, candidate["payload"]) or "not_selected",
                        "covered_requirements": selected_by_index.get(index, {}).get("covered_requirements", []),
                        "source_table_binding": candidate["payload"].get("source_table_binding"),
                    } for index, candidate in enumerate(candidates)
                ],
            })
        return selected

    def _project_selected_table_rows(
        self, question: str, hits: List[Dict[str, Any]], documents: List[str],
        metadata: Dict[int, Dict[str, Any]], mapping: Dict[int, int],
        ranked: List[Dict[str, Any]],
    ) -> Tuple[List[str], Dict[int, Dict[str, Any]]]:
        """仅为已选材料投影显式所问的同表原始行，保持精排输入与来源绑定不变。"""
        if not getattr(self.config, "TABLE_QUERY_ROWS_ENABLED", False):
            return documents, metadata
        payloads = [
            {**hits[mapping.get(index, index)]["payload"], **metadata.get(index, {})}
            for index in range(len(documents))
        ]
        validator = getattr(self, "citation_validator", None) or CitationValidator(
            corpus_root=getattr(self.config, "CITATION_CORPUS_ROOT", None),
        )
        projected, overrides, audit = project_selected_rows(
            question, documents, payloads, [item["index"] for item in ranked],
            lambda source: read_unique_source(source, validator),
            max_added_chars=getattr(self.config, "TABLE_QUERY_ROWS_MAX_ADDED_CHARS", 2000),
            total_added_chars=getattr(self.config, "TABLE_QUERY_ROWS_TOTAL_ADDED_CHARS", 6000),
            max_context_chars=getattr(self.config, "TABLE_QUERY_ROWS_MAX_CONTEXT_CHARS", 20000),
        )
        updated_metadata = dict(metadata)
        for index, override in overrides.items():
            updated_metadata[index] = {**metadata.get(index, {}), **override}
        trace = get_trace()
        if trace is not None:
            trace.extra.setdefault("table_delivery_runs", []).append({
                "query_sha256": hashlib.sha256(question.encode("utf-8")).hexdigest(), **audit,
            })
        return projected, updated_metadata

    def _build_candidate_contexts(
        self,
        search_results: List[Dict[str, Any]],
        candidate_docs: List[str],
        aggregated_meta: Dict[int, Dict[str, Any]],
        agg_index_map: Dict[int, int],
        *,
        for_rerank: bool = False,
        question: str = "",
    ) -> List[str]:
        """按候选索引拼“元数据 + 正文”，供生成使用。

        精排与生成共用带主体和来源的上下文；引用内容仍取candidate_docs原文，
        避免表行缺少公司名而在精排阶段丢失主体。
        """
        contexts: List[str] = []
        payloads: List[Dict[str, Any]] = []
        for i, doc in enumerate(candidate_docs):
            if agg_index_map and i in agg_index_map:
                original = search_results[agg_index_map[i]]["payload"]
            elif i < len(search_results):
                original = search_results[i]["payload"]
            else:
                original = {}
            payload = dict(original)
            if aggregated_meta and i in aggregated_meta:
                payload.update(aggregated_meta[i])
            payloads.append(payload)
            ranking_text = (payload.get("table_evidence") or {}).get("rerank_content")
            contexts.append(build_evidence_context(
                ranking_text if for_rerank and ranking_text else doc, payload,
            ))
        mode = getattr(self.config, "TABLE_RERANK_REPRESENTATION", "current")
        if for_rerank and mode != "current":
            if getattr(self.config, "RERANK_MODEL", "") != "qwen3-rerank":
                raise ValueError("table_rerank_candidate_requires_qwen3_rerank")
            contexts, audit = build_table_rerank_contexts(
                question, candidate_docs, payloads, mode=mode,
                document_byte_limit=getattr(self.config, "TABLE_RERANK_DOCUMENT_BYTES", 3800),
                request_byte_limit=getattr(self.config, "TABLE_RERANK_REQUEST_BYTES", 110000),
                top_n=self.config.RERANK_TOP_N * self.config.RERANK_OVERSAMPLE,
            )
            trace = get_trace()
            if trace is not None:
                trace.extra.setdefault("table_rerank_representation_runs", []).append(audit)
        return contexts

    def _judge_adaptive_evidence(self, request: Dict[str, Any], timeout: float) -> str:
        """单次判定调用，禁用SDK自动重试；usage独立记录，不覆盖答案生成用量。"""
        model = getattr(self.config, "ADAPTIVE_EVIDENCE_MODEL", "qwen-flash")
        client = self.llm_generator.client.with_options(max_retries=0, timeout=max(0.01, timeout))
        response = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": evidence_prompt(request)}],
            temperature=0, max_tokens=getattr(self.config, "ADAPTIVE_EVIDENCE_MAX_OUTPUT_TOKENS", 1536),
            extra_body={"enable_thinking": False},
        )
        trace = get_trace()
        if trace is not None:
            usage = getattr(response, "usage", None)
            trace.extra.setdefault("adaptive_evidence_judge_usage", []).append({
                "model": model,
                "usage": usage.model_dump() if hasattr(usage, "model_dump") else usage if isinstance(usage, dict) else None,
            })
        return response.choices[0].message.content or ""

    def _adaptive_candidate_evidence(
        self, question: str, hits: List[Dict[str, Any]], documents: List[str],
        metadata: Dict[int, Dict[str, Any]], mapping: Dict[int, int],
        ranked: List[Dict[str, Any]], filters: QueryFilters,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """把原候选和表头绑定接入按需闭环；补查复用原题主体与来源限制。"""
        candidates = []
        for index, document in enumerate(documents):
            original = hits[mapping.get(index, index) if mapping else index]
            payload = {**original["payload"], **metadata.get(index, {}), "content": document}
            if metadata.get(index, {}).get("paper_path"):
                payload["source"] = metadata[index]["paper_path"]
            candidates.append({**original, "payload": payload})

        def prepare(query: str, recalled: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            cleaned = prepare_evidence_hits(recalled)
            scoped = explicit_report_indices(query, cleaned)
            if scoped is not None:
                cleaned = [cleaned[index] for index in scoped]
            if getattr(self.config, "ROW_GATE_ENABLED", False):
                cleaned, _ = apply_row_gate(
                    cleaned, known_names=self._get_stock_vocabulary(),
                    max_chars=getattr(self.config, "ROW_GATE_MAX_CHARS", 200),
                )
            cleaned, _ = self._gate_query_entities(query, cleaned, filters)
            if getattr(self.config, "BOILERPLATE_STRIP_ENABLED", False):
                cleaned = [hit for hit in cleaned if hit["payload"].get("chunk_type") != "boilerplate"]
            cleaned = self._restore_revenue_growth_rows(query, cleaned)
            cleaned = self._restore_weekly_table_rows(query, cleaned)
            return self._restore_candidate_table_evidence(cleaned)

        budget = EvidenceBudget(
            max_rounds=getattr(self.config, "ADAPTIVE_EVIDENCE_MAX_ROUNDS", 1),
            max_candidates=getattr(self.config, "ADAPTIVE_EVIDENCE_MAX_CANDIDATES", 100),
            max_input_chars=getattr(self.config, "ADAPTIVE_EVIDENCE_MAX_INPUT_CHARS", 48000),
            max_candidate_chars=getattr(self.config, "ADAPTIVE_EVIDENCE_MAX_CANDIDATE_CHARS", 4000),
            max_context_chars=getattr(self.config, "ADAPTIVE_EVIDENCE_MAX_CONTEXT_CHARS", 20000),
            max_seconds=getattr(self.config, "ADAPTIVE_EVIDENCE_MAX_SECONDS", 90),
            top_k=self.config.RETRIEVAL_K,
            top_n=min(self.config.RERANK_TOP_N, getattr(self.config, "GENERATOR_CONTEXT_TOP_N", 10) or self.config.RERANK_TOP_N),
        )
        retriever = AdaptiveEvidenceRetriever(
            self._get_retriever(), self.reranker, self._judge_adaptive_evidence, budget, prepare,
            rerank_contexts=(
                lambda query, recalled: self._build_candidate_contexts(
                    recalled, [hit["payload"]["content"] for hit in recalled], {}, {},
                    for_rerank=True, question=query,
                )
            ) if getattr(self.config, "TABLE_RERANK_REPRESENTATION", "current") != "current" else None,
        )
        selected = retriever.select(question, candidates, ranked)
        trace = get_trace()
        if trace is not None:
            trace.extra.setdefault("adaptive_evidence_runs", []).append(retriever.report)
        return selected, retriever.report
    
    def _generate_summaries(self, texts: List[str], batch_size: int = 20) -> List[str]:
        """
        批量生成文本摘要。对于空文本或过短文本，直接返回原文前50字。
        使用 qwen-flash 模型以降低成本（D4：原 qwen-turbo 恒 429）。
        """
        summaries = []
        # 分批调用 API
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            batch_summaries = []
            for text in batch:
                if not text or len(text) < 100:
                    # 文本过短，直接截取
                    batch_summaries.append(text[:100] + ("..." if len(text) > 100 else ""))
                    continue

                prompt = SUMMARY_PROMPT_TEMPLATE.format(text=text)

                try:
                    response = _chat_create_with_retry(
                        self.llm_generator.client,
                        model="qwen-flash",
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.3,
                        max_tokens=80
                    )
                    summary = response.choices[0].message.content.strip()
                    batch_summaries.append(summary)
                except Exception as e:
                    logger.warning("摘要生成失败，回退截断（error_type=%s）", type(e).__name__)
                    batch_summaries.append(text[:100] + "...")
            summaries.extend(batch_summaries)
            # 避免请求过快
            time.sleep(0.5)
        return summaries

    def build_index(self, force_rebuild: bool = False) -> None:
        """
        构建向量索引

        步骤：加载并核对来源 → 分块 → 生成Embedding → 清理旧集合（重建时）→ 存入Qdrant

        Args:
            force_rebuild: 是否强制重建（清空已有数据）
        """
        # 1. 加载个股研报
        stock_docs = load_markdown_documents(
            self.config.MARKDOWN_DIR,
            excel_metadata_path=self.config.EXCEL_METADATA_PATH
        )
        # 加载行业研报
        industry_docs = load_industry_documents(
            self.config.INDUSTRY_MARKDOWN_DIR,
            excel_metadata_path=self.config.INDUSTRY_EXCEL_PATH
        )
        all_docs = stock_docs + industry_docs
        logger.info(f"总计加载 {len(all_docs)} 篇研报（个股 {len(stock_docs)}，行业 {len(industry_docs)}）")
        if not all_docs:
            logger.error("未找到任何Markdown文档，请检查路径")
            return
        if force_rebuild:
            coverage = validate_rebuild_coverage(self.qdrant_client.scroll_all(), all_docs)
            logger.info("重建来源覆盖检查通过：%s", coverage)

        # 2. 分块
        chunks = split_documents(
            all_docs,
            chunk_size=self.config.CHUNK_SIZE,
            chunk_overlap=self.config.CHUNK_OVERLAP,
            min_chars=self.config.CHUNK_MIN_CHARS,
            table_mode=self.config.TABLE_CHUNK_MODE,
            table_slice_rows=self.config.TABLE_SLICE_ROWS,
            table_slice_max_chars=getattr(self.config, "TABLE_SLICE_MAX_CHARS", 0),
            strip_boilerplate=getattr(self.config, "BOILERPLATE_STRIP_ENABLED", False),
            row_fact_mode=getattr(self.config, "TABLE_ROW_FACT_MODE", "off"),
        )
        if not chunks:
            raise ValueError("没有有效分块，保留现有索引")
        # ----- 为非表格行生成摘要 -----
        non_table_texts = []
        non_table_indices = []
        for idx, chunk in enumerate(chunks):
            if (not chunk["metadata"].get("is_table_row", False)
                    and chunk["metadata"].get("chunk_type") not in ("table", "row_fact", "boilerplate")):
                non_table_texts.append(chunk["content"])
                non_table_indices.append(idx)

        if non_table_texts:
            logger.info(f"开始为 {len(non_table_texts)} 个文本块生成摘要...")
            summaries = self._generate_summaries(non_table_texts)
            for idx, summary in zip(non_table_indices, summaries):
                chunks[idx]["metadata"]["summary"] = summary
            logger.info("摘要生成完成。")

        # 3. 生成Embedding
        texts = [chunk["content"] for chunk in chunks]
        embeddings = self.embedding_client.generate_embeddings(texts, text_type="document")
        if len(embeddings) != len(chunks):
            raise ValueError("Embedding数量与分块不一致，保留现有索引")

        # 4. 构建payload（包含文本和元数据）
        payloads = []
        for chunk, embedding in zip(chunks, embeddings):
            payload = {
                "content": chunk["content"],
                **chunk["metadata"]
            }
            payloads.append(payload)

        # 5. 存入Qdrant
        if force_rebuild:
            logger.warning("来源与Embedding准备完成，开始替换现有索引")
            self.qdrant_client.clear_collection()
        self.qdrant_client.insert_vectors(embeddings, payloads)

        logger.info("索引构建完成！")
    
    def add_new_documents(self, new_doc_contents: List[Dict[str, str]],
                          excel_metadata_path: Optional[str] = None) -> None:
        """
        将一批新文档增量插入向量数据库。
        new_doc_contents 结构: [{"content": "...", "metadata": {...}}, ...]
        """
        if not new_doc_contents:
            logger.info("没有需要插入的新文档")
            return

        # 1. 元数据匹配（如果提供了Excel）
        if excel_metadata_path:
            metadata_dict = load_excel_metadata_by_title(excel_metadata_path)
            for doc in new_doc_contents:
                title = doc["metadata"].get("title", "")
                matched = get_best_metadata_for_title(title, metadata_dict)
                if matched:
                    doc["metadata"].update(matched)

        # 2. 分块
        chunks = split_documents(
            new_doc_contents,
            chunk_size=self.config.CHUNK_SIZE,
            chunk_overlap=self.config.CHUNK_OVERLAP,
            min_chars=self.config.CHUNK_MIN_CHARS,
            table_mode=self.config.TABLE_CHUNK_MODE,
            table_slice_rows=self.config.TABLE_SLICE_ROWS,
            table_slice_max_chars=getattr(self.config, "TABLE_SLICE_MAX_CHARS", 0),
            strip_boilerplate=getattr(self.config, "BOILERPLATE_STRIP_ENABLED", False),
            row_fact_mode=getattr(self.config, "TABLE_ROW_FACT_MODE", "off"),
        )

        if not chunks:
            logger.info("分块后无有效数据，跳过插入")
            return

        # 3. 为非表格块生成摘要（与 build_index 行为一致）
        non_table_texts, non_table_indices = [], []
        for idx, chunk in enumerate(chunks):
            if (not chunk["metadata"].get("is_table_row", False)
                    and chunk["metadata"].get("chunk_type") not in ("table", "row_fact", "boilerplate")):
                non_table_texts.append(chunk["content"])
                non_table_indices.append(idx)
        if non_table_texts:
            summaries = self._generate_summaries(non_table_texts)
            for idx, summary in zip(non_table_indices, summaries):
                chunks[idx]["metadata"]["summary"] = summary

        # 4. Embedding
        texts = [chunk["content"] for chunk in chunks]
        embeddings = self.embedding_client.generate_embeddings(texts, text_type="document")

        # 5. 构建payload并插入（自动生成不重复ID）
        payloads = []
        for chunk in chunks:
            payload = {"content": chunk["content"], **chunk["metadata"]}
            payloads.append(payload)

        self.qdrant_client.insert_vectors(embeddings, payloads)
        logger.info(f"增量插入完成，新增 {len(embeddings)} 个向量")

    def add_new_stock_reports(self, directory: Optional[str] = None) -> None:
        """
        增量插入个股研报。默认使用 config.NEW_STOCK_DIR，
        也可临时传入 directory 覆盖。
        """
        target_dir = directory or self.config.NEW_STOCK_DIR
        if not target_dir:
            logger.warning("未指定个股研报目录 (NEW_STOCK_DIR 为空)，跳过增量插入")
            return
        if not Path(target_dir).exists():
            logger.error(f"个股研报目录不存在: {target_dir}")
            return
        logger.info(f"开始增量插入个股研报，目录: {target_dir}")
        new_docs = load_markdown_documents(target_dir, self.config.EXCEL_METADATA_PATH)
        self.add_new_documents(new_docs, self.config.EXCEL_METADATA_PATH)

    def add_new_industry_reports(self, directory: Optional[str] = None) -> None:
        """
        增量插入行业研报。默认使用 config.NEW_INDUSTRY_DIR，
        也可临时传入 directory 覆盖。
        """
        target_dir = directory or self.config.NEW_INDUSTRY_DIR
        if not target_dir:
            logger.warning("未指定行业研报目录 (NEW_INDUSTRY_DIR 为空)，跳过增量插入")
            return
        if not Path(target_dir).exists():
            logger.error(f"行业研报目录不存在: {target_dir}")
            return
        logger.info(f"开始增量插入行业研报，目录: {target_dir}")
        new_docs = load_industry_documents(target_dir, self.config.INDUSTRY_EXCEL_PATH)
        self.add_new_documents(new_docs, self.config.INDUSTRY_EXCEL_PATH)
    
    def _extract_image_title_with_llm(self, text: str) -> str:
        """
        使用 LLM 判断文本块中是否包含图片，并返回图片的标题/说明。
        如果没有图片或无法提取，返回空字符串。
        """
        # 快速检查：文本中是否包含 ![]( 标记
        if '![]' not in text:
            return ""

        cache_key = hashlib.md5(text[:4000].encode("utf-8")).hexdigest()
        with self._img_title_lock:
            if cache_key in self._img_title_cache:
                return self._img_title_cache[cache_key]

        prompt = IMAGE_DETECT_PROMPT_TEMPLATE.format(text=text[:4000])
        try:
            response = self.llm_generator.client.chat.completions.create(
                model="qwen-flash",  # 轻量模型，速度快
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=128
            )
            title = response.choices[0].message.content.strip()
            if title == "无图片" or not title:
                return ""
            with self._img_title_lock:
                self._img_title_cache[cache_key] = title
            return title
        except Exception as e:
            logger.warning("LLM 提取图片标题失败（error_type=%s）", type(e).__name__)
            return ""

    def _build_reference_for_doc(self, idx: int, search_results: List[Dict], candidate_docs: List[str], aggregated_meta: Dict[int, Dict[str, Any]] = None, index_map: Optional[Dict[int, int]] = None) -> Dict[str, Any]:
        """根据候选文档索引构建引用条目，提取图表标题作为 paper_image。

        idx 是聚合后候选列表的位置；index_map（聚合返回）负责回映射到原始 search_results 索引，
        避免聚合导致 paper_path/摘要取错文件。

        text 是引用片段（非表格块默认该块前 200 字），并附 chunk_index / chunk_total /
        text_total / text_truncated，供前端如实标注片段来源位置与截断情况；
        full_text 是该块**原文全文**（= text_total 对应的字符串，即喂给生成阶段的同一条
        上下文；表格聚合块由多条表格行拼接而成，当前语料为纯文本 ``表头: 值; ...``），
        用于评测 / 人工复核的同口径材料与 claim 级证据定位。
        """
        orig_idx = index_map.get(idx, idx) if index_map else idx
        chunk_index: Optional[int] = None
        chunk_total: Optional[int] = None
        payload: Dict[str, Any] = {}
        chunk_type = "text"
        if aggregated_meta and idx in aggregated_meta and "paper_path" in aggregated_meta[idx]:
            meta = aggregated_meta[idx]
            if orig_idx < len(search_results):
                payload = search_results[orig_idx]["payload"]
            paper_path = meta.get("paper_path", "聚合表格/多源")
            full_text = candidate_docs[idx]
            chunk_type = "table"
            # 聚合表格：转纯文本作为引用内容，避免"查看原文"只有占位文案
            summary_text = _table_html_to_text(full_text)
            if len(summary_text) > 1200:
                summary_text = summary_text[:1200] + "\n...(表格内容过长，已截断)" 
        elif orig_idx < len(search_results):
            payload = search_results[orig_idx]["payload"]
            paper_path = payload.get("source", "")
            chunk_index = payload.get("chunk_index")
            chunk_total = payload.get("chunk_total")
            chunk_type = _resolve_chunk_type(payload)
            full_text = candidate_docs[idx] if idx < len(candidate_docs) else payload.get("content", "")
            summary_text = full_text[:1200] if payload.get("source_table_binding") else full_text[:200]
        else:
            paper_path = "未知来源"
            full_text = candidate_docs[idx] if idx < len(candidate_docs) else ""
            summary_text = full_text[:200]

        # 图文分离：只有块内真的含图片标记（![](）时才提取图表标题；
        # 表格块不挂图表标题，避免把图表数据展示在表格/纯文本引用卡片下。
        paper_image = ""
        if chunk_type != "table" and "![]" in full_text:
            chart_pattern = r'图表\s*\d+\s*[：:]\s*[^\n]+'
            match = re.search(chart_pattern, full_text)
            if match:
                paper_image = match.group(0).strip()
            if not paper_image:
                paper_image = self._extract_image_title_with_llm(full_text)

        markdown, markdown_truncated = _table_text_to_markdown(full_text) if chunk_type == "table" else ("", False)

        # 引用片段口径：text 是该块内容的截断片段（非表格块默认前 200 字），
        # 前端据 text_total / text_truncated 标注「第 i/j 块 · 前 N 字 / 共 M 字」，避免被误读为完整原文
        text_total = len(full_text)
        text_truncated = len(summary_text) < text_total

        # 表格占位符（研报 md 中的 [TABLE_PLACEHOLDER_N] / [表格_N]）在引文中无内容，
        # 替换为明确提示，避免"查看原文"只看到占位符（表格行引用已由聚合逻辑补充内容）
        summary_text = re.sub(
            r"\[TABLE_PLACEHOLDER_\d+\]|\[表格_\d+\]",
            "[表格数据详见研报原文，此处省略]",
            summary_text,
        )

        ref = {
            "paper_path": paper_path,
            "text": summary_text,
            "paper_image": paper_image,
            "chunk_type": chunk_type,
            "markdown": markdown,
            "markdown_truncated": markdown_truncated,
            "chunk_index": chunk_index,
            "chunk_total": chunk_total,
            "text_total": text_total,
            "text_truncated": text_truncated,
        }
        if payload.get("generated_description_removed"):
            ref["generated_description_removed"] = True
        binding = (aggregated_meta or {}).get(idx, {}).get("source_table_binding") or payload.get("source_table_binding")
        if binding:
            ref["source_table_binding"] = dict(binding)
        evidence = (aggregated_meta or {}).get(idx, {}).get("table_evidence") or payload.get("table_evidence")
        if evidence:
            ref["table_excerpt"] = {
                key: value for key, value in evidence.items()
                if key not in {"parent_markdown", "original_row", "rerank_content", "rerank_table"}
            }
            ref["parent_markdown"] = evidence["parent_markdown"]
        if chunk_type != "table" and payload:
            from tools.research_scope import build_report_scope_material

            scope_material = build_report_scope_material(full_text, payload)
            if scope_material:
                ref["report_scope_material"] = scope_material
        # 引用全文默认不进 API payload（体积约 8 倍）；评测 / 人工复核用
        # CITATION_FULL_TEXT_IN_PAYLOAD=1 开启（口径见 tools/claim_evidence_locator.py）
        attach_full_text(ref, full_text)
        # 私有暂存：仅供 claim 级定位（_annotate_reference_claims）使用，定位后立即 pop，
        # 绝不随 payload 返回；引用全文是否进响应体只由上面的开关决定
        ref["_full_text"] = full_text
        return ref
    
    def _annotate_reference_claims(self, result: Dict[str, Any], question: str = "") -> None:
        """给引用条目补 claim 级定位（产品层，与评测层共享 tools/claim_evidence_locator.py）。

        引用卡片原先只有「块级摘要」，看不出这条引用**支撑答案里的哪句话**。这里用与评测层
        完全相同的定位逻辑（数字 claim 走规则，窗口 / 单位变体 / SQL 容差口径一致），把答案里的
        数字断言逐条定位到引用原文，写成 ``ref["claims"]``：每项含断言原文、命中与未命中数字、
        证据片段（字符偏移 + 档位 + 分数）。

        定位材料取 ``_build_reference_for_doc`` 暂存的 ``_full_text``（块原文全文，定位后即 pop），
        因此**定位用的是全文**；引用全文是否进响应体仍由 ``CITATION_FULL_TEXT_IN_PAYLOAD`` 决定。

        Args:
            result: 形如 ``{"content": 答案, "references": [...]}``，就地写入 claims

        Returns:
            None
        """
        references = result.get("references") if isinstance(result, dict) else None
        if not references:
            return
        # 先取出全文并 pop 私有字段：无论定位是否成功，私有字段都不允许进入 payload
        materials: List[Dict[str, Any]] = []
        for ref in references:
            if not isinstance(ref, dict):
                materials.append({"full_text": ""})
                continue
            material = {
                    "paper_path": ref.get("paper_path", ""),
                    "chunk_index": ref.get("chunk_index"),
                    "is_sql_material": ref.get("is_sql_material", False),
                    "full_text": ref.pop("_full_text", "") or ref.get("full_text") or ref.get("text", ""),
                    "evidence_id": ref.get("evidence_id"),
                }
            if "_claim_answer_spans" in ref:
                material["answer_spans"] = ref.pop("_claim_answer_spans")
            materials.append(material)
        try:
            blocks = locate_claims_per_reference(str(result.get("content") or ""), materials, question=question)
        except Exception as e:  # noqa: BLE001
            logger.warning("claim 级引用定位失败（回退块级摘要，error_type=%s）", type(e).__name__)
            return
        for ref, ref_claims in zip(references, blocks):
            if isinstance(ref, dict):
                ref["claims"] = ref_claims
                ref["n_claims"] = len(ref_claims)

    def _load_conversation(self, user_id: str) -> ConversationState:
        """按 user_id 加载会话状态（优先持久化存储；缺失/过期回退新会话）"""
        if self.memory_store is not None:
            try:
                data = self.memory_store.get(user_id)
                if data:
                    state = ConversationState.from_dict(data)
                    if state.user_id == user_id:
                        return state
            except Exception as e:  # noqa: BLE001
                logger.warning("会话记忆加载失败（error_type=%s）", type(e).__name__)
        cached = runtime_for(self).load(user_id)
        return ConversationState.from_dict(cached) if cached else ConversationState(user_id=user_id)

    def _save_conversation(self, state: ConversationState) -> None:
        """持久化会话状态快照（按 user_id）"""
        if self.memory_store is None:
            runtime_for(self).save(state, self.config.MEMORY_TTL_SECONDS)
            return
        try:
            self.memory_store.set(state.user_id, state.to_dict(), ttl=self.config.MEMORY_TTL_SECONDS)
        except Exception as e:  # noqa: BLE001
            logger.warning("会话记忆保存失败（error_type=%s）", type(e).__name__)
            runtime_for(self).save(state, self.config.MEMORY_TTL_SECONDS)

    @conversation_turn
    def reset_conversation(self, user_id: str = "default") -> None:
        """清空指定用户的会话记忆（内存 + 持久化）"""
        for name in ("_langgraph_multi_planner", "_langgraph_planner"):
            planner = getattr(self, name, None)
            if planner is not None:
                planner.reset(user_id)
        runtime_for(self).delete(user_id)
        if self.memory_store is not None:
            try:
                self.memory_store.delete(user_id)
            except Exception as e:  # noqa: BLE001
                logger.warning("会话记忆删除失败（error_type=%s）", type(e).__name__)
        if self.conversation_state.user_id == user_id:
            self.conversation_state = ConversationState(user_id=user_id)

    def _get_agent_planner(self) -> Any:
        """按配置返回 Agent 编排后端：handwritten=自研循环（默认）/ langgraph=StateGraph 版 / langgraph+multi-agent=多 Agent 协作（实验）。"""
        if getattr(self.config, "AGENT_PLANNER_BACKEND", "handwritten") == "langgraph":
            if getattr(self.config, "AGENT_LANGGRAPH_MULTI_AGENT", False):
                if self._langgraph_multi_planner is None:
                    from agents.langgraph_multi_agent import LangGraphMultiAgentPlanner

                    self._langgraph_multi_planner = LangGraphMultiAgentPlanner(
                        llm_client=self.llm_generator.client,
                        config=self.config,
                        rag_pipeline=self,
                    )
                return self._langgraph_multi_planner
            if self._langgraph_planner is None:
                from agents.langgraph_planner import LangGraphPlanner

                self._langgraph_planner = LangGraphPlanner(
                    llm_client=self.llm_generator.client,
                    config=self.config,
                    rag_pipeline=self,
                )
                logger.info("Agent 编排后端已切换为 LangGraph（实验）")
            return self._langgraph_planner
        return self.agent_planner

    @conversation_turn
    def agent_query(self, question: str, user_id: str = "default", verbose: bool = True, on_stage: Optional[Callable[[str], None]] = None, on_chunk: Optional[Callable[[str], None]] = None) -> dict:
        trace = get_trace()
        agent_started = time.perf_counter()
        original_question = question
        names = []
        # B-28 错字归一化（Agent 入口统一处理，覆盖 handwritten / langgraph 两后端）：
        # 在拆解前还原公司简称/指标错字（云白要→云南白药、资产负债绿→资产负债率 等），
        # 避免 supervisor 先改写错字导致后续无法纠回（C2011 根因）
        if question and question.strip():
            try:
                from tools.typo_normalizer import load_company_abbrs_from_config, normalize_question_typos  # noqa: PLC0415

                names = load_company_abbrs_from_config(self.config)
                norm_question, fixes = normalize_question_typos(question, names)
                if fixes:
                    logger.info("B-28 错字归一化(agent_query 入口)完成（fix_count=%d）", len(fixes))
                question = norm_question
            except Exception as exc:  # noqa: BLE001
                logger.warning("B-28 错字归一化跳过（不影响主流程，error_type=%s）", type(exc).__name__)
        # 按 user_id 加载会话（持久化存储优先；重启后跨进程恢复）
        state = self._load_conversation(user_id)
        self.conversation_state = state
        # 检查超时
        current_time = time.time()
        if current_time - state.last_active > self.config.CONVERSATION_TIMEOUT_SECONDS:
            state = ConversationState(user_id=user_id)
            self.conversation_state = state
            if verbose:
                print("[系统] 对话已超时，已开始新话题。")
        state.last_active = current_time

        from core.evidence_contracts import metric_scope_text

        # 仅用正向指标构建会话槽位；传给规划器的原文仍须保留排除条件。
        scope_text = metric_scope_text(question)
        effective_question, financial_context, clarification = resolve_financial_context(
            scope_text, state.financial_context, names,
            pending_question=state.pending_question,
        )
        if not clarification and effective_question.endswith(scope_text):
            # 独立的完整合并口径查数无需继承前缀，避免重复指标破坏唯一字段约束。
            from agents.source_routing import explicit_source_tasks

            if explicit_source_tasks(question, []) == [{"agent": "financial", "query": question}]:
                effective_question = question
            elif scope_text != question:
                effective_question = effective_question.removesuffix(scope_text) + question
        state.financial_context = financial_context

        from core.evidence_contracts import build_requirements, merge_clarification_requirements
        from memory.evidence_runtime import ContractObserver, contract_scope

        observer = None
        reliability_enabled = bool(getattr(self.config, "AGENT_RELIABILITY_ENABLED", False))
        if reliability_enabled or getattr(self.config, "AGENT_CONTRACT_SHADOW", False):
            try:
                contract = build_requirements(
                    original_question, state.evidence_contract, names,
                    turn=len(state.rounds) + 1,
                )
                if state.pending_question and not clarification and financial_context:
                    contract = merge_clarification_requirements(
                        original_question, effective_question, state.pending_question,
                        financial_context, state.evidence_contract, names,
                        turn=len(state.rounds) + 1,
                    )
                observer = ContractObserver(
                    contract, max(1, getattr(self.config, "AGENT_CONTRACT_MAX_FACTS", 100)),
                )
                if reliability_enabled:
                    from core.agent_reliability import ReliabilityObserver, active_requirements

                    observer = ReliabilityObserver(
                        active_requirements(contract, state.evidence_contract),
                        max(1, getattr(self.config, "AGENT_CONTRACT_MAX_FACTS", 100)),
                        max(1, getattr(self.config, "AGENT_RELIABILITY_MAX_SOURCE_CHARS", 100000)),
                    )
            except Exception as exc:
                logger.warning("需求影子契约初始化失败: %s", type(exc).__name__)
                if reliability_enabled:
                    raise RuntimeError("reliability_contract_initialization_failed") from exc
        if observer is None:
            state.evidence_contract = {}
            state.evidence_observation = {}

        # 意图清晰，执行真正的 Agent，并传入历史（后端：handwritten 自研默认 / langgraph 实验）
        if clarification:
            answer = {
                "content": clarification, "image": [], "references": [],
                "route_type": "financial", "needs_clarification": True,
            }
            state.pending_question = state.pending_question or question
            state.clarify_question = clarification
            state.status = ClarifyStatus.NEED_CLARIFY
        else:
            with contract_scope(observer):
                answer = self._get_agent_planner().execute(
                    user_query=effective_question,
                    history=state.history,
                    user_id=user_id,
                    verbose=verbose,
                    on_stage=on_stage,
                    on_chunk=None if reliability_enabled else on_chunk,
                )
            state.pending_question = None
            state.clarify_question = None
            state.status = ClarifyStatus.READY
        if observer is not None:
            try:
                state.evidence_contract = observer.contract
                state.evidence_observation = observer.report()
                if trace is not None:
                    trace.extra["agent_contract_shadow"] = {
                        "fact_count": len(observer.facts),
                        "missing_binding_count": len(state.evidence_observation["inspection"]["missing_bindings"]),
                        "error_count": len(observer.errors),
                    }
            except Exception as exc:
                logger.warning("影子契约收口失败: %s", type(exc).__name__)
        # answer 现在是字典
        if trace is not None:
            trace.record_stage("agent_total_ms", (time.perf_counter() - agent_started) * 1000.0)
            trace.extra["agent_backend"] = getattr(self.config, "AGENT_PLANNER_BACKEND", None)
            trace.extra["multi_agent"] = bool(getattr(self.config, "AGENT_LANGGRAPH_MULTI_AGENT", False))
        # claim 级引用定位：聚合答案与各子链路引用在此刻才齐备，就地补 ref["claims"]
        self._annotate_reference_claims(answer, question=effective_question)
        state.history.append({"role": "user", "content": question})
        state.history.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)})
        state.last_active = time.time()

        # 将本轮回答加入 rounds 列表
        state.rounds.append(answer)

        # 持久化会话快照（按 user_id）
        self._save_conversation(state)

        if reliability_enabled and on_chunk is not None:
            on_chunk(str(answer.get("content") or ""))
        return answer

    def get_accumulated_sql(self, user_id: str = "default") -> List[Dict[str, Any]]:
        """返回指定用户会话的所有sql语句"""
        if self.conversation_state.user_id == user_id:
            return self.conversation_state.sql
        # 当前会话不是该用户时，尝试从持久化存储恢复
        if self.memory_store is not None:
            try:
                data = self.memory_store.get(user_id)
                if data:
                    return ConversationState.from_dict(data).sql
            except Exception:  # noqa: BLE001
                pass
        return []
    
    @conversation_turn
    def conversational_query(self, user_input: str, user_id: str = "default", verbose: bool = True) -> Tuple[str, bool]:
        """
        执行一轮对话查询。
        返回: (回复内容, 是否已完成一次完整问答)
        """
        self._validate_retrieval_candidate()
        # B-28 错字归一化（Agent 入口统一处理，覆盖 handwritten / langgraph 两后端）：
        # 在拆解前还原公司简称/指标错字（云白要→云南白药、资产负债绿→资产负债率 等），
        # 避免 supervisor 先改写错字导致后续无法纠回（C2011 根因）
        if user_input and user_input.strip():
            try:
                from tools.typo_normalizer import load_company_abbrs_from_config, normalize_question_typos  # noqa: PLC0415

                names = load_company_abbrs_from_config(self.config)
                normalized_input, fixes = normalize_question_typos(user_input, names)
                if fixes:
                    logger.info("B-28 错字归一化(conversational_query 入口)完成（fix_count=%d）", len(fixes))
                user_input = normalized_input
            except Exception as exc:  # noqa: BLE001
                logger.warning("B-28 错字归一化跳过（不影响主流程，error_type=%s）", type(exc).__name__)
        # 按 user_id 加载会话（持久化存储优先；重启后跨进程恢复）
        state = self._load_conversation(user_id)
        self.conversation_state = state
        current_time = time.time()
        if current_time - state.last_active > self.config.CONVERSATION_TIMEOUT_SECONDS:  # 5分钟超时
            state = ConversationState(user_id=user_id)
            self.conversation_state = state
            if verbose:
                print("[系统] 对话已超时，已开始新话题。")
        state.last_active = current_time
        # 1. 更新历史
        self.conversation_state.history.append({"role": "user", "content": user_input})

        # 2. 解析过滤条件（传入历史，使LLM能理解代词指代）
        new_filters = self._parse_filters_with_llm(
            user_input,
            self.conversation_state.history[:-1]  # 除本轮外的历史
        )
        # 合并非空字段到状态中的filters
        for field in new_filters.__dataclass_fields__:
            value = getattr(new_filters, field)
            if value is not None:
                setattr(self.conversation_state.filters, field, value)

        # 3. 检查关键字段缺失
        missing = []
        if not self.conversation_state.filters.stock_name:
            missing.append("stock_name")
        # 可扩展：检查其他必填字段（如日期有时也关键）

        if missing:
            question = self._generate_clarify_question(missing)
            self.conversation_state.status = ClarifyStatus.NEED_CLARIFY
            self.conversation_state.clarify_question = question
            reply, template_id = build_suggest_missing(list(missing), clarify_question=question)
            _log_fallback(template_id, detail="clarify_missing_" + ",".join(missing))
            self.conversation_state.history.append({"role": "assistant", "content": reply})
            self._save_conversation(self.conversation_state)
            return reply, False  # 未结束，等待用户补充

        # 4. 信息充分，执行检索
        self.conversation_state.status = ClarifyStatus.READY
        if verbose:
            print(f"[过滤条件] {self.conversation_state.filters}")

        # 向量检索（软过滤：不硬过滤，召回后用元数据匹配得分重排，与 query() 保持一致） 
        search_results = prepare_evidence_hits(self._get_retriever().retrieve(user_input, query_filter=None))
        # 裸表行闸门（B-59 A，默认关）：先清掉「提到公司但不含指标词」的表格碎片，再做主体硬过滤
        if getattr(self.config, "ROW_GATE_ENABLED", False):
            search_results, row_meta = apply_row_gate(
                search_results,
                known_names=self._get_stock_vocabulary(),
                max_chars=getattr(self.config, "ROW_GATE_MAX_CHARS", 200),
            )
            if verbose:
                print(f"[裸表行闸门] 丢弃 {row_meta['dropped']}/{row_meta['n_in']} 条")
        search_results, gate_meta = self._gate_query_entities(
            user_input, search_results, new_filters, inherited=self.conversation_state.filters,
        )
        if verbose:
            print(f"[实体闸门] {gate_meta['reason']}")
        # 软约束：融合元数据匹配得分，重新排序
        alpha = 0.8
        for res in search_results:
            vector_score = res["score"]
            match_score = self.conversation_state.filters.compute_match_score(res["payload"])
            res["combined_score"] = alpha * vector_score + (1 - alpha) * match_score
        search_results.sort(key=lambda x: x["combined_score"], reverse=True)
        search_results = search_results[:self.config.RETRIEVAL_K]

        if verbose:
            print(f"\n[检索阶段] 召回 {len(search_results)} 个相关片段")

        search_results = self._restore_candidate_table_evidence(search_results, user_input)
        candidate_docs = [res["payload"]["content"] for res in search_results]

        # 可选：父表聚合
        if self._should_aggregate_table(user_input):
            if verbose:
                print("[聚合模式] 检测到趋势/对比类问题，将合并相关表格行")
            candidate_docs, _, aggregated_meta, agg_index_map = self._aggregate_parent_table(search_results, candidate_docs)
        else:
            aggregated_meta = {}
            agg_index_map = {}

        # Rerank（请求 oversample 条，再按每文件上限收敛回 RERANK_TOP_N）
        candidate_contexts = self._build_candidate_contexts(
            search_results, candidate_docs, aggregated_meta, agg_index_map
        )
        rerank_contexts = self._build_candidate_contexts(
            search_results, candidate_docs, aggregated_meta, agg_index_map, for_rerank=True, question=user_input,
        )
        rerank_results = self.reranker.rerank(
            query=user_input,
            documents=rerank_contexts,
            top_n=self.config.RERANK_TOP_N * self.config.RERANK_OVERSAMPLE
        ) if candidate_docs else []
        # 多样性按候选列表对齐文件键（聚合后 candidate_docs 与 search_results 索引不再一一对应）
        initial_ranked = list(rerank_results)
        rerank_results = self._select_evidence(
            user_input, rerank_results, search_results, candidate_docs, aggregated_meta, agg_index_map,
            rerank_contexts=rerank_contexts,
        )
        adaptive_report = None
        if getattr(self.config, "ADAPTIVE_EVIDENCE_ENABLED", False) and not is_weekly_question(user_input):
            selected_indices = {item["index"] for item in rerank_results}
            search_results, adaptive_report = self._adaptive_candidate_evidence(
                user_input, search_results, candidate_docs, aggregated_meta, agg_index_map,
                rerank_results + [item for item in initial_ranked if item["index"] not in selected_indices],
                self.conversation_state.filters,
            )
            candidate_docs = [hit["payload"]["content"] for hit in search_results]
            candidate_contexts = self._build_candidate_contexts(search_results, candidate_docs, {}, {})
            rerank_results = [{"index": index, "relevance_score": hit["_adaptive_selection"]["relevance_score"]}
                              for index, hit in enumerate(search_results)]
        elif getattr(self.config, "ADAPTIVE_EVIDENCE_ENABLED", False):
            trace = get_trace()
            if trace is not None:
                trace.extra["adaptive_evidence_bypass"] = "weekly_scope_uses_existing_specialized_path"

        if getattr(self.config, "TABLE_QUERY_ROWS_ENABLED", False):
            candidate_docs, aggregated_meta = self._project_selected_table_rows(
                user_input, search_results, candidate_docs, aggregated_meta, agg_index_map, rerank_results,
            )
            candidate_contexts = self._build_candidate_contexts(
                search_results, candidate_docs, aggregated_meta, agg_index_map,
            )
        final_contexts = []
        for item in rerank_results:
            idx = item["index"]
            doc_text = candidate_contexts[idx] if idx < len(candidate_contexts) else ""
            final_contexts.append(doc_text)

        if verbose:
            print(f"[重排序阶段] 保留前 {len(rerank_results)} 个最相关片段\n")
            for i, item in enumerate(rerank_results, 1):
                score = item.get("relevance_score")
                print(f"  [{i}] 相关性分数: {score:.4f}" if score is not None else f"  [{i}] 周度证据保留")

        # 生成回答
        if verbose:
            print("\n[生成回答]\n")

        # 注意：这里假设 generate 方法可以接收历史对话，若不能，先仅使用当前上下文
        if adaptive_report is not None and not final_contexts:
            answer = "本次尚未取得能可靠支持问题的证据，请核对来源后重试；这不表示原报告或全库没有相关信息。"
        else:
            answer = self.generator.generate(
                query=bounded_generation_question(user_input, adaptive_report),
                contexts=final_contexts,
                history=self.conversation_state.history[:-1],
                stream=self.config.STREAM
            )

        self.conversation_state.history.append({"role": "assistant", "content": answer})
        self.conversation_state.status = ClarifyStatus.READY
        self.conversation_state.last_active = time.time()  # 回答完毕后也更新活跃时间
        self._save_conversation(self.conversation_state)
        return answer, True
    
    def query(
        self, question: str, verbose: bool = True,
        stream_callback: Optional[Callable[[str], None]] = None,
        generation_question: Optional[str] = None,
    ) -> Dict[str, Any]:
        """RAG 问答入口。
        默认手写链路（由 IRetriever/IReranker/IGenerator 接口编排）；
        use_langchain_chain / use_langchain_retriever 为实验开关，仅调试用。

        question用于检索、过滤与精排；generation_question仅供生成承接工具事实和职责边界。
        """
        trace = get_trace()
        query_started = time.perf_counter()
        adaptive_report = None
        self._validate_retrieval_candidate()
        # 0. 【实验】LCEL 完整链路分支（跳过手写 Embedding/检索/Rerank/生成逻辑）
        if self.use_langchain_chain:
            if generation_question is not None:
                return {
                    "content": "当前检索链路不支持独立的财务解释上下文，本次未生成研报原因。",
                    "image": [], "references": [],
                }
            print("[QUERY DEBUG] 进入 LCEL 分支")
            try:
                if self.langchain_rag_chain is None:
                    from chains.rag_chain import LangChainRAGChain
                    retriever = self.get_langchain_retriever()
                    self.langchain_rag_chain = LangChainRAGChain(retriever=retriever)
                result = self.langchain_rag_chain.invoke(question)
                print(f"[QUERY DEBUG] invoke 返回结果: {repr(result)}")
                if trace is not None:
                    trace.record_stage("query_total_ms", (time.perf_counter() - query_started) * 1000.0)
                return {"content": result, "image": [], "references": []}
            except Exception as e:
                import traceback
                traceback.print_exc()
                logger.error(f"LCEL 链路执行异常: {e}")
                return {"content": f"LCEL 链路执行异常: {e}", "image": [], "references": []}
        # 1. 检索（默认手写链路；use_langchain_retriever 为实验链路） 
        filter_box: Dict[str, Any] = {}
        filter_thread = threading.Thread(
            target=copy_context().run,
            args=(lambda: filter_box.__setitem__("filters", self._parse_filters_with_llm(question)),),
            daemon=True,
        )
        scope_spec = report_scope_spec(question)
        if scope_spec is None:
            filter_thread.start()
        query_filter = None  # 硬过滤已架空，仅保留软约束

        t_retrieval = time.perf_counter()
        if scope_spec is not None:
            search_results = self._get_retriever().retrieve(
                f"{scope_spec.predicate} 风险提示",
                query_filter=query_filter,
                top_k=max(
                    self.config.RETRIEVAL_K,
                    getattr(self.config, "HYBRID_TOPK_VECTOR", self.config.RETRIEVAL_K),
                    getattr(self.config, "HYBRID_TOPK_BM25", self.config.RETRIEVAL_K),
                ),
            )
            recalled_count = len(search_results)
            search_results = select_report_scope_hits(
                scope_spec, search_results, self._get_stock_vocabulary(),
            )
            if trace is not None:
                trace.extra["report_scope_retrieval"] = {
                    "recalled_count": recalled_count, "qualified_company_count": len(search_results),
                    "coverage": "retrieved_evidence_candidates_not_exhaustive",
                }
        else:
            search_results = self._get_retriever().retrieve(question, query_filter=query_filter)
        if trace is not None:
            trace.record_stage("retrieval_ms", (time.perf_counter() - t_retrieval) * 1000.0)
            trace.extra["retrieved_count"] = len(search_results)
        if not search_results and (self.use_langchain_retriever or self.use_hybrid_retriever) and not (
            getattr(self.config, "ADAPTIVE_EVIDENCE_ENABLED", False) and scope_spec is None
        ):
            # 实验链路：空召回直接返回（与历史行为一致） 
            if trace is not None:
                trace.record_stage("query_total_ms", (time.perf_counter() - query_started) * 1000.0)
            return {"content": "未找到相关内容，请尝试其他问题。", "image": [], "references": []}
        # 过滤条件解析与检索并行：检索完成后等待其结束（超时则放弃软过滤）
        if scope_spec is None:
            filter_thread.join(timeout=8.0)
        filters = filter_box.get("filters") or QueryFilters()
        if verbose and filters.has_any_filter():
            print(f"[过滤条件（软约束）] {filters}")
        if verbose:
            if self.use_hybrid_retriever:
                label = "（混合检索：向量 + BM25）"
            elif self.use_langchain_retriever:
                label = "（LangChain 检索器）"
            else:
                label = ""
            print(f"\n[检索阶段] 召回 {len(search_results)} 个相关片段{label}")
        # 4a-0. 裸表行闸门（B-59 A，默认关）：排除「提到公司但不含指标词」的表格碎片（如 `300181. SZ 佐力药业 0.72 …`）
        search_results = prepare_evidence_hits(search_results)
        if getattr(self.config, "ROW_GATE_ENABLED", False):
            search_results, row_meta = apply_row_gate(
                search_results,
                known_names=self._get_stock_vocabulary(),
                max_chars=getattr(self.config, "ROW_GATE_MAX_CHARS", 200),
            )
            if verbose:
                print(f"[裸表行闸门] 丢弃 {row_meta['dropped']}/{row_meta['n_in']} 条")
        search_results, gate_meta = self._gate_query_entities(question, search_results, filters)
        if verbose:
            print(f"[实体闸门] {gate_meta['reason']}")
        if trace is not None:
            trace.extra["entity_gate"] = gate_meta
        if not search_results and not (
            getattr(self.config, "ADAPTIVE_EVIDENCE_ENABLED", False) and scope_spec is None
        ):
            if trace is not None:
                trace.record_stage("query_total_ms", (time.perf_counter() - query_started) * 1000.0)
            return {"content": "未找到与所问主体相符的证据，无法据此给出数值。", "image": [], "references": []}
        # 4a-2. 锅炉板闸门（§3.2，与入库开关同源）：声明/签名区（`chunk_type = boilerplate`）不进候选
        if getattr(self.config, "BOILERPLATE_STRIP_ENABLED", False):
            before_bp = len(search_results)
            search_results = [
                res for res in search_results if res["payload"].get("chunk_type") != "boilerplate"
            ]
            if verbose and before_bp != len(search_results):
                print(f"[锅炉板闸门] 丢弃 {before_bp - len(search_results)}/{before_bp} 条")
        # 4. 软约束：融合元数据匹配得分，重新排序
        alpha = 0.8  # 向量相似度权重，匹配度权重为 1-alpha
        for res in search_results:
            vector_score = res["score"]  # Qdrant 返回的相似度（余弦距离转换后通常在 0~1）
            match_score = filters.compute_match_score(res["payload"])
            res["combined_score"] = alpha * vector_score + (1 - alpha) * match_score

        # 按组合得分降序排序
        search_results.sort(key=lambda x: x["combined_score"], reverse=True)
        # 取前 RETRIEVAL_K 个进入后续处理
        search_results = search_results[:self.config.RETRIEVAL_K]

        # 提取文档内容
        search_results = self._restore_revenue_growth_rows(question, search_results)
        search_results = self._restore_weekly_table_rows(question, search_results)
        search_results = self._restore_candidate_table_evidence(search_results, question)
        candidate_docs = [res["payload"]["content"] for res in search_results]

        # ----- 判断是否需要父表聚合 -----
        if scope_spec is None and self._should_aggregate_table(question):
            if verbose:
                print("[聚合模式] 检测到趋势/对比类问题，将合并相关表格行")
            candidate_docs, _, aggregated_meta, agg_index_map = self._aggregate_parent_table(search_results, candidate_docs)
        else:
            aggregated_meta = {}
            agg_index_map = {}

        # 5. Rerank 重排序（请求 oversample 条，再按每文件上限收敛回 RERANK_TOP_N）
        t_rerank = time.perf_counter()
        candidate_contexts = self._build_candidate_contexts(
            search_results, candidate_docs, aggregated_meta, agg_index_map
        )
        rerank_contexts = self._build_candidate_contexts(
            search_results, candidate_docs, aggregated_meta, agg_index_map, for_rerank=True, question=question,
        )
        rerank_results = self.reranker.rerank(
            query=question,
            documents=rerank_contexts,
            top_n=self.config.RERANK_TOP_N * self.config.RERANK_OVERSAMPLE
        ) if candidate_docs else []
        if trace is not None:
            trace.record_stage("rerank_ms", (time.perf_counter() - t_rerank) * 1000.0)
        # 多样性按候选列表对齐文件键（聚合后 candidate_docs 与 search_results 索引不再一一对应）
        initial_ranked = list(rerank_results)
        rerank_results = self._select_evidence(
            question, rerank_results, search_results, candidate_docs, aggregated_meta, agg_index_map,
            rerank_contexts=rerank_contexts,
        )
        if (
            getattr(self.config, "ADAPTIVE_EVIDENCE_ENABLED", False)
            and scope_spec is None and not is_weekly_question(question)
        ):
            selected_indices = {item["index"] for item in rerank_results}
            search_results, adaptive_report = self._adaptive_candidate_evidence(
                question, search_results, candidate_docs, aggregated_meta, agg_index_map,
                rerank_results + [item for item in initial_ranked if item["index"] not in selected_indices], filters,
            )
            candidate_docs = [hit["payload"]["content"] for hit in search_results]
            aggregated_meta, agg_index_map = {}, {}
            candidate_contexts = self._build_candidate_contexts(search_results, candidate_docs, {}, {})
            rerank_results = [{"index": index, "relevance_score": hit["_adaptive_selection"]["relevance_score"]}
                              for index, hit in enumerate(search_results)]
            if not search_results:
                if trace is not None:
                    trace.record_stage("query_total_ms", (time.perf_counter() - query_started) * 1000.0)
                return {
                    "content": "本次证据筛选未能完成，暂不能可靠回答，请稍后重试。" if adaptive_report["stop_reason"] == "component_error"
                    else "本次检索尚未取得能直接支持原问题的证据，暂不能可靠作答；这不代表原报告或全库没有相关信息。",
                    "image": [], "references": [],
                }
        elif getattr(self.config, "ADAPTIVE_EVIDENCE_ENABLED", False) and trace is not None:
            trace.extra["adaptive_evidence_bypass"] = (
                "weekly_scope_uses_existing_specialized_path" if is_weekly_question(question)
                else "report_scope_uses_existing_specialized_path"
            )

        if getattr(self.config, "TABLE_QUERY_ROWS_ENABLED", False):
            candidate_docs, aggregated_meta = self._project_selected_table_rows(
                question, search_results, candidate_docs, aggregated_meta, agg_index_map, rerank_results,
            )
            candidate_contexts = self._build_candidate_contexts(
                search_results, candidate_docs, aggregated_meta, agg_index_map,
            )
        ref_indices = [item["index"] for item in rerank_results]
        if verbose:
            print(f"[重排序阶段] 保留前 {len(rerank_results)} 个最相关片段\n")
            for i, item in enumerate(rerank_results, 1):
                score = item.get("relevance_score")
                print(f"  [{i}] 相关性分数: {score:.4f}" if score is not None else f"  [{i}] 周度证据保留")
        gen_top_n = getattr(self.config, "GENERATOR_CONTEXT_TOP_N", 10) or 0
        if gen_top_n > 0:
            ref_indices = ref_indices[:gen_top_n]
        evidence_prefix = f"R{uuid.uuid4().hex[:12]}"
        evidence_ids = [f"{evidence_prefix}-E{position}" for position in range(1, len(ref_indices) + 1)]
        contexts_by_id = {
            evidence_id:
            f"[{evidence_id}]\n{candidate_contexts[idx]}"
            for evidence_id, idx in zip(evidence_ids, ref_indices)
        }

        if verbose:
            print("\n[引用核验]\n")

        t_references = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as ref_executor:
            futures = [
                ref_executor.submit(copy_context().run, self._build_reference_for_doc, idx, search_results, candidate_docs, aggregated_meta, agg_index_map)
                for idx in ref_indices
            ]
            references = [f.result() for f in futures]
        for evidence_id, reference in zip(evidence_ids, references):
            reference["evidence_id"] = evidence_id
            if scope_spec is not None and reference.get("report_scope_material"):
                risk_text = "\n\n".join(reference["report_scope_material"]["risk_sections"])
                reference.update({
                    "text": risk_text, "text_total": len(risk_text), "text_truncated": False,
                    "paper_image": "", "_full_text": risk_text, "evidence_role": "company_risk_scope",
                })
                if "full_text" in reference:
                    reference["full_text"] = risk_text
        if adaptive_report is not None:
            adaptive_report["reference_bindings"] = [
                {"evidence_id": evidence_id, "candidate_id": search_results[index]["_adaptive_selection"]["candidate_id"]}
                for evidence_id, index in zip(evidence_ids, ref_indices)
            ]

        references = self._filter_citations(references, verbose=verbose)
        if adaptive_report is not None:
            adaptive_report["post_citation_count"] = len(references)
        if adaptive_report is not None and len(references) != len(ref_indices):
            adaptive_report.update({"model_assessed_sufficient": False, "stop_reason": "citation_filter_removed_evidence"})
        final_contexts = [contexts_by_id[reference["evidence_id"]] for reference in references]
        if trace is not None:
            trace.record_stage("reference_validation_ms", (time.perf_counter() - t_references) * 1000.0)
            trace.extra["context_count"] = len(final_contexts)
            trace.extra["reference_count"] = len(references)
            trace.extra["retrieval_question_chars"] = len(question)
            trace.extra["generation_question_chars"] = len(generation_question or question)
            trace.extra["separate_generation_question"] = generation_question is not None
        if not references:
            if trace is not None:
                trace.record_stage("query_total_ms", (time.perf_counter() - query_started) * 1000.0)
            return {
                "content": "本次检索证据未通过引用核验，暂不能据此回答，请核对来源后重试。",
                "image": [], "references": [],
            }
        if verbose:
            print("\n[生成回答]\n")
        from memory.evidence_runtime import active_observer

        reliability = active_observer()
        if reliability is not None and generation_question is None:
            references = reliability.recover_documents(question, references, self.citation_validator)
            from core.period_percentage import period_percentage_result

            controlled_result = period_percentage_result(question, references)
            if controlled_result is not None:
                self._annotate_reference_claims(controlled_result, question=question)
                if stream_callback is not None:
                    stream_callback(controlled_result["content"])
                if trace is not None:
                    trace.record_stage("query_total_ms", (time.perf_counter() - query_started) * 1000.0)
                return controlled_result
        period_result = build_period_result(question, references) if generation_question is None else None
        if period_result is not None:
            self._annotate_reference_claims(period_result, question=question)
            if stream_callback is not None:
                stream_callback(period_result["content"])
            if trace is not None:
                trace.extra["period_report_contract"] = period_result["calculation_contract"]["version"]
                trace.record_stage("query_total_ms", (time.perf_counter() - query_started) * 1000.0)
            return period_result
        weekly_result = build_weekly_result(question, references) if generation_question is None else None
        if weekly_result is not None:
            self._annotate_reference_claims(weekly_result, question=question)
            if stream_callback is not None:
                stream_callback(weekly_result["content"])
            if trace is not None:
                trace.extra["weekly_report_contract"] = weekly_result["calculation_contract"]["version"]
                trace.record_stage("query_total_ms", (time.perf_counter() - query_started) * 1000.0)
            return weekly_result
        point_result = None
        if generation_question is None:
            references_by_id = {reference["evidence_id"]: reference for reference in references}
            point_evidence = []
            for evidence_id, idx in zip(evidence_ids, ref_indices):
                if evidence_id not in references_by_id:
                    continue
                original_idx = agg_index_map.get(idx, idx) if agg_index_map else idx
                payload = dict(search_results[original_idx]["payload"])
                payload.update({"content": candidate_docs[idx]})
                if aggregated_meta and idx in aggregated_meta:
                    payload.update(aggregated_meta[idx])
                if (payload.get("source_table_binding") or {}).get("method") == "unique_original_table_row":
                    payload["content"] = search_results[original_idx]["payload"]["content"]
                point_evidence.append({"payload": payload, "reference": references_by_id[evidence_id]})
            point_result = build_table_point_result(question, point_evidence)
        if point_result is not None:
            self._annotate_reference_claims(point_result, question=question)
            if stream_callback is not None:
                stream_callback(point_result["content"])
            if trace is not None:
                trace.extra["table_point_fact_count"] = len(point_result["calculation_contract"]["facts"])
                trace.record_stage("query_total_ms", (time.perf_counter() - query_started) * 1000.0)
            return point_result
        comparison = build_percentage_comparison(question, references) if generation_question is None else None
        if comparison is not None:
            operands = "；".join(
                f"{operand['subject']}，{operand['period']}{operand['metric']}，"
                f"{operand['value']}% [{operand['evidence_id']}]"
                for operand in comparison["operands"]
            )
            final_contexts[-1] += "\n\n" + VERIFIED_PERCENTAGE_CONTEXT_TEMPLATE.format(
                operands=operands, formula=comparison["formula"],
            )
            if trace is not None:
                trace.extra["verified_percentage_comparison"] = comparison["version"]
        t_generate = time.perf_counter()
        answer_text = self.generator.generate(
            query=bounded_generation_question(generation_question or question, adaptive_report),
            contexts=final_contexts,
            stream=stream_callback is not None,
            on_chunk=stream_callback,
        )
        if trace is not None:
            trace.record_stage("generate_ms", (time.perf_counter() - t_generate) * 1000.0)

        result = {
                "content": answer_text,
                "image": [],
                "references": references
            }
        # 6. claim 级引用定位：把每条引用对应到答案里的具体断言（产品层展示用）
        self._annotate_reference_claims(result, question=question)
        if trace is not None:
            trace.record_stage("query_total_ms", (time.perf_counter() - query_started) * 1000.0)
        return result

