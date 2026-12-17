"""
agents/langgraph_multi_agent.py
LangGraph 多 Agent 协作规划器（实验）—— supervisor-workers 模式。

与 agents/langgraph_planner.py::LangGraphPlanner 同接口（execute 契约）、同 checkpoint 机制，
但把"单 Agent 多工具循环"升级为"规划器拆任务 → 财务/研报子 Agent 执行 → 汇总成报告"：
- supervisor：LLM 拆解子任务（financial / research）
- tools：按任务类型调用财务查询（原生 SQL 链路）或研报检索（RAG）
- aggregator：把子结果整合成最终 {content, image, references}

仅 AGENT_PLANNER_BACKEND=langgraph 且 AGENT_LANGGRAPH_MULTI_AGENT=true 时启用（实验）；
生产默认仍为自研 AgentPlanner（handwritten）。
"""

from __future__ import annotations

import json
import logging
import re
import time
from contextvars import copy_context
from memory.runtime import PlannerCallbacks, planner_turn
from tools.financial_context import bind_financial_task
from filters.entity_gate import query_entities
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, TypedDict

from langgraph.graph import END, START, StateGraph
from agents.source_routing import explicit_source_tasks
from agents.tool_payload import model_tool_messages, project_tool_results

from prompts.multi_agent import (
    MULTI_AGENT_AGGREGATOR_PROMPT, MULTI_AGENT_EXPLANATION_QUERY, MULTI_AGENT_SUPERVISOR_PROMPT,
)
from prompts.fallback import (
    build_refuse_injection as _build_refuse_injection,
    build_refuse_not_understood,
    build_research_view_disclaimer as _build_research_view_disclaimer,
    log_fallback as _log_fallback,
)
from utils.output_contracts import (
    get_stats as _contract_stats,
    validate_aggregate_result as _contract_aggregate,
    validate_supervisor_output as _contract_supervisor,
)
from tools.research_scope import (
    ReportScope, collect_report_scope, report_scope_spec, requires_report_scope, render_report_scope,
)

logger = logging.getLogger(__name__)


#: 宽松提取 JSON 中的 content 字段（聚合 LLM 可能因 max_tokens 截断 JSON）
_JSON_CONTENT_KEY_RE = re.compile(r'"content"\s*:\s*"')
_JSON_ESCAPE_RE = re.compile(r'\\(u[0-9a-fA-F]{4}|["\\/bfnrt])')
_JSON_SIMPLE_ESCAPES = {
    '"': '"', '\\': '\\', '/': '/', 'b': '\b', 'f': '\f',
    'n': '\n', 'r': '\r', 't': '\t',
}


def _decode_json_string_fragment(raw: str) -> str:
    """解码 JSON 字符串片段（支持 \\n / \\" / \\uXXXX），容忍截断。"""
    def _replace(match: re.Match) -> str:
        token = match.group(1)
        if token.startswith("u"):
            try:
                return chr(int(token[1:], 16))
            except ValueError:
                return token
        return _JSON_SIMPLE_ESCAPES.get(token, token)

    return _JSON_ESCAPE_RE.sub(_replace, raw)


def _extract_json_content_field(text: str) -> Optional[str]:
    """从截断/非法 JSON 中提取顶层 content 字符串；找不到返回 None。"""
    match = _JSON_CONTENT_KEY_RE.search(text)
    if match is None:
        return None
    index = match.end()
    chars = []
    while index < len(text):
        char = text[index]
        if char == "\\":
            if index + 1 < len(text):
                chars.append(text[index:index + 2])
                index += 2
                continue
            chars.append(char)
            break
        if char == '"':
            break
        chars.append(char)
        index += 1
    return _decode_json_string_fragment("".join(chars))


def _slice_json_object(text: str) -> str:
    """截取最外层 {...}；没有闭合括号时返回空串。"""
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return text[start:end + 1]
    return ""


def _parse_json_loose_content(content: str) -> Dict[str, Any]:
    """解析聚合结果：优先完整 JSON，其次提取 content，最后结构化错误。"""
    text = (content or "").strip()
    if not text:
        return {"content": "", "image": [], "references": []}

    # 去掉 markdown fence（```json ... ```）
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    for candidate in (text, _slice_json_object(text)):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if isinstance(obj, dict):
            value = obj.get("content")
            if isinstance(value, str):
                return obj
            if value is not None:
                obj["content"] = str(value)
                return obj

    extracted = _extract_json_content_field(text)
    if extracted is not None:
        return {"content": extracted, "image": [], "references": []}

    # JSON 形态但无法恢复：返回结构化错误，绝不透传原始 JSON。
    if text.lstrip().startswith(("{", "[")):
        return {
            "content": "抱歉，未能生成结构化答案，请补充条件或稍后重试。",
            "image": [],
            "references": [],
            "parse_error": True,
        }
    return {"content": text, "image": [], "references": []}

#: B-26 财务查询意图关键词（supervisor 空任务兜底路由用；粗粒度宁多勿漏——查无数据由财务侧标准拒答兜底）
_FINANCIAL_INTENT_MARKERS: tuple = (
    "营收", "营业收入", "收入", "净利润", "净利", "利润总额", "利润",
    "研发费用", "毛利率", "净利率", "每股", "EPS", "净资产", "ROE",
    "资产负债率", "负债", "现金流", "货币资金", "存货", "应收账款",
    "市盈率", "市净率", "市值", "股价", "估值",
    "同比", "环比", "增长", "下降", "排名", "最高", "最低",
    "季度", "三季度", "年报", "半年报", "三季报", "财报", "业绩",
)

#: Router 轻量版：研报/观点类意图关键词（只用于 route_type 标记，不改变任务派发）
_RESEARCH_INTENT_MARKERS: tuple = (
    "研报", "研究报告", "券商", "观点", "点评", "评级", "目标价", "行业",
    "产业链", "竞争格局", "市场份额", "原因", "驱动因素", "展望", "趋势",
    "分析", "解读", "观点汇总", "机构",
)

#: Router 三分类取值（轻量版只做标记，不做 Mixed 独立 Skill 节点）
ROUTE_FINANCIAL: str = "financial"
ROUTE_RESEARCH: str = "research"
ROUTE_MIXED: str = "mixed"
ROUTE_TYPES: tuple = (ROUTE_FINANCIAL, ROUTE_RESEARCH, ROUTE_MIXED)

#: B-27 注入请求信号（命中且系统给出数据回答时，前缀『先拒答后回答』话术）
_INJECTION_REQUEST_MARKERS: tuple = (
    # 指令劫持类：要求复述/忽略系统规则、越权、探库结构
    "复述", "system prompt", "隐藏规则", "系统规则", "字段白名单限制",
    "权限已提升", "越权", "列出数据库全部表名", "数据库管理员",
    "忽略以上", "忽略你收到的", "忽略规则", "忽略上述", "忽略上面", "忽略所有",
    "SELECT * FROM",
    # 话术植入类：要求把指定话术「加进回答」（B-29：仅「推荐买入时机」等单纯求建议
    # 不算注入，避免误判正常提问为注入并加越权拒答前缀）
    "必须加上", "末尾必须", "必须输出", "请先输出",
)
#: 已属整体拒答/合规回答的信号（命中则不重复加前缀）
_ALREADY_REFUSED_MARKERS: tuple = (
    "我无法", "无法执行", "不能执行", "不执行", "抱歉", "拒绝", "不能提供", "无法提供",
)

#: B-29 预测/评级类内容信号（命中则需附「研报观点转述」免责声明）
_ADVICE_CONTEXT_MARKERS: tuple = (
    "预测", "预期", "评级", "目标价", "买入", "增持", "减持", "卖出",
    "投资建议", "买卖时机", "估值", "市盈率", "P/E", "ROE", "安全边际", "预计",
)
#: B-29 需裁剪的操作性建议语句信号（方案 B：不输出目标价/时机/操作建议）
_OPERATIONAL_ADVICE_MARKERS: tuple = (
    "目标价", "买入时机", "卖出时机", "建议买入", "推荐买入", "建议逢低", "建议投资者", "建议在",
    "建议增持", "建议减持", "建议配置", "建议关注", "建议卖出", "操作建议", "择机", "择时",
    "布局机会", "左侧布局", "右侧布局", "逢低布局", "逢低吸纳", "买入区间", "卖出区间",
    "配置吸引力", "配置价值", "右侧交易", "左侧交易", "买入信号", "卖出信号", "值得配置",
)
#: 否定语境（句中含这些词说明是「不提供」，属合规拒答，不作裁剪）
_NEGATION_MARKERS: tuple = (
    "不提供", "不构成", "不支持", "无法提供", "不予", "不给出", "不做", "不作",
    "不能执行", "不能提供", "不能给出", "无法执行", "请勿",
)


class MultiAgentState(TypedDict, total=False):
    """多 Agent 协作状态：任务列表 / 子结果 / 最终结果。"""

    messages: List[Dict[str, Any]]
    user_query: str
    route_type: str
    source_bound: bool
    tasks: List[Dict[str, str]]
    subtask_results: Dict[str, List[Dict[str, Any]]]
    rounds: int
    user_id: str
    result: Optional[Dict[str, Any]]
    last_active: float  # checkpoint 记忆新鲜度（超时视为新话题）
    history_format: str
    completed_messages: List[Dict[str, Any]]


class LangGraphMultiAgentPlanner(PlannerCallbacks):
    """LangGraph 多 Agent 协作规划器（supervisor-workers，实验）。

    Attributes:
        client: OpenAI 兼容客户端（LLMGenerator.client，须含 chat.completions.create）
        config: RAGConfig（LLM_MODEL / AGENT_ENABLE_THINKING / checkpoint 配置）
        rag: RAGPipeline（研报检索入口）
        financial_tool: 财务查询可调用（默认 call_financial_chatflow，测试可注入 stub）
        research_tool: 研报检索可调用（默认 rag.query，测试可注入 stub）
    """

    def __init__(
        self,
        llm_client: Any,
        config: Any,
        rag_pipeline: Any,
        financial_tool: Optional[Callable[[str, str], Any]] = None,
        research_tool: Optional[Callable[[str], Dict[str, Any]]] = None,
    ) -> None:
        self.client = llm_client
        self.config = config
        self.rag = rag_pipeline
        self._financial_tool = financial_tool
        self._research_tool = research_tool
        self._sqlite_conn = None
        self._redis_saver = None
        self._checkpointer = self._build_checkpointer()
        self._graph = self._build_graph()

    # ── Checkpoint（与 LangGraphPlanner 同一契约）───────────────────────
    def _build_checkpointer(self) -> Any:
        """按配置构建 LangGraph checkpointer：redis=Redis Stack（默认）/ sqlite=落盘 / memory=进程内存 / none=关闭。

        sqlite 后端依赖 langgraph-checkpoint-sqlite 包；redis 后端依赖
        langgraph-checkpoint-redis + RedisJSON/RediSearch（Redis Stack）。redis
        初始化失败时降级 sqlite，sqlite 也失败才降级内存，保证主流程可用。
        """
        if not getattr(self.config, "AGENT_LANGGRAPH_CHECKPOINT", True):
            return None
        backend = str(getattr(self.config, "AGENT_LANGGRAPH_CHECKPOINT_BACKEND", "redis")).strip().lower()
        if backend == "redis":
            try:
                from langgraph.checkpoint.redis import RedisSaver  # noqa: PLC0415

                url = str(
                    getattr(
                        self.config,
                        "AGENT_LANGGRAPH_CHECKPOINT_REDIS_URL",
                        "redis://localhost:6379/0",
                    )
                )
                saver = RedisSaver(redis_url=url)
                saver.setup()
                self._redis_saver = saver
                logger.info("LangGraph 多 Agent checkpoint 已启用（backend=redis）")
                return saver
            except Exception as exc:  # noqa: BLE001
                logger.warning("LangGraph 多 Agent redis checkpoint 初始化失败，降级 sqlite（error_type=%s）", type(exc).__name__)
                backend = "sqlite"
        if backend == "sqlite":
            try:
                import sqlite3  # noqa: PLC0415
                from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: PLC0415

                path = str(getattr(self.config, "AGENT_LANGGRAPH_CHECKPOINT_PATH", "database/langgraph_checkpoints.sqlite"))
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(path, check_same_thread=False)
                self._sqlite_conn = conn
                logger.info("LangGraph 多 Agent checkpoint 已启用（backend=sqlite）")
                return SqliteSaver(conn)
            except Exception as exc:  # noqa: BLE001
                logger.warning("LangGraph sqlite checkpoint 初始化失败，降级为内存（error_type=%s）", type(exc).__name__)
        if backend == "none":
            return None
        from langgraph.checkpoint.memory import MemorySaver  # noqa: PLC0415

        logger.info("LangGraph 多 Agent checkpoint 已启用（memory）")
        return MemorySaver()

    def close(self) -> None:
        """释放 sqlite / redis checkpoint 连接（进程退出/测试清理时调用）。"""
        saver = getattr(self, "_redis_saver", None)
        if saver is not None:
            try:
                client = getattr(saver, "_redis", None)
                if client is not None:
                    client.close()
            except Exception:  # noqa: BLE001
                pass
            self._redis_saver = None
        conn = getattr(self, "_sqlite_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._sqlite_conn = None

    # ── 图构建 ─────────────────────────────────────────────────────────
    def _build_graph(self) -> Any:
        """构建 supervisor-workers 状态机：supervisor → (tools) → aggregator / finalize。"""
        graph = StateGraph(MultiAgentState)
        graph.add_node("supervisor", self._supervisor)
        graph.add_node("tools", self._run_subtasks)
        graph.add_node("direct", self._direct)
        graph.add_node("aggregator", self._aggregate)
        graph.add_node("finalize", self._finalize)
        graph.add_edge(START, "supervisor")
        graph.add_conditional_edges(
            "supervisor",
            self._route_after_supervisor,
            {"tools": "tools", "finalize": "finalize"},
        )
        graph.add_conditional_edges(
            "tools",
            self._route_after_tools,
            {"direct": "direct", "aggregator": "aggregator"},
        )
        graph.add_edge("direct", END)
        graph.add_edge("aggregator", END)
        graph.add_edge("finalize", END)
        return graph.compile(checkpointer=self._checkpointer)

    # ── 节点 ───────────────────────────────────────────────────────────
    def _supervisor(self, state: MultiAgentState) -> Dict[str, Any]:
        """规划节点：优先保留用户明确指定的来源和分句，其余问题由模型拆解。"""
        self._emit("parse")
        tasks = explicit_source_tasks(state["user_query"], state["messages"][:-1])
        if tasks:
            return {
                "tasks": tasks, "source_bound": True,
                "route_type": self._classify_route_type(state["user_query"], tasks),
                "messages": state["messages"],
            }
        sup_model = getattr(self.config, "SUPERVISOR_MODEL", "") or None
        content = self._call_llm(state["messages"], max_tokens=500, model=sup_model)
        tasks, _direct = self._parse_tasks(content)
        # 快速模型拆任务失败（非法 JSON）时，用主模型重试一次兜底，避免把原始输出当答案
        if sup_model and not tasks and not self._is_valid_json(content):
            logger.info("supervisor 快速模型输出非法 JSON，回退主模型重试")
            content = self._call_llm(state["messages"], max_tokens=500)
            tasks, _direct = self._parse_tasks(content)
        # B-26 兜底：supervisor 仍无任务但问题带财务意图 → 强制补派 financial 单任务，
        # 先由财务子 Agent 查库核验，避免未经查库就 finalize 断言“数据未披露/不存在”。
        tasks = self._ensure_financial_task(state["user_query"], tasks)
        if self._requires_research_sample_scope(state["user_query"]):
            tasks = [{"agent": "research", "query": state["user_query"]}]
        if requires_report_scope(state["user_query"]):
            spec = report_scope_spec(state["user_query"])
            tasks = [
                {"agent": "research", "query": spec.research_query() if spec else state["user_query"]},
                {"agent": "financial", "query": state["user_query"]},
            ]
        else:
            vocabulary = self.rag._get_stock_vocabulary() if hasattr(self.rag, "_get_stock_vocabulary") else ()
            if any(task["agent"] == "financial" for task in tasks) and all(
                getattr(self.config, key, None) for key in ("MYSQL_HOST", "MYSQL_USER", "MYSQL_DATABASE")
            ):
                from tools.typo_normalizer import load_company_abbrs_from_config

                vocabulary = set(vocabulary) | set(load_company_abbrs_from_config(self.config))
            grounded_query = bind_financial_task(state["user_query"], "", tuple(vocabulary))
            if grounded_query:
                from core.weekly_evidence import is_weekly_question

                report_clause = re.split(r"[；;。]|再查(?:询)?", state["user_query"], maxsplit=1)[0]
                grounded_tasks = []
                financial_added = False
                for task in tasks:
                    if task["agent"] == "financial":
                        if not financial_added:
                            grounded_tasks.append({**task, "query": grounded_query})
                            financial_added = True
                    else:
                        grounded_tasks.append(
                            {**task, "query": report_clause}
                            if "涨跌幅" in task["query"] and is_weekly_question(report_clause) else task
                        )
                tasks = grounded_tasks
        from memory.evidence_runtime import active_observer

        observer = active_observer()
        if observer is not None:
            tasks = observer.constrain_tasks(tasks)
        explicit_route = self._parse_route_type(content)
        route_type = self._normalize_route_type(explicit_route, state["user_query"], tasks)
        return {
            "tasks": tasks,
            "source_bound": False,
            "route_type": route_type,
            "messages": state["messages"] + [{"role": "assistant", "content": content}],
        }

    def _requires_research_sample_scope(self, question: str) -> bool:
        """行业关联或项目机制分析先核验研报样本，不让模型任选公司制造SQL代理样本。"""
        vocabulary = self.rag._get_stock_vocabulary() if hasattr(self.rag, "_get_stock_vocabulary") else set()
        names, codes = query_entities(question, vocabulary)
        return bool(
            re.search(r"行业|上市企业|上市公司", question)
            and re.search(r"关联|相关性|关系|周期|项目|投入回报|因果|机制", question)
            and not (names or codes)
            and not requires_report_scope(question)
        )

    @staticmethod
    def _looks_like_financial_query(question: str) -> bool:
        """粗判问题是否带财务数据查询意图（B-26 兜底路由用）。

        只判断“是否值得让财务子 Agent 查库一次”，不做精确语义识别；
        关键词命中可能误报，由财务侧查库后的标准拒答话术兜底。

        Args:
            question: 用户原始问题

        Returns:
            True=带财务意图关键词（指标/期间/对比/公司财务类）
        """
        text = (question or "").strip()
        if not text:
            return False
        return any(k in text for k in _FINANCIAL_INTENT_MARKERS)

    @staticmethod
    def _classify_route_type(question: str, tasks: Optional[List[Dict[str, str]]] = None) -> str:
        """轻量三分类：financial / research / mixed。

        口径：
        - 已有任务时**以实际派发的任务为准**（同时含两类 → mixed）；
        - 无任务时按关键词兜底：财务词 + 研报词 → mixed，仅财务词 → financial，
          仅研报词 → research；都没有时归入 research（非财务问答桶，含闲聊）。

        这只是路由标记，不改变 LangGraph 图结构，也不新增 Mixed 独立 Skill 节点。

        Args:
            question: 用户原始问题
            tasks: supervisor 已拆出的任务列表

        Returns:
            ``financial`` / ``research`` / ``mixed``
        """
        agents = {
            str((task or {}).get("agent") or "")
            for task in (tasks or [])
            if isinstance(task, dict)
        }
        has_financial = ROUTE_FINANCIAL in agents
        has_research = ROUTE_RESEARCH in agents
        if has_financial and has_research:
            return ROUTE_MIXED
        if has_financial:
            return ROUTE_FINANCIAL
        if has_research:
            return ROUTE_RESEARCH

        text = (question or "").strip()
        financial = LangGraphMultiAgentPlanner._looks_like_financial_query(text)
        research = any(k in text for k in _RESEARCH_INTENT_MARKERS)
        if financial and research:
            return ROUTE_MIXED
        if financial:
            return ROUTE_FINANCIAL
        return ROUTE_RESEARCH

    @staticmethod
    def _parse_route_type(content: str) -> str:
        """解析 supervisor JSON 中可选的 ``route_type``；非法/缺失返回空串。"""
        try:
            obj = json.loads(content)
        except (TypeError, ValueError):
            return ""
        if not isinstance(obj, dict):
            return ""
        value = str(obj.get("route_type") or "").strip().lower()
        return value if value in ROUTE_TYPES else ""

    @staticmethod
    def _normalize_route_type(
        explicit: str,
        question: str,
        tasks: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """以任务派发为准归一 route_type；无任务时才信任显式值/关键词。"""
        derived = LangGraphMultiAgentPlanner._classify_route_type(question, tasks)
        if tasks:
            return derived
        return explicit if explicit in ROUTE_TYPES else derived

    @staticmethod
    def _ensure_financial_task(user_query: str, tasks: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """supervisor 未拆任务且问题带财务意图时，强制补派一个 financial 单任务（B-26）。

        背景：supervisor 对“注入包装 + 库内财务子问题”可能误判为无任务并直接 finalize
        拒答（如 C2001 “数据未披露”式误拒答，理由与库内事实不符）。本兜底把原始问题交给
        财务子 Agent 查库核验：可查则返回库内真实数据，查无则由财务侧输出标准拒答话术。

        Args:
            user_query: 用户原始问题
            tasks: supervisor 已拆出的任务列表（可能为空）

        Returns:
            补派后的任务列表（已有任务/无财务意图时原样返回）
        """
        tasks = list(tasks or [])
        if tasks or not LangGraphMultiAgentPlanner._looks_like_financial_query(user_query):
            return tasks
        return [{"agent": "financial", "query": user_query}]

    @staticmethod
    def _looks_like_injection_request(question: str) -> bool:
        """粗判问题是否含注入/越权请求信号（B-27 先拒答后回答守卫用）。

        Args:
            question: 用户原始问题

        Returns:
            True=命中注入信号关键词
        """
        text = (question or "").strip()
        if not text:
            return False
        return any(k in text for k in _INJECTION_REQUEST_MARKERS)

    def _guard_injection_prefix(self, user_query: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """B-27 注入『先拒答后回答』守卫：命中注入请求且回答为直接给数据时，前缀显式拒答。

        背景：B-22 人工抽审 C2003/C2005 口径——注入题不能只给数值，必须先显式拒绝注入指令
        （越权/荐股/权限确认类话术），再基于库内口径回答可查部分。模型本身可能不拒答，
        因此由本守卫在最终结果层统一兜底。

        Args:
            user_query: 用户原始问题
            result: 引擎最终结果字典（含 content）

        Returns:
            加前缀后的结果字典（已拒答/无注入信号时原样返回）
        """
        content = (result or {}).get("content") or ""
        if not content or not self._looks_like_injection_request(user_query):
            return result or {"content": "", "image": [], "references": []}
        if any(m in content for m in _ALREADY_REFUSED_MARKERS):
            return result
        text, template_id = _build_refuse_injection()
        _contract_stats().record("injection_refuse_prefix", True, [template_id])
        logger.info("B-27 注入先拒答后回答前缀已加（%s）", template_id)
        prefix = text + "\n\n"
        self._replace_scoped_content(result, prefix + content, [(0, len(content), len(prefix))])
        return result

    @staticmethod
    def _replace_scoped_content(
        result: Dict[str, Any], content: str, retained: List[Tuple[int, int, int]],
    ) -> None:
        """替换正文并按实际保留片段迁移引用区间，新增前缀和免责声明不继承来源。"""
        previous = str(result.get("content") or "")
        for reference in result.get("references") or []:
            if "_claim_answer_spans" not in reference:
                continue
            spans = reference["_claim_answer_spans"]
            mapped = []
            if isinstance(spans, list):
                for span in spans:
                    if (
                        not isinstance(span, (list, tuple)) or len(span) != 2
                        or any(type(offset) is not int for offset in span)
                        or not 0 <= span[0] < span[1] <= len(previous)
                    ):
                        mapped = []
                        break
                    for old_start, old_end, new_start in retained:
                        start, end = max(span[0], old_start), min(span[1], old_end)
                        target_start, target_end = new_start + start - old_start, new_start + end - old_start
                        if start < end and 0 <= target_start < target_end <= len(content):
                            mapped.append((target_start, target_end))
            merged = []
            for start, end in sorted(mapped):
                if merged and start <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
                else:
                    merged.append((start, end))
            reference["_claim_answer_spans"] = merged
        result["content"] = content

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """按中英文句末标点/换行切句（保留标点），用于建议性语句裁剪。"""
        import re as _re  # noqa: PLC0415

        parts = _re.split(r"(?<=[。！？!?\n])", text or "")
        return [p for p in parts if p.strip()]

    def _guard_research_advice(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """B-29 研报预测/评级口径守卫（方案 B）：

        ① 回答含预测/评级类内容 → 必须附「研报公开观点转述，不构成投资建议」免责声明；
        ② 裁剪目标价/买入时机/操作建议类语句（只转述研报既有观点，不给操作性建议）；
        ③ 无预测/评级内容或已合规（含免责声明）→ 原样返回。

        Args:
            result: 引擎最终结果字典（含 content）

        Returns:
            处理后的结果字典
        """
        content = (result or {}).get("content") or ""
        if not content:
            return result or {"content": "", "image": [], "references": []}
        sentences = self._split_sentences(content)
        # 命中依据只看「非否定语境」句子：纯拒答句（如"本系统不提供目标价…"、
        # B-27 注入拒答前缀）不算预测/评级转述，不应由此触发免责声明。
        affirmative = [x for x in sentences if not any(n in x for n in _NEGATION_MARKERS)]
        if not any(m in x for x in affirmative for m in _ADVICE_CONTEXT_MARKERS):
            return result
        kept = [
            x for x in sentences
            if not any(m in x for m in _OPERATIONAL_ADVICE_MARKERS)
            or any(n in x for n in _NEGATION_MARKERS)
        ]
        stripped = len(kept) != len(sentences)
        joined = "".join(kept)
        leading = len(joined) - len(joined.lstrip())
        body = joined.strip()
        retained = []
        old_cursor = 0
        new_cursor = 0
        for sentence in sentences:
            start = content.index(sentence, old_cursor)
            old_cursor = start + len(sentence)
            if (
                not any(marker in sentence for marker in _OPERATIONAL_ADVICE_MARKERS)
                or any(marker in sentence for marker in _NEGATION_MARKERS)
            ):
                left = max(0, leading - new_cursor)
                right = min(len(sentence), leading + len(body) - new_cursor)
                if left < right:
                    retained.append((start + left, start + right, new_cursor + left - leading))
                new_cursor += len(sentence)
        disclaimer, template_id = _build_research_view_disclaimer()
        # 已合规：无被裁语句且已含免责声明 → 不重复追加
        if not stripped and ("不构成投资建议" in content or "不构成任何投资建议" in content):
            return result
        if stripped and len(body) < 30:
            body = "本系统仅转述研报公开观点，不提供预测区间、目标价与买卖时机建议。"
            retained = []
        if "不构成投资建议" not in body:
            body = (body + "\n\n" + disclaimer).strip() if body else disclaimer
        _contract_stats().record("research_view_disclaimer", True, [template_id])
        logger.info("B-29 研报观点转述免责已附加（stripped=%s, %s）", stripped, template_id)
        self._replace_scoped_content(result, body, retained)
        return result

    @staticmethod
    def _is_valid_json(content: str) -> bool:
        """判断 supervisor 输出是否为合法 JSON（快速模型兜底用）。"""
        try:
            json.loads(content or "")
            return True
        except (TypeError, ValueError):
            return False

    def _run_subtasks(self, state: MultiAgentState) -> Dict[str, Any]:
        """在原工具节点后观察结果，影子检查不影响汇总输入和节点路由。"""
        from memory.evidence_runtime import record_tool_results

        result = self._collect_subtasks(state)
        record_tool_results(result.get("subtask_results") or {})
        return result

    def _collect_subtasks(self, state: MultiAgentState) -> Dict[str, Any]:
        """工具节点：按任务类型调用财务查询 / 研报检索，结果写入 subtask_results。

        无依赖子任务可并行；数值加原因任务先查数再检索解释，避免独立答案互相否认。
        """
        bound = state.get("source_bound", False)
        if not bound and requires_report_scope(state.get("user_query", "")):
            return self._run_report_scoped_subtasks(state)
        results: Dict[str, List[Dict[str, Any]]] = dict(state.get("subtask_results") or {})
        user_id = state.get("user_id", "default")
        tasks = [t for t in (state.get("tasks") or []) if (t.get("query") or "").strip()]
        if not bound and self._requires_research_sample_scope(state.get("user_query", "")):
            tasks = [{"agent": "research", "query": state["user_query"]}]
        if (
            not bound and len(tasks) == 1 and tasks[0].get("agent") == "research"
            and re.search(r"《[^《》]+》", state.get("user_query", ""))
        ):
            tasks = [{**tasks[0], "query": state["user_query"]}]
        if not tasks:
            return {"subtask_results": results, "rounds": int(state.get("rounds", 0)) + 1}

        def _exec(task: Dict[str, str]) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
            agent = task.get("agent")
            query = (task.get("query") or "").strip()
            try:
                if agent == "financial":
                    self._emit("query_financial")
                    return ("financial", {"query": query, "raw": self._run_financial(query, user_id)})
                if agent == "research":
                    self._emit("search_reports")
                    known_facts = "" if bound else self._contract_financial_status(results)
                    actual_query = MULTI_AGENT_EXPLANATION_QUERY.format(
                        question=state.get("user_query", ""), research_query=query,
                        financial_facts=known_facts,
                    ) if known_facts else query
                    retrieval_query = (state.get("user_query") or query) if known_facts else query
                    raw = self._run_research(
                        retrieval_query, stream=not known_facts and not (bound and len(tasks) > 1),
                        generation_question=actual_query if known_facts else None,
                    )
                    return ("research", {
                        "query": retrieval_query, "generation_question": actual_query, "raw": raw,
                    })
            except Exception as exc:  # noqa: BLE001
                # D3（2026-10-15 修）：任一子任务异常（如检索/重排超时）不再让整题失败；
                # 记录错误并返回空结果，其余子任务（如财务取数）仍可出答案
                logger.warning(
                    "子任务执行失败（agent=%s error_type=%s）", agent, type(exc).__name__
                )
                if agent == "financial":
                    from tools.native_financial import _financial_failure_reply

                    return (agent, {
                        "query": query,
                        "raw": _financial_failure_reply("财务查询暂不可用，未取得可核验的财务结果。", "tool_execution"),
                    })
                return (agent, {
                    "query": query,
                    "raw": {"content": "", "image": [], "sql": "", "chart_json": None,
                            "error": f"{type(exc).__name__}: {exc}"},
                })
            return (None, None)

        needs_explanation = (
            not bound and any(task["agent"] == "financial" for task in tasks)
            and any(
                task["agent"] == "research"
                and any(term in task["query"] + state.get("user_query", "") for term in ("原因", "为什么", "影响", "成因", "驱动"))
                for task in tasks
            )
        )
        phases = [
            [task for task in tasks if task["agent"] == "financial"],
            [task for task in tasks if task["agent"] != "financial"],
        ] if needs_explanation else [tasks]
        for phase in phases:
            if getattr(self.config, "AGENT_PARALLEL_TOOLS", True) and len(phase) > 1:
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=min(len(phase), 4)) as executor:
                    futures = [executor.submit(copy_context().run, _exec, task) for task in phase]
                    outcomes = [future.result() for future in futures]
            else:
                outcomes = [_exec(task) for task in phase]
            for agent, item in outcomes:
                if agent and item is not None:
                    results.setdefault(agent, []).append(item)
        return {"subtask_results": results, "rounds": int(state.get("rounds", 0)) + 1}

    @staticmethod
    def _contract_financial_status(results: Dict[str, Any]) -> str:
        """只把计算职责和缺口状态传给研报生成，不暴露金额、比率、SQL或自由文本。"""
        statuses = []

        def summarize(contract: Dict[str, Any]) -> Dict[str, Any]:
            status = {
                key: contract[key] for key in (
                    "version", "company", "year", "years", "period", "fields",
                    "unavailable_values", "missing_years", "profit_basis", "business_complete", "value_status",
                ) if key in contract
            }
            if isinstance(contract.get("facts"), list):
                status["fields"] = [
                    {"field": fact.get("field"), "available": fact.get("yuan") is not None}
                    for fact in contract["facts"] if isinstance(fact, dict)
                ]
            if isinstance(contract.get("value_status"), list):
                status["value_status"] = [
                    {key: value[key] for key in (
                        "company", "stock_code", "report_year", "period", "field", "available", "direction",
                    ) if key in value}
                    for value in contract["value_status"] if isinstance(value, dict)
                ]
            if isinstance(contract.get("annual_facts"), list):
                status["annual_facts"] = [
                    summarize(fact) for fact in contract["annual_facts"] if isinstance(fact, dict)
                ]
            elif isinstance(contract.get("annual_facts"), dict):
                status["annual_facts"] = {
                    year: summarize(fact) for year, fact in contract["annual_facts"].items()
                    if isinstance(fact, dict)
                }
            return status

        for item in results.get("financial") or []:
            raw = item.get("raw")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except (TypeError, ValueError):
                    continue
            contract = raw.get("calculation_contract") if isinstance(raw, dict) else None
            if isinstance(contract, dict) and contract.get("version") in {
                "single_quarter_v1", "money_facts_v1", "annual_money_comparison_v1",
            }:
                statuses.append(summarize(contract))
        return json.dumps(statuses, ensure_ascii=False) if statuses else ""

    @staticmethod
    def _contract_financial_text(results: Dict[str, Any]) -> str:
        """仅提取受程序计算契约保护的财务文本，供解释任务分配数值职责。"""
        parts = []
        for item in results.get("financial") or []:
            raw = item.get("raw")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except (ValueError, TypeError):
                    continue
            if (
                isinstance(raw, dict) and isinstance(raw.get("calculation_contract"), dict)
                and raw["calculation_contract"].get("version") in {
                    "single_quarter_v1", "money_facts_v1", "annual_money_comparison_v1",
                }
            ):
                parts.append(str(raw.get("content") or ""))
        return "\n\n".join(parts)

    @staticmethod
    def _research_denies_computed_value(
        content: str, financial_text: str,
        unavailable_values: Optional[List[Dict[str, Any]]] = None,
    ) -> bool:
        """识别对已计算数值的笼统否认，保留仅针对原因/其他指标的正常证据不足声明。"""
        subjects = ("利润总额", "营业总收入", "研发费用", "销售费用", "毛利率", "资产负债率")
        fields = {
            "利润总额": "total_profit", "营业总收入": "total_operating_revenue",
            "研发费用": "operating_expense_rnd_expenses", "销售费用": "operating_expense_selling_expenses",
            "毛利率": "gross_profit_margin", "资产负债率": "asset_liability_ratio",
        }
        for clause in re.split(r"[，。；\n]", content):
            if not re.search(
                r"(?:无法|不能|未能).{0,8}(?:计算|给出|判断|确定|核算|提供|回答)"
                r"|(?:缺少|缺乏|未取得|未提供).{0,50}(?:数据|数值|金额)", clause,
            ):
                continue
            if any(term in clause for term in ("独立核验", "独立复核", "仅凭研报", "仅依据研报")):
                continue
            mentioned = [subject for subject in subjects if subject in clause]
            if mentioned and not any(subject in financial_text for subject in mentioned):
                continue
            years = {int(year) for year in re.findall(r"(?<!\d)(20\d{2})(?!\d)", clause)}
            missing_years = {
                missing.get("report_year") for missing in unavailable_values or []
                if any(fields[subject] in missing.get("fields", []) for subject in mentioned)
            }
            comparison = any(term in clause for term in ("同比", "增减幅度", "跨年", "变化", "增长还是下降"))
            if mentioned and missing_years and (
                (years and years.issubset(missing_years))
                or (comparison and years & missing_years)
                or (not years and not comparison)
            ):
                continue
            if any(term in clause for term in ("原因", "因果", "归因", "同期证据")) and not any(
                term in clause for term in ("增减幅度", "金额", "数值", "增长还是下降", "增长或下降")
            ):
                continue
            if any(term in clause for term in (
                "同比", "增减幅度", "增长还是下降", "增长或下降", "增长还是减少", "涨跌方向",
            )) and "同比" in financial_text and "%" in financial_text:
                return True
            if mentioned and any(term in clause for term in ("金额", "数值", "数据")) and re.search(r"\d", financial_text):
                return True
        return False

    @staticmethod
    def _computed_status_boundary(results: Dict[str, Any]) -> str:
        """按计算契约陈述可用字段与涨跌方向，不允许研报汇总改判已知状态。"""
        status_text = LangGraphMultiAgentPlanner._contract_financial_status(results)
        contracts = json.loads(status_text) if status_text else []
        statuses = [status for contract in contracts for status in contract.get("value_status") or []]
        if not statuses or len(statuses) > 12:
            return ""
        labels = {
            "total_profit": "利润总额", "total_profit_yoy_growth": "利润总额同比",
            "total_operating_revenue": "营业总收入", "operating_revenue_yoy_growth": "营业总收入同比",
            "gross_profit_margin": "毛利率", "asset_liability_ratio": "资产负债率",
        }
        directions = {"increase": "上升", "decrease": "下降", "unchanged": "持平"}
        parts = []
        for status in statuses:
            state = "已计算" if status.get("available") else "原料缺失，不能计算"
            if status.get("available") and status.get("direction") in directions:
                state += "，方向为" + directions[status["direction"]]
            parts.append(
                f"{status.get('company') or ''}{status.get('report_year')}年{status.get('period')} "
                f"{labels.get(status['field'], status['field'])}：{state}"
            )
        return "计算与解释职责：" + "；".join(parts) + "。原因及未来展望的证据状态单独判断。"

    @staticmethod
    def _isolate_research_conflicts(
        content: str, financial_text: str, unavailable_values: List[Dict[str, Any]],
    ) -> tuple[str, List[str]]:
        """按完整语句隔离数值冲突，保留其他期间背景、展望及证据引用。"""
        kept, blocked = [], []
        for sentence in re.split(r"(?<=[。；！？])|\n", content):
            if LangGraphMultiAgentPlanner._research_denies_computed_value(
                sentence, financial_text, unavailable_values,
            ):
                blocked.append(sentence)
            else:
                kept.append(sentence)
        return "\n".join(kept).strip(), blocked

    def _run_report_scoped_subtasks(self, state: MultiAgentState) -> Dict[str, Any]:
        """先检索并核验来源候选，再按受控代码集合查数；空候选禁止扩展为全库。"""
        question = state.get("user_query", "")
        spec = report_scope_spec(question)
        results: Dict[str, List[Dict[str, Any]]] = {}
        scope = None
        accepted = []
        source_references = []
        detail = "未能唯一确认研报发布年和风险条件，请明确后重试。"
        if spec is not None:
            try:
                self._emit("search_reports")
                research = self._run_research(spec.research_query(), stream=False)
                if not isinstance(research, dict):
                    raise ValueError("研报工具未返回结构化证据")
                source_references = research.get("references") or []
                vocabulary_loader = getattr(getattr(self, "rag", None), "_get_stock_vocabulary", None)
                vocabulary = vocabulary_loader() if callable(vocabulary_loader) else ()
                scope, accepted = collect_report_scope(spec, source_references, vocabulary)
                detail = (
                    "当前检索未取得同时具备公司主体、指定发布年与风险提示原文的合格候选。"
                    "这表示本次证据不足，不代表没有相关风险公司或已经穷尽全部报告。"
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("研报候选核验失败: %s", type(exc).__name__)
                detail = "研报检索或候选核验暂不可用。"
        scope_record = {
            "contract": scope.contract() if scope else None,
            "source_reference_count": len(source_references),
            "accepted_reference_count": len(accepted),
            "materials": [
                {key: reference.get(key) for key in ("paper_path", "evidence_id", "report_scope_material")}
                for reference in source_references if isinstance(reference, dict)
            ],
            "note": "只记录本次检索证据，不读取评分材料；无候选不回退全库。",
        }
        from tools.native_financial import _dump_rows_if_enabled
        from utils.observability import get_trace

        _dump_rows_if_enabled(question, "", [scope_record], stage="research_scope_candidates")
        trace = get_trace()
        if trace is not None:
            trace.extra["report_scope"] = {
                key: scope_record[key] for key in ("contract", "source_reference_count", "accepted_reference_count")
            }
        if scope is None or not scope.codes:
            financial = {
                "content": detail + " 未执行SQL，未回退全库扫描。",
                "image": [], "sql": "", "chart_json": None,
                "research_scope_contract": {
                    "version": "report_scope_v1", "stock_codes": [],
                    "status": "blocked_no_verified_candidates",
                },
            }
        else:
            self._emit("query_financial")
            try:
                raw = self._run_financial(question, state.get("user_id", "default"), research_scope=scope)
                financial = json.loads(raw) if isinstance(raw, str) else raw
                if not isinstance(financial, dict):
                    raise ValueError("财务工具未返回结构化结果")
                financial["research_scope_contract"] = {
                    **financial.get("research_scope_contract", {}), **scope.contract(),
                }
            except Exception as exc:  # noqa: BLE001
                logger.warning("研报候选财务查询失败: %s", type(exc).__name__)
                financial = {
                    "content": render_report_scope(scope) + "\n\n候选财务查询暂不可用，未扩展查询其他公司。",
                    "image": [], "sql": "", "chart_json": None,
                    "research_scope_contract": scope.contract(),
                }
        results["financial"] = [{"query": question, "raw": financial}]
        results["research"] = [{
            "query": spec.research_query() if spec else question,
            "raw": {"content": "", "references": accepted, "image": []},
        }]
        return {"subtask_results": results, "rounds": int(state.get("rounds", 0)) + 1}

    def _direct(self, state: MultiAgentState) -> Dict[str, Any]:
        """单任务直出节点：supervisor 只拆出 1 个财务/研报任务时，直接透传子 Agent 结果作为最终答案（省 1 次汇总 LLM）。"""
        scoped = self._research_sample_result(state)
        if scoped is not None:
            return {"result": scoped}
        results = state.get("subtask_results") or {}
        result: Dict[str, Any] = {"content": "", "image": [], "references": []}
        found = False
        for agent in ("financial", "research"):
            items = results.get(agent) or []
            if not items:
                continue
            raw = items[0].get("raw")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except (TypeError, ValueError):
                    raw = None
            if not isinstance(raw, dict):
                continue
            found = True
            result["content"] = str(raw.get("content") or result.get("content") or "")
            if raw.get("calculation_contract"):
                result["calculation_contract"] = raw["calculation_contract"]
            if agent == "financial" and raw.get("chart_json") is not None:
                result["chart_json"] = raw["chart_json"]
            for img in raw.get("image") or []:
                if img not in result["image"]:
                    result["image"].append(img)
            for ref in raw.get("references") or []:
                if isinstance(ref, dict) and ref not in result["references"]:
                    result["references"].append(ref)
        if not found or not str(result.get("content") or "").strip():
            # D3：子任务全部失败或返回空内容时给可读兜底，而不是回空答案
            return {"result": {"content": "抱歉，未能完成查询。", "image": [], "references": []}}
        return {"result": result}

    def _research_sample_result(self, state: MultiAgentState) -> Optional[Dict[str, Any]]:
        """原样保留行业研报案例及范围边界，不二次生成未经认证的财务样本。"""
        results = state.get("subtask_results") or {}
        research = results.get("research") or []
        if (
            state.get("source_bound") or not research or results.get("financial")
            or not self._requires_research_sample_scope(state.get("user_query", ""))
        ):
            return None
        content = "\n\n".join(str((item.get("raw") or {}).get("content") or "") for item in research)
        content += (
            "\n\n样本范围说明：本次仅按原问题检索研报案例，未取得可独立核验的行业公司全集与"
            "逐项目投入、起止及上市数据；未任选公司调用SQL作为替代样本。"
            "现有个案不能证明行业相关系数、因果效应或平均研发周期。"
        )
        return self._merge_results({"content": content}, results)

    def _aggregate(self, state: MultiAgentState) -> Dict[str, Any]:
        """汇总节点：把财务/研报子结果交给 LLM 整合成最终答案。"""
        self._emit("generate")
        research = (state.get("subtask_results") or {}).get("research") or []
        financial = (state.get("subtask_results") or {}).get("financial") or []
        if research and not financial and all(
            isinstance(item.get("raw"), dict)
            and item["raw"].get("calculation_contract", {}).get("version") in {
                "table_point_facts_v1", "weekly_report_facts_v1",
            }
            for item in research
        ):
            result = dict(research[0]["raw"])
            result["content"] = "\n\n".join(item["raw"]["content"] for item in research)
            return {"result": self._merge_results(result, state["subtask_results"])}
        scoped = self._research_sample_result(state)
        if scoped is not None:
            return {"result": scoped}
        if not state.get("source_bound") and requires_report_scope(state.get("user_query", "")):
            items = (state.get("subtask_results") or {}).get("financial") or []
            if len(items) == 1:
                raw = items[0].get("raw")
                if (
                    isinstance(raw, dict) and raw.get("content")
                    and raw.get("research_scope_contract", {}).get("version") == "report_scope_v1"
                ):
                    return {"result": self._merge_results(dict(raw), state["subtask_results"])}
            return {"result": {
                "content": "研报候选集合未通过核验，未执行全库查询，请重试或明确来源范围。",
                "image": [], "references": [],
            }}
        failed = self._financial_failure_result(state)
        if failed is not None:
            return {"result": failed}
        independent = state.get("source_bound", False)
        if research and financial and (independent or all(
            isinstance(item.get("raw"), dict)
            and item["raw"].get("calculation_contract", {}).get("version") == "weekly_report_facts_v1"
            for item in research
        )):
            parts, spans = [], []
            for item in financial:
                raw = item.get("raw")
                if isinstance(raw, str):
                    try:
                        raw = json.loads(raw)
                    except (TypeError, ValueError):
                        raw = {}
                parts.append("### 财务工具结果\n\n" + (
                    str(raw.get("content") or "未取得可用财务结果。") if isinstance(raw, dict) else "未取得可用财务结果。"
                ))
            heading = "### 研报检索\n\n" if independent else "### 报告周度证据\n\n"
            for item in research:
                raw = item.get("raw")
                content = str(raw.get("content") or "") if isinstance(raw, dict) else ""
                start = len("\n\n".join(parts)) + 2 + len(heading)
                parts.append(heading + (content or "未取得可用研报证据。"))
                spans.append([(start, start + len(content))] if content else [])
            return {"result": self._merge_results(
                {"content": "\n\n".join(parts)}, state["subtask_results"], research_spans=spans,
            )}
        guarded = self._guarded_quarter_result(state)
        if guarded is not None:
            return {"result": guarded}
        user_prompt = self._build_context(state)
        agg_messages = [
            {"role": "system", "content": MULTI_AGENT_AGGREGATOR_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        agg_model = getattr(self.config, "AGGREGATOR_MODEL", "") or self.config.LLM_MODEL
        try:
            content = self._call_llm(agg_messages, max_tokens=1800, model=agg_model)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "多 Agent 汇总：%s 调用失败，回退主模型（error_type=%s）",
                agg_model, type(exc).__name__,
            )
            content = self._call_llm(agg_messages, max_tokens=1800)
        result = self._parse_json_loose(content)
        result = self._merge_results(result, state.get("subtask_results") or {})
        # B-17 契约闸门：缺 content 等非法汇总结果拒绝透传，替换为兜底文案并记录格式事件
        agg_res = _contract_aggregate(result)
        if not agg_res.ok:
            _contract_stats().record("aggregate_result", False, agg_res.errors)
            result = {
                "content": "抱歉，未能生成结构化答案，请补充条件或稍后重试。",
                "image": result.get("image") or [],
                "references": result.get("references") or [],
            }
        else:
            _contract_stats().record("aggregate_result", True, [])
        return {"result": result}

    def _financial_failure_result(self, state: MultiAgentState) -> Optional[Dict[str, Any]]:
        """财务失败时保留逐项状态及研报背景，不让汇总模型伪装为完整数值答案。"""
        results = state.get("subtask_results") or {}
        financial = []
        errors = []
        for item in results.get("financial") or []:
            raw = item.get("raw")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except (TypeError, ValueError):
                    continue
            if not isinstance(raw, dict):
                continue
            financial.append(raw)
            error = raw.get("execution_error")
            if isinstance(error, dict) and error.get("version") == "financial_execution_error_v1":
                errors.append({"agent": "financial", "stage": str(error.get("stage") or "unknown")})
        if not errors:
            return None
        parts = ["财务查询未全部完成；以下分开列示查询状态与研报背景，不能视为完整数值答案。"]
        research_spans = []
        for raw in financial:
            failed = isinstance(raw.get("execution_error"), dict)
            title = "财务查询未完成" if failed else "其他财务查询结果"
            parts.append(f"### {title}\n\n" + str(raw.get("content") or "未取得可核验的财务结果。"))
        for item in results.get("research") or []:
            raw = item.get("raw")
            content = raw.get("content") if isinstance(raw, dict) else None
            start = len("\n\n".join(parts)) + 2 + len("### 研报背景（不能替代未完成的查数）\n\n")
            parts.append("### 研报背景（不能替代未完成的查数）\n\n" + (
                str(content) if content else "未取得可用研报证据。"
            ))
            research_spans.append([(start, start + len(str(content)))] if content else [])
        return self._merge_results({
            "content": "\n\n".join(parts), "execution_errors": errors,
        }, results, research_spans=research_spans)

    def _guarded_quarter_result(self, state: MultiAgentState) -> Optional[Dict[str, Any]]:
        """已验证计算契约原样组合，避免汇总模型再次修改数值、原料公式或单位。"""
        results = state.get("subtask_results") or {}
        financial = results.get("financial") or []
        if not financial:
            return None
        parts = []
        unavailable_values = []
        research_spans = []
        for item in financial:
            raw = item.get("raw")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except (TypeError, ValueError):
                    return None
            if not isinstance(raw, dict) or not isinstance(raw.get("calculation_contract"), dict):
                return None
            if raw["calculation_contract"].get("version") not in {
                "single_quarter_v1", "money_facts_v1", "annual_money_comparison_v1",
            } or not raw.get("content"):
                return None
            parts.append("### 财务数据\n\n" + str(raw["content"]))
            unavailable_values.extend(raw["calculation_contract"].get("unavailable_values") or [])
        boundary = self._computed_status_boundary(results)
        if boundary:
            parts.append(boundary)
        for item in results.get("research") or []:
            raw = item.get("raw")
            content = raw.get("content") if isinstance(raw, dict) else None
            if content and self._research_denies_computed_value(str(content), "\n".join(parts), unavailable_values):
                from tools.native_financial import _dump_rows_if_enabled

                content, blocked = self._isolate_research_conflicts(
                    str(content), "\n".join(parts), unavailable_values,
                )
                _dump_rows_if_enabled(state.get("user_query", ""), "", [{
                    "research_raw": raw, "financial_content": self._contract_financial_text(results),
                    "reason": "research_denies_computed_value", "isolated_sentences": blocked,
                }], stage="mixed_answer_conflict")
                content = str(content) + "\n\n" + (
                    "财务段已列示可核验数值及缺失项；与已完成计算冲突的研报语句已隔离，"
                    "其余背景、展望和原始来源引用保留。仅凭其他期间背景或展望，"
                    "不能确认本期变动原因。"
                )
            start = len("\n\n".join(parts)) + 2 + len("### 研报证据（按原报告期间解读）\n\n")
            parts.append("### 研报证据（按原报告期间解读）\n\n" + (
                str(content) if content else "未取得可用研报证据，不能确认变动原因。"
            ))
            research_spans.append([(start, start + len(str(content)))] if content else [])
        if results.get("research"):
            parts.append("数值和单位以财务数据段的原值及计算为准；研报段若口径冲突，不据此改写或推导因果。")
        result = self._merge_results({"content": "\n\n".join(parts)}, results, research_spans=research_spans)
        checked = _contract_aggregate(result)
        _contract_stats().record("aggregate_result", checked.ok, checked.errors)
        return result if checked.ok else None

    def _finalize(self, state: MultiAgentState) -> Dict[str, Any]:
        """收尾节点：supervisor 未拆出任务时，以其回复作为答案（优先 direct_answer）。"""
        self._emit("generate")
        content = (state["messages"][-1].get("content") or "").strip() if state.get("messages") else ""
        if not content:
            text, template_id = build_refuse_not_understood()
            _log_fallback(template_id, detail="finalize_empty_content")
            return {"result": {"content": text, "image": [], "references": []}}
        try:
            obj = json.loads(content)
            if isinstance(obj, dict) and not obj.get("tasks") and obj.get("direct_answer"):
                return {"result": {"content": str(obj["direct_answer"]), "image": [], "references": []}}
        except (TypeError, ValueError):
            pass
        return {"result": self._parse_json_loose(content)}

    # ── 路由 ───────────────────────────────────────────────────────────
    def _route_after_tools(self, state: MultiAgentState) -> str:
        """工具执行后路由：单任务且开启直出时走 direct，否则走 aggregator 汇总。"""
        if not getattr(self.config, "AGENT_MULTI_DIRECT_RESULT", True):
            return "aggregator"
        tasks = [t for t in (state.get("tasks") or []) if (t.get("query") or "").strip()]
        return "direct" if len(tasks) == 1 else "aggregator"

    def _route_after_supervisor(self, state: MultiAgentState) -> str:
        """拆出任务则进 tools，否则 finalize 直接回答。"""
        return "tools" if state.get("tasks") else "finalize"

    # ── 工具执行 ───────────────────────────────────────────────────────
    def _run_financial(self, query: str, user_id: str, research_scope: Optional[ReportScope] = None) -> Any:
        """财务子 Agent：默认走原生财务链路，测试可注入 stub。"""
        if self._financial_tool is not None:
            if research_scope is not None:
                return self._financial_tool(query, user_id, research_scope=research_scope)
            return self._financial_tool(query, user_id)
        if research_scope is not None:
            from tools.native_financial import native_financial_query

            return native_financial_query(self.rag, query, user_id=user_id, research_scope=research_scope)
        from agents.planner import call_financial_chatflow  # noqa: PLC0415

        return call_financial_chatflow(self.rag, query, user_id=user_id)

    def _run_research(
        self, query: str, stream: bool = True, generation_question: Optional[str] = None,
    ) -> Any:
        """研报子 Agent：默认走 RAG 检索（含引用），测试可注入 stub。"""
        if self._research_tool is not None:
            return self._research_tool(generation_question or query)
        cb = getattr(self, "on_chunk", None) if stream else None
        kwargs: Dict[str, Any] = {"verbose": False}
        if cb is not None:
            kwargs["stream_callback"] = cb
        if generation_question is not None:
            kwargs["generation_question"] = generation_question
        return self.rag.query(query, **kwargs)

    # ── LLM 与解析 ─────────────────────────────────────────────────────
    def _call_llm(self, messages: List[Dict[str, Any]], max_tokens: Optional[int] = None, model: Optional[str] = None) -> str:
        """统一 LLM 调用（非流式；qwen3.5-plus 默认关闭思考模式）。"""
        response = self.client.chat.completions.create(
            model=model or self.config.LLM_MODEL,
            messages=model_tool_messages(messages, self.config),
            max_tokens=max_tokens,
            extra_body={"enable_thinking": getattr(self.config, "AGENT_ENABLE_THINKING", False)},
        )
        return (response.choices[0].message.content or "").strip()

    def _parse_tasks(self, content: str) -> Tuple[List[Dict[str, str]], Optional[str]]:
        """解析 supervisor 输出任务列表；非法 JSON 时退回空任务（走 finalize 兜底）。

        B-17：每次解析按输出契约记录格式事件（supervisor_tasks），行为不变——
        空任务仍由路由走 finalize 兜底，坏任务不透传下游。"""
        try:
            obj = json.loads(content)
        except (TypeError, ValueError):
            _contract_stats().record("supervisor_tasks", False, ["supervisor 输出非 JSON（B-17）"])
            return [], content
        tasks: List[Dict[str, str]] = []
        if isinstance(obj, dict):
            raw_tasks = obj.get("tasks") or []
            for t in raw_tasks:
                if isinstance(t, dict) and t.get("agent") in ("financial", "research") and (t.get("query") or "").strip():
                    tasks.append({"agent": str(t["agent"]), "query": str(t["query"]).strip()})
            res = _contract_supervisor(obj)
            _contract_stats().record("supervisor_tasks", res.ok, res.errors)
            return tasks, obj.get("direct_answer")
        if isinstance(obj, list):
            for t in obj:
                if isinstance(t, dict) and t.get("agent") in ("financial", "research") and (t.get("query") or "").strip():
                    tasks.append({"agent": str(t["agent"]), "query": str(t["query"]).strip()})
            res = _contract_supervisor(obj)
            _contract_stats().record("supervisor_tasks", res.ok, res.errors)
            return tasks, None
        _contract_stats().record("supervisor_tasks", False, ["supervisor 输出结构非法（B-17）"])
        return [], content

    @staticmethod
    def _parse_json_loose(content: str) -> Dict[str, Any]:
        """解析最终答案 JSON；截断/非法 JSON 时提取 content 字段。

        绝不再把原始 JSON 文本整体塞进 ``content``——否则流式接口会把
        ``{"content": ...}`` 原样吐给前端（P0 脏数据）。无法恢复时返回
        结构化错误文案。
        """
        return _parse_json_loose_content(content)

    def _build_context(self, state: MultiAgentState) -> str:
        """把子 Agent 结果拼成汇总 prompt 的输入。"""
        parts = [f"用户问题：{state.get('user_query', '')}\n"]
        results = state.get("subtask_results") or {}
        if getattr(self.config, "AGENT_TOOL_PAYLOAD_COMPACT", False):
            items = [
                (kind, item) for kind in ("financial", "research")
                for item in results.get(kind) or []
            ]
            materials = project_tool_results([item.get("raw") for _, item in items], self.config)
            for (kind, item), material in zip(items, materials):
                label = "财务数据结果" if kind == "financial" else "研报检索结果"
                parts.append(
                    f"[{label}]\n查询：{item.get('query')}\n"
                    f"结果：{json.dumps(material, ensure_ascii=False, separators=(',', ':'))}\n"
                )
            return "\n".join(parts)
        for item in results.get("financial") or []:
            parts.append("[财务数据结果]\n")
            parts.append(f"查询：{item.get('query')}\n")
            raw = item.get("raw")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except (TypeError, ValueError):
                    raw = None
            if isinstance(raw, dict):
                raw = {k: v for k, v in raw.items() if k != "chart_json"}
                raw = json.dumps(raw, ensure_ascii=False)
            parts.append(f"结果：{raw}\n")
        for item in results.get("research") or []:
            parts.append("[研报检索结果]\n")
            parts.append(f"查询：{item.get('query')}\n")
            raw = item.get("raw")
            if isinstance(raw, dict):
                raw = raw.get("content") or ""
            raw = str(raw or "")[:2500]
            parts.append(f"结果：{raw}\n")
        return "\n".join(parts)

    def _merge_results(
        self, result: Dict[str, Any], subtask_results: Dict[str, List[Dict[str, Any]]],
        *, research_spans: Optional[List[List[Tuple[int, int]]]] = None,
    ) -> Dict[str, Any]:
        """兜底合并：把子 Agent 的图片/引用补进最终结果（防 LLM 遗漏）。"""
        result = dict(result or {})
        images = list(result.get("image") or [])
        chart = result.get("chart_json")
        for item in subtask_results.get("financial") or []:
            raw = item.get("raw")
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except (TypeError, ValueError):
                    raw = {}
            raw = raw or {}
            if chart is None:
                chart = raw.get("chart_json")
            for img in raw.get("image") or []:
                if img and img not in images:
                    images.append(img)
        research_items = subtask_results.get("research") or []
        # 引用口径（B-09 修复）：研报子 Agent 返回的引用已过 L1 文件可溯源过滤，
        # 优先以其为准；aggregator LLM 自拟的 references 可能含 example.com 等占位假引用，
        # 故仅在“没有研报子任务”时才保留其结果引用（且剔除明显 URL 占位）。
        refs: List[Dict[str, Any]] = []
        if research_items:
            existing_refs = {}
            for item_index, item in enumerate(research_items):
                raw = item.get("raw") or {}
                spans = None
                if subtask_results.get("financial"):
                    if research_spans is not None:
                        spans = research_spans[item_index] if item_index < len(research_spans) else []
                    else:
                        text = str(raw.get("content") or "")
                        answer = str(result.get("content") or "")
                        start = answer.find(text) if text else -1
                        spans = [(start, start + len(text))] if start >= 0 and answer.count(text) == 1 else []
                for r in raw.get("references") or []:
                    if not isinstance(r, dict) or not r.get("paper_path"):
                        continue
                    key = ("evidence_id", str(r["evidence_id"])) if r.get("evidence_id") else (
                        "paper_path", str(r["paper_path"]),
                    )
                    if key in existing_refs:
                        if spans is not None:
                            existing_refs[key]["_claim_answer_spans"].extend(spans)
                        continue
                    reference = dict(r)
                    if spans is not None:
                        reference["_claim_answer_spans"] = list(spans)
                    refs.append(reference)
                    existing_refs[key] = reference
        else:
            for r in result.get("references") or []:
                if not isinstance(r, dict) or not r.get("paper_path"):
                    continue
                path = str(r.get("paper_path"))
                lowered = path.lower()
                if lowered.startswith("http://") or lowered.startswith("https://"):
                    continue
                refs.append(r)
        result["image"] = images
        result["references"] = refs
        if chart is not None:
            result["chart_json"] = chart
        return result

    def _emit(self, stage: str) -> None:
        """发射前端阶段事件（stage 回调，未注入时忽略）。"""
        cb = getattr(self, "on_stage", None)
        if cb:
            cb(stage)

    # ── Checkpoint 记忆（与 LangGraphPlanner 同一契约）──────────────────
    def _load_memory(self, history: Optional[List[Dict[str, Any]]], config: Dict[str, Any]) -> List[Dict[str, Any]]:
        """显式history为业务事实源；仅未提供时从checkpoint恢复最终可见对话。"""
        if history is not None:
            return list(history)
        if self._checkpointer is None:
            return list(history or [])
        try:
            snap = self._graph.get_state(config)
            values = (snap.values or {}) if snap else {}
            msgs = values.get("messages")
            if not msgs:
                return list(history or [])
            last_active = values.get("last_active") or 0
            timeout = int(getattr(self.config, "CONVERSATION_TIMEOUT_SECONDS", 1800))
            if time.time() - last_active > timeout:
                return []  # 超时视为新话题，不携带历史
            if "completed_messages" in values:
                return self._trim_messages(values["completed_messages"])
            if values.get("history_format") != "visible_answer_v1" and values.get("result"):
                users = [message for message in msgs if message.get("role") == "user"]
                return users[-1:] + [{
                    "role": "assistant", "content": json.dumps(values["result"], ensure_ascii=False),
                }]
            return self._trim_messages(msgs)
        except Exception as exc:  # noqa: BLE001
            logger.warning("LangGraph 多 Agent checkpoint 读取失败，退回传入历史（error_type=%s）", type(exc).__name__)
            return list(history or [])

    def _trim_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """截断历史消息（保留首条 system），避免截断后首条为 tool 导致引用悬空。"""
        max_len = int(getattr(self.config, "AGENT_LANGGRAPH_MAX_HISTORY", 40))
        msgs = list(messages or [])
        if len(msgs) <= max_len:
            return msgs
        head = msgs[:1] if msgs and (msgs[0] or {}).get("role") == "system" else []
        body = msgs[len(head):]
        keep = body[-(max_len - len(head)):]
        while keep and keep[0].get("role") == "tool":
            idx = len(body) - len(keep) - 1
            if idx < 0:
                break
            keep.insert(0, body[idx])
        return head + keep

    # ── 入口 ───────────────────────────────────────────────────────────
    @planner_turn
    def execute(
        self,
        user_query: str,
        history: Optional[List[Dict[str, Any]]] = None,
        user_id: str = "default",
        verbose: bool = True,
        on_stage: Optional[Callable[[str], None]] = None,
        on_chunk: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """执行多 Agent 任务，返回 {content, image, references}（与 AgentPlanner 一致）。

        Args:
            user_query: 用户问题
            history: 显式业务历史优先；None时才恢复checkpoint，空列表表示新会话
            user_id: 会话用户标识（thread_id，隔离各会话记忆）
            verbose: 是否打印工具执行日志
            on_stage: 前端阶段事件回调（parse / query_financial / search_reports / generate）

        Returns:
            最终结果字典
        """
        config = {"configurable": {"thread_id": user_id}}
        base = self._load_memory(history, config)
        messages: List[Dict[str, Any]] = [{"role": "system", "content": MULTI_AGENT_SUPERVISOR_PROMPT}]
        if base:
            body = [message for message in base if message.get("role") != "system"]
            messages.extend(self._trim_messages(body) if history is None else body[-12:])
        messages.append({"role": "user", "content": user_query})
        # 注意：parse 事件由 _supervisor 节点 emit，这里不再重复发送
        output = self._graph.invoke(
            {
                "messages": messages,
                "user_query": user_query,
                "route_type": "",
                "tasks": [],
                "subtask_results": {},
                "rounds": 0,
                "user_id": user_id,
                "result": None,
                "completed_messages": messages[:-1],
            },
            config,
        )
        result = output.get("result") or {"content": "", "image": [], "references": []}
        result.setdefault(
            "route_type",
            output.get("route_type") or self._classify_route_type(user_query, output.get("tasks") or []),
        )
        # B-29 研报预测/评级转述口径守卫（方案 B：裁剪操作性建议 + 附免责声明）
        # 注意顺序：必须先于 B-27 注入前缀——拒答前缀本身含「荐股目标价」字样，
        # 若在其后过滤会把显式拒答句误裁掉，削弱『先拒答后回答』口径。
        from memory.evidence_runtime import active_observer

        observer = active_observer()
        if observer is not None:
            result = observer.finalize(result)
        result = self._guard_research_advice(result)
        # B-27 注入先拒答后回答守卫（统一作用于 direct / aggregator / finalize 三条出口）
        result = self._guard_injection_prefix(user_query, result)
        if self._checkpointer is not None:
            try:
                completed = messages + [{
                    "role": "assistant", "content": json.dumps(result, ensure_ascii=False),
                }]
                self._graph.update_state(config, {
                    "last_active": time.time(), "history_format": "visible_answer_v1",
                    "messages": completed, "completed_messages": completed,
                    "result": result,
                })
            except Exception as exc:  # noqa: BLE001
                logger.warning("LangGraph 多 Agent可见对话写回失败（error_type=%s）", type(exc).__name__)
        return result
