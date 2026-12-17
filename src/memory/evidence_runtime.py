"""请求内影子契约采集；不改变工具参数、答案、流式事件或SQL安全边界。"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import json
import logging
from threading import Lock
from typing import Any, Iterator

from core.evidence_contracts import EvidenceFact, fingerprint, inspect_requirements, propose_calculations, sql_row_facts


logger = logging.getLogger(__name__)
_OBSERVER: ContextVar[Any] = ContextVar("agent_evidence_shadow", default=None)


class ContractObserver:
    """只在本次请求保存有限结构化事实，历史助手文本不进入操作数。"""

    def __init__(self, contract: dict[str, Any], limit: int = 100) -> None:
        self.contract = deepcopy(contract)
        self.limit = limit
        self.facts: list[EvidenceFact] = []
        self.tools: list[dict[str, Any]] = []
        self.materials: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self.truncated = False
        self._lock = Lock()

    def observe_sql(
        self, sql: str, rows: list[dict[str, Any]],
        source_manifest: dict[str, Any] | None = None,
    ) -> None:
        """从执行节点接收真实行；结果指纹绑定本次原料，来源认证另行记录。"""
        facts = sql_row_facts(
            sql, rows[:self.limit], fingerprint(rows), self.contract["turn"], source_manifest,
        )
        with self._lock:
            remaining = self.limit - len(self.facts)
            self.facts.extend(facts[:remaining])
            self.truncated |= len(facts) > remaining or len(rows) > self.limit

    def observe_tools(self, results: dict[str, Any]) -> None:
        """工具返回值只作为候选；忽略模型自报verified、business_complete等标记。"""
        with self._lock:
            for tool, items in results.items():
                for item in items:
                    raw = item.get("raw")
                    if isinstance(raw, str):
                        try:
                            raw = json.loads(raw)
                        except ValueError:
                            raw = {}
                    raw = raw if isinstance(raw, dict) else {}
                    refs = raw.get("references") or []
                    for reference in refs:
                        if not isinstance(reference, dict):
                            continue
                        if len(self.materials) >= self.limit:
                            self.truncated = True
                            break
                        text = reference.get("_full_text") or reference.get("full_text") or reference.get("text") or ""
                        self.materials.append({
                            "source_id": reference.get("paper_path"),
                            "location": reference.get("chunk_index"),
                            "evidence_id": reference.get("evidence_id"),
                            "source_version": fingerprint(text) if text else None,
                            "status": "candidate", "numeric_binding": "unreviewed",
                        })
                    self.tools.append({
                        "tool": tool, "query": str(item.get("query") or ""),
                        "output_sha256": fingerprint(item.get("raw")),
                        "tool_status": "failed" if raw.get("error") or raw.get("error_type") or raw.get("execution_error") else "returned",
                        "reference_count": len(refs), "support_status": "candidate",
                        "legacy_calculation_claim": bool(raw.get("calculation_contract")),
                        "trusted_numeric_rows_observed": bool(self.facts) if tool == "financial" else False,
                    })
            if len(self.tools) > self.limit:
                self.tools = self.tools[:self.limit]
                self.truncated = True

    def report(self) -> dict[str, Any]:
        """导出影子检查；不推断答案正确率，不把缺少结构化事实判为真实不可答。"""
        with self._lock:
            return {
                "schema_version": self.contract["schema_version"], "mode": "shadow",
                "requirements": deepcopy(self.contract),
                "facts": [fact.to_dict() for fact in self.facts],
                "tools": deepcopy(self.tools), "errors": list(self.errors),
                "materials": deepcopy(self.materials),
                "truncated": self.truncated,
                "inspection": inspect_requirements(self.contract, self.facts, self.tools),
                "calculation_proposals": propose_calculations(self.contract, self.facts),
                "answer_modified": False, "additional_model_calls": 0,
            }


@contextmanager
def contract_scope(observer: ContractObserver | None) -> Iterator[None]:
    """绑定并在异常退出时恢复请求观察者，线程仅经已有copy_context显式继承。"""
    token = _OBSERVER.set(observer)
    try:
        yield
    finally:
        _OBSERVER.reset(token)


def record_sql_rows(
    sql: str, rows: list[dict[str, Any]], source_manifest: dict[str, Any] | None = None,
) -> None:
    """默认无操作；影子采集失败仅登记异常类型，不影响原SQL链路。"""
    observer = _OBSERVER.get()
    if observer is not None:
        try:
            observer.observe_sql(sql, rows, source_manifest)
        except Exception as exc:
            with observer._lock:
                observer.errors.append(type(exc).__name__)
            logger.warning("SQL影子契约采集失败: %s", type(exc).__name__)


def record_tool_results(results: dict[str, Any]) -> None:
    """在工具节点结束、汇总前观察候选；不接受工具自报计算作为受信原料。"""
    observer = _OBSERVER.get()
    if observer is not None:
        try:
            observer.observe_tools(results)
        except Exception as exc:
            with observer._lock:
                observer.errors.append(type(exc).__name__)
            logger.warning("工具影子契约采集失败: %s", type(exc).__name__)


def active_observer() -> Any:
    """返回当前请求受控观察者；影子模式和默认关闭路径均返回None。"""
    observer = _OBSERVER.get()
    return observer if observer is not None and hasattr(observer, "finalize") else None
