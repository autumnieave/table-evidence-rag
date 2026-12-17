"""按问题选择证据、缺项补查与预算停止；模型充分性判断不等于事实认证。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import time
from typing import Any, Callable

from core.evidence_context import build_evidence_context, prepare_evidence_hits
from core.interfaces import IReranker, IRetriever
from core.retrievers import explicit_report_indices
from core.rerankers import evidence_filter_reason
from prompts.pipeline import (
    ADAPTIVE_EVIDENCE_BOUNDARY_TEMPLATE, ADAPTIVE_EVIDENCE_PROMPT, ADAPTIVE_EVIDENCE_STOP_LABELS,
)


@dataclass(frozen=True)
class EvidenceBudget:
    """限制逻辑补查轮数、候选、判定输入、最终上下文与调度软时限。"""

    max_rounds: int = 1
    max_candidates: int = 100
    max_input_chars: int = 48000
    max_candidate_chars: int = 4000
    max_context_chars: int = 20000
    max_seconds: float = 90
    top_k: int = 50
    top_n: int = 10

    def __post_init__(self) -> None:
        if not 0 <= self.max_rounds <= 3 or not math.isfinite(self.max_seconds) or any(value <= 0 for value in (
            self.max_candidates, self.max_input_chars, self.max_candidate_chars,
            self.max_context_chars, self.max_seconds, self.top_k, self.top_n,
        )):
            raise ValueError("invalid_adaptive_evidence_budget")


def evidence_prompt(request: dict[str, Any]) -> str:
    """序列化不含金标或历史助手答案的候选判定请求。"""
    return ADAPTIVE_EVIDENCE_PROMPT + "\n" + json.dumps(request, ensure_ascii=False)


def bounded_generation_question(question: str, report: dict[str, Any] | None) -> str:
    """将尚未核实的需求告知生成器，不把模型判定或停止原因当作原文事实。"""
    if not report or report.get("model_assessed_sufficient"):
        return question
    return ADAPTIVE_EVIDENCE_BOUNDARY_TEMPLATE.format(
        question=question, reason=ADAPTIVE_EVIDENCE_STOP_LABELS.get(report["stop_reason"], "证据覆盖尚未确认"),
        missing="\n".join("- " + item for item in report.get("missing", [])) or "原题的证据覆盖尚未确认。",
    )


def validate_decision(raw: Any, materials: list[dict[str, Any]]) -> dict[str, Any]:
    """校验来源编号、原句及结构；引文在场不代表其语义支持已经认证。"""
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, dict) or type(raw.get("sufficient")) is not bool:
        raise ValueError("adaptive_decision_structure")
    selected, missing = raw.get("selected"), raw.get("missing")
    if not isinstance(selected, list) or not isinstance(missing, list):
        raise ValueError("adaptive_decision_lists")
    if len(missing) > 4 or any(not isinstance(item, str) or not item.strip() or len(item) > 300 for item in missing):
        raise ValueError("adaptive_missing_requirements")
    visible = {item["candidate_id"]: item["text"] for item in materials}
    grouped: dict[str, dict[str, Any]] = {}
    rejected = []
    for index, item in enumerate(selected):
        if not isinstance(item, dict):
            rejected.append({"index": index, "reason": "adaptive_selection_structure"})
            continue
        identifier, quote = item.get("candidate_id"), item.get("quote")
        if not isinstance(identifier, str) or identifier not in visible:
            reason = "adaptive_unknown_candidate"
        elif item.get("role") not in {"fact", "context", "counterevidence"}:
            reason = "adaptive_selection_role"
        elif not isinstance(quote, str) or not quote.strip() or quote not in visible[identifier]:
            reason = "adaptive_quote_not_exact"
        elif not isinstance(item.get("supports"), str) or not item["supports"].strip() or len(item["supports"]) > 300:
            reason = "adaptive_selection_support"
        else:
            reason = None
        if reason:
            rejected.append({"index": index, "candidate_id": identifier, "reason": reason})
            continue
        group = grouped.setdefault(identifier, {"candidate_id": identifier, "quotes": []})
        quote_detail = {
            "role": item["role"], "quote": quote, "supports": item["supports"],
        }
        if quote_detail not in group["quotes"]:
            group["quotes"].append(quote_detail)

    normalized = []
    for group in grouped.values():
        first = group["quotes"][0]
        normalized.append({
            "candidate_id": group["candidate_id"],
            "role": first["role"],
            "quote": first["quote"],
            "supports": first["supports"],
            "quotes": group["quotes"],
        })

    sufficient = raw["sufficient"] and not missing and bool(normalized) and not rejected
    if rejected and len(missing) < 4:
        missing = [*missing, "部分引句未通过来源或原文校验，已剔除；相关事实仍需核实。"]
    if raw["sufficient"] and not normalized and not rejected and len(missing) < 4:
        missing = [*missing, "没有选出可核验的支持材料。"]
    return {
        "selected": normalized, "missing": missing, "sufficient": sufficient,
        "rejected_selections": rejected,
    }


class AdaptiveEvidenceRetriever(IRetriever):
    """复用检索与精排协议；判定器和预处理器可注入离线替身。"""

    def __init__(
        self, retriever: IRetriever, reranker: IReranker,
        judge: Callable[[dict[str, Any], float], Any], budget: EvidenceBudget,
        prepare: Callable[[str, list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        rerank_contexts: Callable[[str, list[dict[str, Any]]], list[str]] | None = None,
    ) -> None:
        self.retriever, self.reranker, self.judge = retriever, reranker, judge
        self.budget, self.prepare, self.clock = budget, prepare, clock
        self.rerank_contexts = rerank_contexts
        self.report: dict[str, Any] = {}

    def retrieve(
        self, query: str, query_filter: Any = None, top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """独立接口首次检索后进入同一选择闭环，不修改底层索引。"""
        hits = self.retriever.retrieve(query, query_filter=query_filter, top_k=top_k or self.budget.top_k)
        hits = self.prepare(query, hits) if self.prepare else hits
        ranked = self.reranker.rerank(
            query, self._ranking_contexts(query, hits),
            top_n=len(hits),
        ) if hits else []
        return self.select(query, hits, ranked, query_filter)

    def _ranking_contexts(self, query: str, hits: list[dict[str, Any]]) -> list[str]:
        """精排表示允许由产品接线注入，判定和生成仍使用原候选正文。"""
        if self.rerank_contexts is not None:
            return self.rerank_contexts(query, hits)
        return [build_evidence_context(hit["payload"]["content"], hit["payload"]) for hit in hits]

    def select(
        self, query: str, initial: list[dict[str, Any]], ranked: list[dict[str, Any]],
        query_filter: Any = None,
    ) -> list[dict[str, Any]]:
        """从已有候选开始按需选择；最多补查max_rounds次，不补满top_n。"""
        started = self.clock()
        pool: dict[str, dict[str, Any]] = {}
        ordered: list[str] = []
        seen: set[str] = set()
        scores: dict[str, Any] = {}
        selected: list[dict[str, Any]] = []
        missing: list[str] = []
        inspected: set[str] = set()
        self.report = {
            "version": "adaptive_evidence_v1", "rounds": [], "judge_calls": 0,
            "supplement_retrievals": 0, "judge_input_chars": 0, "candidate_count": 0,
            "model_assessed_sufficient": False, "semantic_support_certified": False,
            "budget": asdict(self.budget), "candidates": [],
        }

        def remaining() -> float:
            return self.budget.max_seconds - (self.clock() - started)

        def admit(hits: list[dict[str, Any]], ranking: list[dict[str, Any]]) -> list[str]:
            ranks = {
                item["index"]: (position, item.get("relevance_score"))
                for position, item in enumerate(ranking)
                if type(item.get("index")) is int and 0 <= item["index"] < len(hits)
            }
            added = []
            for index in sorted(range(len(hits)), key=lambda index: ranks.get(index, (len(hits) + index, None))[0]):
                prepared = prepare_evidence_hits([hits[index]])
                if not prepared:
                    continue
                hit = prepared[0]
                payload = hit["payload"]
                if explicit_report_indices(query, [hit]) == [] or evidence_filter_reason(query, payload):
                    continue
                source = str(payload.get("source") or payload.get("paper_path") or payload.get("file_path") or "")
                content = str(payload.get("content") or "")
                fingerprint = hashlib.sha256(json.dumps([source.replace("\\", "/"), content], ensure_ascii=False).encode()).hexdigest()
                if fingerprint in seen or len(pool) >= self.budget.max_candidates:
                    continue
                seen.add(fingerprint)
                identifier = f"C{len(pool) + 1}"
                pool[identifier] = hit
                scores[identifier] = ranks.get(index, (0, None))[1]
                self.report["candidates"].append({
                    "candidate_id": identifier, "source": source,
                    "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                    "relevance_score": scores[identifier],
                })
                ordered.append(identifier)
                added.append(identifier)
            self.report["candidate_count"] = len(pool)
            return added

        admit(initial, ranked)
        stop = "no_candidates"
        try:
            for round_number in range(self.budget.max_rounds + 1):
                if remaining() <= 0:
                    stop = "time_budget"
                    break
                request: dict[str, Any] = {
                    "question": query, "materials": [], "previous_missing": missing,
                    "previous_selected": [item["candidate_id"] for item in selected],
                }
                allowance = (self.budget.max_input_chars - self.report["judge_input_chars"]) // (
                    self.budget.max_rounds + 1 - round_number
                )
                identifiers = list(dict.fromkeys(request["previous_selected"] + ordered))
                for identifier in identifiers:
                    payload = pool[identifier]["payload"]
                    text = str(payload["content"])
                    material = {
                        "candidate_id": identifier,
                        "source": str(payload.get("source") or payload.get("paper_path") or ""),
                        "text": text[:self.budget.max_candidate_chars],
                        "truncated": len(text) > self.budget.max_candidate_chars,
                    }
                    request["materials"].append(material)
                    if len(evidence_prompt(request)) > allowance:
                        request["materials"].pop()
                if (not request["materials"] and pool) or len(evidence_prompt(request)) > allowance:
                    stop = "judge_input_budget"
                    break
                if round_number and all(item["candidate_id"] in inspected for item in request["materials"]):
                    stop = "judge_input_budget"
                    break
                self.report["judge_input_chars"] += len(evidence_prompt(request))
                self.report["judge_calls"] += 1
                inspected.update(item["candidate_id"] for item in request["materials"])
                decision = validate_decision(self.judge(request, remaining()), request["materials"])
                selected, missing = [], decision["missing"]
                context_chars = 0
                for item in decision["selected"]:
                    payload = pool[item["candidate_id"]]["payload"]
                    size = len(build_evidence_context(payload["content"], payload)) + 64
                    if len(selected) >= self.budget.top_n or context_chars + size > self.budget.max_context_chars:
                        continue
                    selected.append(item)
                    context_chars += size
                excluded = len(selected) != len(decision["selected"])
                self.report["rounds"].append({
                    "round": round_number, "visible_candidates": [item["candidate_id"] for item in request["materials"]],
                    "selected": selected, "missing": list(missing), "context_chars": context_chars,
                    "model_assessed_sufficient": decision["sufficient"], "context_budget_excluded": excluded,
                    "rejected_selections": decision["rejected_selections"],
                })
                if excluded:
                    stop = "context_budget"
                    break
                if decision["sufficient"]:
                    self.report["model_assessed_sufficient"] = True
                    stop = "model_assessed_sufficient"
                    break
                if not missing:
                    stop = "sufficiency_unknown"
                    break
                if round_number >= self.budget.max_rounds:
                    stop = "round_budget"
                    break
                unseen = [identifier for identifier in ordered if identifier not in inspected]
                if unseen:
                    ordered[:] = unseen + [identifier for identifier in ordered if identifier in inspected]
                    continue
                if len(pool) >= self.budget.max_candidates:
                    stop = "candidate_budget"
                    break
                if remaining() <= 0:
                    stop = "time_budget"
                    break
                supplement_query = query + "\n仅补查原问题的缺项：" + "；".join(missing)
                self.report["supplement_retrievals"] += 1
                hits = self.retriever.retrieve(supplement_query, query_filter=query_filter, top_k=self.budget.top_k)
                if remaining() <= 0:
                    stop = "time_budget"
                    break
                hits = hits[:self.budget.top_k]
                hits = self.prepare(query, hits) if self.prepare else hits
                new_ranking = self.reranker.rerank(
                    supplement_query,
                    self._ranking_contexts(supplement_query, hits),
                    top_n=len(hits),
                ) if hits else []
                added = admit(hits, new_ranking)
                if not added:
                    stop = "no_new_evidence"
                    break
                ordered[:] = added + [identifier for identifier in ordered if identifier not in added]
        except Exception as exc:
            stop = "component_error"
            self.report["error_type"] = type(exc).__name__
        self.report.update({
            "stop_reason": stop, "missing": missing, "selected_count": len(selected),
            "selected_ids": [item["candidate_id"] for item in selected],
            "elapsed_seconds": self.clock() - started,
        })
        return [{
            **pool[item["candidate_id"]],
            "_adaptive_selection": {**item, "relevance_score": scores[item["candidate_id"]]},
        } for item in selected]
