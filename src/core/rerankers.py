"""精排接口适配层（2026-08-22 链路收敛 #3）

RerankClient 已与 IReranker 结构化兼容；适配层用于统一 query() 的依赖边界，
后续可替换为其他精排实现（如 Cohere Rerank）而不改调用方。
"""
import os
import math
import re
from typing import Any, Dict, List, Optional

from core.interfaces import IReranker
from core.retrievers import explicit_report_indices
from core.weekly_evidence import weekly_anchor_indices
from core.table_evidence import table_requirement_coverage
from core.table_delivery import bound_row_requirements
from data.boilerplate import heading_label, is_boilerplate_heading


def evidence_filter_reason(query: str, payload: Dict[str, Any]) -> Optional[str]:
    """只排除与当前问题无关的纯声明材料；风险、混合正文及声明类提问保留。"""
    body = re.sub(r"《[^《》]+》", "", query)
    if re.search(r"声明|免责|评级|分析师|联系方式|版权|适当性|公司简介", body):
        return None
    text = str(payload.get("content") or "").strip()
    headings = [
        label for line in text.splitlines()
        if (label := heading_label(line, strong_only=True)) is not None
    ]
    broker_profile = text.startswith("中邮证券及其所属关联机构可能会持有")
    if headings and not all(
        is_boilerplate_heading(label) or (broker_profile and label == "公司简介")
        for label in headings
    ):
        return None
    if re.search(r"营业收入|净利润|毛利率|临床|研发|集采|风险提示", text):
        return None
    declaration = re.match(
        r"^(?:[#*\s]*)(?:免责声明|免责条款|分析师声明|分析师承诺|"
        r"(?:\S{0,12}证券)?投资评级说明|中邮证券及其所属关联机构可能会持有|本报告仅供)",
        text,
    )
    return "unrequested_declaration" if declaration else None


def _refine_candidates(
    query: str,
    ranked: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    min_score: Optional[float],
) -> List[Dict[str, Any]]:
    if min_score is not None and not math.isfinite(min_score):
        raise ValueError("evidence_min_score_must_be_finite")
    seen = set()
    selected = []
    for item in ranked:
        index = item.get("index")
        if not isinstance(index, int) or not 0 <= index < len(candidates):
            continue
        payload = candidates[index].get("payload") or {}
        if evidence_filter_reason(query, payload):
            continue
        score = item.get("relevance_score")
        if min_score is not None and (
            not isinstance(score, (int, float)) or not math.isfinite(score) or score < min_score
        ):
            continue
        source = str(payload.get("source") or payload.get("paper_path") or payload.get("file_path") or "")
        content = re.sub(r"\s+", " ", str(payload.get("content") or "")).strip()
        evidence = payload.get("table_evidence") or {}
        binding = payload.get("source_table_binding") or {}
        if (
            evidence.get("projection") == "whole_parent_preserved"
            and binding.get("source_text_sha256") and "table_index" in binding
        ):
            key = (
                source.replace("\\", "/"), binding["source_text_sha256"], binding["table_index"],
            )
        else:
            key = (source.replace("\\", "/"), content) if content else ("index", index)
        if key in seen:
            continue
        seen.add(key)
        selected.append(item)
    return selected


def _coverage_anchors(
    query: str, candidates: List[Dict[str, Any]], allowed: List[int],
    ranked: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    by_index = {item["index"]: item for item in ranked}
    positions = {item["index"]: position for position, item in enumerate(ranked)}
    covered = set()
    anchors = []
    for index in sorted(allowed, key=lambda index: positions.get(index, len(candidates) + index)):
        payload = candidates[index].get("payload") or {}
        coverage = table_requirement_coverage(query, payload)
        source = str(payload.get("source") or payload.get("paper_path") or "")
        keys = {(source, key) for key in coverage}
        if not keys or keys.issubset(covered):
            continue
        original = by_index.get(index, {"index": index, "relevance_score": None})
        anchors.append({
            **original, "evidence_selection": "bound_table_requirement",
            "covered_requirements": list(coverage),
        })
        covered.update(keys)
    return anchors


class RerankerAdapter(IReranker):
    """将 RerankClient 包装为 IReranker 接口"""

    def __init__(self, rerank_client: Any):
        self.rerank_client = rerank_client

    def rerank(
        self,
        query: str,
        documents: List[str],
        top_n: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """委托 RerankClient（top_n=None 时由其按配置兜底）"""
        return self.rerank_client.rerank(
            query=query,
            documents=documents,
            top_n=top_n,
        )


def apply_file_diversity(
    reranked: List[Dict[str, Any]],
    file_keys: List[str],
    top_n: int,
    max_per_file: int,
) -> List[Dict[str, Any]]:
    """按精排分降序逐条选择，同一文件最多保留 max_per_file 条，直到凑满 top_n。

    用于缓解精排把上下文压缩到少数文件导致的引用文件/数字覆盖下降；
    max_per_file <= 0 时退化为取前 top_n 条。
    """
    if max_per_file <= 0:
        return reranked[:top_n]
    counts: Dict[str, int] = {}
    selected: List[Dict[str, Any]] = []
    for item in reranked:
        idx = item.get("index")
        key = file_keys[idx] if (idx is not None and 0 <= idx < len(file_keys)) else f"__idx{idx}"
        if counts.get(key, 0) >= max_per_file:
            continue
        counts[key] = counts.get(key, 0) + 1
        selected.append(item)
        if len(selected) >= top_n:
            break
    return selected


def file_keys_from_candidates(candidates: List[Dict[str, Any]]) -> List[str]:
    """提取候选片段的文件键（basename；缺失时退回空串，使每条独立成组）。"""
    return [os.path.basename(str(r.get("payload", {}).get("file_path", "") or "")) for r in candidates]


def _prioritize_bound_requirements(
    query: str, ranked: List[Dict[str, Any]], candidates: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    covered = set()
    reserved = []
    for item in ranked:
        payload = candidates[item["index"]].get("payload") or {}
        source = str(payload.get("source") or payload.get("file_path") or "")
        coverage = bound_row_requirements(query, payload)
        keys = {(source, key) for key in coverage}
        if keys - covered:
            reserved.append({
                **item, "evidence_selection": "bound_explicit_table_fact",
                "covered_requirements": list(coverage),
            })
            covered.update(keys)
    indices = {item["index"] for item in reserved}
    return reserved + [item for item in ranked if item["index"] not in indices]


def select_query_evidence(
    query: str,
    reranked: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    top_n: int,
    max_per_file: int,
    *,
    refine: bool = False,
    min_score: Optional[float] = None,
    required_facts: bool = False,
) -> List[Dict[str, Any]]:
    """按问题来源范围选择精排证据，返回不超过top_n条的原始精排结果。

    未点名报告时保留原文件多样性策略；点名报告时仅选择匹配来源，
    单报告可使用总预算，多报告按来源数量分配配额，不扩张上下文上限。
    """
    if top_n <= 0:
        return []
    if refine or required_facts:
        reranked = _refine_candidates(query, reranked, candidates, min_score)
    scoped = explicit_report_indices(query, candidates)
    if scoped is None:
        if required_facts:
            reranked = _prioritize_bound_requirements(query, reranked, candidates)
        return apply_file_diversity(reranked, file_keys_from_candidates(candidates), top_n, max_per_file)
    allowed = set(scoped)
    ranked = [item for item in reranked if item.get("index") in allowed]
    if required_facts:
        ranked = _prioritize_bound_requirements(query, ranked, candidates)
    keys = []
    for candidate in candidates:
        payload = candidate.get("payload") or {}
        source = str(payload.get("source") or payload.get("paper_path") or payload.get("file_path") or "")
        keys.append(source.replace("\\", "/").rsplit("/", 1)[-1])
    source_count = len({keys[index] for index in scoped})
    if not source_count:
        return []
    quota = (top_n + source_count - 1) // source_count
    if refine and source_count == 1:
        # 在同一指定来源内按需求去重，允许精排截断的唯一绑定行回补；显式分数阈值优先。
        by_index = {item["index"]: item for item in ranked}
        anchors = {}
        indices = list(by_index)
        if min_score is None:
            indices.extend(i for i in scoped if i not in by_index)
        for index in indices:
            payload = candidates[index]["payload"]
            target = (payload.get("table_evidence") or {}).get("explicit_row")
            if not target or not payload.get("source_table_binding") or evidence_filter_reason(query, payload):
                continue
            key = target["requirement"]
            anchors.setdefault(key, {
                **by_index.get(index, {"index": index, "relevance_score": None}),
                "evidence_selection": "explicit_statement_row", "covered_requirements": [key],
            })
        if anchors:
            used = {item["index"] for item in anchors.values()}
            return (list(anchors.values()) + [item for item in ranked if item["index"] not in used])[:top_n]
    eligible_scope = [item["index"] for item in ranked] if required_facts else scoped
    required = _coverage_anchors(query, candidates, eligible_scope, reranked) if refine else []
    if required:
        if source_count == 1:
            by_index = {item["index"]: item for item in ranked}
            eligible = [
                index for index in eligible_scope
                if not evidence_filter_reason(query, candidates[index].get("payload") or {})
            ]
            included = {item["index"] for item in required}
            required.extend(
                by_index.get(index, {
                    "index": index, "relevance_score": None, "evidence_selection": "weekly_anchor",
                })
                for index in weekly_anchor_indices(query, candidates, eligible) if index not in included
            )
        reserved = apply_file_diversity(required, keys, top_n, quota)
        reserved_indices = {item["index"] for item in reserved}
        combined = reserved + [item for item in ranked if item["index"] not in reserved_indices]
        return apply_file_diversity(combined, keys, top_n, quota)
    if source_count == 1:
        eligible = [
            index for index in eligible_scope
            if not refine or not evidence_filter_reason(query, candidates[index].get("payload") or {})
        ]
        anchors = weekly_anchor_indices(query, candidates, eligible)[:top_n]
        by_index = {item["index"]: item for item in ranked}
        reserved = [
            by_index[index] if index in by_index else {
                "index": index, "relevance_score": None, "evidence_selection": "weekly_anchor",
            } for index in anchors
        ]
        if reserved:
            return (reserved + [item for item in ranked if item["index"] not in anchors])[:top_n]
    return apply_file_diversity(ranked, keys, top_n, quota)
