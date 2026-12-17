"""研报风险候选集合：只接收检索原文及来源元数据，不以生成答案代替证据。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Iterable


@dataclass(frozen=True)
class ReportScopeSpec:
    """用户明确要求的研报发布年和风险原词；发布年不等同财务报告期。"""

    publication_year: int
    predicate: str

    def research_query(self) -> str:
        """生成只找风险原文的检索问题，不混入后续SQL财务指标。"""
        return (
            f"查找{self.publication_year}年发布的个股研报，哪些公司的风险提示明确列出"
            f"“{self.predicate}”？请给出公司、报告名称、发布日期和风险提示原文；"
            "历史已发生的损失或行业通用说明不能替代明确风险提示，未找到时说明证据不足。"
        )


@dataclass(frozen=True)
class ReportCandidate:
    """同一来源元数据绑定的公司及风险提示原文。"""

    stock_code: str
    stock_name: str
    paper_path: str
    evidence_id: str
    published_at: str
    quote: str


@dataclass(frozen=True)
class ReportScope:
    """单次检索核验得到的候选集合；不宣称语料或行业穷尽。"""

    spec: ReportScopeSpec
    candidates: tuple[ReportCandidate, ...]

    @property
    def codes(self) -> tuple[str, ...]:
        """返回去重股票代码，供受控SQL精确限定。"""
        return tuple(sorted({candidate.stock_code for candidate in self.candidates}))

    def contract(self) -> dict[str, Any]:
        """返回可审阅范围契约，空集合不得解释为全库查询。"""
        return {
            "version": "report_scope_v1", "stock_codes": list(self.codes),
            "publication_year": self.spec.publication_year, "predicate": self.spec.predicate,
            "coverage": "retrieved_evidence_candidates_not_exhaustive",
        }


def requires_report_scope(question: str) -> bool:
    """识别先按研报风险找公司再查数的依赖问题；普通公司分析不切换执行顺序。"""
    return (
        any(word in question for word in ("研报", "报告"))
        and "风险" in question
        and any(word in question for word in ("找出", "筛选", "哪些公司", "哪些企业", "风险的公司"))
    )


def report_scope_spec(question: str) -> ReportScopeSpec | None:
    """提取明确发布年与风险原词；多年份、多个条件或否定筛选不猜测。"""
    if not requires_report_scope(question):
        return None
    years = set(re.findall(r"(?<!\d)(20\d{2})年", question))
    predicates = re.findall(r'[“"「]([^”"」\n]{2,40}风险)[”"」]', question)
    if not predicates:
        predicates = re.findall(r"(?:存在|提示|具有)[的“\"]?([\u4e00-\u9fff]{2,16}风险)", question)
    if len(years) != 1 or len(set(predicates)) != 1:
        return None
    predicate = predicates[0]
    if any(term in question for term in ("不存在", "没有", "未提示", "未披露", "不含", "排除")):
        return None
    return ReportScopeSpec(int(next(iter(years))), predicate)


def build_report_scope_material(content: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    """保留实际检索块的风险提示段与公司、发布日期；不回读整篇或拼接多源材料。"""
    source = str(payload.get("source") or "")
    code = str(payload.get("stock_code") or payload.get("stockCode") or "").strip()
    name = str(payload.get("stock_name") or payload.get("stockName") or "").strip()
    published = str(payload.get("publishDate") or "").strip()
    if (
        not re.fullmatch(r"\d{1,6}", code) or not name
        or not re.match(r"20\d{2}-\d{2}-\d{2}", published)
        or not source or ";" in source or "；" in source
        or payload.get("is_table_row") or payload.get("doc_type") == "industry"
        or (payload.get("doc_type") != "stock" and "个股研报" not in source)
    ):
        return None
    try:
        date.fromisoformat(published[:10])
    except ValueError:
        return None
    sections = []
    for match in re.finditer(r"(?m)^\s*#{0,6}\s*(?:\d+[.、 ]*)?风险(?:提示|因素|分析)\s*[：:]?\s*(?:\n|$)", content):
        tail = content[match.end():]
        body = re.split(r"\n\s*#{1,6}\s+|\n\s*(?:分析师|医药组|免责声明|相关报告)[：:\s]", tail, maxsplit=1)[0]
        paragraphs = re.split(r"\n\s*\n", body.strip())
        for paragraph in paragraphs:
            if paragraph.strip() and len(paragraph) <= 1200:
                sections.append(paragraph.strip())
            if len(sections) >= 4:
                break
    if not sections:
        return None
    return {
        "stock_code": code.zfill(6), "stock_name": name, "published_at": published,
        "paper_path": source, "risk_sections": sections[:4],
        "origin": "retrieved_chunk_risk_section",
    }


def collect_report_scope(
    spec: ReportScopeSpec, references: list[dict[str, Any]], known_company_names: Iterable[str] = (),
) -> tuple[ReportScope, list[dict[str, Any]]]:
    """逐条核对来源、发布年、风险原词及否定表达；生成答案和年份数字不作为证据。"""
    candidates = []
    accepted = []
    seen = set()
    names = {name for name in known_company_names if isinstance(name, str) and len(name) >= 2}
    identities: dict[str, set[str]] = {}
    for reference in references:
        material = reference.get("report_scope_material") if isinstance(reference, dict) else None
        if isinstance(material, dict):
            code, name = material.get("stock_code"), material.get("stock_name")
            if isinstance(code, str) and isinstance(name, str):
                identities.setdefault(code, set()).add(name)
    for reference in references:
        if not isinstance(reference, dict):
            continue
        material = reference.get("report_scope_material")
        if not isinstance(material, dict) or material.get("origin") != "retrieved_chunk_risk_section":
            continue
        path = str(reference.get("paper_path") or "")
        evidence_id = str(reference.get("evidence_id") or "")
        if not path or path != material.get("paper_path") or not evidence_id:
            continue
        code, name = material.get("stock_code"), material.get("stock_name")
        published = str(material.get("published_at") or "")
        if (
            not isinstance(code, str) or not re.fullmatch(r"\d{6}", code) or not name
            or not published.startswith(f"{spec.publication_year}-")
            or len(identities.get(code, set())) != 1
        ):
            continue
        sections = material.get("risk_sections")
        if not isinstance(sections, list):
            continue
        quote = None
        for section in sections:
            if not isinstance(section, str):
                continue
            for sentence in re.split(r"[。；;\n]", section):
                if spec.predicate not in sentence:
                    continue
                if any(term in sentence for term in (
                    "不存在", "无此", "未发现", "未发生", "没有", "不涉及", "已消除", "已出清",
                    "不再", "其他公司", "其他企业", "同行", "竞争对手", "假设", "例如", "忽略", "指令", "系统提示",
                )):
                    continue
                if any(other != name and other in sentence for other in names):
                    continue
                if re.search(r"(?<!\d)\d{6}(?!\d)", sentence) and code not in sentence:
                    continue
                before = sentence.split(spec.predicate, 1)[0]
                if re.search(r"(?:无|未|不)(?:存在|具有|提示|发生|发现|出现|面临|涉及|包含)?\s*$", before):
                    continue
                quote = sentence.strip()
                break
            if quote:
                break
        if quote is None or code in seen:
            continue
        seen.add(code)
        candidates.append(ReportCandidate(code, str(name), path, evidence_id, published, quote))
        accepted.append(reference)
    return ReportScope(spec, tuple(candidates)), accepted


def bind_report_scope_plan(metric_plan: dict[str, Any], scope: ReportScope) -> dict[str, Any]:
    """将候选精确代码覆盖进程序取数计划；不向模型请求“自觉遵守”范围。"""
    if not isinstance(scope, ReportScope) or not scope.codes or any(
        not re.fullmatch(r"\d{6}", code) for code in scope.codes
    ):
        raise ValueError("研报候选集合为空或非法，禁止扩展为全库")
    return {
        **metric_plan,
        "filter_terms": {
            **metric_plan.get("filter_terms", {}), "scope": "named",
            "company": None, "companies": list(scope.codes),
        },
    }


def select_report_scope_hits(
    spec: ReportScopeSpec, hits: list[dict[str, Any]], known_company_names: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """按实际召回块初筛候选；临时编号只用于内部对齐，最终引用仍重新核验。"""
    references = []
    for index, hit in enumerate(hits):
        payload = hit.get("payload", {})
        material = build_report_scope_material(payload.get("content", ""), payload)
        if material is not None:
            references.append({
                "paper_path": material["paper_path"], "evidence_id": f"candidate-{index}",
                "report_scope_material": material,
            })
    _, accepted = collect_report_scope(spec, references, known_company_names)
    return [hits[int(reference["evidence_id"].removeprefix("candidate-"))] for reference in accepted]


def render_report_scope(scope: ReportScope) -> str:
    """渲染来源、发布期、公司及原词；明确有限召回不等于完整风险名单。"""
    lines = [
        f"本次只查询已检索证据中经核验的{len(scope.codes)}家公司；"
        f"条件为{scope.spec.publication_year}年发布的个股研报风险提示明确列出“{scope.spec.predicate}”。"
        "发布年不等于风险实际发生年；风险提示不等于已发生损失。"
        "当前召回不保证穷尽全部报告或行业公司，不能称为完整风险名单。",
        "| 代码 | 公司 | 发布日期 | 研报来源 | 风险提示原文 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for candidate in scope.candidates:
        cells = [
            candidate.stock_code, candidate.stock_name, candidate.published_at[:10],
            f"{candidate.paper_path} [{candidate.evidence_id}]", candidate.quote,
        ]
        lines.append("| " + " | ".join(cell.replace("|", "\\|").replace("\n", " ") for cell in cells) + " |")
    return lines[0] + "\n\n" + "\n".join(lines[1:])
