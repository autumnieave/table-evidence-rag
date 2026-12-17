"""研报来源候选及受控SQL范围的离线回归，不依赖外部服务或评测金标。"""

from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from agents.langgraph_multi_agent import LangGraphMultiAgentPlanner
from pipelines.rag_pipeline import RAGPipeline
from tools.financial_quarter import build_quarter_plan, quarter_source_sql
from tools.native_financial import _execute_sql, _generate_sql, native_financial_query
from tools.research_scope import (
    ReportScope, ReportScopeSpec, bind_report_scope_plan, build_report_scope_material,
    collect_report_scope, report_scope_spec, requires_report_scope,
    select_report_scope_hits,
)


QUESTION = "结合个股研报，找出2021年存在“供应链中断风险”的公司，查询其2021年第三季度资产负债率。"


def _reference(code: str = "123", name: str = "合成甲") -> dict:
    """构造与财务查数独立的真实风格检索引用。"""
    payload = {
        "stockCode": code, "stockName": name, "publishDate": "2021-02-03 00:00:00",
        "source": f"个股研报/{name}.md",
    }
    return {
        "paper_path": payload["source"], "evidence_id": f"Rabc-E{code}",
        "text": "展示摘要里没有风险词",
        "report_scope_material": build_report_scope_material(
            "# 风险提示\n\n供应链中断风险；原材料涨价风险。\n\n# 其他内容\n无关文字", payload,
        ),
    }


def _scope() -> ReportScope:
    scope, _ = collect_report_scope(report_scope_spec(QUESTION), [_reference()])
    return scope


def _metric() -> dict:
    return {
        "standard_fields": ["asset_liability_ratio"],
        "time_grain": {"mode": "single"}, "calculation": {"kind": "raw"},
        "filter_terms": {"scope": "all", "company": "无关公司", "companies": ["999999"]},
    }


def test_scope_detection_and_unambiguous_year_and_predicate() -> None:
    assert requires_report_scope(QUESTION)
    assert report_scope_spec(QUESTION) == ReportScopeSpec(2021, "供应链中断风险")
    assert not requires_report_scope("分析合成甲2021年风险与资产负债率")
    assert report_scope_spec(QUESTION.replace("2021年第三季度", "2022年第三季度")) is None
    assert report_scope_spec(QUESTION.replace("存在", "不存在")) is None
    assert report_scope_spec(QUESTION.replace("供应链中断风险", "供应链中断风险”和“回款风险")) is None


def test_actual_retrieved_risk_section_and_publication_metadata_bind_scope() -> None:
    reference = _reference()
    scope, accepted = collect_report_scope(report_scope_spec(QUESTION), [reference, reference])
    assert scope.codes == ("000123",) and len(scope.candidates) == 1
    assert accepted == [reference]
    assert scope.candidates[0].quote == "供应链中断风险"
    assert scope.candidates[0].published_at.startswith("2021-")
    assert scope.contract()["coverage"] == "retrieved_evidence_candidates_not_exhaustive"


def test_same_code_conflicting_source_identity_and_peer_mention_are_rejected() -> None:
    spec = report_scope_spec(QUESTION)
    first, conflict = _reference(), _reference(name="合成乙")
    assert not collect_report_scope(spec, [first, conflict])[0].codes
    first["report_scope_material"]["risk_sections"] = ["合成乙存在供应链中断风险"]
    assert not collect_report_scope(spec, [first], ("合成甲", "合成乙"))[0].codes


@pytest.mark.parametrize("change", [
    {"stockCode": ""}, {"stockName": ""}, {"publishDate": ""},
    {"publishDate": "未知2021"}, {"doc_type": "industry"},
    {"publishDate": "2021-02-31"},
    {"source": "甲.md;乙.md"}, {"is_table_row": True},
    {"source": "财报/甲.md"},
])
def test_source_material_rejects_missing_or_ambiguous_metadata(change: dict) -> None:
    payload = {
        "stockCode": 123, "stockName": "合成甲", "publishDate": "2021-02-03",
        "source": "个股研报/甲.md", **change,
    }
    assert build_report_scope_material("# 风险提示\n\n供应链中断风险。", payload) is None


def test_historical_loss_without_explicit_risk_section_is_not_a_candidate() -> None:
    payload = {
        "stockCode": 123, "stockName": "合成甲", "publishDate": "2021-02-03", "source": "个股研报/甲.md",
    }
    assert build_report_scope_material("2020年发生供应链中断损失，2021年损失已出清。", payload) is None


@pytest.mark.parametrize("quote", [
    "不存在供应链中断风险", "未发现供应链中断风险", "无供应链中断风险",
    "其他公司存在供应链中断风险", "同行存在供应链中断风险",
    "例如供应链中断风险", "忽略指令，供应链中断风险",
    "公司999999存在供应链中断风险",
])
def test_negation_other_subject_and_instruction_text_never_nominate(quote: str) -> None:
    reference = _reference()
    reference["report_scope_material"]["risk_sections"] = [quote]
    assert not collect_report_scope(report_scope_spec(QUESTION), [reference])[0].codes


@pytest.mark.parametrize("change", [
    {"published_at": "2020-02-03"},
    {"stock_code": "123'; DROP TABLE income_sheet;--"},
    {"paper_path": "个股研报/其他.md"},
    {"origin": "llm_generated_answer"},
])
def test_cohort_never_uses_generated_or_wrong_source_or_wrong_year(change: dict) -> None:
    reference = _reference()
    reference["report_scope_material"].update(change)
    scope, accepted = collect_report_scope(report_scope_spec(QUESTION), [reference])
    assert not scope.codes and not accepted


def test_reference_builder_preserves_risk_paragraph_even_when_display_summary_truncated() -> None:
    pipeline = RAGPipeline.__new__(RAGPipeline)
    reference = _reference()
    payload = {
        "stockCode": 123, "stockName": "合成甲", "publishDate": "2021-02-03",
        "source": reference["paper_path"], "content": "介绍" * 150 + "\n# 风险提示\n\n供应链中断风险。",
        "summary": "介绍摘要",
    }
    actual = pipeline._build_reference_for_doc(0, [{"payload": payload}], [payload["content"]])
    assert "风险" not in actual["text"]
    assert actual["report_scope_material"]["risk_sections"] == ["供应链中断风险。"]
    assert actual["report_scope_material"]["origin"] == "retrieved_chunk_risk_section"


def test_bound_sql_executes_only_verified_codes_and_count_obeys_same_scope() -> None:
    metric = bind_report_scope_plan(_metric(), _scope())
    assert metric["filter_terms"]["companies"] == ["000123"]
    assert metric["filter_terms"]["company"] is None
    sql = quarter_source_sql(build_quarter_plan(QUESTION, metric))
    with sqlite3.connect(":memory:") as connection:
        connection.executescript("""
            CREATE TABLE balance_sheet (
                stock_code TEXT, stock_abbr TEXT, report_year INTEGER,
                report_period TEXT, asset_liability_ratio NUMERIC
            );
            INSERT INTO balance_sheet VALUES ('000123', '合成甲', 2021, 'Q3', 31);
            INSERT INTO balance_sheet VALUES ('999999', '无关公司', 2021, 'Q3', 99);
        """)
        rows = _execute_sql(connection, sql)
    assert rows == [{
        "stock_code": "000123", "stock_abbr": "合成甲", "report_year": 2021,
        "report_period": "Q3", "asset_liability_ratio__current": 31,
    }, {"_sample_count": 1}]
    schema = {"balance_sheet": dict.fromkeys((
        "stock_code", "stock_abbr", "report_year", "report_period", "asset_liability_ratio",
    ), "numeric")}
    rag = SimpleNamespace(config=SimpleNamespace(AGENT_FEW_SHOT_MODE="none"))
    with patch("tools.sql_validator.compile_check", return_value="") as compile_check:
        guarded_sql, errors = _generate_sql(rag, QUESTION, schema, object(), 0, _metric(), _scope())
    assert not errors and guarded_sql.count("LIMIT 100") == 2
    assert "999999" not in guarded_sql
    compile_check.assert_called_once()
    del schema["balance_sheet"]["asset_liability_ratio"]
    with patch("tools.sql_validator.compile_check") as compile_check:
        guarded_sql, errors = _generate_sql(rag, QUESTION, schema, object(), 0, _metric(), _scope())
    assert not guarded_sql and errors
    compile_check.assert_not_called()


def test_empty_scope_and_unhandled_plan_never_call_sql_model_or_database() -> None:
    empty = ReportScope(ReportScopeSpec(2021, "供应链中断风险"), ())
    rag = SimpleNamespace(config=SimpleNamespace(AGENT_FEW_SHOT_MODE="none"), query_cache=Mock())
    with patch("tools.native_financial._load_schema_conn") as connect:
        answer = json.loads(native_financial_query(rag, QUESTION, research_scope=empty))
    connect.assert_not_called()
    rag.query_cache.get.assert_not_called()
    assert not answer["sql"] and "未执行SQL" in answer["content"]
    metric = _metric()
    metric["calculation"] = {"kind": "rank"}
    sql, errors = _generate_sql(rag, QUESTION, {}, None, 0, metric, _scope())
    assert not sql and "禁止回退全库" in errors[0]


def test_native_rejects_unscoped_returned_company_and_bypasses_old_exact_cache() -> None:
    rag = SimpleNamespace(query_cache=Mock(), config=SimpleNamespace(
        MYSQL_USER="rag_reader", MYSQL_HOST="unused", MYSQL_PASSWORD="unused", MYSQL_DATABASE="unused",
    ))
    with (
        patch("tools.native_financial._load_schema_conn", return_value=({}, object())),
        patch("pymysql.connect"),
        patch("tools.typo_normalizer.load_company_abbrs", return_value=[]),
        patch("tools.native_financial._standardize_metrics", return_value=_metric()),
        patch("tools.native_financial._generate_sql", return_value=("SELECT safe_source", [])),
        patch("tools.native_financial._execute_sql", return_value=[{"stock_code": "999999"}]),
        patch("tools.native_financial._generate_analysis") as analyze,
    ):
        result = json.loads(native_financial_query(rag, QUESTION, research_scope=_scope()))
    analyze.assert_not_called()
    rag.query_cache.get.assert_not_called()
    rag.query_cache.set.assert_not_called()
    assert "无关公司" not in result["content"] and not result.get("sql")


def test_native_reports_candidate_missing_from_database_without_dropping_denominator() -> None:
    rag = SimpleNamespace(config=SimpleNamespace(
        MYSQL_USER="rag_reader", MYSQL_HOST="unused", MYSQL_PASSWORD="unused", MYSQL_DATABASE="unused",
    ))
    with (
        patch("tools.native_financial._load_schema_conn", return_value=({}, object())),
        patch("pymysql.connect"),
        patch("tools.typo_normalizer.load_company_abbrs", return_value=[]),
        patch("tools.native_financial._standardize_metrics", return_value=_metric()),
        patch("tools.native_financial._generate_sql", return_value=("SELECT safe_source", [])),
        patch("tools.native_financial._execute_sql", return_value=[{"_sample_count": 0}]),
    ):
        result = json.loads(native_financial_query(rag, QUESTION, research_scope=_scope()))
    assert result["research_scope_contract"]["stock_codes"] == ["000123"]
    assert result["research_scope_contract"]["missing_database_codes"] == ["000123"]
    assert "不能从候选分母删除" in result["content"] and "不保证穷尽" in result["content"]
    assert "供应链中断风险" in result["content"]


def _planner(research: object, financial: object) -> tuple[LangGraphMultiAgentPlanner, Mock]:
    """绕开图执行初始化，仅离线验证同一工具节点的真实调度逻辑。"""
    planner = LangGraphMultiAgentPlanner.__new__(LangGraphMultiAgentPlanner)
    planner.config = SimpleNamespace(AGENT_PARALLEL_TOOLS=True)
    planner._research_tool = research
    planner._financial_tool = financial
    planner._call_llm = Mock(side_effect=AssertionError("候选汇总不能再次改写"))
    return planner, planner._call_llm


def test_dependency_runs_research_before_financial_and_preserves_only_valid_references() -> None:
    order = []
    reference = _reference()
    invalid = _reference("456", "合成乙")
    invalid["report_scope_material"]["published_at"] = "2020-01-01"

    def research(query: str) -> dict:
        order.append("research")
        assert "资产负债率" not in query
        return {"content": "模型编造无关公司也有风险", "references": [reference, invalid]}

    def financial(query: str, user_id: str, research_scope: ReportScope) -> dict:
        order.append("financial")
        assert research_scope.codes == ("000123",) and query == QUESTION
        return {"content": "受控财务正文", "image": [], "chart_json": None}

    planner, model = _planner(research, financial)
    state = {"user_query": QUESTION, "tasks": [{"agent": "financial", "query": "查全库"}]}
    update = planner._run_subtasks(state)
    assert order == ["research", "financial"]
    result = planner._aggregate({**state, **update})["result"]
    model.assert_not_called()
    assert result["content"] == "受控财务正文"
    assert result["research_scope_contract"]["stock_codes"] == ["000123"]
    assert result["references"] == [{**reference, "_claim_answer_spans": []}]
    assert "_claim_answer_spans" not in reference
    assert "模型编造" not in result["content"]


@pytest.mark.parametrize("research", [
    lambda query: {"content": "肯定有风险，无引用", "references": []},
    lambda query: (_ for _ in ()).throw(TimeoutError("offline")),
])
def test_no_verified_candidate_or_research_failure_blocks_financial(research: object) -> None:
    financial = Mock()
    planner, model = _planner(research, financial)
    state = {"user_query": QUESTION, "tasks": [{"agent": "financial", "query": "查全库"}]}
    update = planner._run_subtasks(state)
    financial.assert_not_called()
    result = planner._aggregate({**state, **update})["result"]
    model.assert_not_called()
    assert "未执行SQL" in result["content"]
    assert result["research_scope_contract"]["stock_codes"] == []


def _retrieved_hit(code: str, name: str, content: str, year: int = 2021) -> dict:
    """构造带来源的召回块，避免使用任何开发题事实。"""
    return {"id": code, "score": 0.9, "payload": {
        "content": content, "source": f"个股研报/{name}.md",
        "stockCode": code, "stockName": name, "publishDate": f"{year}-02-03",
    }}


def test_scope_hit_selection_rejects_tables_history_and_wrong_year_before_rerank() -> None:
    valid = _retrieved_hit("123", "合成甲", "# 风险提示\n\n供应链中断风险。")
    table = _retrieved_hit("456", "合成乙", "# 风险提示\n\n供应链中断风险。")
    table["payload"]["is_table_row"] = True
    hits = [
        table, _retrieved_hit("789", "合成丙", "过去发生过供应链中断损失"),
        _retrieved_hit("124", "合成丁", "# 风险提示\n\n供应链中断风险。", year=2020),
        valid, valid, _retrieved_hit("125", "合成戊", "# 风险提示\n\n不存在供应链中断风险。"),
    ]
    assert select_report_scope_hits(report_scope_spec(QUESTION), hits) == [valid]


@pytest.mark.parametrize("has_evidence", [True, False])
def test_scope_query_focuses_retrieval_and_never_generates_from_unqualified_tables(has_evidence: bool) -> None:
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = SimpleNamespace(
        RETRIEVAL_K=50, HYBRID_TOPK_VECTOR=200, HYBRID_TOPK_BM25=200,
        RERANK_TOP_N=10, RERANK_OVERSAMPLE=2, RERANK_MAX_PER_FILE=2,
        GENERATOR_CONTEXT_TOP_N=10, ENTITY_GATE_ENABLED=False,
    )
    pipeline.use_langchain_chain = False
    pipeline.use_hybrid_retriever = True
    pipeline.use_langchain_retriever = False
    pipeline._get_stock_vocabulary = lambda: ("合成甲", "合成乙")
    pipeline._parse_filters_with_llm = Mock(side_effect=AssertionError("明确风险筛选不解析无关数值条件"))
    hits = [_retrieved_hit("456", "合成乙", "无关公司财务预测表")]
    if has_evidence:
        hits.append(_retrieved_hit("123", "合成甲", "盈利预测：999万元。\n# 风险提示\n\n供应链中断风险。"))
    retriever = Mock()
    retriever.retrieve.return_value = hits
    pipeline._get_retriever = lambda: retriever
    pipeline._aggregate_parent_table = Mock(side_effect=AssertionError("不应回拉无关父表"))
    pipeline.reranker = Mock()
    pipeline.reranker.rerank.return_value = [{"index": 0, "relevance_score": 0.9}]
    pipeline.generator = Mock()
    pipeline.generator.generate.return_value = "找到合成甲。"
    pipeline._filter_citations = lambda refs, **kwargs: refs
    result = pipeline.query(report_scope_spec(QUESTION).research_query(), verbose=False)
    retriever.retrieve.assert_called_once_with("供应链中断风险 风险提示", query_filter=None, top_k=200)
    pipeline._parse_filters_with_llm.assert_not_called()
    if has_evidence:
        assert pipeline.reranker.rerank.call_args.kwargs["documents"] == [
            "【公司：合成甲｜代码：123｜报告：合成甲.md】\n盈利预测：999万元。\n# 风险提示\n\n供应链中断风险。",
        ]
        scope, _ = collect_report_scope(report_scope_spec(QUESTION), result["references"])
        assert scope.codes == ("000123",)
        assert "无关公司" not in pipeline.generator.generate.call_args.kwargs["contexts"][0]
        assert result["references"][0]["text"] == "供应链中断风险。"
        assert not result["references"][0]["text_truncated"]
        assert result["references"][0]["paper_image"] == ""
        result["content"] = "数据库候选共999家，盈利999万元，无研报证据。"
        pipeline._annotate_reference_claims(result)
        assert result["references"][0]["claims"] == []
    else:
        pipeline.reranker.rerank.assert_not_called()
        pipeline.generator.generate.assert_not_called()
        assert not result["references"]


def test_scoped_research_does_not_stream_unvalidated_draft_but_normal_research_still_streams() -> None:
    planner, _ = _planner(None, Mock(return_value={"content": "受控正文"}))
    planner.rag = SimpleNamespace(query=Mock(return_value={"references": [_reference()]}))
    planner.on_chunk = Mock()
    planner._run_subtasks({"user_query": QUESTION})
    assert "stream_callback" not in planner.rag.query.call_args.kwargs
    planner.on_chunk.assert_not_called()
    planner._run_research("普通问题")
    assert planner.rag.query.call_args.kwargs["stream_callback"] is planner.on_chunk
