"""需求绑定、受控计算与影子路径测试；不连接LLM、数据库或向量库。"""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import replace
import json
from types import SimpleNamespace
from typing import Any

import pytest

from core.evidence_contracts import (
    EvidenceFact, build_requirements, calculate, inspect_requirements,
    merge_clarification_requirements, propose_calculations, sql_row_facts,
)
from memory.conversation import ConversationState
from memory.evidence_runtime import ContractObserver, contract_scope, record_sql_rows, record_tool_results
from pipelines.rag_pipeline import RAGPipeline
from agents.langgraph_multi_agent import LangGraphMultiAgentPlanner


SQL = "SELECT stock_abbr, stock_code, report_year, report_period, total_operating_revenue FROM income_sheet"
ROW = {"stock_abbr": "公司甲", "stock_code": "000001", "report_year": 2024,
       "report_period": "FY", "total_operating_revenue": "123.45"}


def _fact(value: str | None = "20", **kwargs: Any) -> EvidenceFact:
    return EvidenceFact(**{
        "fact_id": "current", "subject": "公司甲", "metric": "营业总收入",
        "period": "2024:FY", "period_type": "annual", "raw_value": value, "raw_unit": "万元",
        "source_id": "executed_sql_hash", "source_version": "rows_hash", "location": "row:0.field",
        "origin_turn": 1, "actuality": "actual", "binding_status": "bound", **kwargs,
    })


def test_explicit_constraints_win_and_history_answers_are_not_inputs() -> None:
    first = build_requirements("公司甲2023年全年合并净利润", company_names=["公司甲", "公司乙"])
    second = build_requirements("换成公司乙2024年全年归母净利润", first, ["公司甲", "公司乙"], 2)
    assert second["slots"]["subjects"] == ["公司乙"]
    assert second["slots"]["years"] == ["2024"]
    assert second["slots"]["accounting_scope"] == ["parent"]
    assert second["origins"]["subjects"]["kind"] == "explicit_user"
    assert second["revisions"]
    assert second["facts_inherited"] is False


def test_followup_and_relative_year_keep_user_provenance() -> None:
    first = build_requirements("公司甲2024年全年营业总收入", company_names=["公司甲"])
    second = build_requirements("那去年呢", first, ["公司甲"], 2)
    assert second["slots"]["subjects"] == ["公司甲"]
    assert second["slots"]["years"] == ["2023"]
    assert second["origins"]["years"]["kind"] == "relative_user"
    assert second["origins"]["subjects"]["from_turn"] == 1
    third = build_requirements("换成公司乙呢", second, ["公司甲", "公司乙"], 3)
    assert third["slots"]["subjects"] == ["公司乙"]
    assert third["slots"]["years"] == ["2023"]
    assert not third["slots"]["codes"]


def test_new_topic_does_not_inherit_slots_or_explicit_report_scope() -> None:
    first = build_requirements("公司甲2024年全年营业总收入，按《报告甲》", company_names=["公司甲"])
    fresh = build_requirements("解释肿瘤药物机制", first, ["公司甲"], 2)
    assert not fresh["slots"]["subjects"] and not fresh["slots"]["years"]
    second = build_requirements("还是这家公司，按《报告乙》查同一指标", first, ["公司甲"], 2)
    assert second["slots"]["sources"] == ["报告乙"]


@pytest.mark.parametrize(("question", "period"), [
    ("公司甲2024年第三季度营业总收入", "single:Q3"),
    ("公司甲2024年前三季度营业总收入", "cumulative:Q3"),
    ("公司甲2024年Q3营业总收入", "ambiguous:Q3"),
    ("公司甲2024年全年营业总收入", "annual:FY"),
])
def test_period_types_remain_distinct(question: str, period: str) -> None:
    assert build_requirements(question)["slots"]["periods"] == [period]


def test_report_years_do_not_replace_query_year() -> None:
    contract = build_requirements("按《2025行业报告》查询公司甲2024年全年营业总收入")
    assert contract["slots"]["years"] == ["2024"]
    assert contract["slots"]["sources"] == ["2025行业报告"]


@pytest.mark.parametrize("metric", ["营业总收入", "经营活动产生的现金流量净额"])
def test_clarification_merges_pending_year_and_difference_without_assistant_facts(metric: str) -> None:
    from tools.financial_context import resolve_financial_context

    pending = "还是这家公司，2024年全年同一指标是多少？与刚才那年相比增加或减少多少元？"
    supplement = f"公司是公司甲，指标是{metric}，比较基期2023年；请保留数据库原值并换算为元。"
    _, context, _ = resolve_financial_context(pending, {}, ["公司甲"])
    effective, context, clarification = resolve_financial_context(
        supplement, context, ["公司甲"], pending_question=pending,
    )
    assert clarification is None
    merged = merge_clarification_requirements(
        supplement, effective, pending, context, company_names=["公司甲"], turn=2,
    )
    assert merged["slots"]["subjects"] == ["公司甲"]
    assert set(merged["slots"]["years"]) == {"2023", "2024"}
    assert merged["slots"]["periods"] == ["annual:FY"]
    assert merged["slots"]["metrics"] == build_requirements(metric)["slots"]["metrics"]
    assert set(merged["calculations"]) == {"money_conversion", "difference"}
    assert merged["comparison_years"] == ["2024", "2023"]
    assert merged["submitted_question"] == supplement and merged["pending_question"] == pending
    assert merged["origins"]["years"]["kind"] == "resolved_user"
    assert merged["origins"]["subjects"]["kind"] == "explicit_user"
    assert merged["facts_inherited"] is False
    assert "facts" not in merged


@pytest.mark.parametrize("context", [
    {"company": "公司乙", "year": "2024", "comparison_year": "2023", "metrics": ["营业总收入"]},
    {"company": "公司甲", "year": "2024", "comparison_year": "2024", "metrics": ["营业总收入"]},
    {"company": "公司甲", "year": "2024", "metrics": ["营业总收入"]},
    {"company": "公司甲", "year": "2024", "comparison_year": "2023", "metrics": ["净利润"]},
])
def test_clarification_does_not_guess_direction_from_unmatched_context(context: dict) -> None:
    merged = merge_clarification_requirements(
        "基期2023年", "公司甲2024年全年营业总收入与2023年差多少元",
        "待补全问题", context, company_names=["公司甲"], turn=2,
    )
    assert "comparison_years" not in merged


def test_live_sql_projection_retains_original_unit_and_provenance() -> None:
    fact = sql_row_facts(SQL, [ROW], "snapshot", 2)[0]
    assert fact.raw_value == "123.45" and fact.raw_unit == "万元"
    assert fact.location == "row:0.total_operating_revenue"
    assert fact.binding_status == "bound"
    assert fact.period == "2024:FY" and fact.origin_turn == 2
    assert "sql" not in fact.to_dict()
    assert fact.to_dict()["normalized_value"] == "1234500.00"
    assert calculate("money_conversion", [fact], "元")["value"] == "1234500.00"


@pytest.mark.parametrize("sql", [
    "SELECT 1 AS stock_abbr, 2024 AS report_year, 'FY' AS report_period, total_operating_revenue FROM income_sheet",
    "SELECT stock_abbr, report_year, report_period, SUM(total_operating_revenue) AS total_operating_revenue FROM income_sheet",
    "SELECT stock_abbr, report_year, report_period, total_operating_revenue FROM other_table",
    "SELECT stock_abbr, report_year, report_period, total_operating_revenue FROM cash_flow_sheet",
    "SELECT * FROM income_sheet",
])
def test_computed_or_unapproved_projections_are_not_bound(sql: str) -> None:
    assert sql_row_facts(sql, [ROW], "snapshot", 1) == []


def test_null_is_missing_not_zero_and_unknown_profit_not_certified() -> None:
    facts = sql_row_facts(
        SQL.replace("total_operating_revenue", "net_profit"),
        [{**ROW, "net_profit": None}], "snapshot", 1,
    )
    assert facts[0].raw_value is None
    assert facts[0].accounting_scope == "unknown"
    assert calculate("money_conversion", facts)["reason"] == "missing_or_nonfinite"


def test_difference_retains_signed_values_and_operand_order() -> None:
    result = calculate("difference", [
        _fact("-37396.35"), _fact("24990.09", fact_id="previous", period="2023:FY"),
    ], "元")
    assert result["value"] == "-623864400.00"
    assert result["operand_ids"] == ["current", "previous"]
    assert result["evidence"][1]["period"] == "2023:FY"


def test_percentage_point_difference_does_not_calculate_relative_growth() -> None:
    facts = [
        _fact("35.49", metric="持仓占比", raw_unit="%"),
        _fact("37.50", fact_id="previous", period="2018:FY", metric="持仓占比", raw_unit="%"),
    ]
    result = calculate("percentage_point_difference", facts)
    assert result["value"] == "-2.01" and result["unit"] == "个百分点"


@pytest.mark.parametrize(("overrides", "reason"), [
    ({"binding_status": "candidate"}, "unbound_evidence"),
    ({"source_id": ""}, "unbound_evidence"),
    ({"actuality": "forecast"}, "basis_mismatch"),
    ({"period_type": "single"}, "basis_mismatch"),
    ({"subject": "公司乙"}, "subject_or_metric_mismatch"),
    ({"metric": "销售费用"}, "subject_or_metric_mismatch"),
    ({"accounting_scope": "parent"}, "accounting_scope_mismatch"),
    ({"raw_unit": "%"}, "money_unit_required"),
])
def test_mismatched_operands_blocked(overrides: dict[str, Any], reason: str) -> None:
    result = calculate("difference", [_fact(), _fact("10", fact_id="base", **overrides)])
    assert result["status"] == "blocked" and result["reason"] == reason


@pytest.mark.parametrize("value", [None, "NaN", "Infinity", "text"])
def test_invalid_numbers_never_become_zero(value: str | None) -> None:
    assert calculate("money_conversion", [_fact(value)])["reason"] == "missing_or_nonfinite"


@pytest.mark.parametrize("value", ["0", "-10"])
def test_ratio_requires_positive_denominator(value: str) -> None:
    assert calculate("ratio", [_fact(), _fact(value, fact_id="base")])["reason"] == "nonpositive_denominator"


def test_ratio_normalizes_units_and_checks_same_period() -> None:
    expense = _fact("2", metric="研发费用")
    revenue = _fact("100000", fact_id="base", raw_unit="元")
    assert calculate("ratio", [expense, revenue])["value"] == "20.0"
    assert calculate("ratio", [expense, replace(revenue, period="2023:FY")])["reason"] == "ratio_scope_mismatch"


def test_arbitrary_expression_and_unknown_profit_scope_blocked() -> None:
    assert calculate("__import__('os')", [])["reason"] == "operation_not_allowed"
    assert calculate("difference", [
        _fact(metric="净利润"), _fact("10", metric="净利润", fact_id="previous"),
    ])["reason"] == "accounting_scope_unknown"


def test_source_scope_and_unknown_facts_do_not_complete_task() -> None:
    contract = build_requirements("按《报告甲》公司甲2024年全年营业总收入", company_names=["公司甲"])
    report = inspect_requirements(contract, [_fact()], [{"tool": "financial", "query": "公司乙2023年"}])
    assert report["business_success"] is None
    assert any(item["field"] == "sources" for item in report["missing_bindings"])
    assert report["tool_query_review"]
    assert not report["tool_success_is_task_success"]


def test_conflicting_raw_values_not_silently_selected() -> None:
    report = inspect_requirements(build_requirements("营业总收入"), [_fact("20"), _fact("21")])
    assert len(report["conflicts"]) == 1


def test_stale_user_slots_not_inherited_across_unobserved_turns() -> None:
    first = build_requirements("公司甲2024年全年营业总收入", company_names=["公司甲"])
    third = build_requirements("那去年呢", first, ["公司甲"], 3)
    assert not third["slots"]["subjects"] and not third["slots"]["years"]


def test_existing_core_revenue_projection_uses_existing_money_unit() -> None:
    facts = sql_row_facts(SQL.replace("income_sheet", "core_performance_indicators_sheet"), [ROW], "rows", 1)
    assert facts[0].raw_unit == "万元"


def test_money_proposal_requires_real_rows_not_model_calculation_claim() -> None:
    contract = build_requirements("公司甲2024年全年营业总收入换算为元", company_names=["公司甲"])
    observer = ContractObserver(contract)
    observer.observe_tools({"financial": [{"query": contract["question"], "raw": {
        "calculation_contract": {"verified": True, "facts": [ROW]},
        "business_complete": True, "content": "1234500元",
    }}]})
    assert observer.report()["facts"] == []
    assert observer.report()["calculation_proposals"] == []
    observer.observe_sql(SQL, [ROW])
    result = observer.report()
    assert result["calculation_proposals"][0]["value"] == "1234500.00"
    assert result["inspection"]["business_success"] is None


def test_shadow_context_isolated_across_parallel_requests_and_reset_after_exit() -> None:
    def call(name: str) -> dict[str, Any]:
        observer = ContractObserver(build_requirements(name))
        with contract_scope(observer):
            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(copy_context().run, record_sql_rows, SQL, [{**ROW, "stock_abbr": name}]).result()
        record_sql_rows(SQL, [ROW])
        return observer.report()

    with ThreadPoolExecutor(max_workers=2) as pool:
        reports = list(pool.map(call, ["公司甲", "公司乙"]))
    assert [[fact["subject"] for fact in report["facts"]] for report in reports] == [["公司甲"], ["公司乙"]]


def test_observer_limit_and_failures_do_not_change_tool_execution() -> None:
    observer = ContractObserver(build_requirements("查询"), limit=1)
    with contract_scope(observer):
        record_sql_rows("NOT SQL", [ROW])
        record_sql_rows(SQL, [ROW, {**ROW, "report_year": 2023}])
        record_tool_results({"financial": [{"query": "查询", "raw": {"error_type": "timeout"}}]})
    assert observer.errors
    assert len(observer.facts) == 1 and observer.truncated
    assert observer.report()["tools"][0]["tool_status"] == "failed"


def test_existing_tools_node_returns_identical_results_with_shadow() -> None:
    planner = LangGraphMultiAgentPlanner.__new__(LangGraphMultiAgentPlanner)
    expected = {"subtask_results": {"research": [{
        "query": "原查询", "raw": {"content": "原回答", "references": [{
            "paper_path": "report.md", "chunk_index": 4, "text": "原始引用",
        }]},
    }]}, "rounds": 1}
    planner._collect_subtasks = lambda state: expected
    observer = ContractObserver(build_requirements("原查询"))
    with contract_scope(observer):
        result = planner._run_subtasks({})
    assert result is expected
    report = observer.report()
    assert report["tools"][0]["query"] == "原查询"
    assert report["materials"][0]["source_id"] == "report.md"
    assert report["materials"][0]["status"] == "candidate"


def test_legacy_conversation_and_json_roundtrip() -> None:
    legacy = ConversationState.from_dict({"user_id": "legacy"})
    assert legacy.evidence_contract == {} and legacy.evidence_observation == {}
    legacy.evidence_contract = build_requirements("公司甲2024年全年营业总收入")
    restored = ConversationState.from_dict(json.loads(json.dumps(legacy.to_dict())))
    assert restored.evidence_contract == legacy.evidence_contract


@pytest.mark.parametrize("enabled", [False, True])
def test_pipeline_shadow_preserves_answer_stream_and_user_input(
    enabled: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tools.typo_normalizer.load_company_abbrs_from_config", lambda config: ["公司甲"])
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = SimpleNamespace(
        MEMORY_TTL_SECONDS=3600, CONVERSATION_TIMEOUT_SECONDS=1800,
        AGENT_CONTRACT_SHADOW=enabled, AGENT_CONTRACT_MAX_FACTS=100,
    )
    pipeline.memory_store = None
    pipeline.conversation_state = ConversationState()
    pipeline._annotate_reference_claims = lambda *args, **kwargs: None
    chunks = []
    expected = {"content": "1234500元", "references": []}

    def execute(**kwargs: Any) -> dict[str, Any]:
        record_sql_rows(SQL, [ROW])
        kwargs["on_chunk"]("原始流片段")
        return dict(expected)

    pipeline._get_agent_planner = lambda: SimpleNamespace(execute=execute)
    answer = pipeline.agent_query(
        "公司甲2024年全年营业总收入换算为元", verbose=False, on_chunk=chunks.append,
    )
    assert answer == expected and chunks == ["原始流片段"]
    state = pipeline._load_conversation("default")
    if enabled:
        assert state.evidence_observation["calculation_proposals"][0]["value"] == "1234500.00"
        assert state.evidence_contract["question"] == "公司甲2024年全年营业总收入换算为元"
    else:
        assert state.evidence_contract == {} and state.evidence_observation == {}


def test_excluded_parent_profit_is_not_the_requested_metric() -> None:
    from core.evidence_contracts import build_requirements

    slots = build_requirements('查2025年上半年合并净利润，不用归母净利润替代')['slots']
    assert slots['accounting_scope'] == ['consolidated'] and slots['metrics'] == ['净利润']
    assert build_requirements('查询归母净利润')['slots']['accounting_scope'] == ['parent']


def test_consolidated_exclusion_does_not_pollute_conversation() -> None:
    from core.evidence_contracts import metric_scope_text
    from pipelines.rag_pipeline import resolve_financial_context

    question = '查财务数据库，示例公司（600001）2025年上半年累计合并净利润是多少？不用归母净利润替代。'
    original = metric_scope_text(question)
    effective, context, _ = resolve_financial_context(original, {}, ['示例公司'], pending_question=None)
    assert '归母' not in effective and '归母' not in str(context)
    assert effective.endswith(original)
    assert metric_scope_text('查归母净利润') == '查归母净利润'
