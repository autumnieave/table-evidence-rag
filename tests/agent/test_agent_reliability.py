"""有限纠正的离线安全回归；不读取金标，不调用外部服务。"""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from core.agent_reliability import ReliabilityObserver, active_requirements, financial_request
from core.evidence_contracts import EvidenceFact, build_requirements
from core.period_percentage import period_percentage_result
from memory.evidence_runtime import active_observer, contract_scope, ContractObserver


def contract(question: str, previous: dict | None = None, turn: int = 1) -> dict:
    """使用虚构公司构建用户需求。"""
    return active_requirements(build_requirements(question, previous, ["公司甲", "公司乙"], turn), previous)


def fact(year: int = 2024, value: str | None = "12.34", **kwargs: Any) -> EvidenceFact:
    """构造模拟执行节点的原始事实。"""
    return EvidenceFact(**{
        "fact_id": str(year), "subject": "公司甲", "aliases": ("公司甲", "000001"),
        "metric": "营业总收入", "period": f"{year}:FY", "period_type": "annual",
        "raw_value": value, "raw_unit": "万元", "source_id": "sql_hash",
        "source_version": "rows_hash", "location": "row:0.field", "origin_turn": 1,
        "actuality": "actual", "binding_status": "bound", **kwargs,
    })


def observer(question: str = "公司甲2024年全年营业总收入换算为元") -> ReliabilityObserver:
    """模拟一次已返回的财务工具调用。"""
    result = ReliabilityObserver(contract(question))
    result.observe_tools({"financial": [{"query": question, "raw": {"content": "模型结果"}}]})
    return result


def test_off_and_shadow_never_activate_controls() -> None:
    assert active_observer() is None
    with contract_scope(ContractObserver(contract("公司甲"))):
        assert active_observer() is None
    controlled = observer()
    with contract_scope(controlled):
        assert active_observer() is controlled
    assert active_observer() is None


def test_followup_binds_both_user_years_and_inherits_unit_without_values() -> None:
    first = contract("公司甲（000001）2023年全年营业总收入换算为元")
    second = contract("还是这家公司，2024年全年同一指标是多少？与刚才那年相比增加或减少多少元？", first, 2)
    assert second["comparison_years"] == ["2024", "2023"]
    request = financial_request(second)
    assert all(token in request for token in ["公司甲", "000001", "2023", "2024", "营业总收入"])
    cash = contract("还是这家公司、同一年度，再查经营活动产生的现金流量净额，并用相同单位列出。", first, 2)
    assert cash["slots"]["display_unit"] == ["元"]
    assert cash["slots"]["years"] == ["2023"]
    assert "经营活动现金流量净额" in financial_request(cash)
    assert second["facts_inherited"] is False


def test_changed_company_does_not_reuse_comparison_year() -> None:
    first = contract("公司甲2023年全年营业总收入")
    second = contract("换成公司乙2024年全年营业总收入，与刚才那年相比差多少元？", first, 2)
    assert "comparison_years" not in second


def test_actual_rows_override_model_verified_claim_and_keep_unit() -> None:
    controlled = observer()
    controlled.facts = [fact()]
    result = controlled.finalize({"content": "公司乙99亿元", "chart_json": {"unsafe": 1}})
    assert "123400.00元" in result["content"] and "12.34万元" in result["content"]
    assert "公司乙" not in result["content"] and result["chart_json"] is None
    assert controlled.report()["additional_model_calls"] == 0
    assert result["reliability"]["business_success"] is None


@pytest.mark.parametrize("facts", [
    [], [fact(value=None)], [fact(), fact(value="99")],
    [fact(subject="公司乙")], [fact(period="2023:FY")],
    [fact(aliases=("999999",))],
])
def test_missing_conflicting_wrong_subject_and_code_cannot_be_used(facts: list[EvidenceFact]) -> None:
    controlled = observer("公司甲（000001）2024年全年营业总收入换算为元")
    controlled.facts = facts
    result = controlled.finalize({"content": "模型编的数"})
    assert "未提供唯一可绑定原值" in result["content"]
    assert not controlled.calculations


def test_difference_uses_explicit_current_minus_previous_without_assistant_values() -> None:
    first = contract("公司甲2024年全年营业总收入换算为元")
    second = contract("还是这家公司，2023年全年同一指标，与刚才那年相比增加或减少多少元？", first, 2)
    controlled = observer()
    controlled.contract = second
    controlled.facts = [fact(2023, "5"), fact(2024, "12.34")]
    answer = controlled.finalize({"content": "旧模型输出"})
    assert "2023年减2024年" in answer["content"]
    assert "-73400.00元" in answer["content"]


def test_profit_unknown_scope_blocks_computation() -> None:
    controlled = observer("公司甲2024年全年合并净利润换算为元")
    controlled.facts = [fact(metric="净利润")]
    assert "未提供唯一可绑定原值" in controlled.finalize({"content": "99元"})["content"]


def test_missing_comparison_direction_remains_incomplete_even_with_both_years() -> None:
    controlled = observer("公司甲2024年与2023年全年营业总收入差额换算为元")
    controlled.facts = [fact(2023, "10"), fact(2024, "7")]
    answer = controlled.finalize({"content": "模型声称比较完成"})
    assert "相减顺序" in answer["content"] and "仅部分完成" in answer["content"]
    assert answer["reliability"]["status"] == "incomplete"
    assert {"reason": "comparison_direction_unbound"} in answer["reliability"]["missing_requirements"]
    assert not any(item["operation"] == "difference" for item in controlled.calculations)


def test_open_explanations_and_source_constrained_questions_keep_original_answer() -> None:
    for question in ["公司甲2024年全年营业总收入下降原因", "按《报告甲》公司甲2024年全年营业总收入换算为元"]:
        controlled = observer(question)
        original = {"content": "有来源的解释", "references": []}
        assert controlled.finalize(original) is original


def test_report_only_constraints_do_not_leak_into_financial() -> None:
    controlled = observer("按《报告甲》公司甲涨跌幅是多少")
    tasks = controlled.constrain_tasks([{"agent": "financial", "query": "公司乙2023年毛利率"}])
    assert tasks == [{"agent": "research", "query": controlled.contract["question"]}]


def test_same_source_recovery_is_single_round_and_does_not_follow_new_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controlled = observer()
    references = [{"paper_path": "报告甲.md", "evidence_id": "E1", "text": "原引用"}]
    original = deepcopy(references)
    reads = []
    monkeypatch.setattr("core.source_tables.read_unique_source", lambda source, validator: reads.append(source) or "原始正文")
    monkeypatch.setattr("core.source_tables.parse_source_tables", lambda text: [])
    monkeypatch.setattr("core.source_tables.recover_weekly_parent", lambda *args: {
        "content": "原表原值", "binding": {"table_text_sha256": "table_hash"},
    })
    question = "根据《报告甲》公司甲本周涨跌幅是多少"
    recovered = controlled.recover_documents(question, references, SimpleNamespace())
    assert references == original and len(recovered) == 2
    assert recovered[-1]["evidence_id"] == "E2"
    assert recovered[-1]["paper_path"] == "报告甲.md"
    controlled.recover_documents(question, references, SimpleNamespace())
    assert reads == ["报告甲.md"]


def test_active_pipeline_buffers_body_and_checkpoint_stores_final_checked_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from agents.langgraph_multi_agent import LangGraphMultiAgentPlanner
    from memory.conversation import ConversationState
    from memory.evidence_runtime import record_sql_rows
    from pipelines.rag_pipeline import RAGPipeline

    monkeypatch.setattr("tools.typo_normalizer.load_company_abbrs_from_config", lambda config: ["公司甲"])
    config = SimpleNamespace(
        AGENT_RELIABILITY_ENABLED=True, MEMORY_TTL_SECONDS=3600,
        CONVERSATION_TIMEOUT_SECONDS=1800, AGENT_LANGGRAPH_CHECKPOINT=True,
        AGENT_LANGGRAPH_CHECKPOINT_BACKEND="memory", LLM_MODEL="offline",
    )
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = config
    pipeline.memory_store = None
    pipeline.conversation_state = ConversationState()
    pipeline._annotate_reference_claims = lambda *args, **kwargs: None
    sql = "SELECT stock_abbr, stock_code, report_year, report_period, total_operating_revenue FROM income_sheet"

    def financial(query: str, user_id: str) -> str:
        record_sql_rows(sql, [{
            "stock_abbr": "公司甲", "stock_code": "000001", "report_year": 2024,
            "report_period": "FY", "total_operating_revenue": "12.34",
        }])
        return json.dumps({"content": "未经检查的公司乙错误原文"})

    planner = LangGraphMultiAgentPlanner(None, config, pipeline, financial_tool=financial)
    planner._call_llm = lambda *args, **kwargs: json.dumps({
        "tasks": [{"agent": "financial", "query": "错误的公司乙2023年"}],
    })
    pipeline._get_agent_planner = lambda: planner
    chunks = []
    try:
        answer = pipeline.agent_query(
            "公司甲（000001）2024年全年营业总收入换算为元",
            user_id="same", verbose=False, on_chunk=chunks.append,
        )
        assert chunks == [answer["content"]] and "123400.00元" in chunks[0]
        assert "错误原文" not in str(chunks)
        saved = pipeline._load_conversation("same")
        assert saved.evidence_observation["mode"] == "bounded_correction"
        history = planner._load_memory(None, {"configurable": {"thread_id": "same"}})
        assert json.loads(history[-1]["content"])["content"] == answer["content"]
        assert saved.rounds[-1]["content"] == answer["content"]
    finally:
        planner.close()


def test_failed_execution_is_not_relabelled_as_successful_no_rows() -> None:
    controlled = ReliabilityObserver(contract("公司甲2024年全年营业总收入换算为元"))
    controlled.observe_tools({"financial": [{"query": "原问题", "raw": {
        "content": "安全闸门阻止", "execution_error": {"stage": "sql"},
    }}]})
    original = {"content": "安全闸门阻止"}
    assert controlled.finalize(original) is original


def test_direct_column_alias_is_bound_to_original_field_and_original_unit() -> None:
    controlled = observer()
    controlled.observe_sql(
        "SELECT stock_abbr, stock_code, report_year, report_period, "
        "total_operating_revenue AS revenue_amount, "
        "(total_operating_revenue * 10000) AS total_operating_revenue FROM income_sheet",
        [{"stock_abbr": "公司甲", "stock_code": "000001", "report_year": 2024,
          "report_period": "FY", "revenue_amount": "12.34", "total_operating_revenue": "123400"}],
    )
    assert len(controlled.facts) == 1
    assert controlled.facts[0].raw_value == "12.34"
    assert controlled.facts[0].raw_unit == "万元"
    assert controlled.facts[0].location == "row:0.revenue_amount"
    assert "123400.00元" in controlled.finalize({"content": "草稿"})["content"]


def test_recovery_offsets_reference_original_document_including_removed_descriptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = (
        "<table><tr><td>比例</td><td>板块甲</td><td>板块乙</td></tr>"
        "<tr><td>2023Q1</td><td>30.12%</td><td>69.88%</td></tr>"
        "<tr><td>2024Q1</td><td>25.25%</td><td>74.75%</td></tr></table>"
    )
    document = (
        "前置正文\n\n**图表说明：** " + "这段生成描述不能充当原文。" * 100
        + "\n\n# 表1板块内部轮动情况\n" + table + "\n\n后续正文"
    )
    monkeypatch.setattr("core.source_tables.read_unique_source", lambda *args: document)
    controlled = observer()
    query = "按《报告甲》，板块甲持仓占比从2023Q1到2024Q1如何变化，列两期并计算百分点变化"
    refs = [{"paper_path": "报告甲.md", "evidence_id": "E1", "text": "召回候选段"}]
    recovered = controlled.recover_documents(query, refs, SimpleNamespace())
    assert recovered[-1]["text"] == "# 表1板块内部轮动情况\n" + table
    result = period_percentage_result(query, recovered)
    assert result["calculation_contract"]["result"] == "-4.87"
    binding = recovered[-1]["source_table_binding"]
    assert document[binding["source_char_start"]:binding["source_char_end"]] == table


def test_unhandled_financial_metrics_and_explanations_are_not_silently_removed() -> None:
    tasks = [{"agent": "financial", "query": "原财务任务"}, {"agent": "research", "query": "原研报任务"}]
    controlled = observer("按《报告甲》分析公司甲2024年全年毛利率")
    assert controlled.constrain_tasks(tasks) is tasks
    for question in [
        "公司甲2024年全年营业总收入并解释变化影响",
        "公司甲2024年全年营业总收入画折线图",
    ]:
        assert financial_request(contract(question)) is None
