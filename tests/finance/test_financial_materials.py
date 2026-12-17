"""年度原料契约的离线回归：真实守卫、模拟执行行与最终受控计算。"""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from typing import Any

import pytest

from core.agent_reliability import ReliabilityObserver, active_requirements, financial_request
from core.evidence_contracts import build_requirements, merge_clarification_requirements
from memory.evidence_runtime import ContractObserver, contract_scope, record_sql_rows
from tools.financial_facts import annual_material_sql
from tools.native_financial import _generate_sql


def _observer(metric: str = "营业总收入") -> ReliabilityObserver:
    """建立跨年追问，只继承用户约束，不继承助手原值。"""
    first = build_requirements(
        f"公司甲（000001）2023年全年{metric}换算为元", company_names=["公司甲"],
    )
    second = active_requirements(build_requirements(
        "还是这家公司，2024年全年同一指标是多少？与刚才那年相比增加或减少多少元？",
        first, ["公司甲"], 2,
    ), first)
    observer = ReliabilityObserver(second)
    observer.observe_tools({"financial": [{"raw": {"content": "工具模拟原文"}}]})
    return observer


def _manifest(field: str = "net_profit", years: tuple[int, ...] = (2023, 2024)) -> dict[str, Any]:
    """模拟已由加载器验证指纹的来源清单，数值不直接进入计算。"""
    table = "income_sheet" if field == "net_profit" else "core_performance_indicators_sheet"
    return {"snapshot_sha256": "a" * 64, "records": [{
        "table": table, "field": field, "stock_code": "000001",
        "report_year": year, "report_period": "FY", "value": "10" if year == 2023 else "-3",
        "scope": "consolidated_net_profit", "period_basis": "year_to_date",
        "source_sha256": "b" * 64, "physical_page_1based": 1,
    } for year in years]}


def _schema() -> dict[str, dict[str, str]]:
    """提供各表身份列及金额白名单，不连接MySQL。"""
    tags = ["stock_code", "stock_abbr", "report_year", "report_period"]
    return {
        table: dict.fromkeys(tags + fields, "decimal")
        for table, fields in {
            "income_sheet": ["total_operating_revenue", "net_profit"],
            "cash_flow_sheet": ["operating_cf_net_amount"],
            "core_performance_indicators_sheet": ["net_profit_10k_yuan"],
        }.items()
    }


def _plan() -> dict[str, Any]:
    """模拟标准化模型漏年、错表；受控查询应以用户槽位为准。"""
    return {
        "standard_fields": ["net_profit_10k_yuan"],
        "time_grain": {"mode": "annual_fy", "years": [2024]},
        "filter_terms": {"company": "公司乙"}, "calculation": {"kind": "raw"},
    }


def _rag() -> SimpleNamespace:
    """任何意外模型调用都会失败，便于验证不新增SQL生成请求。"""
    return SimpleNamespace(
        config=SimpleNamespace(AGENT_FEW_SHOT_MODE="none", LLM_MODEL="offline"),
        llm_generator=SimpleNamespace(client=SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=Mock(side_effect=AssertionError("unexpected_llm"))),
        ))),
    )


@pytest.mark.parametrize(("metric", "field", "table", "values", "delta"), [
    ("营业总收入", "total_operating_revenue", "income_sheet", ("10", "7"), "-30000"),
    ("经营活动现金流量净额", "operating_cf_net_amount", "cash_flow_sheet", ("10", "-3"), "-130000"),
    ("合并净利润", "net_profit", "income_sheet", ("10", "-3"), "-130000"),
])
def test_two_year_materials_pass_real_gates_and_calculate_from_executed_rows(
    monkeypatch: pytest.MonkeyPatch, metric: str, field: str, table: str,
    values: tuple[str, str], delta: str,
) -> None:
    controlled, rag = _observer(metric), _rag()
    manifest = _manifest()
    monkeypatch.setattr("tools.native_financial.load_financial_sources", lambda config: manifest)
    compile_check = Mock(return_value="")
    monkeypatch.setattr("tools.sql_validator.compile_check", compile_check)
    with contract_scope(controlled):
        sql, errors = _generate_sql(
            rag, financial_request(controlled.contract), _schema(), object(), 0, _plan(),
        )
        assert not errors and f"FROM {table} m0" in sql
        for tag in ("stock_code", "stock_abbr", "report_year", "report_period"):
            assert f"m0.{tag}" in sql.split(" FROM ")[0]
        assert "stock_code='000001'" in sql and "IN (2024,2023)" in sql
        assert "report_period='FY'" in sql and "LIMIT 100" in sql
        record_sql_rows(sql, [{
            "stock_code": "000001", "stock_abbr": "公司甲", "report_year": year,
            "report_period": "FY", field: value,
        } for year, value in zip((2023, 2024), values)], manifest)
    controlled.observe_tools({"financial": [{"raw": {"content": "不可信模型数值999"}}]})
    answer = controlled.finalize({"content": "不可信模型数值999"})
    assert delta + "元" in answer["content"]
    assert "未提供唯一可绑定原值" not in answer["content"]
    assert answer["calculation_contract"]["business_success"] is None
    assert controlled.calculations[-1]["operation"] == "difference"
    compile_check.assert_called_once()
    rag.llm_generator.client.chat.completions.create.assert_not_called()


def test_profit_source_prefers_certified_income_over_uncertified_core() -> None:
    slots = _observer("合并净利润").contract["slots"]
    sql = annual_material_sql(slots, _manifest())
    assert "income_sheet" in sql and "net_profit_10k_yuan" not in sql
    assert "10" not in sql and "-3" not in sql
    core_sql = annual_material_sql(slots, _manifest("net_profit_10k_yuan"))
    assert "core_performance_indicators_sheet" in core_sql


def test_incomplete_source_registration_preserves_available_year_without_certifying_other_year() -> None:
    controlled = _observer("合并净利润")
    manifest = _manifest(years=(2023,))
    sql = annual_material_sql(controlled.contract["slots"], manifest)
    controlled.observe_sql(sql, [{
        "stock_code": "000001", "stock_abbr": "公司甲", "report_year": year,
        "report_period": "FY", "net_profit": value,
    } for year, value in ((2023, "10"), (2024, "-3"))], manifest)
    answer = controlled.finalize({"content": "草稿"})
    assert "100000元" in answer["content"]
    assert "2024年全年净利润：当前执行结果未提供" in answer["content"]
    assert not any(item["operation"] == "difference" for item in controlled.calculations)


@pytest.mark.parametrize("change", [
    {"stock_code": "000002"}, {"stock_abbr": "公司乙"}, {"report_year": 2022},
    {"report_period": "Q3"}, {"net_profit": "11"}, {"net_profit": None},
])
def test_wrong_identity_period_or_live_value_cannot_be_certified(change: dict[str, Any]) -> None:
    controlled = _observer("合并净利润")
    manifest = _manifest()
    sql = annual_material_sql(controlled.contract["slots"], manifest)
    controlled.observe_sql(sql, [{
        "stock_code": "000001", "stock_abbr": "公司甲", "report_year": 2023,
        "report_period": "FY", "net_profit": "10", **change,
    }], manifest)
    answer = controlled.finalize({"content": "草稿"})
    assert not controlled.calculations
    assert "未提供唯一可绑定原值" in answer["content"]


def test_missing_year_is_not_filled_from_manifest_or_previous_answer() -> None:
    controlled = _observer("合并净利润")
    manifest = _manifest()
    sql = annual_material_sql(controlled.contract["slots"], manifest)
    controlled.observe_sql(sql, [{
        "stock_code": "000001", "stock_abbr": "公司甲", "report_year": 2023,
        "report_period": "FY", "net_profit": "10",
    }], manifest)
    controlled.finalize({"content": "2024年-3万元"})
    assert len(controlled.facts) == 1
    assert not any(item["operation"] == "difference" for item in controlled.calculations)


@pytest.mark.parametrize("change", [
    {"stock_code": "000002"}, {"report_year": 2022}, {"report_period": "Q3"},
    {"scope": "parent_net_profit"}, {"period_basis": "single"},
    {"table": "unknown_table"}, {"field": "unknown_field"},
])
def test_unrelated_or_wrong_scope_manifest_does_not_authorize_profit_source(change: dict[str, Any]) -> None:
    manifest = _manifest(years=(2023,))
    manifest["records"][0].update(change)
    with pytest.raises(ValueError, match="认证来源"):
        annual_material_sql(_observer("合并净利润").contract["slots"], manifest)


@pytest.mark.parametrize("change", [
    {"codes": ["000001' OR 1=1 --"]}, {"codes": ["000001", "000002"]},
    {"years": ["2024) OR 1=1"]}, {"years": ["2022", "2023", "2024"]},
    {"periods": ["single:Q3"]}, {"metrics": ["归母净利润"]},
    {"accounting_scope": ["parent"]}, {"actuality": ["forecast"]},
])
def test_material_builder_rejects_widened_scope_or_sql_injection(change: dict[str, Any]) -> None:
    slots = deepcopy(_observer().contract["slots"])
    slots.update(change)
    with pytest.raises(ValueError, match="年度原料契约"):
        annual_material_sql(slots)


def test_multi_metric_join_binds_code_year_and_period_without_generated_values() -> None:
    slots = deepcopy(_observer().contract["slots"])
    slots["metrics"] = ["营业总收入", "经营活动现金流量净额"]
    sql = annual_material_sql(slots)
    from tools.sql_validator import validate_sql

    assert validate_sql(sql, _schema()) == (True, [])
    assert "m1.stock_code=m0.stock_code" in sql
    assert "m1.report_year=m0.report_year" in sql
    assert "m1.report_period=m0.report_period" in sql
    assert "*" not in sql


def test_controlled_sql_still_obeys_whitelist_and_compile_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    controlled = _observer()
    monkeypatch.setattr("tools.native_financial.load_financial_sources", lambda config: None)
    compile_check = Mock(return_value="compile_rejected")
    monkeypatch.setattr("tools.sql_validator.compile_check", compile_check)
    with contract_scope(controlled):
        sql, errors = _generate_sql(
            _rag(), financial_request(controlled.contract), _schema(), object(), 0, _plan(),
        )
        assert not sql and "编译错误: compile_rejected" in errors
        sql, errors = _generate_sql(
            _rag(), financial_request(controlled.contract), {}, object(), 0, _plan(),
        )
        assert not sql and errors
    compile_check.assert_called_once()


@pytest.mark.parametrize("malicious", ["DELETE FROM income_sheet", "SELECT * FROM secret_table"])
def test_controlled_sql_never_bypasses_original_security_gates(
    monkeypatch: pytest.MonkeyPatch, malicious: str,
) -> None:
    controlled = _observer()
    monkeypatch.setattr(controlled, "financial_source_sql", lambda *args: malicious)
    monkeypatch.setattr("tools.native_financial.load_financial_sources", lambda config: None)
    compile_check = Mock()
    monkeypatch.setattr("tools.sql_validator.compile_check", compile_check)
    with contract_scope(controlled):
        sql, errors = _generate_sql(
            _rag(), financial_request(controlled.contract), _schema(), object(), 0, _plan(),
        )
    assert not sql and errors
    compile_check.assert_not_called()


def test_missing_profit_registration_blocks_free_sql_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    controlled, rag = _observer("合并净利润"), _rag()
    monkeypatch.setattr("tools.native_financial.load_financial_sources", lambda config: None)
    with contract_scope(controlled):
        sql, errors = _generate_sql(
            rag, financial_request(controlled.contract), _schema(), object(), 0, _plan(),
        )
    assert not sql and "认证来源" in errors[0]
    rag.llm_generator.client.chat.completions.create.assert_not_called()


@pytest.mark.parametrize("shadow", [False, True])
def test_off_and_shadow_preserve_original_model_sql(monkeypatch: pytest.MonkeyPatch, shadow: bool) -> None:
    rag, controlled = _rag(), _observer()
    original = "SELECT stock_abbr, report_year, report_period, total_operating_revenue FROM income_sheet"
    rag.llm_generator.client.chat.completions.create = Mock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=original))],
    ))
    plan = {**_plan(), "standard_fields": ["total_operating_revenue"]}
    plan["time_grain"] = {"mode": "annual_fy", "years": [2023, 2024]}
    monkeypatch.setattr("tools.sql_validator.compile_check", lambda *args: "")
    with contract_scope(ContractObserver(controlled.contract) if shadow else None):
        sql, errors = _generate_sql(
            rag, financial_request(controlled.contract), _schema(), object(), 0, plan,
        )
    assert not errors and sql == original + " LIMIT 100"
    rag.llm_generator.client.chat.completions.create.assert_called_once()


def test_unrelated_subtask_and_unsupported_user_scope_do_not_activate() -> None:
    controlled = _observer()
    assert controlled.financial_source_sql("查询公司乙2024年收入", None) is None
    controlled.contract["question"] += "并解释变化原因"
    assert controlled.financial_source_sql(controlled.contract["question"], None) is None


def test_active_tool_cache_cannot_replace_execution_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.native_financial import native_financial_query

    controlled, rag = _observer(), _rag()
    rag.query_cache = Mock()
    rag.config.MYSQL_USER = "root"
    monkeypatch.setattr("tools.native_financial.load_financial_sources", lambda config: None)
    with contract_scope(controlled):
        result = native_financial_query(rag, financial_request(controlled.contract))
    rag.query_cache.get.assert_not_called()
    assert "execution_error" in result


def _clarified_contract() -> dict[str, Any]:
    """合成缺代码的澄清续答，不使用真实快照或既有回答。"""
    from tools.financial_context import resolve_financial_context

    pending = "还是这家公司，2024年全年同一指标是多少？与刚才那年相比增加或减少多少元？"
    supplement = "公司是公司甲，指标是营业总收入，比较基期2023年；请保留数据库原值并换算为元。"
    _, context, _ = resolve_financial_context(pending, {}, ["公司甲"])
    effective, context, _ = resolve_financial_context(
        supplement, context, ["公司甲"], pending_question=pending,
    )
    return merge_clarification_requirements(
        supplement, effective, pending, context, company_names=["公司甲"], turn=2,
    )


@pytest.mark.parametrize("baseline_present", [False, True])
def test_name_only_clarification_uses_both_years_despite_wrong_model_plan(
    monkeypatch: pytest.MonkeyPatch, baseline_present: bool,
) -> None:
    controlled = ReliabilityObserver(_clarified_contract())
    monkeypatch.setattr("tools.native_financial.load_financial_sources", lambda config: None)
    monkeypatch.setattr("tools.sql_validator.compile_check", lambda *args: "")
    with contract_scope(controlled):
        sql, errors = _generate_sql(
            _rag(), financial_request(controlled.contract), _schema(), object(), 0, _plan(),
        )
        assert not errors
        assert "stock_abbr='公司甲'" in sql and "IN (2024,2023)" in sql
        assert "net_profit" not in sql and "LIMIT 100" in sql
        rows = [{
            "stock_code": "000001", "stock_abbr": "公司甲", "report_year": 2024,
            "report_period": "FY", "total_operating_revenue": "7.25",
        }]
        if baseline_present:
            rows.append({**rows[0], "report_year": 2023, "total_operating_revenue": "10"})
        record_sql_rows(sql, rows)
    controlled.observe_tools({"financial": [{"raw": {"content": "只有单年也声称完成"}}]})
    answer = controlled.finalize({"content": "只有单年也声称完成"})
    checks = answer["calculation_contract"]
    assert "72500.00元" in answer["content"]
    assert checks["business_success"] is None
    if baseline_present:
        assert "-27500.00元" in answer["content"]
        assert checks["structural_status"] == "covered" and not checks["missing_requirements"]
    else:
        assert "仅部分完成" in answer["content"] and "未计算" in answer["content"]
        assert checks["structural_status"] == "incomplete" and checks["missing_requirements"]
        assert not any(item["operation"] == "difference" for item in checks["calculations"])
        assert "-27500" not in answer["content"]


def test_name_only_materials_require_clarification_and_do_not_weaken_profit_identity() -> None:
    controlled = ReliabilityObserver(_clarified_contract())
    slots = controlled.contract["slots"]
    with pytest.raises(ValueError, match="年度原料契约"):
        annual_material_sql(slots)
    assert "stock_abbr='公司甲'" in annual_material_sql(slots, allow_company_name=True)
    controlled.contract.pop("clarification_resolved")
    assert controlled.financial_source_sql(financial_request(controlled.contract), None) is None
    slots["metrics"] = ["净利润"]
    with pytest.raises(ValueError, match="年度原料契约"):
        annual_material_sql(slots, _manifest(), allow_company_name=True)


@pytest.mark.parametrize("company", ["公司甲' OR 1=1 --", "公司甲\\", "公司甲\n", "公司甲;DROP TABLE x"])
def test_name_only_materials_reject_unsafe_literal(company: str) -> None:
    slots = _clarified_contract()["slots"]
    slots["subjects"] = [company]
    with pytest.raises(ValueError, match="年度原料契约"):
        annual_material_sql(slots, allow_company_name=True)


@pytest.mark.parametrize("baseline_code", ["000002", None])
def test_name_only_same_abbreviation_with_different_codes_cannot_be_merged(
    baseline_code: str | None,
) -> None:
    controlled = ReliabilityObserver(_clarified_contract())
    sql = annual_material_sql(controlled.contract["slots"], allow_company_name=True)
    controlled.observe_sql(sql, [{
        "stock_code": code, "stock_abbr": "公司甲", "report_year": year,
        "report_period": "FY", "total_operating_revenue": "10",
    } for year, code in ((2023, baseline_code), (2024, "000001"))])
    controlled.observe_tools({"financial": [{"raw": {"content": "模型草稿"}}]})
    answer = controlled.finalize({"content": "两年相等"})
    assert answer["reliability"]["status"] == "incomplete"
    assert not any(item["operation"] == "difference" for item in controlled.calculations)
    assert "未计算" in answer["content"]
    if baseline_code is None:
        assert "2024年全年营业总收入：数据库原值 10万元" in answer["content"]
    else:
        assert not controlled.calculations


@pytest.mark.parametrize("rows_kind", ["complete", "missing_baseline", "empty", "ambiguous"])
def test_clarification_pipeline_graph_native_sql_and_final_answer_stay_aligned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows_kind: str,
) -> None:
    from agents.langgraph_multi_agent import LangGraphMultiAgentPlanner
    from memory.conversation import ConversationState
    from memory.store import SQLiteMemoryStore
    from pipelines.rag_pipeline import RAGPipeline
    from tools.native_financial import native_financial_query

    rows = [{
        "stock_code": "000001", "stock_abbr": "公司甲", "report_year": 2024,
        "report_period": "FY", "total_operating_revenue": "7.25",
    }]
    if rows_kind in {"complete", "ambiguous"}:
        rows.append({
            **rows[0], "report_year": 2023, "total_operating_revenue": "10",
            "stock_code": "000002" if rows_kind == "ambiguous" else "000001",
        })
    if rows_kind == "empty":
        rows = []
    monkeypatch.setattr("tools.typo_normalizer.load_company_abbrs_from_config", lambda config: ["公司甲"])
    monkeypatch.setattr("tools.typo_normalizer.load_company_abbrs", lambda conn: ["公司甲"])
    monkeypatch.setattr("tools.native_financial.load_financial_sources", lambda config: None)
    monkeypatch.setattr("tools.native_financial._load_schema_conn", lambda config: (_schema(), object()))
    connect = Mock()
    monkeypatch.setattr("pymysql.connect", connect)
    standardize = Mock(return_value=_plan())
    monkeypatch.setattr("tools.native_financial._standardize_metrics", standardize)
    compile_check = Mock(return_value="")
    monkeypatch.setattr("tools.sql_validator.compile_check", compile_check)
    execute = Mock(return_value=rows)
    monkeypatch.setattr("tools.native_financial._execute_sql", execute)
    monkeypatch.setattr("tools.native_financial._generate_analysis", lambda *args: "模型只说当期已完成")
    monkeypatch.setattr("tools.native_financial._generate_chart", lambda *args: None)
    monkeypatch.delenv("NATIVE_FINANCIAL_DUMP_ROWS", raising=False)
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = SimpleNamespace(
        AGENT_RELIABILITY_ENABLED=True, AGENT_FEW_SHOT_MODE="none",
        AGENT_LANGGRAPH_CHECKPOINT=True, AGENT_LANGGRAPH_CHECKPOINT_BACKEND="memory",
        CONVERSATION_TIMEOUT_SECONDS=1800, MEMORY_TTL_SECONDS=3600, LLM_MODEL="offline",
        MYSQL_USER="rag_reader", MYSQL_HOST="unused", MYSQL_PASSWORD="unused", MYSQL_DATABASE="unused",
    )
    pipeline.llm_generator = _rag().llm_generator
    pipeline.memory_store = SQLiteMemoryStore(str(tmp_path / "memory.db"), ttl=3600)
    pipeline.conversation_state = ConversationState()
    pipeline._annotate_reference_claims = Mock()
    pipeline.query_cache = Mock()
    planner = LangGraphMultiAgentPlanner(
        None, pipeline.config, pipeline,
        financial_tool=lambda query, user_id: native_financial_query(pipeline, query, user_id),
    )
    supervisor = Mock(return_value=json.dumps({
        "tasks": [{"agent": "financial", "query": "错误的公司乙2024年净利润"}],
    }))
    planner._call_llm = supervisor
    pipeline._get_agent_planner = lambda: planner
    try:
        pending = "还是这家公司，2024年全年同一指标是多少？与刚才那年相比增加或减少多少元？"
        first = pipeline.agent_query(pending, user_id="same", verbose=False)
        assert first["needs_clarification"]
        supervisor.assert_not_called()
        connect.assert_not_called()
        standardize.assert_not_called()
        pipeline.conversation_state = ConversationState()
        chunks = []
        answer = pipeline.agent_query(
            "公司是公司甲，指标是营业总收入，比较基期2023年；请保留数据库原值并换算为元。",
            user_id="same", verbose=False, on_chunk=chunks.append,
        )
        supervisor.assert_called_once()
        connect.assert_called_once()
        compile_check.assert_called_once()
        execute.assert_called_once()
        sql = execute.call_args.args[1]
        assert "IN (2024,2023)" in sql and "stock_abbr='公司甲'" in sql and "LIMIT 100" in sql
        assert "net_profit" not in sql
        assert "2024年减2023年" in standardize.call_args.args[1]
        assert chunks == [answer["content"]]
        assert "模型只说当期已完成" not in answer["content"]
        assert answer["calculation_contract"]["business_success"] is None
        if rows_kind == "complete":
            assert "100000元" in answer["content"] and "72500.00元" in answer["content"]
            assert "-27500.00元" in answer["content"]
            assert answer["calculation_contract"]["structural_status"] == "covered"
        else:
            assert "仅部分完成" in answer["content"]
            assert answer["reliability"]["status"] == "incomplete"
            assert not any(
                item["operation"] == "difference"
                for item in answer["calculation_contract"]["calculations"]
            )
        saved = pipeline._load_conversation("same")
        assert saved.evidence_contract["comparison_years"] == ["2024", "2023"]
        assert saved.evidence_contract["submitted_question"].startswith("公司是公司甲")
        assert saved.pending_question is None and saved.rounds[-1]["content"] == answer["content"]
        history = planner._load_memory(None, {"configurable": {"thread_id": "same"}})
        assert json.loads(history[-1]["content"])["content"] == answer["content"]
        assert pipeline._load_conversation("other").financial_context == {}
        pipeline.query_cache.get.assert_not_called()
        pipeline.llm_generator.client.chat.completions.create.assert_not_called()
    finally:
        planner.close()
