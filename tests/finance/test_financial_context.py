"""财务澄清、用户槽位持久化及多轮继承的离线测试。"""

from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock
import time

import pytest

from memory.conversation import ClarifyStatus, ConversationState
from memory.store import SQLiteMemoryStore
from pipelines.rag_pipeline import RAGPipeline
from tools.financial_context import bind_financial_task, resolve_financial_context


_NAMES = ["甲方药业", "乙方药业", "桂林三金"]


def test_missing_year_clarifies_and_yoy_keeps_original_metric() -> None:
    _, state, clarification = resolve_financial_context("甲方药业利润总额是多少", {}, _NAMES)
    assert clarification and "年份" in clarification and "year" not in state
    query, state, clarification = resolve_financial_context("2022年第三季度的", state, _NAMES)
    assert clarification is None and "利润总额" in query
    query, state, clarification = resolve_financial_context("同比增长还是下降了？为什么", state, _NAMES)
    assert clarification is None
    assert all(term in query for term in ("甲方药业", "2022年第三季度", "利润总额", "同比", "为什么"))


def test_partial_company_is_not_silently_assumed_and_confirmation_is_required() -> None:
    _, state, clarification = resolve_financial_context("企业名称：三金，第三季度主营业务收入是多少", {}, _NAMES)
    assert clarification and "桂林三金" in clarification and "company" not in state
    _, state, clarification = resolve_financial_context("2022年的", state, _NAMES)
    assert clarification and "确认公司" in clarification
    query, state, clarification = resolve_financial_context("公司是桂林三金", state, _NAMES)
    assert clarification is None and "2022年第三季度" in query and "主营业务收入" in query


def test_two_metrics_and_revenue_denominator_survive_three_turns() -> None:
    _, state, _ = resolve_financial_context("甲方药业2022年研发费用是多少", {}, _NAMES)
    _, state, _ = resolve_financial_context("销售费用是多少", state, _NAMES)
    query, state, clarification = resolve_financial_context(
        "上面两个指标与销售收入占比是多少，对销售收入涨跌有什么影响", state, _NAMES,
    )
    assert clarification is None
    assert set(state["metrics"]) == {"研发费用", "销售费用", "营业总收入"}
    assert "甲方药业" in query and "2022年全年" in query


def test_new_company_and_topic_do_not_inherit_old_period() -> None:
    _, previous, _ = resolve_financial_context("甲方药业2022年研发费用", {}, _NAMES)
    _, state, clarification = resolve_financial_context("乙方药业销售费用", previous, _NAMES)
    assert clarification and state["company"] == "乙方药业" and "year" not in state
    question = "行业收入趋势"
    assert resolve_financial_context(question, previous, _NAMES) == (question, {}, None)
    question = "根据研报说明增长原因"
    assert resolve_financial_context(question, previous, _NAMES) == (question, {}, None)


def test_stock_code_is_explicit_identifier_and_relative_year_is_not_invented() -> None:
    query, state, clarification = resolve_financial_context("000001在2022年研发费用", {}, [])
    assert clarification is None and state["company"] == "000001"
    _, state, clarification = resolve_financial_context("甲方药业去年销售费用", {}, _NAMES)
    assert clarification and "year" not in state


def test_supervisor_cannot_drop_yoy_or_substitute_company_period() -> None:
    question = "甲方药业2022年第三季度利润总额同比，为什么下降"
    assert bind_financial_task(question, "乙方药业2023年利润总额") == question
    assert bind_financial_task("分析公司", "研发费用") == "研发费用"


def test_mixed_task_keeps_user_financial_clause_and_resolves_only_known_company() -> None:
    question = (
        "按《合成报告2025》找出甲方药业当周涨跌幅和统计区间；再查其2024年全年营业总收入"
        "及经营活动产生的现金流量净额，金额保留原值并换算为元。两类数据请分开列示。"
    )
    bound = bind_financial_task(question, "乙方药业2023年净利润", _NAMES)
    assert all(term in bound for term in ("甲方药业", "2024", "全年", "营业总收入", "经营活动产生的现金流量净额", "保留原值", "元"))
    assert not any(term in bound for term in ("乙方", "2023", "2025", "涨跌幅", "统计区间", "《"))


@pytest.mark.parametrize("names", [[], ["甲方药业", "乙方药业"]])
def test_mixed_ambiguous_company_does_not_trust_model(names: list[str]) -> None:
    question = "甲方药业与乙方药业的股价；再查其2024年营业收入"
    assert bind_financial_task(question, "乙方药业2024年营业收入", names) == question


def test_mixed_financial_period_and_yoy_are_not_taken_from_report_title_or_model() -> None:
    question = "甲方药业2025年股价；查第三季度净利润同比"
    assert bind_financial_task(question, "甲方药业2024年净利润", _NAMES) == question
    question = "甲方药业当周股价；查甲方药业2022年第三季度利润总额同比；金额换算为亿元"
    bound = bind_financial_task(question, "甲方药业2024年净利润", _NAMES)
    assert "2022年第三季度利润总额同比" in bound and "亿元" in bound and "股价" not in bound


def _pipeline(tmp_path: Path) -> RAGPipeline:
    """只构造真实会话存取入口，模型和公司加载均在测试中替换。"""
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = SimpleNamespace(CONVERSATION_TIMEOUT_SECONDS=1800, MEMORY_TTL_SECONDS=3600)
    pipeline.memory_store = SQLiteMemoryStore(db_path=str(tmp_path / "memory.db"), ttl=3600)
    pipeline.conversation_state = ConversationState()
    pipeline._annotate_reference_claims = Mock()
    return pipeline


def test_pipeline_clarification_persists_then_dispatches_grounded_user_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tools.typo_normalizer.load_company_abbrs_from_config", lambda config: _NAMES)
    pipeline = _pipeline(tmp_path)
    planner = Mock()
    planner.execute.return_value = {"content": "模型错误地说2024年乙方药业", "references": []}
    pipeline._get_agent_planner = lambda: planner
    first = pipeline.agent_query("甲方药业利润总额是多少", user_id="alice", verbose=False)
    assert first["needs_clarification"]
    planner.execute.assert_not_called()
    loaded = pipeline._load_conversation("alice")
    assert loaded.status == ClarifyStatus.NEED_CLARIFY and loaded.pending_question
    assert loaded.financial_context["company"] == "甲方药业"
    pipeline.agent_query("2022年第三季度的", user_id="alice", verbose=False)
    second_query = planner.execute.call_args.kwargs["user_query"]
    assert "2022年第三季度" in second_query and "利润总额" in second_query
    pipeline.agent_query("同比下降了吗", user_id="alice", verbose=False)
    third_query = planner.execute.call_args.kwargs["user_query"]
    assert "甲方药业" in third_query and "2022年第三季度" in third_query and "乙方药业" not in third_query
    assert pipeline._load_conversation("alice").status == ClarifyStatus.READY
    assert pipeline._load_conversation("bob").financial_context == {}
    pipeline.reset_conversation("alice")
    assert pipeline._load_conversation("alice").financial_context == {}


def test_financial_pronoun_can_use_one_explicit_user_code_but_not_ambiguous_codes() -> None:
    question = "按《合成周报》查123456当周涨跌幅；再查其2022年全年营业总收入并换算为元。"
    bound = bind_financial_task(question, "模型换成654321", ())
    assert bound.startswith("123456；") and "涨跌幅" not in bound
    ambiguous = question.replace("123456", "123456与654321")
    assert bind_financial_task(ambiguous, "模型任选123456", ()) == ambiguous


_ORPHAN_FOLLOWUP = "还是这家公司，2024年全年同一指标是多少？与刚才那年相比增加或减少多少元？"


@pytest.mark.parametrize("question", [
    _ORPHAN_FOLLOWUP,
    "该公司2022年全年同一个指标是多少元？",
    "同一家公司2022年全年这个指标是多少元？",
    "上述公司2021年该指标是多少？",
    "这家公司2024年全年净利润是多少？",
    "2024年全年同一指标是多少元？",
    "甲方药业同一指标是多少？",
])
def test_orphan_financial_reference_clarifies_without_inventing_slots(question: str) -> None:
    query, state, clarification = resolve_financial_context(question, {}, _NAMES)
    assert query == question and clarification
    if "甲方药业" not in question:
        assert "公司全称或股票代码" in clarification
        assert "company" not in state
        assert "甲方药业" not in clarification and "乙方药业" not in clarification
    if "净利润" not in question:
        assert "财务指标" in clarification and not state.get("metrics")


def test_orphan_comparison_keeps_current_period_but_does_not_invent_baseline() -> None:
    _, state, clarification = resolve_financial_context(_ORPHAN_FOLLOWUP, {}, _NAMES)
    assert state == {"year": "2024", "period": "全年"}
    assert "比较基期年份" in clarification
    _, state, clarification = resolve_financial_context(
        "公司是甲方药业，指标为营业总收入", state, _NAMES, pending_question=_ORPHAN_FOLLOWUP,
    )
    assert clarification and "比较基期年份" in clarification
    assert state["year"] == "2024" and "comparison_year" not in state
    query, state, clarification = resolve_financial_context(
        "基期2023年", state, _NAMES, pending_question=_ORPHAN_FOLLOWUP,
    )
    assert clarification is None
    assert state["year"] == "2024" and state["comparison_year"] == "2023"
    assert "甲方药业 2024年全年 营业总收入" in query
    assert "比较基期：2023年" in query and _ORPHAN_FOLLOWUP in query


def test_grounded_reference_compares_against_prior_user_year_before_updating() -> None:
    _, previous, _ = resolve_financial_context("甲方药业2023年全年营业总收入是多少元", {}, _NAMES)
    query, state, clarification = resolve_financial_context(_ORPHAN_FOLLOWUP, previous, _NAMES)
    assert clarification is None
    assert state["year"] == "2024" and state["comparison_year"] == "2023"
    assert "营业总收入" in query and "比较基期：2023年" in query
    assert previous["year"] == "2023" and "comparison_year" not in previous


def test_new_company_cannot_inherit_reference_metric_or_comparison_baseline() -> None:
    _, previous, _ = resolve_financial_context("甲方药业2023年全年营业总收入是多少", {}, _NAMES)
    _, state, clarification = resolve_financial_context(
        "乙方药业2024年全年同一指标，与刚才那年相比增加多少元", previous, _NAMES,
    )
    assert clarification and "财务指标" in clarification and "比较基期年份" in clarification
    assert state["company"] == "乙方药业" and not state.get("metrics")
    assert "comparison_year" not in state


@pytest.mark.parametrize("question", [
    "甲方药业2024年全年每股公积金是多少？",
    "甲方药业2024年市场份额是多少？",
    "解释这个指标的含义",
    "这家公司最近有什么新闻？",
    "这家公司研报中同一指标的变化原因是什么？",
    "三家公司2024年营业收入分别是多少？",
    "10家公司2024年利润排名",
])
def test_explicit_external_metrics_and_nonfinancial_queries_keep_planner_path(question: str) -> None:
    assert resolve_financial_context(question, {}, _NAMES) == (question, {}, None)


@pytest.mark.parametrize("reliability_enabled", [False, True])
def test_pipeline_reset_and_partial_confirmation_use_isolated_persisted_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reliability_enabled: bool,
) -> None:
    monkeypatch.setattr("tools.typo_normalizer.load_company_abbrs_from_config", lambda config: _NAMES)
    pipeline = _pipeline(tmp_path)
    pipeline.config.AGENT_RELIABILITY_ENABLED = reliability_enabled
    planner = Mock()
    planner.execute.return_value = {"content": "离线工具回答", "references": []}
    pipeline._get_agent_planner = lambda: planner
    pipeline.agent_query("甲方药业2023年全年营业总收入是多少", user_id="old", verbose=False)
    planner.reset_mock()
    answer = pipeline.agent_query(_ORPHAN_FOLLOWUP, user_id="new", verbose=False)
    assert answer["needs_clarification"] and "比较基期年份" in answer["content"]
    planner.execute.assert_not_called()
    loaded = pipeline._load_conversation("new")
    assert loaded.status == ClarifyStatus.NEED_CLARIFY
    assert loaded.pending_question == _ORPHAN_FOLLOWUP
    assert "company" not in loaded.financial_context and loaded.sql == ""
    pipeline.reset_conversation("old")
    assert pipeline._load_conversation("old").financial_context == {}
    pipeline = _pipeline(tmp_path)
    pipeline.config.AGENT_RELIABILITY_ENABLED = reliability_enabled
    pipeline._get_agent_planner = lambda: planner
    answer = pipeline.agent_query("公司是乙方药业", user_id="new", verbose=False)
    assert answer["needs_clarification"] and "财务指标" in answer["content"]
    answer = pipeline.agent_query("指标是研发费用", user_id="new", verbose=False)
    assert answer["needs_clarification"] and "比较基期年份" in answer["content"]
    planner.execute.assert_not_called()
    pipeline.agent_query("基期2022年", user_id="new", verbose=False)
    planner.execute.assert_called_once()
    effective = planner.execute.call_args.kwargs["user_query"]
    assert all(term in effective for term in ("乙方药业 2024年全年 研发费用", "比较基期：2022年", _ORPHAN_FOLLOWUP))
    assert "甲方药业" not in effective and "2023" not in effective
    loaded = pipeline._load_conversation("new")
    assert loaded.status == ClarifyStatus.READY and loaded.pending_question is None
    assert loaded.clarify_question is None
    if reliability_enabled:
        assert loaded.evidence_contract["slots"]["subjects"] == ["乙方药业"]
        assert set(loaded.evidence_contract["slots"]["years"]) == {"2022", "2024"}
        assert loaded.evidence_contract["slots"]["metrics"] == ["研发费用"]
        assert "difference" in loaded.evidence_contract["calculations"]
        assert loaded.evidence_contract["comparison_years"] == ["2024", "2022"]


@pytest.mark.parametrize("reset_mode", ["reset", "expired"])
def test_reset_or_expired_session_cannot_supply_reference_slots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reset_mode: str,
) -> None:
    monkeypatch.setattr("tools.typo_normalizer.load_company_abbrs_from_config", lambda config: _NAMES)
    pipeline = _pipeline(tmp_path)
    pipeline._save_conversation(ConversationState(
        user_id="same",
        financial_context={"company": "甲方药业", "year": "2023", "period": "全年", "metrics": ["净利润"]},
        last_active=time.time() - 1801 if reset_mode == "expired" else time.time(),
    ))
    if reset_mode == "reset":
        pipeline.reset_conversation("same")
    planner = Mock()
    pipeline._get_agent_planner = lambda: planner
    answer = pipeline.agent_query(_ORPHAN_FOLLOWUP, user_id="same", verbose=False)
    assert answer["needs_clarification"] and "财务指标" in answer["content"]
    planner.execute.assert_not_called()
    state = pipeline._load_conversation("same")
    assert "company" not in state.financial_context and "comparison_year" not in state.financial_context
