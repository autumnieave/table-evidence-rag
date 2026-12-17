"""按需证据检索的离线组件回归，不连接模型、数据库或索引服务。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from typing import Any
from unittest.mock import Mock

import pytest

from core.adaptive_evidence import (
    AdaptiveEvidenceRetriever, EvidenceBudget, bounded_generation_question,
    evidence_prompt, validate_decision,
)
from core.interfaces import IRetriever


def _hit(text: str, source: str = "甲报告.md") -> dict[str, Any]:
    return {"score": 0.9, "payload": {"source": source, "content": text}}


def _selected(identifier: str, quote: str, role: str = "fact") -> dict[str, str]:
    return {"candidate_id": identifier, "quote": quote, "role": role, "supports": "原问题的数值或口径"}


def _decision(selected: list[dict[str, str]], missing: list[str] | None = None) -> dict[str, Any]:
    return {"selected": selected, "missing": missing or [], "sufficient": not bool(missing)}


def _rank(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"index": index, "relevance_score": 0.9 - index * 0.01} for index in range(len(hits))]


def _search(judge: Mock, budget: EvidenceBudget | None = None) -> AdaptiveEvidenceRetriever:
    reranker = Mock()
    reranker.rerank.side_effect = lambda query, documents, top_n: _rank(documents)
    return AdaptiveEvidenceRetriever(Mock(), reranker, judge, budget or EvidenceBudget())


def test_two_necessary_materials_do_not_get_padded_to_ten() -> None:
    hits = [_hit("收入12亿元"), _hit("统计期间为2025年")] + [_hit(f"其他板块行情{index}") for index in range(8)]
    before = deepcopy(hits)
    judge = Mock(return_value=_decision([_selected("C1", "收入12亿元"), _selected("C2", "统计期间为2025年", "context")]))
    search = _search(judge)
    selected = search.select("《甲报告》2025年收入是多少", hits, _rank(hits))
    assert len(selected) == 2 and hits == before
    assert search.report["stop_reason"] == "model_assessed_sufficient"
    assert search.report["semantic_support_certified"] is False
    assert selected[0]["_adaptive_selection"]["relevance_score"] == 0.9
    search.retriever.retrieve.assert_not_called()
    assert isinstance(search, IRetriever)


def test_missing_profit_causes_one_targeted_retrieval_with_original_source_and_question() -> None:
    query = "仅以《甲报告》给出2025年收入和利润"
    hits = [_hit("2025年收入12亿元")]
    judge = Mock(side_effect=[
        _decision([_selected("C1", "2025年收入12亿元")], ["2025年净利润"]),
        _decision([_selected("C1", "2025年收入12亿元"), _selected("C2", "2025年净利润2亿元")]),
    ])
    search = _search(judge)
    search.retriever.retrieve.return_value = [
        _hit("2025年净利润999亿元", "乙报告.md"), hits[0], _hit("2025年净利润2亿元"),
    ]
    selected = search.select(query, hits, _rank(hits), query_filter="ORIGINAL_FILTER")
    assert len(selected) == 2 and "999" not in str(selected)
    search.retriever.retrieve.assert_called_once()
    assert search.retriever.retrieve.call_args.args[0].startswith(query)
    assert "2025年净利润" in search.retriever.retrieve.call_args.args[0]
    assert search.retriever.retrieve.call_args.kwargs["query_filter"] == "ORIGINAL_FILTER"
    assert search.report["judge_calls"] == 2 and search.report["supplement_retrievals"] == 1
    assert search.report["candidate_count"] == 2


def test_duplicate_supplement_stops_without_judging_identical_materials_again() -> None:
    hits = [_hit("收入12亿元")]
    judge = Mock(return_value=_decision([_selected("C1", "收入12亿元")], ["净利润"]))
    search = _search(judge, EvidenceBudget(max_rounds=3))
    search.retriever.retrieve.return_value = hits
    assert len(search.select("收入及净利润", hits, _rank(hits))) == 1
    assert search.report["stop_reason"] == "no_new_evidence" and judge.call_count == 1
    assert search.report["model_assessed_sufficient"] is False


def test_round_budget_returns_supported_partial_instead_of_filling_or_claiming_absence() -> None:
    hits = [_hit("收入12亿元"), _hit("银行板块行情")]
    search = _search(Mock(return_value=_decision([_selected("C1", "收入12亿元")], ["净利润"])), EvidenceBudget(max_rounds=0))
    assert len(search.select("收入与利润", hits, _rank(hits))) == 1
    assert search.report["stop_reason"] == "round_budget"
    question = bounded_generation_question("收入与利润", search.report)
    assert "净利润" in question and "不是原文事实或全库缺失证明" in question
    search.retriever.retrieve.assert_not_called()


@pytest.mark.parametrize("invalid", [
    {"selected": [], "missing": [], "sufficient": "false"},
    {"selected": "not a list", "missing": [], "sufficient": False},
    {"selected": [], "missing": "利润", "sufficient": False},
])
def test_decision_rejects_malformed_response_structure(invalid: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        validate_decision(invalid, [{"candidate_id": "C1", "text": "净利润2亿元"}])


def test_invalid_quote_is_dropped_without_discarding_grounded_quote() -> None:
    materials = [
        {"candidate_id": "C12", "text": "医疗研发外包（10.57%）走势较为强势"},
        {"candidate_id": "C13", "text": "医疗设备（12.54%）走势较为强势"},
    ]
    decision = {
        "selected": [
            _selected("C12", "医疗研发外包（ 10.57% ）走势较为强势"),
            _selected("C13", "医疗设备（12.54%）走势较为强势"),
        ],
        "missing": [],
        "sufficient": True,
    }

    validated = validate_decision(decision, materials)

    assert [item["candidate_id"] for item in validated["selected"]] == ["C13"]
    assert validated["sufficient"] is False
    assert validated["rejected_selections"] == [{
        "index": 0, "candidate_id": "C12", "reason": "adaptive_quote_not_exact",
    }]
    assert "已剔除" in validated["missing"][0]


def test_distinct_quotes_from_same_candidate_are_grouped_and_preserved() -> None:
    quote_one = "9月2日诺华以2亿美元预付款、至多20亿美元里程碑与Arrowhead达成协议。"
    quote_two = "9月3日诺华以1.6亿美元预付款、至多52亿美元里程碑与胎望制药达成协议。"
    search = _search(Mock(return_value={
        "selected": [_selected("C1", quote_one), _selected("C1", quote_two)],
        "missing": ["实际到账记录"],
        "sufficient": False,
    }))

    selected = search.select(
        "汇总siRNA交易的实际到账金额",
        [_hit(f"{quote_one}\n{quote_two}")],
        _rank([_hit(f"{quote_one}\n{quote_two}")]),
    )

    assert len(selected) == 1
    assert selected[0]["_adaptive_selection"]["candidate_id"] == "C1"
    assert [item["quote"] for item in selected[0]["_adaptive_selection"]["quotes"]] == [quote_one, quote_two]
    assert search.report["selected_count"] == 1
    assert search.report["missing"] == ["实际到账记录"]
    assert search.report["model_assessed_sufficient"] is False


def test_repeated_identical_quote_is_deduplicated() -> None:
    quote = "净利润2亿元"
    decision = {
        "selected": [_selected("C1", quote), _selected("C1", quote)],
        "missing": [],
        "sufficient": True,
    }

    validated = validate_decision(decision, [{"candidate_id": "C1", "text": quote}])

    assert len(validated["selected"]) == 1
    assert len(validated["selected"][0]["quotes"]) == 1
    assert validated["sufficient"] is True


def test_invalid_judge_output_does_not_fall_back_to_ten_unfiltered_references() -> None:
    hits = [_hit(f"片段{index}") for index in range(10)]
    search = _search(Mock(return_value="not json"))
    assert search.select("收入", hits, _rank(hits)) == []
    assert search.report["stop_reason"] == "component_error"
    assert search.report["error_type"] == "JSONDecodeError"
    search.retriever.retrieve.assert_not_called()


def test_second_judge_error_keeps_first_supported_material_and_missing_status() -> None:
    hits = [_hit("收入12亿元")]
    search = _search(Mock(side_effect=[_decision([_selected("C1", "收入12亿元")], ["利润"]), "bad"]))
    search.retriever.retrieve.return_value = [_hit("利润2亿元")]
    assert len(search.select("收入和利润", hits, _rank(hits))) == 1
    assert search.report["stop_reason"] == "component_error"
    assert search.report["missing"] == ["利润"] and not search.report["model_assessed_sufficient"]


def test_context_budget_does_not_cut_a_table_in_half_or_claim_complete_coverage() -> None:
    hits = [_hit("表头和原始行" * 100)]
    search = _search(Mock(return_value=_decision([_selected("C1", "表头和原始行")])), EvidenceBudget(max_context_chars=50))
    assert search.select("查数", hits, _rank(hits)) == []
    assert search.report["stop_reason"] == "context_budget"
    assert search.report["model_assessed_sufficient"] is False


def test_input_budget_stops_before_any_judge_call() -> None:
    hits = [_hit("原文收入12亿元")]
    judge = Mock()
    search = _search(judge, EvidenceBudget(max_input_chars=10))
    assert search.select("收入", hits, _rank(hits)) == []
    assert search.report["stop_reason"] == "judge_input_budget"
    judge.assert_not_called()


def test_existing_unseen_candidates_are_checked_before_another_external_retrieval() -> None:
    hits = [_hit("无关内容" * 200), _hit("净利润2亿元" + "原文背景" * 200)]
    request = {"question": "净利润", "materials": [{
        "candidate_id": "C1", "source": "甲报告.md", "text": hits[0]["payload"]["content"], "truncated": False,
    }], "previous_missing": [], "previous_selected": []}
    allowance = len(evidence_prompt(request)) + 200
    judge = Mock(side_effect=[
        {"selected": [], "missing": ["净利润"], "sufficient": False},
        _decision([_selected("C2", "净利润2亿元")]),
    ])
    search = _search(judge, EvidenceBudget(max_input_chars=allowance * 2))
    assert len(search.select("净利润", hits, _rank(hits))) == 1
    assert search.report["judge_calls"] == 2 and search.report["judge_input_chars"] <= allowance * 2
    search.retriever.retrieve.assert_not_called()


def test_candidate_and_time_budget_stop_further_network_work() -> None:
    hits = [_hit("收入12亿元")]
    decision = _decision([_selected("C1", "收入12亿元")], ["利润"])
    search = _search(Mock(return_value=decision), EvidenceBudget(max_candidates=1))
    search.select("收入和利润", hits, _rank(hits))
    assert search.report["stop_reason"] == "candidate_budget"
    search.retriever.retrieve.assert_not_called()
    now = [0.0]

    def judge(request: dict[str, Any], timeout: float) -> dict[str, Any]:
        now[0] = 100.0
        return decision

    search = AdaptiveEvidenceRetriever(Mock(), Mock(), judge, EvidenceBudget(max_seconds=1), clock=lambda: now[0])
    assert len(search.select("收入和利润", hits, _rank(hits))) == 1
    assert search.report["stop_reason"] == "time_budget"
    search.retriever.retrieve.assert_not_called()


def test_source_conflicts_are_not_deduplicated_or_forced_into_one_value() -> None:
    hits = [_hit("利润12亿元", "甲.md"), _hit("利润14亿元", "乙.md")]
    search = _search(Mock(return_value=_decision([
        _selected("C1", "利润12亿元"), _selected("C2", "利润14亿元", "counterevidence"),
    ])))
    assert len(search.select("对比《甲》和《乙》的利润", hits, _rank(hits))) == 2


def test_zero_evidence_does_not_select_other_fragments_to_meet_a_quota() -> None:
    search = _search(Mock(return_value={"selected": [], "missing": ["实际到账记录"], "sufficient": False}), EvidenceBudget(max_rounds=0))
    hits = [_hit("合同上限100亿元"), _hit("其他板块行情")]
    assert search.select("实际到账金额", hits, _rank(hits)) == []
    assert search.report["selected_count"] == 0


def test_empty_initial_recall_can_identify_gap_and_attempt_one_scoped_supplement() -> None:
    search = _search(Mock(side_effect=[
        {"selected": [], "missing": ["净利润"], "sufficient": False},
        _decision([_selected("C1", "净利润2亿元")]),
    ]))
    search.retriever.retrieve.return_value = [_hit("净利润2亿元")]
    assert len(search.select("《甲报告》净利润是多少", [], [])) == 1
    assert search.report["supplement_retrievals"] == 1 and search.report["judge_calls"] == 2


def test_truncated_candidate_cannot_be_cited_using_hidden_text() -> None:
    hits = [_hit("表头" + "正文" * 20 + "隐藏数值999")]
    search = _search(Mock(return_value=_decision([_selected("C1", "隐藏数值999")])), EvidenceBudget(max_candidate_chars=10))
    search.retriever.retrieve.return_value = []
    assert search.select("查数", hits, _rank(hits)) == []
    assert search.report["stop_reason"] == "no_new_evidence"
    assert search.report["rounds"][0]["rejected_selections"][0]["reason"] == "adaptive_quote_not_exact"


def test_independent_protocol_path_uses_retriever_and_reranker() -> None:
    search = _search(Mock(return_value=json.dumps(_decision([_selected("C1", "收入12亿元")]), ensure_ascii=False)))
    search.retriever.retrieve.return_value = [_hit("收入12亿元")]
    assert len(search.retrieve("收入", top_k=7)) == 1
    assert search.retriever.retrieve.call_args.kwargs["top_k"] == 7
    search.reranker.rerank.assert_called_once()


@pytest.mark.parametrize("changes", [
    {"max_rounds": 4}, {"max_candidates": 0}, {"max_seconds": float("nan")},
])
def test_invalid_budgets_fail_before_provider_access(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        replace(EvidenceBudget(), **changes)
