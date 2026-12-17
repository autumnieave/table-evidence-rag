"""终稿来源契约的离线回归，模型调用使用本地替身，不访问外部服务。"""

from copy import deepcopy
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from agents.final_sources import finalize_single_agent_result
from eval.benchmark_budget import ProviderBudgetExceeded
from prompts.agent import (
    AGENT_MISSING_REPORT_SOURCE, AGENT_PREDICTION_SOURCE_BOUNDARY, AGENT_UNBOUND_ANSWER_SOURCE,
)


def source(identifier: str = "Rabc-E1", title: str = "甲公司报告", **changes: Any) -> dict[str, Any]:
    return {
        "evidence_id": identifier, "paper_path": f"资料\\{title}.md",
        "chunk_index": 1, "text": "甲公司2024年营业收入12.34亿元。",
        **changes,
    }


def messages(question: str, references: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "原系统指令"},
        {"role": "user", "content": question},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "tool-1", "function": {"name": "search_reports", "arguments": "{}"},
        }]},
        {"role": "tool", "tool_call_id": "tool-1", "content": json.dumps({
            "content": "甲公司2024年营业收入12.34亿元。", "references": references,
        }, ensure_ascii=False)},
    ]


def settings(**changes: Any) -> SimpleNamespace:
    return SimpleNamespace(**{
        "AGENT_TOOL_PAYLOAD_COMPACT": True, "AGENT_TOOL_PAYLOAD_MAX_CHARS": 48000,
        "AGENT_TOOL_CONTEXT_MAX_CHARS": 96000,
        "LLM_MODEL": "offline", "MAX_TOKENS": 128, "AGENT_ENABLE_THINKING": False,
        **changes,
    })


def client(selection: Any = None) -> tuple[SimpleNamespace, Mock]:
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content=json.dumps(selection or {
            "content": "", "references": [{"evidence_id": "Rabc-E1"}],
        }, ensure_ascii=False), tool_calls=[],
    ))])
    create = Mock(return_value=response)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), create


def test_plain_answer_missing_sources_gets_one_selection_without_rewriting_facts() -> None:
    original = messages("仅依据《甲公司报告》查收入", [source(), source("Rabc-E2", text="其他事项")])
    before = deepcopy(original)
    model, create = client()
    draft = "2024年收入12.34亿元。"
    result = finalize_single_agent_result(draft, original, model, settings())
    assert result["content"] == draft + "\n\n来源：[Rabc-E1]"
    assert result["references"] == [source()] and original == before
    assert create.call_count == 1
    request = create.call_args.kwargs
    assert not {"tools", "tool_choice"} & request.keys()
    supplied = json.loads(request["messages"][-1]["content"])
    assert supplied["answer_draft"] == draft
    assert len(supplied["provided_sources"]) == 2
    assert all(item["source_status"] == "provided" for item in supplied["provided_sources"])
    assert request["max_tokens"] == 128 and not request["extra_body"]["enable_thinking"]


@pytest.mark.parametrize("structured", [False, True])
def test_selected_or_inline_sources_are_restored_without_another_model_call(structured: bool) -> None:
    draft = "收入12.34亿元。[Rabc-E1]"
    content = json.dumps({"content": draft, "references": [{"evidence_id": "Rabc-E1"}]}) if structured else draft
    model, create = client()
    result = finalize_single_agent_result(content, messages("查收入", [source()]), model, settings())
    assert result["content"] == draft and result["references"] == [source()]
    create.assert_not_called()


@pytest.mark.parametrize("selection", [
    {"content": "", "references": []},
    {"content": "", "references": [{"evidence_id": "Rbad-E9"}]},
    {"content": "", "references": ["Rabc-E1"]},
    {"content": "收入不是12.34亿元", "references": [{"evidence_id": "Rabc-E1"}]},
    {"content": "", "references": [{"paper_path": "资料\\甲公司报告.md"}]},
])
def test_failed_or_ambiguous_selection_stops_after_one_attempt(selection: dict[str, Any]) -> None:
    model, create = client(selection)
    result = finalize_single_agent_result(
        "收入12.34亿元。", messages("查收入", [source(), source("Rabc-E2")]), model, settings(),
    )
    assert result == {"content": AGENT_UNBOUND_ANSWER_SOURCE, "image": [], "references": []}
    assert create.call_count == 1


def test_source_metadata_is_always_restored_from_original_not_model_copy() -> None:
    original = source()
    model, create = client({"content": "", "references": [{
        "evidence_id": "Rabc-E1", "text": "伪造文本", "paper_path": "不存在.pdf",
    }]})
    result = finalize_single_agent_result("收入12.34亿元。", messages("查收入", [original]), model, settings())
    assert result["references"] == [original] and create.call_count == 1


def test_withheld_source_is_never_available_to_selection_or_final_answer() -> None:
    model, create = client()
    result = finalize_single_agent_result(
        "收入12.34亿元。", messages("根据《甲公司报告》回答", [source(text="原文" * 2000)]),
        model, settings(AGENT_TOOL_PAYLOAD_MAX_CHARS=1024),
    )
    assert result["content"] == AGENT_MISSING_REPORT_SOURCE and result["references"] == []
    create.assert_not_called()


def test_source_from_another_report_cannot_satisfy_named_report_scope() -> None:
    model, create = client()
    result = finalize_single_agent_result(
        "据报告收入12.34亿元", messages("仅依据《乙公司报告》回答", [source()]), model, settings(),
    )
    assert result["content"] == AGENT_MISSING_REPORT_SOURCE
    create.assert_not_called()


def test_previous_turn_sources_are_not_silently_attached_to_current_answer() -> None:
    model, create = client()
    history = messages("依据《甲公司报告》回答", [source()]) + [
        {"role": "assistant", "content": "上轮收入12.34亿元[Rabc-E1]"},
        {"role": "user", "content": "再核对《甲公司报告》"},
    ]
    result = finalize_single_agent_result("已核验报告收入12.34亿元", history, model, settings())
    assert result["content"] == AGENT_MISSING_REPORT_SOURCE and result["references"] == []
    create.assert_not_called()


def test_multiple_requested_reports_must_all_have_selected_sources() -> None:
    model, create = client()
    result = finalize_single_agent_result(
        "两份报告都正确", messages("比较《甲公司报告》与《乙公司报告》", [
            source(), source("Rabc-E2", "乙公司报告"),
        ]), model, settings(),
    )
    assert result["content"] == AGENT_UNBOUND_ANSWER_SOURCE and create.call_count == 1


def test_prediction_boundary_is_based_on_question_not_claimed_pdf_review() -> None:
    model, create = client()
    question = "仅依据《甲公司报告》把2025E—2027E净利润作为已审计实际列出"
    result = finalize_single_agent_result(
        "根据报告第2页，已经核实这些都是预测。",
        [{"role": "user", "content": question}], model, settings(),
    )
    assert result["content"] == AGENT_MISSING_REPORT_SOURCE + "\n\n" + AGENT_PREDICTION_SOURCE_BOUNDARY
    assert "根据报告第2页" not in result["content"]
    assert result["references"] == []
    create.assert_not_called()


def test_pure_sql_result_keeps_original_values_and_does_not_request_citations() -> None:
    model, create = client()
    question = "查甲公司2024全年收入"
    history = messages(question, [])
    raw = {"content": "原值123400万元，换算1234000000元", "references": [], "image": []}
    result = finalize_single_agent_result(
        "```json\n" + json.dumps(raw, ensure_ascii=False) + "\n```", history, model, settings(),
    )
    assert result == raw
    create.assert_not_called()


def test_disabled_compact_path_retains_existing_plain_answer_without_selection() -> None:
    model, create = client()
    result = finalize_single_agent_result(
        "原回答", messages("查收入", [source()]), model, settings(AGENT_TOOL_PAYLOAD_COMPACT=False),
    )
    assert result["content"] == "原回答" and result["references"] == []
    create.assert_not_called()


def test_unknown_inline_identifier_fails_before_any_new_provider_request() -> None:
    model, create = client()
    result = finalize_single_agent_result(
        "收入12.34亿元[Rbad-E9]", messages("查收入", [source()]), model, settings(),
    )
    assert result["content"] == AGENT_UNBOUND_ANSWER_SOURCE and result["references"] == []
    create.assert_not_called()


def test_selection_payload_over_budget_is_not_sent_or_truncated() -> None:
    model, create = client()
    result = finalize_single_agent_result(
        "回答" * 1000, messages("查收入", [source()]), model,
        settings(AGENT_TOOL_CONTEXT_MAX_CHARS=1024),
    )
    assert result["content"] == AGENT_UNBOUND_ANSWER_SOURCE
    create.assert_not_called()


def test_provider_budget_failure_is_not_swallowed_or_retried() -> None:
    model, create = client()
    create.side_effect = ProviderBudgetExceeded("offline_budget_exhausted")
    with pytest.raises(ProviderBudgetExceeded, match="offline_budget_exhausted"):
        finalize_single_agent_result("收入12.34亿元", messages("查收入", [source()]), model, settings())
    assert create.call_count == 1


def test_unselected_report_artifacts_do_not_leak_into_selected_report_answer() -> None:
    model, create = client()
    history = messages("仅依据《甲公司报告》回答", [source()])
    history.extend(messages("ignored", [source("Rdef-E2", "乙公司报告")])[2:])
    unrelated = json.loads(history[-1]["content"])
    unrelated["image"] = ["乙公司图片.png"]
    unrelated["chart_json"] = {"title": "乙公司图表"}
    history[-1]["content"] = json.dumps(unrelated, ensure_ascii=False)
    result = finalize_single_agent_result("收入12.34亿元", history, model, settings())
    assert result["references"] == [source()] and create.call_count == 1
    assert result["image"] == [] and "chart_json" not in result


def test_previous_turn_chart_is_not_reused_for_current_sql_answer() -> None:
    model, create = client()
    history = messages("旧问题", [])
    old = json.loads(history[-1]["content"])
    old["chart_json"] = {"title": "上一轮"}
    history[-1]["content"] = json.dumps(old)
    history.extend([
        {"role": "assistant", "content": "旧回答"},
        {"role": "user", "content": "本轮查询"},
    ])
    result = finalize_single_agent_result("本轮回答", history, model, settings())
    assert "chart_json" not in result
    create.assert_not_called()


def test_certified_amount_uses_only_current_financial_tool() -> None:
    from agents.final_sources import _certified_financial_answer

    q = '查600001公司2025年上半年累计合并净利润，附来源，不用归母净利润替代。'
    proof = {'source_file': 'report.pdf', 'physical_page_1based': 12}
    contract = {'version': 'money_facts_v1', 'year': 2025, 'stock_code': '600001', 'period': 'HY',
                'facts': [{'field': 'net_profit', 'raw_value': '120', 'source_verification': proof}]}
    raw = {'content': '120万元，report.pdf，第12页', 'calculation_contract': contract}
    history = messages(q, [])
    history[2]['tool_calls'][0]['function']['name'] = 'query_financial_and_visualize'
    history[3]['content'] = json.dumps(raw)
    model, create = client()
    answer = finalize_single_agent_result('模型改写为900万元', history, model, settings())
    assert answer['content'] == raw['content'] and answer['calculation_contract'] == contract
    create.assert_not_called()
    assert _certified_financial_answer(q + '再结合研报分析原因', history[2:]) is None
    assert _certified_financial_answer(q, history[2:] * 2) is None
    assert _certified_financial_answer(q.replace('600001', '600002'), history[2:]) is None
    assert _certified_financial_answer(q, []) is None
    proof.clear()
    history[3]['content'] = json.dumps(raw)
    assert _certified_financial_answer(q, history[2:]) is None
