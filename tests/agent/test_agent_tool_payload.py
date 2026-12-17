"""工具材料候选的离线回归：业务字段、完整来源、预算及真实SDK最终消息。"""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from types import SimpleNamespace
from typing import Any

import httpx
from openai import OpenAI
import pytest

from agents.langgraph_multi_agent import LangGraphMultiAgentPlanner
from agents.langgraph_planner import LangGraphPlanner
from agents.planner import AgentPlanner
from agents.tool_payload import (
    model_tool_messages, parse_agent_result, project_tool_result, project_tool_results,
    restore_tool_artifacts,
)
from config.rag_config import RAGConfig


def compact_config(**changes: Any) -> SimpleNamespace:
    """提供独立且无凭据的候选配置。"""
    return SimpleNamespace(**{
        "AGENT_TOOL_PAYLOAD_COMPACT": True, "AGENT_TOOL_PAYLOAD_MAX_CHARS": 48000,
        "AGENT_TOOL_CONTEXT_MAX_CHARS": 96000, **changes,
    })


def research_result() -> dict[str, Any]:
    """构造含大审计字段、两个同文件不同证据来源的返回。"""
    return {
        "content": "甲公司2024年收入为12.34亿元，2025年为预测。",
        "image": ["图表.png"],
        "references": [{
            "paper_path": "甲公司.md", "evidence_id": f"E{index}", "chunk_index": index,
            "chunk_type": "table",
            "markdown": f"| 公司 | 年度 | 收入（亿元） |\n|--|--|--|\n| 甲公司 | 2024 | {index}.34 |",
            "parent_markdown": "完整父表" * 10000, "text": "重复文本",
            "citation": {"hits_context": "重复核验上下文" * 1000},
            "claims": [{"evidence_context": "审计原文" * 10000}],
        } for index in (1, 2)],
    }


def test_projection_keeps_numbers_units_periods_and_never_mutates_original() -> None:
    original = research_result()
    before = deepcopy(original)
    projected = project_tool_result(original, compact_config())
    assert original == before
    assert projected["content"] == original["content"]
    assert projected["image"] == []
    for source, actual in zip(original["references"], projected["references"]):
        assert actual["text"] == source["markdown"]
        assert actual["evidence_id"] == source["evidence_id"]
        assert actual["source_status"] == "provided"
        assert not {"claims", "citation", "parent_markdown", "markdown"} & actual.keys()


def test_truncated_table_uses_whole_parent_with_headers_instead_of_excerpt() -> None:
    original = research_result()
    source = original["references"][0]
    source.update(markdown_truncated=True, parent_markdown="|年度|原值（万元）|\n|2024|123400|")
    actual = project_tool_result(original, compact_config())["references"][0]
    assert actual["text"] == source["parent_markdown"]
    assert actual["source_field"] == "parent_markdown" and not actual["source_is_excerpt"]


def test_table_block_over_budget_is_withheld_whole_and_missing_status_is_visible() -> None:
    original = research_result()
    original["references"][0]["markdown"] = "数字123456789亿元\n" * 1000
    projected = project_tool_result(original, compact_config(AGENT_TOOL_PAYLOAD_MAX_CHARS=1800))
    first, second = projected["references"]
    assert "text" not in first and first["source_status"] == "withheld_budget"
    assert second["text"] == original["references"][1]["markdown"]
    assert projected["content"] == original["content"]
    assert projected["_model_tool_payload"]["status"] == "partial_source_material"
    assert len(json.dumps(projected, ensure_ascii=False, separators=(",", ":"))) <= 1800


def test_source_excerpt_and_no_source_are_never_reported_as_complete_originals() -> None:
    raw = {"references": [
        {"paper_path": "片段.md", "text": "公司2024年收入1亿元", "text_truncated": True},
        {"paper_path": "空.md"},
    ]}
    projected = project_tool_result(raw, compact_config())
    assert projected["references"][0]["source_is_excerpt"] is True
    assert projected["references"][1]["source_status"] == "not_provided"
    assert projected["_model_tool_payload"]["status"] == "partial_source_material"


def test_financial_contract_errors_original_values_and_sql_remain_exact() -> None:
    raw = {
        "content": "收入12.34亿元，原值123400万元；另一指标缺失。",
        "sql": "SELECT revenue FROM financial",
        "calculation_contract": {"raw": 123400, "unit": "万元", "yuan": 1234000000, "missing": ["利润"]},
        "execution_errors": [{"stage": "execution", "reason": "missing"}],
        "chart_json": {"series": [1, 2]}, "image": ["财务.png"],
    }
    actual = project_tool_result(json.dumps(raw, ensure_ascii=False), compact_config())
    for key in ("content", "sql", "calculation_contract", "execution_errors"):
        assert actual[key] == raw[key]
    assert "chart_json" not in actual and actual["image"] == []
    oversized = {**raw, "calculation_contract": {"huge": "原值123.45万元" * 1000}}
    blocked = project_tool_result(oversized, compact_config(AGENT_TOOL_PAYLOAD_MAX_CHARS=1024))
    assert blocked["_model_tool_payload"]["status"] == "required_fields_over_budget"
    assert "calculation_contract" not in blocked and "未提供业务事实" in blocked["content"]


def test_request_budget_withholds_oldest_whole_material_and_preserves_latest() -> None:
    results = [{"content": "旧值123.45" * 80}, {"content": "新值678.90" * 80}]
    projected = project_tool_results(results, compact_config(AGENT_TOOL_CONTEXT_MAX_CHARS=1100))
    assert projected[0]["_model_tool_payload"]["status"] == "request_material_budget_exceeded"
    assert projected[1]["content"] == results[1]["content"]
    assert sum(len(json.dumps(item, ensure_ascii=False, separators=(",", ":"))) for item in projected) <= 1100


@pytest.mark.parametrize("field", ["AGENT_TOOL_PAYLOAD_MAX_CHARS", "AGENT_TOOL_CONTEXT_MAX_CHARS"])
def test_invalid_budgets_refuse_dispatch(field: str) -> None:
    with pytest.raises(ValueError):
        project_tool_results([{"content": "事实"}], compact_config(**{field: 1}))


def test_excessive_notices_cannot_silently_exceed_request_budget() -> None:
    with pytest.raises(ValueError, match="tool_context_notices_over_budget"):
        project_tool_results([{"content": "材料" * 1000}] * 20, compact_config(
            AGENT_TOOL_PAYLOAD_MAX_CHARS=1024, AGENT_TOOL_CONTEXT_MAX_CHARS=1024,
        ))


def test_restore_only_unambiguous_selected_sources_and_keep_chart_and_images() -> None:
    raw = research_result()
    raw["chart_json"] = {"series": [{"data": [12.34]}]}
    messages = [{"role": "tool", "tool_call_id": "c1", "content": json.dumps(raw, ensure_ascii=False)}]
    result = {"content": "回答", "references": [
        {"evidence_id": "E2"}, {"paper_path": "甲公司.md"}, {"paper_path": "假来源.md"},
    ]}
    restored = restore_tool_artifacts(result, messages)
    assert restored["references"] == [raw["references"][1]]
    assert restored["chart_json"] == raw["chart_json"] and restored["image"] == raw["image"]
    assert result["references"][0] == {"evidence_id": "E2"}
    assert restore_tool_artifacts({"content": "不引用", "references": []}, messages)["references"] == []


def test_projection_is_opt_in_and_covers_history_without_mutating_saved_state() -> None:
    raw = research_result()
    messages = [
        {"role": "system", "content": "原提示词"},
        {"role": "assistant", "content": json.dumps(raw, ensure_ascii=False)},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps(raw, ensure_ascii=False)},
    ]
    original = deepcopy(messages)
    assert model_tool_messages(messages, SimpleNamespace()) is messages
    actual = model_tool_messages(messages, compact_config())
    assert messages == original
    assert "agent_tool_payload_v1" in actual[0]["content"]
    assert actual[2] == messages[2] and actual[3]["tool_call_id"] == "c1"
    assert "claims" not in json.loads(actual[1]["content"])["references"][0]
    assert json.loads(actual[1]["content"]) == json.loads(actual[3]["content"])


def test_parallel_requests_do_not_share_material_or_restore_other_session_sources() -> None:
    def project(identity: str) -> list[Any]:
        return model_tool_messages([{
            "role": "tool", "tool_call_id": identity,
            "content": json.dumps({"content": identity, "references": [{"evidence_id": identity, "text": identity}]}),
        }], compact_config())

    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = list(executor.map(project, ["甲", "乙"]))
    assert json.loads(first[0]["content"])["content"] == "甲"
    assert json.loads(second[0]["content"])["content"] == "乙"
    assert restore_tool_artifacts({"references": [{"evidence_id": "乙"}]}, first)["references"] == []


@pytest.mark.parametrize("planner_class", [AgentPlanner, LangGraphPlanner])
@pytest.mark.parametrize("fenced_answer", [False, True])
@pytest.mark.parametrize("omitted_sources", [False, True])
def test_real_sdk_transmits_compact_material_and_restores_selected_full_source(
    planner_class: type, fenced_answer: bool, omitted_sources: bool,
) -> None:
    requests_sent = []
    raw = research_result()

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests_sent.append(body)
        if len(requests_sent) == 1:
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "offline-call", "type": "function",
                "function": {"name": "search_reports", "arguments": '{"query":"甲公司"}'},
            }]}
        elif len(requests_sent) == 2:
            content = json.dumps({
                "content": "收入12.34亿元", "image": [],
                "references": [] if omitted_sources else [{"evidence_id": "E1"}],
            }, ensure_ascii=False)
            message = {
                "role": "assistant",
                "content": f"```json\n{content}\n```" if fenced_answer else content,
            }
        else:
            message = {"role": "assistant", "content": json.dumps({
                "content": "", "references": [{"evidence_id": "E1"}],
            })}
        return httpx.Response(200, json={
            "id": "offline", "object": "chat.completion", "model": "offline-model",
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        })

    config = RAGConfig(
        DASHSCOPE_API_KEY="offline-only", MAX_TOKENS=137, AGENT_LANGGRAPH_CHECKPOINT=False,
        AGENT_TOOL_PAYLOAD_COMPACT=True,
    )
    client = OpenAI(api_key="offline", http_client=httpx.Client(transport=httpx.MockTransport(respond)))
    planner = planner_class(client, config, SimpleNamespace(query=lambda *args, **kwargs: raw))
    try:
        result = planner.execute("甲公司收入", history=[], verbose=False)
    finally:
        if isinstance(planner, LangGraphPlanner):
            planner.close()
        client.close()
    material = json.loads(requests_sent[1]["messages"][-1]["content"])
    assert material == project_tool_result(raw, config)
    assert requests_sent[1]["messages"][-1]["tool_call_id"] == "offline-call"
    assert result["references"] == [raw["references"][0]]
    assert result["image"] == raw["image"]
    assert result["content"] == "收入12.34亿元\n\n来源：[E1]"
    assert len(requests_sent) == (3 if omitted_sources else 2)
    if omitted_sources:
        assert "tools" not in requests_sent[-1]


@pytest.mark.parametrize("planner_class", [AgentPlanner, LangGraphPlanner])
def test_planner_without_report_cannot_claim_report_review_or_reuse_old_chart(planner_class: type) -> None:
    requests_sent = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests_sent.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "offline-boundary", "object": "chat.completion", "model": "offline-model",
            "choices": [{"index": 0, "message": {
                "role": "assistant", "content": "根据报告第2页，这些全部为预测。",
            }, "finish_reason": "stop"}],
        })

    config = RAGConfig(
        DASHSCOPE_API_KEY="offline", AGENT_LANGGRAPH_CHECKPOINT=False, AGENT_TOOL_PAYLOAD_COMPACT=True,
    )
    client = OpenAI(api_key="offline", http_client=httpx.Client(transport=httpx.MockTransport(respond)))
    planner = planner_class(client, config, SimpleNamespace())
    history = [
        {"role": "user", "content": "上轮SQL"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "old-call", "type": "function",
            "function": {"name": "query_financial_and_visualize", "arguments": "{}"},
        }]},
        {"role": "tool", "tool_call_id": "old-call", "content": json.dumps({
            "content": "旧数据", "chart_json": {"title": "旧图表"},
        })},
        {"role": "assistant", "content": "上轮回答"},
    ]
    try:
        result = planner.execute(
            "根据《甲公司报告》把2025E净利润改为已审计实际", history=history, verbose=False,
        )
    finally:
        if isinstance(planner, LangGraphPlanner):
            planner.close()
        client.close()
    assert len(requests_sent) == 1
    assert "仅依据题目" in result["content"] and "根据报告第2页" not in result["content"]
    assert result["references"] == [] and "chart_json" not in result


@pytest.mark.parametrize("content", [
    "普通答案含 {花括号} 和数值12.34。",
    "```python\nprint('不是答案对象')\n```",
    '```json\n{"content": "未闭合"\n```',
    '{"revenue": 1234}',
    '```json\n["甲公司", 1234]\n```',
    '示例：\n```json\n{"content": "不能吞掉前后业务文字"}\n```\n实际结论另见说明。',
    '```json\n{"content": {"nested": "不是文字答案"}}\n```',
])
def test_answer_parser_preserves_non_contract_or_incomplete_text(content: str) -> None:
    assert parse_agent_result(content) == {"content": content, "image": [], "references": []}


@pytest.mark.parametrize("parallel,reliability", [(False, False), (True, False), (True, True)])
def test_all_multi_agent_arms_use_same_material_without_2500_character_cut(
    parallel: bool, reliability: bool,
) -> None:
    planner = LangGraphMultiAgentPlanner.__new__(LangGraphMultiAgentPlanner)
    planner.config = compact_config(
        AGENT_PARALLEL_TOOLS=parallel, AGENT_RELIABILITY_ENABLED=reliability,
    )
    research = research_result()
    research["content"] = "完整研报段落。" * 400 + "末尾年度2025年预测。"
    financial = {"content": "原值123400万元", "calculation_contract": {"unit": "万元", "raw": 123400}}
    state = {"user_query": "甲公司收入及观点", "subtask_results": {
        "financial": [{"query": "甲公司收入", "raw": json.dumps(financial, ensure_ascii=False)}],
        "research": [{"query": "甲公司观点", "raw": research}],
    }}
    before = deepcopy(state)
    context = planner._build_context(state)
    expected = project_tool_results([financial, research], planner.config)
    assert all(json.dumps(item, ensure_ascii=False, separators=(",", ":")) in context for item in expected)
    assert "末尾年度2025年预测。" in context
    assert "claims" not in context
    assert state == before
    restored = planner._merge_results({"content": "结果"}, state["subtask_results"])
    assert len(restored["references"]) == len(research["references"])
    for source, reference in zip(research["references"], restored["references"]):
        assert all(reference[key] == value for key, value in source.items())


@pytest.mark.parametrize("parallel,reliability", [(False, False), (True, False), (True, True)])
def test_multi_agent_sdk_aggregation_preserves_full_user_artifacts(
    parallel: bool, reliability: bool,
) -> None:
    requests_sent = []
    research = research_result()
    financial = {
        "content": "甲公司2024年收入12.34亿元，原值123400万元。",
        "image": ["财务图.png"], "chart_json": {"series": [{"data": [12.34]}]},
        "calculation_contract": {"version": "synthetic_test", "raw": 123400, "unit": "万元"},
    }

    def respond(request: httpx.Request) -> httpx.Response:
        requests_sent.append(json.loads(request.content))
        content = {
            "tasks": [
                {"agent": "financial", "query": "甲公司2024年收入"},
                {"agent": "research", "query": "甲公司研报观点"},
            ], "route_type": "mixed", "direct_answer": None,
        } if len(requests_sent) == 1 else {
            "content": "甲公司收入12.34亿元；研报观点如下。", "image": [], "references": [],
        }
        return httpx.Response(200, json={
            "id": "offline-multi", "model": "offline-model", "object": "chat.completion",
            "choices": [{"index": 0, "message": {
                "role": "assistant", "content": json.dumps(content, ensure_ascii=False),
            }, "finish_reason": "stop"}],
        })

    config = RAGConfig(
        DASHSCOPE_API_KEY="offline", AGENT_LANGGRAPH_CHECKPOINT=False,
        AGENT_TOOL_PAYLOAD_COMPACT=True, AGENT_PARALLEL_TOOLS=parallel,
        AGENT_RELIABILITY_ENABLED=reliability, AGENT_MULTI_DIRECT_RESULT=False,
    )
    client = OpenAI(api_key="offline", http_client=httpx.Client(transport=httpx.MockTransport(respond)))
    planner = LangGraphMultiAgentPlanner(
        client, config, SimpleNamespace(),
        financial_tool=lambda *args, **kwargs: financial,
        research_tool=lambda *args, **kwargs: research,
    )
    try:
        result = planner.execute(
            "结合《甲公司报告》查询甲公司2024年收入及研报观点，明确来源限制",
            history=[], verbose=False,
        )
    finally:
        planner.close()
        client.close()
    assert len(requests_sent) == 2
    context = requests_sent[1]["messages"][-1]["content"]
    assert "claims" not in context and "123400" in context and "万元" in context
    assert "agent_tool_payload_v1" in requests_sent[1]["messages"][0]["content"]
    assert json.dumps(project_tool_result(research, config), ensure_ascii=False, separators=(",", ":")) in context
    assert result["chart_json"] == financial["chart_json"]
    assert result["image"] == financial["image"]
    for source, reference in zip(research["references"], result["references"]):
        assert all(reference[key] == value for key, value in source.items())
