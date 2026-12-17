"""会话隔离与恢复回归；仅用本地图、临时SQLite和伪客户端。"""

from concurrent.futures import ThreadPoolExecutor
import json
from threading import Barrier, Event, Lock
from types import SimpleNamespace
from typing import Any

import pytest

from agents.langgraph_multi_agent import LangGraphMultiAgentPlanner
from agents.planner import _append_sql
from memory.conversation import ConversationState
from memory.store import SQLiteMemoryStore
from memory.runtime import SessionLocks, runtime_for
from pipelines.rag_pipeline import RAGPipeline
from prompts.multi_agent import MULTI_AGENT_SUPERVISOR_PROMPT


def _pipeline(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> RAGPipeline:
    monkeypatch.setattr("tools.typo_normalizer.load_company_abbrs_from_config", lambda config: [])
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = SimpleNamespace(MEMORY_TTL_SECONDS=3600, CONVERSATION_TIMEOUT_SECONDS=1800)
    pipeline.memory_store = SQLiteMemoryStore(str(tmp_path / "memory.sqlite"))
    pipeline.conversation_state = ConversationState()
    pipeline._conversation_lock = Lock()
    pipeline._annotate_reference_claims = lambda *args, **kwargs: None
    return pipeline


def _planner(path: Any = None, research: Any = None) -> LangGraphMultiAgentPlanner:
    config = SimpleNamespace(
        LLM_MODEL="offline", AGENT_ENABLE_THINKING=False,
        AGENT_LANGGRAPH_CHECKPOINT=True,
        AGENT_LANGGRAPH_CHECKPOINT_BACKEND="sqlite" if path else "memory",
        AGENT_LANGGRAPH_CHECKPOINT_PATH=str(path),
        CONVERSATION_TIMEOUT_SECONDS=1800, AGENT_LANGGRAPH_MAX_HISTORY=40,
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=None)))
    planner = LangGraphMultiAgentPlanner(client, config, SimpleNamespace(), research_tool=research)
    planner._call_llm = lambda messages, **kwargs: json.dumps({
        "tasks": [{"agent": "research", "query": messages[-1]["content"]}],
    })
    return planner


def test_concurrent_sessions_keep_callbacks_and_sql_separate(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _pipeline(tmp_path, monkeypatch)
    barrier = Barrier(2)
    stages = {"alice": [], "bob": []}
    chunks = {"alice": [], "bob": []}
    planner = _planner()

    def query(question: str, **kwargs: Any) -> dict[str, Any]:
        _append_sql(pipeline, "SELECT " + question)
        kwargs["stream_callback"](question)
        return {"content": question, "image": [], "references": []}

    def call(messages: Any, **kwargs: Any) -> str:
        barrier.wait(timeout=5)
        return json.dumps({"tasks": [{"agent": "research", "query": messages[-1]["content"]}]})

    planner.rag = pipeline
    planner._call_llm = call
    pipeline.query = query
    pipeline._get_agent_planner = lambda: planner
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(
                pipeline.agent_query, name, user_id=name, verbose=False,
                on_stage=stages[name].append, on_chunk=chunks[name].append,
            ) for name in ("alice", "bob")
        ]
        for future in futures:
            future.result(timeout=10)
    assert chunks == {"alice": ["alice"], "bob": ["bob"]}
    for name in chunks:
        assert "search_reports" in stages[name]
        assert pipeline._load_conversation(name).sql.strip() == "SELECT " + name


def test_same_session_concurrent_turns_do_not_overwrite_history(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _pipeline(tmp_path, monkeypatch)
    first_running, second_loaded, second_started = Event(), Event(), Event()
    original_load = pipeline._load_conversation

    def load(user_id: str) -> ConversationState:
        state = original_load(user_id)
        if first_running.is_set():
            second_loaded.set()
        return state

    def execute(**kwargs: Any) -> dict[str, Any]:
        if kwargs["user_query"] == "第一问":
            first_running.set()
            assert second_started.wait(timeout=5)
            second_loaded.wait(timeout=0.2)
        return {"content": kwargs["user_query"], "references": []}

    def second() -> dict[str, Any]:
        assert first_running.wait(timeout=5)
        second_started.set()
        return pipeline.agent_query("第二问", user_id="same", verbose=False)

    pipeline._load_conversation = load
    pipeline._get_agent_planner = lambda: SimpleNamespace(execute=execute)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(pipeline.agent_query, "第一问", user_id="same", verbose=False)
        later = executor.submit(second)
        first.result(timeout=10)
        later.result(timeout=10)
    questions = [message["content"] for message in original_load("same").history if message["role"] == "user"]
    assert questions == ["第一问", "第二问"]


def test_explicit_empty_history_overrides_old_checkpoint() -> None:
    planner = _planner(research=lambda query: {"content": "可见回答", "references": []})
    try:
        planner.execute("旧问题", user_id="same", verbose=False)
        base = planner._load_memory([], {"configurable": {"thread_id": "same"}})
        assert base == []
    finally:
        planner.close()


def test_checkpoint_uses_current_system_prompt() -> None:
    planner = _planner(research=lambda query: {"content": "可见回答", "references": []})
    try:
        planner.execute("旧问题", user_id="same", verbose=False)
        config = {"configurable": {"thread_id": "same"}}
        snapshot = planner._graph.get_state(config)
        messages = list(snapshot.values["messages"])
        messages[0] = {"role": "system", "content": "过期规则"}
        planner._graph.update_state(config, {"messages": messages, "completed_messages": messages})
        captured = []

        def call(messages: Any, **kwargs: Any) -> str:
            captured.extend(messages)
            return '{"tasks": [], "direct_answer": "收到"}'

        planner._call_llm = call
        planner.execute("新问题", user_id="same", verbose=False)
        assert captured[0]["content"] == MULTI_AGENT_SUPERVISOR_PROMPT
        assert all(message.get("content") != "过期规则" for message in captured)
    finally:
        planner.close()


def test_sqlite_restart_recovers_visible_answer_not_internal_plan(tmp_path: Any) -> None:
    path = tmp_path / "checkpoint.sqlite"
    first = _planner(path, research=lambda query: {"content": "最终可见回答甲", "references": []})
    first.execute("旧问题", user_id="same", verbose=False)
    first.close()
    second = _planner(path, research=lambda query: {"content": "新回答", "references": []})
    try:
        base = second._load_memory(None, {"configurable": {"thread_id": "same"}})
        assistant = [message["content"] for message in base if message["role"] == "assistant"]
        assert any("最终可见回答甲" in content for content in assistant)
        assert not any('"tasks"' in content for content in assistant)
    finally:
        second.close()


def test_pipeline_reset_removes_planner_checkpoint(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _pipeline(tmp_path, monkeypatch)
    planner = _planner(research=lambda query: {"content": "旧回答", "references": []})
    pipeline._langgraph_multi_planner = planner
    pipeline._langgraph_planner = None
    try:
        planner.execute("旧问题", user_id="same", verbose=False)
        pipeline.reset_conversation("same")
        assert planner._load_memory(None, {"configurable": {"thread_id": "same"}}) == []
    finally:
        planner.close()


def test_no_store_retains_isolated_memory_and_reset(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _pipeline(tmp_path, monkeypatch)
    pipeline.memory_store = None
    pipeline._save_conversation(ConversationState(user_id="alice", history=[{"role": "user", "content": "甲"}]))
    assert pipeline._load_conversation("alice").history == [{"role": "user", "content": "甲"}]
    assert pipeline._load_conversation("bob").history == []
    pipeline.reset_conversation("alice")
    assert pipeline._load_conversation("alice").history == []


def test_parallel_workers_inherit_request_context(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _pipeline(tmp_path, monkeypatch)
    planner = _planner()
    barrier = Barrier(2)
    chunks = []

    def query(question: str, **kwargs: Any) -> dict[str, Any]:
        barrier.wait(timeout=5)
        _append_sql(pipeline, "SELECT " + question)
        kwargs["stream_callback"](question)
        return {"content": question, "image": [], "references": []}

    def call(messages: Any, **kwargs: Any) -> str:
        if messages[-1]["role"] == "user":
            return json.dumps({"tasks": [
                {"agent": "research", "query": "甲材料"},
                {"agent": "research", "query": "乙材料"},
            ]})
        return '{"content": "已汇总", "image": [], "references": []}'

    planner.rag = pipeline
    planner._call_llm = call
    pipeline.query = query
    pipeline._get_agent_planner = lambda: planner
    try:
        pipeline.agent_query("比较资料", user_id="alice", verbose=False, on_chunk=chunks.append)
        assert sorted(chunks) == ["乙材料", "甲材料"]
        saved = pipeline._load_conversation("alice")
        assert "SELECT 甲材料" in saved.sql and "SELECT 乙材料" in saved.sql
    finally:
        planner.close()


def test_exception_clears_callbacks_and_lock_entries() -> None:
    planner = _planner()
    emitted = []

    def fail(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError("offline_failure")

    planner._call_llm = fail
    try:
        with pytest.raises(RuntimeError, match="offline_failure"):
            planner.execute("失败请求", on_stage=emitted.append, verbose=False)
        previous = list(emitted)
        planner._emit("after_exception")
        assert emitted == previous
        assert runtime_for(planner).sessions._entries == {}
    finally:
        planner.close()


def test_session_locks_release_entries_after_nested_error() -> None:
    locks = SessionLocks()
    with pytest.raises(RuntimeError):
        with locks.hold("same"):
            with locks.hold("same"):
                raise RuntimeError("offline")
    assert locks._entries == {}


def test_failed_turn_does_not_become_completed_checkpoint_history() -> None:
    planner = _planner(research=lambda query: {"content": "上一轮可见回答", "references": []})
    try:
        planner.execute("已完成问题", user_id="same", verbose=False)

        def fail(*args: Any, **kwargs: Any) -> str:
            raise RuntimeError("offline_failure")

        planner._call_llm = fail
        with pytest.raises(RuntimeError):
            planner.execute("失败中的问题", user_id="same", verbose=False)
        base = planner._load_memory(None, {"configurable": {"thread_id": "same"}})
        assert "上一轮可见回答" in str(base)
        assert "失败中的问题" not in str(base)
    finally:
        planner.close()
