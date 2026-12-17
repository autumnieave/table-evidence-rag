"""六轮真实交付调度、身份边界及新预算的离线验证。"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from eval.benchmark_budget import (
    MODELS, PROVIDER_DISPATCH_ALLOWED, ProviderBudgetExceeded, ProviderMeter, validate_foundation_budget,
)
from eval.delivery.local_delivery import CASES
from eval.delivery.local_delivery_live import DeliveryRequestGate, delivery_schedule


def schedule() -> list[dict]:
    """构造四类原题形式，含两轮追问和清空后的原追问。"""
    return delivery_schedule({"cases": [
        {"category": category, "task_id": task_id,
         "questions": [f"问题{task_id}"] + (["仍是这家，下一年呢？"] if category == "multi_turn" else [])}
        for category, task_id in CASES
    ]})


def approved_budget(tmp_path: Path) -> dict:
    """返回只用于离线预留验证的新范围预算。"""
    today = datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat()
    return {
        "authorization": "local_delivery_sse_20261208", "approved": True,
        "approval_text": "批准", "approval_date": today,
        "max_cost_cny": 3, "max_provider_requests": 100,
        "region": "cn-beijing", "provider_host": "dashscope.aliyuncs.com",
        "price_source": "offline_fixture", "checked_at": today,
        "prices_per_million": {model: {"input": 1, "output": 2} for model in MODELS},
        "shared_ledger": str(tmp_path / "budget.sqlite"), "capture_provider_body": True,
        "proposal_sha256": "1" * 64, "execution_binding_sha256": "2" * 64,
    }


def test_delivery_schedule_contains_only_questions_and_six_turns() -> None:
    items = schedule()
    assert len(items) == 6
    assert [item["task_id"] for item in items] == ["HOLD01", "HOLD17", "HOLD41", "HOLD41", "HOLD41", "HOLD46"]
    assert items[4]["reset_followup"]
    assert all("responses" not in item and "gold" not in item for item in items)


def test_delivery_gate_enforces_multiturn_and_clear_identity() -> None:
    items = schedule()
    gate = DeliveryRequestGate(items)
    for index, item in enumerate(items):
        identity = item["session_group"]
        if index == 3:
            with pytest.raises(ValueError, match="multiturn_identity_changed"):
                gate.accept({"mode": "agent", "question": item["question"], "user_id": "wrong"})
        if index == 4:
            with pytest.raises(ValueError, match="reused_identity"):
                gate.accept({"mode": "agent", "question": item["question"], "user_id": "HOLD41"})
        gate.accept({"mode": "agent", "question": item["question"], "user_id": identity})
    with pytest.raises(ValueError, match="6_turn_limit"):
        gate.accept({"mode": "agent", "question": items[-1]["question"], "user_id": "extra"})


@pytest.mark.parametrize("field,value", [("mode", "rag"), ("question", "其他问题"), ("user_id", "")])
def test_delivery_gate_rejects_other_requests_without_consuming_turn(field: str, value: str) -> None:
    items = schedule()
    gate = DeliveryRequestGate(items)
    request = {"mode": "agent", "question": items[0]["question"], "user_id": "first"}
    request[field] = value
    with pytest.raises(ValueError, match="outside_scope"):
        gate.accept(request)
    assert gate.index == 0


@pytest.mark.parametrize("field,value", [("max_cost_cny", 3.01), ("max_provider_requests", 101)])
def test_delivery_budget_cannot_exceed_user_scope(tmp_path: Path, field: str, value: float) -> None:
    budget = approved_budget(tmp_path)
    budget[field] = value
    with pytest.raises(ValueError, match="invalid_foundation_budget"):
        validate_foundation_budget(budget)


def test_delivery_budget_does_not_reset_across_meter_instances(tmp_path: Path) -> None:
    budget = approved_budget(tmp_path)
    budget["max_provider_requests"] = 1
    first = ProviderMeter(budget, tmp_path / "first")
    first.reserve({"model": "qwen-flash", "max_tokens": 10})
    second = ProviderMeter(budget, tmp_path / "second")
    with pytest.raises(ProviderBudgetExceeded, match="exhausted"):
        second.reserve({"model": "qwen-flash", "max_tokens": 10})
    assert second.shared.snapshot()["attempts"] == 1


@pytest.mark.parametrize("field,value", [
    ("max_cost_cny", 1.01), ("max_provider_requests", 31), ("approved", False),
])
def test_two_turn_clarification_budget_requires_new_bounded_approval(
    tmp_path: Path, field: str, value: object,
) -> None:
    budget = approved_budget(tmp_path)
    budget.update(authorization="local_clarification_sse_20261208", max_cost_cny=1, max_provider_requests=30)
    budget[field] = value
    with pytest.raises(ValueError, match="invalid_foundation_budget"):
        validate_foundation_budget(budget)


def test_first_turn_provider_block_does_not_consume_budget(tmp_path: Path) -> None:
    budget = approved_budget(tmp_path)
    budget.update(authorization="local_clarification_sse_20261208", max_cost_cny=1, max_provider_requests=30)
    meter = ProviderMeter(budget, tmp_path / "usage")
    token = PROVIDER_DISPATCH_ALLOWED.set(False)
    try:
        with pytest.raises(ProviderBudgetExceeded, match="forbidden_for_this_turn"):
            meter.reserve({"model": "qwen-flash", "max_tokens": 10})
    finally:
        PROVIDER_DISPATCH_ALLOWED.reset(token)
    assert meter.shared.snapshot()["attempts"] == 0
    assert list((tmp_path / "usage").iterdir()) == []
    meter.reserve({"model": "qwen-flash", "max_tokens": 10})
    assert meter.shared.snapshot()["attempts"] == 1


def test_two_turn_gate_rejects_identity_change_and_extra_request() -> None:
    items = [{"question": question, "session_group": "same"} for question in ("孤立追问", "补齐条件")]
    gate = DeliveryRequestGate(items)
    gate.accept({"mode": "agent", "question": "孤立追问", "user_id": "new"})
    with pytest.raises(ValueError, match="identity_changed"):
        gate.accept({"mode": "agent", "question": "补齐条件", "user_id": "other"})
    gate.accept({"mode": "agent", "question": "补齐条件", "user_id": "new"})
    with pytest.raises(ValueError, match="2_turn_limit"):
        gate.accept({"mode": "agent", "question": "额外请求", "user_id": "new"})


def test_first_turn_dispatch_guard_propagates_to_background_stream(tmp_path: Path) -> None:
    """异步SSE后台任务与线程继承首轮禁调用上下文，第二轮恢复独立权限。"""
    import asyncio
    from typing import Any

    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from fastapi.testclient import TestClient

    from eval.benchmark_assets import file_sha256
    from eval.delivery.local_delivery_live import install_delivery_guard
    from eval.pipeline.pipeline_benchmark import write_json

    schedule = [
        {"question": question, "session_group": "same", "task_id": "clarification", "turn": number}
        for number, question in enumerate(("孤立追问", "补齐条件"), 1)
    ]
    write_json(tmp_path / "批准与执行冻结.json", {"schedule": schedule})
    budget = approved_budget(tmp_path)
    budget.update(
        authorization="local_clarification_sse_20261208", max_cost_cny=1, max_provider_requests=30,
        execution_binding_sha256=file_sha256(tmp_path / "批准与执行冻结.json"),
    )
    write_json(tmp_path / "budget.json", budget)
    meter = ProviderMeter(budget, tmp_path / "usage")
    app = FastAPI()

    def attempt() -> str:
        try:
            meter.reserve({"model": "qwen-flash", "max_tokens": 10})
            return "reserved"
        except ProviderBudgetExceeded:
            return "blocked"

    @app.post("/chat/stream")
    async def respond() -> Any:
        task = asyncio.create_task(asyncio.to_thread(attempt))

        async def events() -> Any:
            yield "data: " + await task + "\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    install_delivery_guard(app, tmp_path)
    with TestClient(app) as client:
        response = client.post("/chat/stream", json={"question": "孤立追问", "mode": "agent", "user_id": "new"})
        assert response.status_code == 200 and "blocked" in response.text
        assert meter.shared.snapshot()["attempts"] == 0
        response = client.post("/chat/stream", json={"question": "补齐条件", "mode": "agent", "user_id": "new"})
        assert response.status_code == 200 and "reserved" in response.text
        assert meter.shared.snapshot()["attempts"] == 1
        assert client.post("/chat/stream", json={
            "question": "额外请求", "mode": "agent", "user_id": "new",
        }).status_code == 409
