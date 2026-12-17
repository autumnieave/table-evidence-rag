"""离线抽取准备不产生看似真实的模型结果，也不泄露客户端凭据。"""

import json

import pytest

from eval.foundation.extraction_acceptance import ExtractionPreview, bounded_request, placeholder_response


def test_placeholder_is_explicitly_null_and_not_model_evidence() -> None:
    """占位不填真实金额或年份，避免被误计为抽取成功。"""
    result = json.loads(placeholder_response(["asset_total_assets", "report_year"]))
    assert result["asset_total_assets"] is None
    assert result["report_year"] is None
    assert "不是模型结果" in result["extraction_notes"]


def test_client_credentials_are_not_saved_in_request() -> None:
    """客户端创建参数不会进入请求原件。"""
    preview = ExtractionPreview([["amount"]] * 4, "title", "extract")
    client = preview.client(api_key="synthetic-secret", base_url="https://invalid.example")
    client.chat.completions.create(model="title", messages=[{"role": "user", "content": "原表标题"}])
    assert "synthetic-secret" not in json.dumps(preview.requests)
    assert preview.requests[0]["synthetic_response_used_only_for_preview"] is True
    assert preview.requests[0]["execution_payload_proposal"]["max_tokens"] == 512


def test_title_branch_is_not_claimed_as_real_acceptance() -> None:
    """标题true仅供走通准备分支，不伪称云端模型已认可。"""
    preview = ExtractionPreview([["amount"]] * 4, "title", "extract")
    response = preview.create(model="title", messages=[])
    result = json.loads(response.choices[0].message.content)
    assert result["is_title"] is True
    assert "不是模型判断" in result["extraction"]
    assert preview.generated_in_report == 0


def test_four_extraction_requests_then_refuse_extra() -> None:
    """固定四表顺序，禁止无界捕获更多抽取生成。"""
    preview = ExtractionPreview([["amount"]] * 4, "title", "extract")
    for expected in ["资产负债表", "利润表", "现金流量表", "核心业绩指标表"]:
        response = preview.create(model="extract", messages=[], max_tokens=5000)
        assert json.loads(response.choices[0].message.content)["amount"] is None
        assert preview.requests[-1]["sheet"] == expected
    with pytest.raises(ValueError, match="unexpected_extraction_preview_call"):
        preview.create(model="extract", messages=[], max_tokens=5000)


@pytest.mark.parametrize("payload", [
    {"model": "extract", "messages": []},
    {"model": "extract", "messages": [], "max_tokens": True},
    {"model": "extract", "messages": [], "max_tokens": 0},
    {"model": "extract", "messages": [], "max_tokens": 5000, "stream": True},
    {"model": "title", "messages": [], "max_tokens": 100000},
])
def test_unbounded_or_unexpected_requests_are_rejected(payload: dict) -> None:
    """缺输出上限或意外流式均不形成可执行提案。"""
    with pytest.raises(ValueError):
        bounded_request(payload, "title")
from eval.foundation.extraction_acceptance import replay_extraction_dispatch


def test_title_rejection_stops_without_retry_or_extracting() -> None:
    requests = [
        {"request_id": "title", "stage": "title_candidate", "payload": {"model": "qwen-long"}},
        {"request_id": "extract", "stage": "field_extraction", "payload": {"model": "qwen3.5-flash"}},
    ]
    invoked = []

    def invoke(payload: dict) -> dict:
        invoked.append(payload)
        return {"content": '{"is_title":false}'}

    result = replay_extraction_dispatch(requests, invoke)
    assert len(invoked) == len(result) == 1
    assert result[0]["error_type"] == "PreparedTitleBranchRejected"


def test_invalid_title_preserves_failure_without_transport_retry() -> None:
    result = replay_extraction_dispatch([
        {"request_id": "title", "stage": "title_candidate", "payload": {"model": "qwen-long"}},
    ], lambda payload: {"content": "not JSON"})
    assert result[0]["error_type"] == "JSONDecodeError"
