"""公开输入联合绑定及官方价格解析回归；无真实网络或模型调用。"""

from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pytest

from config.rag_config import RAGConfig
from eval.benchmark_assets import dump_json, file_sha256
from eval.optimization.optimization_binding import (
    build_protocol, parse_official_prices, prepare_execution_binding, public_config, verify_execution_binding,
)
from eval.optimization.optimization_pilot import run_approved_pilot, validate_pilot_approval


def price_html() -> bytes:
    """提供带北京标题与跨行阶梯的离线HTML，数值仅用于测试解析。"""
    return """
    <h4>华北 2（北京）</h4>
    <table>
    <tr><td>qwen3.5-plus 当前能力等同于 qwen3.5-plus-2026-02-15</td><td>0&lt;Token≤128K</td><td>0.8 元</td><td>4.8 元</td><td>4.8 元</td></tr>
    <tr><td>128K&lt;Token≤256K</td><td>2 元</td><td>12 元</td><td>12 元</td></tr>
    <tr><td>256K&lt;Token≤1M</td><td>4 元</td><td>24 元</td><td>24 元</td></tr>
    <tr><td>qwen-flash 当前能力等同于 qwen-flash-2025-07-28</td><td>0&lt;Token≤128K</td><td>0.15 元</td><td>1.5 元</td></tr>
    <tr><td>128K&lt;Token≤256K</td><td>0.6 元</td><td>6 元</td></tr>
    <tr><td>256K&lt;Token≤1M</td><td>1.2 元</td><td>12 元</td></tr>
    <tr><td>text-embedding-v2</td><td>0.7 元</td></tr>
    <tr><td>qwen3-rerank</td><td>0.5 元</td></tr>
    </table>
    """.encode("utf-8")


@pytest.fixture
def binding_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """构造20开发题、已验收预检及封存假文件，不包含真实业务参考答案。"""
    prepared, scored, reviewed, sidecar, online, factory = [
        tmp_path / name for name in ("prepared", "scored", "reviewed", "sidecar", "online", "factory")
    ]
    for path in (prepared, scored, reviewed, sidecar, online, factory):
        path.mkdir()
    agent = [{
        "task_id": f"DEV{index}", "category": ("sql", "mixed_tools", "multi_turn")[index % 3],
        "turns": ["合成查询"] * (2 if index % 3 == 2 else 1), "mode": "agent", "endpoint": "/chat",
    } for index in range(20)]
    retrieval = [{"task_id": f"RET{index}", "query": "合成表格查询"} for index in range(20)]
    dump_json(prepared / "agent_development_public.json", {"items": agent})
    dump_json(scored / "retrieval_development_public.json", {"items": retrieval})
    for path in (
        reviewed / "holdout_reviewed_public.json", reviewed / "holdout_reviewed_private.json",
        reviewed / "retrieval_gold_reviewed.json", scored / "retrieval_scoring_private.json",
    ):
        path.write_bytes(b"sealed-content-not-json-do-not-parse")
    cache = tmp_path / "cache.pkl"
    cache.write_bytes(b"trusted-fixture-not-unpickled-in-binding")
    source = tmp_path / "source.md"
    source.write_text("合成语料", encoding="utf-8")
    for name in ("points.jsonl", "tables.jsonl"):
        (sidecar / name).write_text("", encoding="utf-8")
    mapping = {
        "cache_path": str(cache), "cache_sha256": file_sha256(cache),
        "files_sha256": {name: file_sha256(sidecar / name) for name in ("points.jsonl", "tables.jsonl")},
        "sources": [{"path": str(source), "sha256": file_sha256(source)}],
    }
    dump_json(sidecar / "manifest.json", mapping)
    snapshot = tmp_path / "snapshot.json"
    dump_json(snapshot, {"fixture": True})
    source_manifest = tmp_path / "source_manifest.json"
    dump_json(source_manifest, {"snapshot_path": str(snapshot), "snapshot_sha256": file_sha256(snapshot)})
    config = RAGConfig(
        DASHSCOPE_API_KEY="synthetic-key-do-not-export", MYSQL_PASSWORD="synthetic-password",
        FINANCIAL_SOURCE_MANIFEST_PATH=str(source_manifest),
        FINANCIAL_SOURCE_MANIFEST_SHA256=file_sha256(source_manifest),
    )
    for folder, summary in (
        (online, {"status": "online_readonly_preflight_passed", "errors": []}),
        (factory, {"status": "factory_persistence_preflight_passed", "errors": [], "network": {"blocked_attempts": []}}),
    ):
        dump_json(folder / "summary.json", summary)
        dump_json(folder / "manifest.json", {"files_sha256": {"summary.json": file_sha256(folder / "summary.json")}})
    monkeypatch.setattr("eval.optimization.optimization_binding.verify_corpus_sidecar", lambda path: mapping)
    monkeypatch.setattr("eval.optimization.optimization_binding.implementation_hashes", lambda: {"src/test.py": "a" * 64})
    monkeypatch.setattr("eval.optimization.optimization_binding.dependency_versions", lambda: {"python": "fixture", "packages": {}})
    return config, prepared, scored, reviewed, sidecar, online, factory, tmp_path / "bound"


def prepare(inputs: tuple) -> dict:
    """生成仅用于测试的联合绑定。"""
    return prepare_execution_binding(*inputs, price_html())


def test_compact_protocol_and_cached_price_provenance_are_bound(binding_inputs: tuple) -> None:
    config, *rest = binding_inputs
    config.AGENT_TOOL_PAYLOAD_COMPACT = True
    output = rest[-1]
    snapshot = output.parent / "prior-prices"
    snapshot.mkdir()
    (snapshot / "official_pricing.html").write_bytes(price_html())
    prices = parse_official_prices(price_html())
    prices["checked_at"] = "2026-12-15T10:00:00+08:00"
    dump_json(snapshot / "prices.json", prices)
    prepare_execution_binding(config, *rest, price_html(), pricing_snapshot=snapshot)
    protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["tool_material_protocol"]["enabled"] is True
    assert protocol["tool_material_protocol"]["applies_to"] == ["A0", "A1", "A2", "A3", "A4"]
    actual = json.loads((output / "prices.json").read_text(encoding="utf-8"))
    assert actual["checked_at"] == prices["checked_at"]
    assert actual["provenance"]["mode"] == "local_bound_snapshot_not_refetched"
    binding = json.loads((output / "binding.json").read_text(encoding="utf-8"))
    assert binding["data_inputs_sha256"][str((snapshot / "prices.json").resolve())] == file_sha256(snapshot / "prices.json")
    verify_execution_binding(output, config)
    (snapshot / "prices.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="execution_bound_input_changed"):
        verify_execution_binding(output, config)


def test_cached_price_disagreement_cannot_create_new_binding(binding_inputs: tuple) -> None:
    snapshot = binding_inputs[-1].parent / "bad-prices"
    snapshot.mkdir()
    (snapshot / "official_pricing.html").write_bytes(price_html())
    dump_json(snapshot / "prices.json", {"models": {}, "checked_at": "old"})
    with pytest.raises(ValueError, match="local_price_snapshot_mismatch"):
        prepare_execution_binding(*binding_inputs, price_html(), pricing_snapshot=snapshot)
    assert not binding_inputs[-1].exists()


def test_official_parser_preserves_tiers_and_uses_highest_price() -> None:
    prices = parse_official_prices(price_html())
    assert prices["models"]["qwen3.5-plus"]["conservative_per_million"] == {"input": 4.0, "output": 24.0}
    assert prices["models"]["qwen-flash"]["conservative_per_million"] == {"input": 1.2, "output": 12.0}
    assert prices["models"]["qwen3-rerank"]["conservative_per_million"]["output"] == 0
    assert len(prices["models"]["qwen3.5-plus"]["tiers"]) == 3


@pytest.mark.parametrize("replacement", [
    ("华北 2（北京）", "国际"),
    ("qwen3-rerank", "different-model"),
    ("<td>4 元</td>", "<td>限时优惠4 元，原价8 元</td>"),
    ("<tr><td>256K&lt;Token≤1M</td><td>1.2 元</td><td>12 元</td></tr>", ""),
])
def test_price_layout_region_or_discount_changes_fail_closed(replacement: tuple) -> None:
    html = price_html().decode("utf-8").replace(*replacement).encode("utf-8")
    with pytest.raises(ValueError):
        parse_official_prices(html)


def test_public_config_omits_credentials_but_keeps_model_limits_and_flags() -> None:
    config = RAGConfig(DASHSCOPE_API_KEY="never-export-key", MYSQL_PASSWORD="never-export-password")
    value = public_config(config)
    encoded = json.dumps(value)
    assert "never-export" not in encoded and "DASHSCOPE_API_KEY" not in value
    assert value["MAX_TOKENS"] == config.MAX_TOKENS
    assert value["MEMORY_DB_PATH"] == "<isolated-task-directory>"
    assert value["LLM_MODEL"] == config.LLM_MODEL


def test_prepare_binds_public_schedules_without_parsing_sealed_content(binding_inputs: tuple) -> None:
    summary = prepare(binding_inputs)
    config, *_, output = binding_inputs
    assert summary["development_planned_runs"] == {"retrieval": 120, "agent": 100}
    assert summary["pilot"] == {"retrieval_runs": 6, "agent_runs": 15, "agent_turns": 20}
    assert summary["holdout_body_read"] is False
    binding = verify_execution_binding(output, config)
    assert len(binding["sealed_reference_sha256"]) == 4
    proposal = json.loads((output / "budget_proposal_not_approval.json").read_text(encoding="utf-8"))
    assert proposal["approved"] is False and proposal["stage"] == "pilot_only"
    assert not (output / "approved_pilot").exists()
    assert "synthetic-password" not in (output / "public_config.json").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="output_already_exists"):
        prepare(binding_inputs)


@pytest.mark.parametrize("kind", ["public", "sealed", "protocol", "config", "implementation", "dependency"])
def test_post_binding_changes_block_execution(
    binding_inputs: tuple, monkeypatch: pytest.MonkeyPatch, kind: str,
) -> None:
    prepare(binding_inputs)
    config, prepared, _, reviewed, _, _, _, output = binding_inputs
    if kind == "public":
        (prepared / "agent_development_public.json").write_text("changed", encoding="utf-8")
    elif kind == "sealed":
        (reviewed / "holdout_reviewed_private.json").write_text("changed", encoding="utf-8")
    elif kind == "protocol":
        (output / "protocol.json").write_text("changed", encoding="utf-8")
    elif kind == "config":
        config.RETRIEVAL_K += 1
    elif kind == "implementation":
        monkeypatch.setattr("eval.optimization.optimization_binding.implementation_hashes", lambda: {"src/test.py": "b" * 64})
    else:
        monkeypatch.setattr("eval.optimization.optimization_binding.dependency_versions", lambda: {"python": "changed"})
    with pytest.raises(ValueError, match="execution_"):
        verify_execution_binding(output, config)


def test_protocol_does_not_accept_gold_in_public_query(binding_inputs: tuple) -> None:
    _, prepared, scored, *_ = binding_inputs
    agent = json.loads((prepared / "agent_development_public.json").read_text(encoding="utf-8"))["items"]
    retrieval = json.loads((scored / "retrieval_development_public.json").read_text(encoding="utf-8"))["items"]
    with pytest.raises(ValueError, match="leakage"):
        build_protocol(retrieval, [{**agent[0], "gold": "secret"}, *agent[1:]])
    with pytest.raises(ValueError, match="invalid_public"):
        build_protocol([{**retrieval[0], "source_scope": "gold"}, *retrieval[1:]], agent)


def test_unapproved_pilot_never_constructs_client_or_ledger(binding_inputs: tuple) -> None:
    prepare(binding_inputs)
    config, *_, output = binding_inputs
    factory = Mock()
    with pytest.raises(ValueError, match="approval_required"):
        run_approved_pilot(output, output / "budget_proposal_not_approval.json", config, factory=factory)
    factory.assert_not_called()
    assert not (output / "approved_pilot").exists()


@pytest.mark.parametrize("change", [
    {"max_cost_cny": 11}, {"stage": "full_development"}, {"approval_date": "2020-01-01"},
    {"execution_binding_sha256": "c" * 64}, {"extra_unbound_option": True},
])
def test_changed_scope_stale_or_unbound_approval_rejected(binding_inputs: tuple, change: dict) -> None:
    prepare(binding_inputs)
    config, *_, output = binding_inputs
    approval = json.loads((output / "budget_proposal_not_approval.json").read_text(encoding="utf-8"))
    approval.update(
        approved=True, approval_text="synthetic-test-only",
        approval_date=datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat(),
    )
    assert validate_pilot_approval(output, approval, config)
    approval.update(deepcopy(change))
    with pytest.raises(ValueError, match="pilot_approval_not_bound"):
        validate_pilot_approval(output, approval, config)


def test_editing_both_proposal_and_approval_cannot_lower_metering_price(binding_inputs: tuple) -> None:
    prepare(binding_inputs)
    config, *_, output = binding_inputs
    path = output / "budget_proposal_not_approval.json"
    proposal = json.loads(path.read_text(encoding="utf-8"))
    proposal["prices_per_million"]["qwen3.5-plus"]["input"] = 0.0001
    path.write_text(json.dumps(proposal), encoding="utf-8")
    proposal.update(
        approved=True, approval_text="synthetic-test-only",
        approval_date=datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat(),
    )
    with pytest.raises(ValueError, match="pilot_budget_spec_changed"):
        validate_pilot_approval(output, proposal, config)


def test_git_metadata_failure_is_explicit_and_does_not_replace_code_binding(
    binding_inputs: tuple, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "eval.optimization.optimization_binding.subprocess.run",
        Mock(return_value=SimpleNamespace(returncode=128, stdout="", stderr="secret-do-not-export")),
    )
    prepare(binding_inputs)
    config, *_, output = binding_inputs
    binding = verify_execution_binding(output, config)
    assert binding["git_head"] is None
    assert binding["git_metadata_status"] == "unavailable_implementation_files_remain_bound"
    assert binding["implementation_sha256"] == {"src/test.py": "a" * 64}
    assert "secret-do-not-export" not in (output / "binding.json").read_text(encoding="utf-8")
