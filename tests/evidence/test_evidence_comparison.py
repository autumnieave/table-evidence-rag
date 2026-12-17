"""引用修复六题配对协议、运行身份和拒绝付费的离线回归。"""

from copy import deepcopy
from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.benchmark_assets import file_sha256
from eval.benchmark_runtime import AGENT_CONFIG_FIELDS, EVIDENCE_CONFIG_FIELDS
from eval.evidence.evidence_comparison import ARMS, TASK_IDS, TREATMENTS, build_preparation, verify_preflight_runtimes
from eval.pipeline.pipeline_benchmark import CONFIG_FIELDS


def _write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _fixture(root: Path) -> tuple[Path, Path, SimpleNamespace]:
    """构造虚拟六题、旧资格和同日价格，不访问真实数据或网络。"""
    dataset = root / "dataset.json"
    _write(dataset, {"items": [{
        "task_id": task_id, "split": "holdout", "category": "single_table",
        "endpoint": "/chat", "mode": "rag", "turns": [task_id + "公开问题"],
        "facts": ["PRIVATE_GOLD"], "source_scope": "PRIVATE_SCOPE",
    } for task_id in TASK_IDS]})
    config = SimpleNamespace(
        AGENT_PLANNER_BACKEND="langgraph", AGENT_LANGGRAPH_MULTI_AGENT=True,
        LLM_MODEL="qwen3.5-plus", AGENT_RELIABILITY_ENABLED=True,
        TABLE_EVIDENCE_REPAIR_ENABLED=True, EVIDENCE_SELECTION_ENABLED=True,
        EVIDENCE_MIN_RERANK_SCORE=0.8,
    )
    shared = {name: getattr(config, name, None) for name in (*CONFIG_FIELDS, *AGENT_CONFIG_FIELDS)}
    shared.update(
        AGENT_RELIABILITY_ENABLED=False, AGENT_CONTRACT_SHADOW=False,
        QUERY_CACHE_ENABLED=False, SEMANTIC_CACHE_ENABLED=False,
    )
    historical = root / "historical.json"
    _write(historical, {
        "version": "current_snapshot_agent_pair_preparation_v1",
        "dataset_sha256": file_sha256(dataset), "snapshot_sha256": "a" * 64,
        "bound_files_sha256": {"dataset.json": file_sha256(dataset)},
        "source_material_sha256": {}, "dependency_sha256": {},
        "arms": {"C0_current": shared},
    })
    prices = root / "prices.json"
    _write(prices, {
        "checked_at": date.today().isoformat(),
        "price_source": "https://help.aliyun.com/zh/model-studio/model-pricing",
        "pricing_file_sha256": "b" * 64, "region": "cn-beijing",
        "provider_host": "dashscope.aliyuncs.com",
        "comparison": {"prices_per_million": {"qwen3.5-plus": {"input": 4.0, "output": 24.0}}},
    })
    return historical, prices, config


def test_fixed_schedule_is_public_balanced_and_has_no_paid_authorization(tmp_path: Path) -> None:
    historical, prices, config = _fixture(tmp_path)
    original = historical.read_bytes()
    prepared = build_preparation(tmp_path, historical, prices, config)
    assert len(prepared["schedule"]) == prepared["http_turns_total"] == 12
    assert [row["arm"] for row in prepared["schedule"][:4]] == [ARMS[0], ARMS[1], ARMS[1], ARMS[0]]
    assert {row["task_id"] for row in prepared["schedule"]} == set(TASK_IDS)
    assert all(row["mode"] == "agent" for row in prepared["schedule"])
    assert "PRIVATE_" not in json.dumps(prepared["schedule"])
    assert len({row["session_suffix"] for row in prepared["schedule"]}) == 12
    assert prepared["paid_execution_authorized"] is False
    assert prepared["budget_proposal"]["approved"] is False
    assert prepared["budget_proposal"]["max_cost_cny"] == 5
    first, second = [prepared["arms"][arm] for arm in ARMS]
    assert {name for name in first if first[name] != second[name]} == set(TREATMENTS)
    assert first["AGENT_RELIABILITY_ENABLED"] is second["AGENT_RELIABILITY_ENABLED"] is False
    assert first["EVIDENCE_MIN_RERANK_SCORE"] is second["EVIDENCE_MIN_RERANK_SCORE"] is None
    assert historical.read_bytes() == original and config.AGENT_RELIABILITY_ENABLED is True


@pytest.mark.parametrize("fault", ["dataset", "model", "pricing", "pricing_hash"])
def test_changed_inputs_or_common_models_cannot_be_silently_reused(tmp_path: Path, fault: str) -> None:
    historical, prices, config = _fixture(tmp_path)
    if fault == "dataset":
        (tmp_path / "dataset.json").write_text("{}", encoding="utf-8")
    elif fault == "model":
        config.LLM_MODEL = "different-model"
    else:
        data = json.loads(prices.read_text(encoding="utf-8"))
        if fault == "pricing":
            data["checked_at"] = "2000-01-01"
        else:
            data["pricing_file_sha256"] = "not-a-sha256"
        _write(prices, data)
    with pytest.raises(ValueError):
        build_preparation(tmp_path, historical, prices, config)


@pytest.mark.parametrize("fault", ["none", "treatment", "provider", "code", "snapshot", "missing_arm"])
def test_preflight_checks_actual_runtime_identity_and_every_treatment(tmp_path: Path, fault: str) -> None:
    historical, prices, config = _fixture(tmp_path)
    prepared = build_preparation(tmp_path, historical, prices, config)
    runtimes = {}
    for arm in ARMS:
        fields = prepared["arms"][arm]
        runtimes[arm] = {
            "startup_verified": True, "provider_access": "denied_external_http",
            "sql_runtime": {"verified": True, "snapshot_sha256": prepared["snapshot_sha256"]},
            "selected_config": {key: fields[key] for key in CONFIG_FIELDS},
            "agent_config": {key: fields[key] for key in AGENT_CONFIG_FIELDS},
            "evidence_config": {key: fields[key] for key in EVIDENCE_CONFIG_FIELDS},
            "business_source_sha256": {"src/real.py": "a" * 64},
            "prompt_sha256": {"src/prompts/real.py": "b" * 64},
        }
    broken = deepcopy(runtimes)
    if fault == "treatment":
        broken[ARMS[1]]["evidence_config"][TREATMENTS[0]] = False
    elif fault == "provider":
        broken[ARMS[1]]["provider_access"] = "not_metered"
    elif fault == "code":
        broken[ARMS[1]]["business_source_sha256"] = {"src/real.py": "c" * 64}
    elif fault == "snapshot":
        broken[ARMS[1]]["sql_runtime"]["snapshot_sha256"] = "different"
    elif fault == "missing_arm":
        broken.pop(ARMS[1])
    if fault == "none":
        verify_preflight_runtimes(broken, prepared)
    else:
        with pytest.raises(ValueError):
            verify_preflight_runtimes(broken, prepared)


def test_preparation_cli_has_no_paid_execution_option() -> None:
    from eval.runner import build_parser

    args = build_parser().parse_args([
        "evidence-comparison-prepare", "--historical-preparation", "old.json",
        "--pricing-proposal", "prices.json", "--out-dir", "new",
    ])
    assert args.preflight is False
    assert not hasattr(args, "run") and not hasattr(args, "approved")
