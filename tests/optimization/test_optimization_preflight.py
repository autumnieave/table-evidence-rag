"""在线预检只接受绑定快照；外部服务通过替身验证，不依赖本机数据库。"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from eval.benchmark_assets import dump_json, file_sha256
from eval.optimization.optimization_preflight import index_alignment, run_optimization_preflight


def bound_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    """构造经过身份绑定的合成输入，不含题目或答案。"""
    sidecar = tmp_path / "sidecar"
    sidecar.mkdir()
    cache = tmp_path / "cache.pkl"
    cache.write_bytes(b"synthetic-cache-never-unpickled")
    snapshot = tmp_path / "four_tables.json"
    dump_json(snapshot, {"synthetic": []})
    financial = tmp_path / "source_manifest.json"
    dump_json(financial, {"snapshot_path": str(snapshot), "snapshot_sha256": file_sha256(snapshot)})
    mapping = {
        "collection": "synthetic", "cache_path": str(cache), "cache_sha256": file_sha256(cache),
        "counts": {"points": 2},
    }
    dump_json(sidecar / "manifest.json", mapping)
    config = SimpleNamespace(
        QDRANT_HOST="127.0.0.1", MYSQL_HOST="127.0.0.1", QDRANT_COLLECTION_NAME="synthetic",
        VECTOR_DIMENSION=3, FINANCIAL_SOURCE_MANIFEST_PATH=str(financial),
        FINANCIAL_SOURCE_MANIFEST_SHA256=file_sha256(financial),
    )
    health = {
        "collection": "synthetic", "collection_status": "green",
        "cache_path": str(cache), "cache_sha256": file_sha256(cache), "vector_schema": {"size": 3},
        "cache_comparison": {"cached_points": 2, "live_points": 2, "all_ids_and_payloads_match": True},
        "source_assets": {"unreadable_or_ambiguous_sources": 0},
        "read_consistency": "synthetic_nontransactional",
    }
    monkeypatch.setattr("eval.optimization.optimization_preflight.verify_corpus_sidecar", Mock(return_value=mapping))
    monkeypatch.setattr("eval.optimization.optimization_preflight.run_health", Mock(return_value=health))
    monkeypatch.setattr("eval.optimization.optimization_preflight.verify_live_snapshot", Mock(return_value={"verified": True}))
    return config, sidecar, snapshot, mapping, health


def test_index_alignment_requires_bound_cache_not_just_equal_point_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, _, _, mapping, health = bound_input(tmp_path, monkeypatch)
    assert index_alignment(health, mapping, config)["verified"]
    health["cache_sha256"] = "wrong"
    assert index_alignment(health, mapping, config)["checks"]["cache_sha256_matches"] is False
    health["cache_sha256"] = mapping["cache_sha256"]
    health["cache_comparison"]["all_ids_and_payloads_match"] = False
    assert index_alignment(health, mapping, config)["verified"] is False


@pytest.mark.parametrize("change", [
    {"collection_status": "yellow"}, {"vector_schema": {"size": 8}},
    {"collection": "other"}, {"source_assets": {"unreadable_or_ambiguous_sources": 1}},
])
def test_unready_index_wrong_dimensions_or_missing_sources_cannot_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict,
) -> None:
    config, _, _, mapping, health = bound_input(tmp_path, monkeypatch)
    assert not index_alignment({**health, **change}, mapping, config)["verified"]


def test_preflight_saves_both_checks_without_claiming_business_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, sidecar, snapshot, _, _ = bound_input(tmp_path, monkeypatch)
    output = tmp_path / "out"
    result = run_optimization_preflight(config, sidecar, snapshot, output, root=tmp_path)
    assert result["errors"] == []
    assert result["index_alignment_verified"] and result["sql_four_tables_verified"]
    assert result["real_provider_attempts"] == result["index_business_database_mutations"] == 0
    assert result["business_success_rate"] is None and result["ready_for_paid_run"] is False
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["inputs_sha256"][str(snapshot)] == file_sha256(snapshot)


def test_failed_qdrant_does_not_hide_mysql_result_or_print_sensitive_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, sidecar, snapshot, _, _ = bound_input(tmp_path, monkeypatch)
    monkeypatch.setattr("eval.optimization.optimization_preflight.run_health", Mock(side_effect=ConnectionError("private-token")))
    mysql = Mock(return_value={"verified": True})
    monkeypatch.setattr("eval.optimization.optimization_preflight.verify_live_snapshot", mysql)
    output = tmp_path / "out"
    result = run_optimization_preflight(config, sidecar, snapshot, output, root=tmp_path)
    assert result["errors"] == ["online_index_probe_failed"] and result["sql_four_tables_verified"]
    mysql.assert_called_once()
    assert "private-token" not in (output / "index_alignment.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("failure", ["cache", "source_manifest", "sql_snapshot", "remote_host"])
def test_changed_or_unbound_inputs_are_rejected_before_service_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    config, sidecar, snapshot, mapping, _ = bound_input(tmp_path, monkeypatch)
    if failure == "cache":
        Path(mapping["cache_path"]).write_bytes(b"changed")
    elif failure == "source_manifest":
        config.FINANCIAL_SOURCE_MANIFEST_SHA256 = "changed"
    elif failure == "sql_snapshot":
        snapshot.write_text("{}", encoding="utf-8")
    else:
        config.MYSQL_HOST = "remote.example"
    probe = Mock()
    monkeypatch.setattr("eval.optimization.optimization_preflight.run_health", probe)
    with pytest.raises(ValueError):
        run_optimization_preflight(config, sidecar, snapshot, tmp_path / "out", root=tmp_path)
    probe.assert_not_called()
    assert not (tmp_path / "out").exists()


def test_readonly_not_verified_and_mid_probe_input_change_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, sidecar, snapshot, _, _ = bound_input(tmp_path, monkeypatch)

    def mysql(*args: object) -> dict:
        snapshot.write_text("{}", encoding="utf-8")
        return {"verified": False, "probe": {"readonly_verified": False}}

    monkeypatch.setattr("eval.optimization.optimization_preflight.verify_live_snapshot", mysql)
    result = run_optimization_preflight(config, sidecar, snapshot, tmp_path / "out", root=tmp_path)
    assert result["errors"] == ["online_sql_not_aligned_or_readonly", "bound_input_changed_during_preflight"]


def test_existing_output_cannot_be_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config, sidecar, snapshot, _, _ = bound_input(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="new_workspace"):
        run_optimization_preflight(config, sidecar, snapshot, tmp_path, root=tmp_path)
