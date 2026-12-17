"""本机配置隔离、凭据保留和实际RAGConfig覆盖验证。"""

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest

from config.local_profile import (
    build_local_launch, environment_value, local_profile_names, verify_source_manifest,
)
from config.rag_config import RAGConfig


def test_profile_overrides_inherited_experiments_without_mutating_environment(tmp_path) -> None:
    inherited = {
        "DASHSCOPE_API_KEY": "private-test-value",
        "AGENT_RELIABILITY_ENABLED": "false",
        "ADAPTIVE_EVIDENCE_ENABLED": "true",
        "QUERY_CACHE_ENABLED": "true",
        "MEMORY_DB_PATH": "old-memory.db",
    }
    original = dict(inherited)
    launch = build_local_launch(tmp_path, inherited=inherited)
    assert inherited == original
    assert launch.environment["DASHSCOPE_API_KEY"] == inherited["DASHSCOPE_API_KEY"]
    assert launch.environment["AGENT_RELIABILITY_ENABLED"] == "true"
    assert launch.environment["ADAPTIVE_EVIDENCE_ENABLED"] == "false"
    assert launch.environment["QUERY_CACHE_ENABLED"] == "false"
    assert Path(launch.environment["MEMORY_DB_PATH"]).is_relative_to(launch.state_dir)
    assert not launch.state_dir.exists()


def test_env_file_is_read_without_overwriting_credentials(tmp_path) -> None:
    path = tmp_path / ".env"
    original = "DASHSCOPE_API_KEY=local-file-value\nMYSQL_PASSWORD=local-password\n"
    path.write_text(original, encoding="utf-8")
    launch = build_local_launch(tmp_path, inherited={"DASHSCOPE_API_KEY": "shell-value"})
    assert launch.environment["DASHSCOPE_API_KEY"] == "shell-value"
    assert launch.environment["MYSQL_PASSWORD"] == "local-password"
    assert path.read_text(encoding="utf-8") == original
    assert not launch.state_dir.exists()


def test_rollback_keeps_data_and_state_separate(tmp_path) -> None:
    reliable = build_local_launch(tmp_path, "reliable", {})
    baseline = build_local_launch(tmp_path, "baseline", {})
    assert reliable.environment["AGENT_RELIABILITY_ENABLED"] == "true"
    assert baseline.environment["AGENT_RELIABILITY_ENABLED"] == "false"
    for name in ("MEMORY_DB_PATH", "AGENT_LANGGRAPH_CHECKPOINT_PATH", "QUERY_CACHE_DB",
                 "OBSERVABILITY_LOG_DIR", "QUERY_CACHE_VERSION"):
        assert reliable.environment[name] != baseline.environment[name]
    for name in ("QDRANT_COLLECTION_NAME", "FINANCIAL_SOURCE_MANIFEST_SHA256",
                 "FINANCIAL_SOURCE_MANIFEST_PATH", "LLM_MODEL"):
        assert reliable.environment[name] == baseline.environment[name]


def test_public_configuration_does_not_export_credentials(tmp_path) -> None:
    launch = build_local_launch(tmp_path, inherited={
        "DASHSCOPE_API_KEY": "private-model-key",
        "MYSQL_PASSWORD": "private-db-password",
        "API_KEYS": "private-access-key",
    })
    public = json.dumps(launch.public_settings())
    assert "private-" not in public
    assert "DASHSCOPE_API_KEY" not in public
    assert "MYSQL_PASSWORD" not in public
    assert "API_KEYS" not in public


def test_invalid_profile_is_rejected_before_creating_runtime_files(tmp_path) -> None:
    with pytest.raises(ValueError, match="未知本机配置"):
        build_local_launch(tmp_path, "../other", {})
    assert list(tmp_path.iterdir()) == []


def test_private_manifest_pair_is_isolated_from_public_defaults(tmp_path: Path) -> None:
    source = tmp_path / "manifest.json"
    source.write_bytes(b"{}")
    key, digest = "FINANCIAL_SOURCE_MANIFEST_PATH", "FINANCIAL_SOURCE_MANIFEST_SHA256"
    values = {key: source.name, digest: hashlib.sha256(source.read_bytes()).hexdigest()}
    clean = build_local_launch(tmp_path, inherited={})
    assert clean.environment[key] == clean.environment[digest] == ""
    assert not verify_source_manifest(clean)
    assert verify_source_manifest(build_local_launch(tmp_path, inherited=values))

    binding = tmp_path / "src/config/local_profiles.local.json"
    binding.parent.mkdir(parents=True)
    binding.write_text(json.dumps({key: source.name}), encoding="utf-8")
    assert not verify_source_manifest(build_local_launch(tmp_path, inherited=values))
    binding.write_text(json.dumps({**values, "MYSQL_PASSWORD": "unrelated"}), encoding="utf-8")
    launch = build_local_launch(tmp_path, inherited={digest: "wrong"})
    assert verify_source_manifest(launch)
    assert "MYSQL_PASSWORD" not in launch.environment


def test_source_manifest_must_exist_and_match_bytes(tmp_path) -> None:
    launch = build_local_launch(tmp_path, inherited={})
    assert not verify_source_manifest(launch)
    source = tmp_path / "source.json"
    source.write_text("{}", encoding="utf-8")
    environment = {
        **launch.environment,
        "FINANCIAL_SOURCE_MANIFEST_PATH": str(source),
        "FINANCIAL_SOURCE_MANIFEST_SHA256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    bound = replace(launch, environment=environment)
    assert verify_source_manifest(bound)
    source.write_text('{"changed": true}', encoding="utf-8")
    assert not verify_source_manifest(bound)


@pytest.mark.parametrize("profile", local_profile_names())
def test_profile_reaches_real_rag_configuration(tmp_path, monkeypatch, profile) -> None:
    launch = build_local_launch(tmp_path, profile, {})
    for name, value in launch.environment.items():
        monkeypatch.setenv(name, value)
    config = RAGConfig()
    for name, expected in launch.overrides.items():
        if hasattr(config, name):
            assert environment_value(getattr(config, name)) == environment_value(expected), name


def test_candidate_overrides_hostile_experiment_flags_and_isolates_old_state(tmp_path) -> None:
    candidate = build_local_launch(tmp_path, "a1_j2", {
        "AGENT_LANGGRAPH_MULTI_AGENT": "true", "AGENT_PARALLEL_TOOLS": "true",
        "AGENT_RELIABILITY_ENABLED": "true", "AGENT_TOOL_PAYLOAD_COMPACT": "false",
        "VECTOR_SEARCH_EXACT": "true", "TABLE_RERANK_REPRESENTATION": "whole_table",
        "TABLE_REQUIRED_FACTS_ENABLED": "false", "TABLE_QUERY_ROWS_ENABLED": "false",
        "TABLE_QUERY_ROWS_MAX_CONTEXT_CHARS": "1",
    })
    assert candidate.environment["AGENT_LANGGRAPH_MULTI_AGENT"] == "false"
    assert candidate.environment["AGENT_PARALLEL_TOOLS"] == "false"
    assert candidate.environment["AGENT_RELIABILITY_ENABLED"] == "false"
    assert candidate.environment["AGENT_TOOL_PAYLOAD_COMPACT"] == "true"
    assert candidate.environment["VECTOR_SEARCH_EXACT"] == "false"
    assert candidate.environment["TABLE_RERANK_REPRESENTATION"] == "current"
    assert candidate.environment["TABLE_REQUIRED_FACTS_ENABLED"] == "true"
    assert candidate.environment["TABLE_QUERY_ROWS_ENABLED"] == "true"
    assert candidate.environment["TABLE_QUERY_ROWS_MAX_CONTEXT_CHARS"] == "20000"
    assert candidate.version == "local-20261216-a1-j2-v1"
    for profile in ("reliable", "baseline"):
        historical = build_local_launch(tmp_path, profile, {})
        assert historical.version == "local-20261208-v1"
        for name in ("MEMORY_DB_PATH", "AGENT_LANGGRAPH_CHECKPOINT_PATH", "QUERY_CACHE_DB",
                     "OBSERVABILITY_LOG_DIR"):
            assert candidate.environment[name] != historical.environment[name]
    assert build_local_launch(tmp_path, inherited={}).profile == "reliable"
    assert not candidate.state_dir.exists()


def test_launcher_accepts_candidate_without_starting_services(monkeypatch) -> None:
    import sys
    from scripts import local_app

    monkeypatch.setattr(sys, "argv", ["local_app", "check", "--profile", "a1_j2"])
    seen = []

    def check(launch) -> dict:
        seen.append(launch.profile)
        return {"ready": True}

    monkeypatch.setattr(local_app, "preflight", check)
    assert local_app.main() == 0
    assert seen == ["a1_j2"]
