"""真实输入离线回放的来源与无供应商分数边界。"""

import argparse
import hashlib
import json
from pathlib import Path

import pytest

from eval.evidence.evidence_selection_audit import audit_saved_inputs, cmd_evidence_selection_audit


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def test_saved_inputs_replay_preserves_files_and_never_invents_rerank_scores(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "合成估值.md"
    source.write_text(
        "<table><tr><td>板块</td><td>2025PE</td><td>2026PE</td></tr>"
        "<tr><td>合成甲</td><td>20.04</td><td>17.41</td></tr></table>", encoding="utf-8",
    )
    prefix = "【报告：合成估值.md】\n"
    documents = [prefix + "# 免责声明\n本报告仅供参考。", prefix + "板块: 合成甲; 2025PE: 20.04; 2026PE: 17.41"]
    query = "《合成估值》合成甲2025PE与2026PE分别多少？"
    run_dir = tmp_path / "run"
    request = run_dir / "C0/capture/provider_requests/request.json"
    _write(request, {
        "model": "qwen3-rerank",
        "request_json": {"input": {"query": query, "documents": documents}},
    })
    _write(run_dir / "供应商调用离线关联.json", {"items": [{
        "task_id": "CASE01", "arm": "C0",
        "request_path": "C0/capture/provider_requests/request.json",
        "turn_trace_id": "trace", "association_method": "serial_process_request_time_window",
    }]})
    _write(run_dir / "C0/capture/generation_input.json", {
        "call_id": "generation", "stage": "rag_generation", "trace_id": "trace",
        "kwargs": {"query": query, "contexts": ["[E1]\n" + documents[0]]},
    })
    before = hashlib.sha256(request.read_bytes()).hexdigest()
    result = audit_saved_inputs(run_dir, corpus, ["CASE01"])
    assert result["summary"]["restored_candidates"] == 1
    assert result["summary"]["all_original_rows_preserved"]
    replay = result["items"][0]["selection_replay"]
    assert replay["before_indices"] == [0] and replay["after_indices"] == [1]
    assert replay["after_selection"][0]["relevance_score"] is None
    assert "2026PE" in result["items"][0]["candidates"][1]["content"]
    assert hashlib.sha256(request.read_bytes()).hexdigest() == before
    with pytest.raises(ValueError, match="missing"):
        audit_saved_inputs(run_dir, corpus, ["UNKNOWN"])


def test_audit_refuses_to_overwrite_original_run_directory(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(ValueError, match="separate"):
        cmd_evidence_selection_audit(argparse.Namespace(
            run_dir=str(run_dir), out_dir=str(run_dir / "audit"),
            corpus_root=str(tmp_path), only=["CASE01"],
        ))
