"""检索路线预检的离线隔离、原表绑定与证据预算回归。"""

from collections import Counter
from pathlib import Path
import socket
from typing import Any

import pytest

from core.structure_probe import (
    ReportScopeResolver,
    ScopedLexicalRetriever,
    build_probe_records,
    fuse_rankings,
    lexical_subqueries,
    project_table,
    question_body,
    shared_evidence,
    text_sha256,
)
from eval.retrieval.retrieval_routes import (
    audit_lexical_probe,
    cell_matches_value,
    deny_network,
    file_hash,
    load_runtime,
    read_json,
    run_lexical_probe,
    table_bindings_for_review,
    verified_path,
    write_json,
)
from eval.runner import build_parser


HTML = (
    '<table><tr><th>公司</th><th>期间</th><th>利润</th></tr>'
    '<tr><td rowspan="2">甲药业</td><td>2024</td><td>2</td></tr>'
    '<tr><td>2025</td><td>4</td></tr></table>'
)


def make_source(identifier: str = "DOC_A", title: str = "甲报告", content: str = HTML) -> dict[str, Any]:
    """构造不依赖真实数据的完整报告。"""
    return {"document_id": identifier, "title": title, "source": title + ".md", "content": content}


@pytest.fixture
def frozen_bundle(tmp_path: Path) -> tuple[Path, Path, Path]:
    """构造公开输入与评分参考分离、带摘要的微型协议。"""
    stage = tmp_path / "S1"
    runtime = stage / "runtime"
    corpus_dir = runtime / "corpus"
    corpus_dir.mkdir(parents=True)
    review_dir = stage / "review_only"
    review_dir.mkdir()
    documents = []
    for identifier, title in (("DOC_A", "甲报告"), ("DOC_B", "乙报告")):
        path = corpus_dir / (title + ".md")
        path.write_text("表1：利润\n" + HTML, encoding="utf-8")
        documents.append({
            "document_id": identifier, "title": title,
            "text": {"path": str(path.relative_to(tmp_path)), "sha256": file_hash(path)},
            "pdf": {"sha256": identifier + "_pdf"},
        })
    corpus_path = runtime / "corpus_manifest.json"
    write_json(corpus_path, {"n_documents": 2, "documents": documents})
    tasks_path = runtime / "tasks.json"
    write_json(tasks_path, {"tasks": [
        {"task_id": "TASK_A", "turns": [{"question": "《甲报告》甲药业2024利润多少？", "mode": "agent"}]},
        {"task_id": "TASK_B", "turns": [{"question": "《乙报告》甲药业利润多少？", "mode": "agent"}]},
    ]})
    reference_path = review_dir / "reference.json"
    write_json(reference_path, {"items": [{
        "task_id": "TASK_A", "slice": "T",
        "facts": [{
            "fact_id": "F1", "entity": "甲药业", "metric": "利润",
            "value": "2", "unit": "", "support": [{"source_sha256": "DOC_A_pdf"}],
        }],
    }]})
    protocol_path = stage / "protocol.json"
    write_json(protocol_path, {
        "task_count": 2, "groups": {"T": {"tasks": ["TASK_A"]}},
        **{
            key: {"path": str(path.relative_to(tmp_path)), "sha256": file_hash(path)}
            for key, path in (("tasks", tasks_path), ("corpus", corpus_path), ("references", reference_path))
        },
    })
    return protocol_path, reference_path, tmp_path / "S2" / "probe"


def test_index_keeps_original_offsets_spans_and_distinct_sources() -> None:
    content = "表1：结构\n" + HTML + "\n\n| 公司 | 利润 |\n| --- | --- |\n| 乙药业 | 9 |\n"
    sources = [make_source(content=content), make_source("DOC_B", "乙报告", content)]
    flat, tables = build_probe_records(sources)
    assert len(tables) == 4
    assert len({table["id"] for table in tables}) == 4
    for table in tables:
        payload = table["payload"]
        raw = content[payload["source_char_start"]:payload["source_char_end"]]
        assert text_sha256(raw) == payload["table_text_sha256"]
    html_table = tables[0]["payload"]
    assert html_table["merged_cells"] == [{"row": 0, "col": 0, "rowspan": 2, "colspan": 1}]
    assert html_table["rows"][1] == ["甲药业", "2025", "4"]
    assert any(item["payload"].get("bound_table_id") == tables[0]["id"] for item in flat)


def test_repeated_table_rows_are_not_assigned_to_arbitrary_parent() -> None:
    flat, tables = build_probe_records([make_source(content=HTML + "\n\n" + HTML)])
    assert len(tables) == 2
    assert tables[0]["payload"]["source_char_start"] != tables[1]["payload"]["source_char_start"]
    assert all("bound_table_id" not in item["payload"] for item in flat)


def test_scoped_retrieval_respects_only_original_explicit_report() -> None:
    flat, _ = build_probe_records([make_source(), make_source("DOC_B", "乙报告")])
    retriever = ScopedLexicalRetriever(flat)
    results = retriever.retrieve("《甲报告》甲药业利润", top_k=5)
    assert results
    assert {item["payload"]["document_id"] for item in results} == {"DOC_A"}
    assert retriever.retrieve("《不存在报告》甲药业利润") == []
    with pytest.raises(ValueError, match="filter|scope"):
        retriever.retrieve("甲药业", query_filter={"answer": "2"})
    with pytest.raises(ValueError, match="positive"):
        retriever.retrieve("甲药业", top_k=0)


def test_projection_preserves_headers_sections_and_escapes_cells() -> None:
    _, tables = build_probe_records([make_source()])
    payload = {
        **tables[0]["payload"], "headers": ["项目", "值|口径"],
        "rows": [["分节", ""], ["目标", "1|2"], ["其他", "3"]],
        "section_rows": [0], "sub_header_rows": [],
    }
    projected = project_table(payload, "目标", max_rows=1)
    assert projected["selected_row_indices"] == [0, 1]
    assert "| 项目 | 值\\|口径 |" in projected["content"]
    assert "| 目标 | 1\\|2 |" in projected["content"]
    assert "| --- | --- |" in projected["content"]
    assert projected["table_bindings"] == [payload["table_text_sha256"]]
    assert projected["whole_table_returned"] is False


def test_row_and_table_candidates_share_identical_parent_projection() -> None:
    sources = [make_source()]
    flat, tables = build_probe_records(sources)
    row = next(item for item in flat if item["payload"].get("bound_table_id"))
    legacy = shared_evidence("《甲报告》甲药业利润", [row], sources, tables)
    structured = shared_evidence("《甲报告》甲药业利润", tables, sources, tables)
    assert legacy["items"][0]["payload"]["content"] == structured["items"][0]["payload"]["content"]
    assert legacy["items"][0]["payload"]["table_bindings"] == structured["items"][0]["payload"]["table_bindings"]


def test_specialized_parent_restore_applies_to_both_candidate_types(monkeypatch: pytest.MonkeyPatch) -> None:
    sources = [make_source()]
    flat, tables = build_probe_records(sources)
    row = next(item for item in flat if item["payload"].get("bound_table_id"))
    monkeypatch.setattr("core.structure_probe.is_weekly_question", lambda question: True)
    monkeypatch.setattr("core.structure_probe.recover_weekly_parent", lambda *args, **kwargs: {
        "content": "已命中原报告的共同恢复",
        "binding": {"method": "same_shared_restore", "table_text_sha256": "same-original"},
    })
    for candidates in ([row], tables):
        evidence = shared_evidence("《甲报告》甲药业涨跌幅", candidates, sources, tables)
        assert evidence["items"][0]["payload"]["content"] == "已命中原报告的共同恢复"
        assert evidence["items"][0]["payload"]["table_bindings"] == ["same-original"]


def test_budget_skips_whole_items_and_caps_per_source_and_total() -> None:
    candidates = [
        {"id": str(index), "payload": {
            "document_id": "DOC_" + str(index // 3),
            "content": "甲" * (100 if index == 0 else index),
        }} for index in range(1, 31)
    ]
    oversized = {"id": "oversize", "payload": {"document_id": "DOC_0", "content": "甲" * 100}}
    result = shared_evidence("利润", [oversized, *candidates], [], [], byte_budget=500)
    assert result["utf8_bytes_upper_bound"] == sum(
        len(item["payload"]["content"].encode("utf-8")) for item in result["items"]
    )
    assert result["utf8_bytes_upper_bound"] <= 500
    assert max(Counter(item["payload"]["document_id"] for item in result["items"]).values()) <= 2
    assert len(result["items"]) <= 10
    tiny = shared_evidence("利润", [oversized, candidates[0]], [], [], byte_budget=4)
    assert tiny["items"][0]["payload"]["content"] == "甲"
    assert tiny["skipped"][0]["candidate_id"] == "oversize"
    assert tiny["token_count"] is None


def test_query_split_and_rrf_do_not_introduce_reference_text() -> None:
    question = "《甲报告》与《乙报告》比较甲药业利润，说明期间；给出差值。"
    queries = lexical_subqueries(question)
    assert queries[0] == question
    assert len(queries) == 3
    assert "《甲报告》" in queries[1] and "《乙报告》" in queries[2]
    candidates = [{"id": str(index), "score": 1000, "payload": {}} for index in range(60)]
    fused = fuse_rankings([candidates, list(reversed(candidates))], limit=50)
    assert len(fused) == len({item["id"] for item in fused}) == 50
    assert candidates[0]["score"] == 1000


def test_network_is_blocked_and_socket_functions_are_restored() -> None:
    original = socket.create_connection
    with deny_network() as attempts:
        with pytest.raises(RuntimeError, match="forbids_network"):
            socket.create_connection(("example.invalid", 443))
        with pytest.raises(RuntimeError, match="forbids_network"):
            socket.getaddrinfo("example.invalid", 443)
        assert len(attempts) == 2
    assert socket.create_connection is original


def test_runtime_does_not_read_review_material(frozen_bundle: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    protocol_path, reference_path, _ = frozen_bundle
    read_text = Path.read_text

    def guarded_read(path: Path, *args: Any, **kwargs: Any) -> str:
        assert path != reference_path
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read)
    _, tasks, sources = load_runtime(protocol_path, protocol_path.parent.parent)
    assert len(tasks) == len(sources) == 2


@pytest.mark.parametrize("location", ["../review_only/secret.json", "../../outside.md"])
def test_paths_cannot_escape_runtime(tmp_path: Path, location: str) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    with pytest.raises(ValueError, match="outside_frozen_runtime"):
        verified_path({"path": location, "sha256": "unused"}, runtime, runtime)


def test_changed_source_hash_is_rejected(frozen_bundle: tuple[Path, Path, Path]) -> None:
    protocol_path, _, _ = frozen_bundle
    source = protocol_path.parent / "runtime" / "corpus" / "甲报告.md"
    source.write_text("modified", encoding="utf-8")
    with pytest.raises(ValueError, match="hash_changed"):
        load_runtime(protocol_path, protocol_path.parent.parent)


def test_answer_fields_cannot_be_injected_into_public_tasks(frozen_bundle: tuple[Path, Path, Path]) -> None:
    import json

    protocol_path, _, _ = frozen_bundle
    task_path = protocol_path.parent / "runtime" / "tasks.json"
    tasks = read_json(task_path)
    tasks["tasks"][0]["answer"] = "2"
    task_path.write_text(json.dumps(tasks), encoding="utf-8")
    protocol = read_json(protocol_path)
    protocol["tasks"]["sha256"] = file_hash(task_path)
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(ValueError, match="public_single_turn"):
        load_runtime(protocol_path, protocol_path.parent.parent)


@pytest.mark.parametrize(
    ("cell", "value", "unit", "expected"),
    [("2周", "2", "周", True), ("12周", "2", "周", False),
     ("(18.50%)", "-18.50", "%", True), ("18.50%", "-18.50", "%", False),
     ("2.0", "2", "", False), ("18.66", "18.66", "倍", True)],
)
def test_original_cell_value_matching_is_conservative(cell: str, value: str, unit: str, expected: bool) -> None:
    assert cell_matches_value(cell, {"value": value, "unit": unit}) is expected


def test_audit_retains_ambiguity_and_excludes_derived_values() -> None:
    _, tables = build_probe_records([make_source(content=HTML + "\n\n" + HTML)])
    facts = [
        {"fact_id": "F1", "entity": "甲药业", "metric": "利润", "value": "2", "unit": "",
         "support": [{"source_sha256": "pdf"}]},
        {"fact_id": "F2", "entity": "甲药业", "metric": "前项减后项", "value": "99",
         "support": [{"source_sha256": "pdf"}]},
    ]
    result = table_bindings_for_review(
        [{"task_id": "TASK_A", "slice": "T", "facts": facts}],
        tables, {"documents": [{"document_id": "DOC_A", "pdf": {"sha256": "pdf"}}]},
    )
    assert len(result[0]["facts"]) == 1
    assert len(result[0]["facts"][0]["candidates"]) == 2
    assert "pending_semantic_review" in result[0]["status"]


def test_probe_and_independent_audit_use_only_frozen_inputs(frozen_bundle: tuple[Path, Path, Path]) -> None:
    protocol_path, reference_path, output = frozen_bundle
    root = protocol_path.parent.parent
    summary = run_lexical_probe(protocol_path, output, root)
    assert summary["model_calls"] == summary["database_calls"] == summary["network_attempts"] == 0
    assert Counter(record["group"] for record in summary["records"]) == {"LEX0": 2, "LEXQ": 2, "LEXT": 1}
    audit = audit_lexical_probe(output, reference_path, root)
    assert len(audit["rows"]) == 3
    assert all(row["mapping_available"] for row in audit["rows"])
    assert {candidate["document_id"] for candidate in audit["bindings"][0]["facts"][0]["candidates"]} == {"DOC_A"}
    assert audit["original_source_offsets_and_raw_hashes_verified"] is True
    with pytest.raises(FileExistsError, match="new_output"):
        run_lexical_probe(protocol_path, output, root)


def test_audit_rejects_modified_result(frozen_bundle: tuple[Path, Path, Path]) -> None:
    protocol_path, reference_path, output = frozen_bundle
    root = protocol_path.parent.parent
    summary = run_lexical_probe(protocol_path, output, root)
    (output / summary["records"][0]["path"]).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="result_changed"):
        audit_lexical_probe(output, reference_path, root)


def test_cli_requires_distinct_probe_and_audit_inputs() -> None:
    parser = build_parser()
    probe = parser.parse_args(["retrieval-routes", "probe", "--protocol", "p.json", "--out-dir", "out"])
    audit = parser.parse_args(["retrieval-routes", "audit", "--run-dir", "out", "--reference", "gold.json"])
    assert probe.action == "probe" and not hasattr(probe, "reference")
    assert audit.action == "audit" and not hasattr(audit, "protocol")


def test_unique_main_title_alias_is_derived_from_corpus() -> None:
    sources = [make_source(title="2025医疗报告：全球及中国趋势")]
    flat, tables = build_probe_records(sources)
    for records in (flat, tables):
        retriever = ScopedLexicalRetriever(records, sources)
        scope = retriever.scope.resolve("《2025医疗报告》甲药业利润")
        assert scope["document_ids"] == ["DOC_A"]
        assert scope["resolutions"][0]["method"] == "unique_main_title_alias"
        assert retriever.retrieve("《2025医疗报告》甲药业利润")
        assert retriever.retrieve("《2024医疗报告》甲药业利润") == []
        assert retriever.retrieve("《医疗报告》甲药业利润") == []


def test_main_title_ambiguity_uses_full_corpus_even_when_index_is_partial() -> None:
    sources = [
        make_source(title="2025医疗报告：全球趋势"),
        make_source("DOC_B", "2025医疗报告：中国趋势", "只有正文，没有表格。"),
    ]
    _, tables = build_probe_records(sources)
    retriever = ScopedLexicalRetriever(tables, sources)
    scope = retriever.scope.resolve("《2025医疗报告》甲药业利润")
    assert scope["complete"] is False
    assert scope["resolutions"][0]["status"] == "ambiguous"
    assert retriever.retrieve("《2025医疗报告》甲药业利润") == []
    assert retriever.retrieve("《2025医疗报告：全球趋势》甲药业利润")


def test_exact_title_precedes_alias_and_missing_report_does_not_expand_scope() -> None:
    resolver = ReportScopeResolver([
        make_source(title="2025医疗报告"), make_source("DOC_B", "2025医疗报告：中国趋势"),
    ])
    exact = resolver.resolve("《2025医疗报告》利润")
    assert exact["document_ids"] == ["DOC_A"]
    assert exact["resolutions"][0]["method"] == "exact"
    partial = resolver.resolve("比较《2025医疗报告》和《不存在报告》")
    assert partial["complete"] is False and partial["document_ids"] == []


def test_report_titles_do_not_enter_content_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    sources = [make_source()]
    flat, _ = build_probe_records(sources)
    retriever = ScopedLexicalRetriever(flat, sources)
    actual_queries = []

    def capture(query: str, **kwargs: Any) -> list[dict[str, Any]]:
        actual_queries.append(query)
        return []

    monkeypatch.setattr(retriever.index, "retrieve", capture)
    question = "依据《甲报告》，甲药业的2024利润？"
    retriever.retrieve(question)
    assert actual_queries == [question_body(question)]
    assert "甲报告" not in actual_queries[0]
    assert "2024" in actual_queries[0]


def test_relevance_selection_happens_before_source_quota_for_all_candidate_types() -> None:
    sources = [make_source()]
    flat, tables = build_probe_records(sources)
    row = next(item for item in flat if item["payload"].get("bound_table_id"))
    distractions = [
        {"id": f"text_{index}", "payload": {
            "document_id": "DOC_A", "source": "甲报告.md", "content": content,
        }} for index, content in enumerate(("行业背景介绍", "政策风险提示"))
    ]
    for target in (row, tables[0]):
        result = shared_evidence("《甲报告》甲药业利润", [*distractions, target], sources, tables)
        assert result["items"][0]["candidate_id"] == target["id"]
        assert result["items"][0]["retrieval_rank"] == 3
        assert result["items"][0]["selection_score"] > 0
        assert len(result["items"]) == 2
        assert any(item["reason"] == "source_quota_after_relevance_selection" for item in result["skipped"])


def test_alias_is_used_for_shared_parent_restore_without_broadening_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    sources = [make_source(title="年度报告：完整标题"), make_source("DOC_B", "另一个报告")]
    flat, _ = build_probe_records(sources)
    candidate = next(item for item in flat if item["payload"]["document_id"] == "DOC_A")
    outside = next(item for item in flat if item["payload"]["document_id"] == "DOC_B")
    monkeypatch.setattr("core.structure_probe.is_weekly_question", lambda question: True)
    monkeypatch.setattr("core.structure_probe.recover_weekly_parent", lambda *args, **kwargs: {
        "content": "恢复后的甲药业利润",
        "binding": {"method": "same_shared_restore", "table_text_sha256": "same-original"},
    })
    result = shared_evidence("《年度报告》甲药业利润", [outside, candidate], sources, [])
    assert len(result["items"]) == 1
    assert result["items"][0]["payload"]["document_id"] == "DOC_A"
    assert result["items"][0]["payload"]["shared_original_recovery"] == "same_shared_restore"
    assert result["skipped"][0]["reason"] == "outside_resolved_report_scope"


def test_ambiguous_report_yields_no_evidence() -> None:
    sources = [make_source(title="年度报告：第一版"), make_source("DOC_B", "年度报告：第二版")]
    flat, tables = build_probe_records(sources)
    result = shared_evidence("《年度报告》甲药业利润", flat, sources, tables)
    assert result["items"] == []
    assert result["report_scope"]["complete"] is False
    assert result["source_chars_read_for_shared_recovery"] == 0
