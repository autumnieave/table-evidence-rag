"""复核展示的来源映射、安全渲染及原件保全回归。"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from eval.evidence.evidence_review import refresh_review
from eval.evidence.evidence_review_view import build_presentation, render_markdown


def _review_data() -> dict:
    return {
        "run_sha256": "fixture", "reviewer": "已复核", "reviewed_at": "2026-12-07",
        "tasks": [{
            "task_id": "HOLD01", "question": "核验利润", "reference": {
                "answerable": True, "facts": [{"fact_id": "F01", "value": "12"}],
                "required_relations": [], "missing_requirements": [],
            },
            "required_items": ["原始评分项"],
            "answers": [{
                "label": "A", "answer": "**利润** [Rabcdef123456-E10]",
                "references": [{"evidence_id": "Rabcdef123456-E1"}, {"evidence_id": "Rabcdef123456-E10"}],
                "required_items_status": ["met"], "completion": "complete",
                "evidence_compliant": True, "unsupported_core_claim": False,
                "notes": "已有人工备注", "materials": [],
            }],
        }],
    }


def test_markdown_maps_exact_ids_without_changing_raw_answers() -> None:
    raw = "**利润12%** [Rabcdef123456-E10] [Rabcdef123456-E1]"
    references = [{"evidence_id": "Rabcdef123456-E1"}, {"evidence_id": "Rabcdef123456-E10"}]
    assert '<a href="#citation-HOLD01-A-2">〔2〕</a>' in render_markdown(raw, references, "HOLD01-A")
    assert '<a href="#citation-HOLD01-B-2">〔2〕</a>' in render_markdown(raw, references, "HOLD01-B")
    assert "<strong>利润12%</strong>" in render_markdown(raw, references, "HOLD01-A")
    assert raw.endswith("[Rabcdef123456-E1]")


def test_markdown_keeps_code_links_and_marks_missing_sources_without_running_html() -> None:
    raw = '`[E1]`\n\n```text\n[E1]\n```\n\n[[E1]](https://example.com) [Rabcdef123456-E9] [7]\n\n<script>alert(1)</script>'
    rendered = render_markdown(raw, [{"evidence_id": "E1"}], "turn")
    assert "<code>[E1]</code>" in rendered and "[E1]</a>" in rendered
    assert "〔来源待核验〕" in rendered and "[7]" in rendered
    assert "#citation-" not in rendered
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered
    assert 'href="javascript:' not in render_markdown("[x](javascript:alert(1))", [], "turn")


def test_presentation_flags_corrupted_reference_and_keeps_existing_scores() -> None:
    data = _review_data()
    data["tasks"][0]["reference"]["required_relations"] = ["不可恢复\ufffd"]
    before = deepcopy(data)
    presentation = build_presentation(data)
    assert presentation["tasks"]["HOLD01"]["encoding_warning"] is True
    assert presentation["tasks"]["HOLD01"]["answers"]["A"]["references"][1]["anchor"] == "citation-HOLD01-A-2"
    assert data == before


def test_source_groups_use_rendered_citations_and_preserve_attached_text() -> None:
    data = _review_data()
    answer = data["tasks"][0]["answers"][0]
    answer["answer"] += "\n\n`[Rabcdef123456-E1]`"
    answer["references"][1].update(markdown="|表|\n|--|\n|12|", text="标题与单位：万元")
    original = deepcopy(data)
    refs = build_presentation(data)["tasks"]["HOLD01"]["answers"]["A"]["references"]
    assert [reference["cited"] for reference in refs] == [False, True]
    assert "标题与单位" in refs[1]["attached_html"]
    assert data == original


def test_source_image_links_are_explanations_without_network_images() -> None:
    rendered = render_markdown("![图片](images/original.jpg)\n\n![remote](https://example.com/a.jpg)", [], "scope")
    assert "<img" not in rendered
    assert rendered.count("原文图片链接，本页未附图") == 2
    assert "images/original.jpg" in rendered


def test_truncated_reference_binds_exact_id_and_turn_to_final_http_slice() -> None:
    data = _review_data()
    reference = data["tasks"][0]["answers"][0]["references"][0]
    reference.update(text="截断", text_total=200, text_truncated=True, review_turn=2)
    identifier = reference["evidence_id"]
    actual = f"说明\n## 参考资料\n[{identifier}0]\n不属于E1\n\n---\n\n[{identifier}]\n完整期间2月5日至14日\n\n## 对话历史\n无"
    turns = [{
        "turn": number, "trace_id": f"trace-{number}", "tools": [],
        "model_requests": [{
            "label": "研报RAG回答生成", "messages": [{"role": "user", "content": text}],
            "provenance": {"path": f"{number}.json", "sha256": str(number)},
        }],
    } for number, text in [(1, actual.replace("完整期间", "另一轮")), (2, actual)]]
    execution = {"tasks": {"HOLD01": {"A": {"turns": turns}}}}
    original = deepcopy(data)
    view = build_presentation(data, execution)["tasks"]["HOLD01"]["answers"]["A"]["references"][0]
    assert view["truncation"] == ["text显示2字符／原记录200字符"]
    assert len(view["supports"]) == 1
    support = view["supports"][0]
    provenance = support["provenance"]
    assert provenance["turn"] == 2 and provenance["trace_id"] == "trace-2"
    assert support["text"] == actual[provenance["char_start"]:provenance["char_end"]]
    assert "完整期间" in support["text"]
    assert "不属于E1" not in support["text"]
    assert "## 对话历史" not in support["text"]
    assert data == original


def test_program_period_support_does_not_claim_full_excerpt_or_model_input() -> None:
    data = _review_data()
    reference = data["tasks"][0]["answers"][0]["references"][0]
    reference.update(text="期间", text_truncated=True, review_turn=1)
    identifier = reference["evidence_id"]
    execution = {"tasks": {"HOLD01": {"A": {"turns": [{
        "turn": 1, "trace_id": "trace", "model_requests": [],
        "tools": [{
            "contract": {
                "version": "weekly_report_facts_v1",
                "facts": [{"evidence_id": identifier + "0", "value": "无关事实"}],
                "period": {"evidence_ids": [identifier], "display": "2月5日至14日"},
            }, "provenance": {"output": {"path": "out.json", "sha256": "out"}},
        }],
    }]}}}}
    support = build_presentation(data, execution)["tasks"]["HOLD01"]["answers"]["A"]["references"][0]["supports"][0]
    assert support["kind"] == "program_contract"
    assert "非模型输入，也非全文恢复" in support["label"]
    assert support["record"]["matching_records"] == [{"evidence_ids": [identifier], "display": "2月5日至14日"}]
    assert "无关事实" not in json.dumps(support, ensure_ascii=False)


def test_truncated_reference_without_bound_record_is_not_filled_from_parent() -> None:
    data = _review_data()
    data["tasks"][0]["answers"][0]["references"][0].update(
        text="截断", text_truncated=True, parent_markdown="扩展父表",
    )
    view = build_presentation(data)["tasks"]["HOLD01"]["answers"]["A"]["references"][0]
    assert view["supports"] == []
    assert "扩展父表" in view["parent_html"]


def test_refresh_archives_previous_view_and_preserves_all_raw_files(tmp_path: Path) -> None:
    data = _review_data()
    template = tmp_path / "人工复核模板.json"
    template.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "集中人工复核.html").write_text("OLD_VIEW", encoding="utf-8")
    (tmp_path / "解盲映射_评分后查看.json").write_text('{"original":true}', encoding="utf-8")
    (tmp_path / "manifest.json").write_text('{"files":[]}', encoding="utf-8")
    before = {path.name: path.read_bytes() for path in (template, tmp_path / "解盲映射_评分后查看.json")}
    result = refresh_review(tmp_path)
    assert result["model_calls"] == 0 and result["encoding_warning_tasks"] == []
    assert (tmp_path / result["previous_presentation"] / "集中人工复核.html").read_text(encoding="utf-8") == "OLD_VIEW"
    assert (tmp_path / result["previous_presentation"] / "manifest.json").read_text(encoding="utf-8") == '{"files":[]}'
    for name, original in before.items():
        assert (tmp_path / name).read_bytes() == original
    html = (tmp_path / "集中人工复核.html").read_text(encoding="utf-8")
    assert "__PAYLOAD__" not in html and "__VIEW__" not in html
    assert json.loads(template.read_text(encoding="utf-8")) == data
