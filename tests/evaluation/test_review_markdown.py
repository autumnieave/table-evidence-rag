"""Markdown复核交付的内容保全、链接和覆盖保护。"""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from eval.evidence.evidence_review import REVIEW_HTML
from eval.evidence.evidence_review_view import render_review_html
from eval.evidence.review_markdown import export_markdown_review


def _files(directory: Path) -> dict:
    directory.mkdir()
    data = {
        "version": "fixture", "run_sha256": "run", "dataset_sha256": "gold",
        "reviewer": "已有复核者", "reviewed_at": "2026-12-08",
        "tasks": [{
            "task_id": "HOLD01", "question": "第1轮：利润及期间？",
            "reference": {
                "answerable": True, "facts": [{
                    "entity": "甲", "period": "2025", "metric": "利润", "value": "12",
                    "unit": "万元", "period_type": "actual", "absolute_tolerance": 0.01,
                    "support": [{"locator": "原文PDF物理第3页"}],
                }], "required_relations": ["单季"], "missing_requirements": [],
            },
            "required_items": ["利润与期间"], "answers": [{
                "label": "A", "answer": "利润12万元 [E1]\n\n`[E1]`",
                "http_status": 200, "error_type": None,
                "references": [{
                    "evidence_id": "E1", "paper_path": "报告.pdf", "review_turn": 1,
                    "text": "标题与单位：万元", "markdown": "|利润|\n|---|\n|12|",
                    "parent_markdown": "全表 ![原图](images/one.jpg)",
                }, {"evidence_id": "E2", "text": "未被正文引用"}],
                "materials": [{"material_id": 1, "turn": 1, "text": "候选文本", "relevance": "context"}],
                "provider_messages": [], "required_items_status": ["met"],
                "completion": "partial", "evidence_compliant": True,
                "unsupported_core_claim": False, "notes": "已有人工结论\n第二行",
            }],
        }],
    }
    execution = {
        "run_sha256": "run", "tasks": {"HOLD01": {"A": {"turns": [{
            "turn": 1, "trace_id": "trace", "route": "研报程序作答",
            "explanation": "程序记录不是模型输入", "notes": ["不猜归属"], "model_outputs": [],
            "tools": [{
                "label": "研报工具", "kind": "_run_research", "query": "实际问题",
                "content": "12万元", "contract": {"value": "12"}, "provenance": {
                    "path": "F0_current/原件.json",
                },
            }],
            "model_requests": [{"label": "Agent任务规划", "model": "fixture",
                                "messages": [{"role": "user", "content": "实际规划输入"}]}],
        }]}}},
    }
    for name, content in (("人工复核模板.json", data), ("实际作答材料索引.json", execution)):
        (directory / name).write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    (directory / "集中人工复核.html").write_text(render_review_html(REVIEW_HTML, data, execution), encoding="utf-8")
    return data


def test_markdown_exports_complete_answers_scores_and_separate_evidence_without_mutation(tmp_path: Path) -> None:
    directory, output = tmp_path / "review", tmp_path / "md"
    data = _files(directory)
    original = {path: path.read_bytes() for path in directory.iterdir()}
    result = export_markdown_review(directory, output)
    main = (output / "集中人工复核.md").read_text(encoding="utf-8")
    assert "利润12万元 [〔1〕](核查材料/HOLD01.md#a-source-1)" in main
    assert "`[E1]`" in main
    assert "| completion | 完成度 | partial |" in main
    assert "| evidence_compliant | 回答的引用、来源与数值口径合规 | true |" in main
    assert "required_items_status[1]：met" in main
    assert "material_id=1：context" in main
    assert "已有人工结论\n第二行" in main
    assert "PDF物理第3页" in main
    assert "F0_current" not in main
    evidence = (output / "核查材料/HOLD01.md").read_text(encoding="utf-8")
    assert "正文明确引用的来源（1条）" in evidence
    assert "其他返回材料（1条）" in evidence
    assert "标题与单位：万元" in evidence
    assert "本文件未附图" in evidence and "![" not in evidence
    assert "候选文本" in evidence and "实际规划输入" in evidence
    assert "F0_current" not in evidence
    assert "F0_current" in (output / "技术追溯/HOLD01.md").read_text(encoding="utf-8")
    assert result["answers_gold_and_scores_changed"] is False
    assert result["model_calls"] == 0
    assert all(path.read_bytes() == content for path, content in original.items())
    assert json.loads((directory / "人工复核模板.json").read_text(encoding="utf-8")) == data
    for name in result["files"]:
        assert not (output / name).read_bytes().startswith(b"\xef\xbb\xbf")


def test_markdown_never_overwrites_human_edits_and_rejects_changed_bindings(tmp_path: Path) -> None:
    directory, output = tmp_path / "review", tmp_path / "md"
    _files(directory)
    export_markdown_review(directory, output)
    target = output / "集中人工复核.md"
    target.write_text("人工修改", encoding="utf-8")
    with pytest.raises(ValueError, match="do_not_overwrite_human_scores"):
        export_markdown_review(directory, output)
    assert target.read_text(encoding="utf-8") == "人工修改"
    path = directory / "实际作答材料索引.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["run_sha256"] = "wrong"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="binding_mismatch"):
        export_markdown_review(directory, tmp_path / "other")
    assert not (tmp_path / "other").exists()


def test_markdown_requires_html_payload_to_match_template(tmp_path: Path) -> None:
    directory = tmp_path / "review"
    data = _files(directory)
    changed = deepcopy(data)
    changed["tasks"][0]["answers"][0]["answer"] = "另一版回答"
    (directory / "集中人工复核.html").write_text(render_review_html(REVIEW_HTML, changed), encoding="utf-8")
    with pytest.raises(ValueError, match="html_payload_mismatch"):
        export_markdown_review(directory, tmp_path / "other")
