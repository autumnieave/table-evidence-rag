"""本机回放的原件保护、会话隔离与零模型调用约束。"""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.delivery.local_delivery import CASES, SavedAnswerPipeline, load_replay, prepare_delivery
from eval.pipeline.pipeline_benchmark import read_json, write_json
from eval.benchmark_assets import file_sha256
from eval.delivery.local_clarification import load_clarification, prepare_clarification


@pytest.fixture
def comparison(tmp_path: Path) -> Path:
    """提供不含真实语料或服务的最小四任务原件。"""
    source = tmp_path / "comparison"
    tasks = []
    for index, (category, task_id) in enumerate(CASES):
        questions = [f"原问题{task_id}"]
        if category == "multi_turn":
            questions.append("还是这家公司，与前一年比较？")
        tasks.append({"task_id": task_id, "turns": questions})
        write_json(source / f"03_批准执行/F0_F1_real/tasks/{index}_{task_id}_F1_reliability.json", {
            "task_id": task_id, "arm": "F1_reliability", "remaining_turns_not_attempted": 0,
            "turns": [{"request": {"question": question}, "http_status": 200, "error_type": None,
                       "response": {"content": f"原回答{number}", "references": [{"text": "原表"}]}}
                      for number, question in enumerate(questions)],
        })
    write_json(source / "01_冻结准备/运行资格草案.json", {
        "public_tasks": tasks, "arms": {"F1_reliability": {"AGENT_RELIABILITY_ENABLED": True}},
    })
    write_json(source / "06_人评收口/双组人评与逐题增退.json", {
        "all_main_scores_complete": True, "candidate": "F1_reliability",
    })
    return source


def test_delivery_freezes_original_responses_without_paid_authorization(comparison: Path, tmp_path: Path) -> None:
    output = tmp_path / "prepared"
    result = prepare_delivery(comparison, output)
    fixture = load_replay(output)
    assert result["saved_answer_turns"] == 5
    assert result["model_calls"] == 0
    assert result["proposal"]["approved"] is False
    assert result["proposal"]["api_turns"] == 6
    assert fixture["cases"][0]["responses"][0]["content"] == "原回答0"
    with pytest.raises(ValueError, match="output_must_be_new"):
        prepare_delivery(comparison, output)


@pytest.mark.parametrize("target", ["prepared", "original"])
def test_delivery_rejects_changed_saved_answers(
    comparison: Path, tmp_path: Path, target: str,
) -> None:
    output = tmp_path / "prepared"
    prepare_delivery(comparison, output)
    changed = output / "演示任务与历史回答.json" if target == "prepared" else next(
        (comparison / "03_批准执行/F0_F1_real/tasks").glob("*.json")
    )
    changed.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="file_changed"):
        load_replay(output)


def test_replay_isolates_identity_and_never_mutates_saved_response(comparison: Path, tmp_path: Path) -> None:
    output = tmp_path / "prepared"
    prepare_delivery(comparison, output)
    fixture = load_replay(output)
    original = deepcopy(fixture)
    pipeline = SavedAnswerPipeline(fixture, output / "requests.jsonl")
    case = next(case for case in fixture["cases"] if case["category"] == "multi_turn")
    pipeline.agent_query(case["questions"][0], user_id="old")
    result = pipeline.agent_query(case["questions"][1], user_id="old")
    assert result["content"] == "原回答1"
    result["references"][0]["text"] = "不能改原件"
    new_result = pipeline.agent_query(case["questions"][1], user_id="new")
    assert "【离线回放提示】" in new_result["content"]
    assert fixture == original
    with pytest.raises(ValueError, match="仅接受四类"):
        pipeline.agent_query("不在回放中的问题", user_id="new")


def test_delivery_requires_completed_human_review(comparison: Path, tmp_path: Path) -> None:
    path = comparison / "06_人评收口/双组人评与逐题增退.json"
    scores = read_json(path)
    scores["all_main_scores_complete"] = False
    path.write_text(json.dumps(scores, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="completed_candidate_human_review"):
        prepare_delivery(comparison, tmp_path / "prepared")


@pytest.fixture
def clarification_assets(comparison: Path, tmp_path: Path) -> tuple[Path, Path, SimpleNamespace]:
    """构造两轮准备需要的本地原件，旧预算故意保留approved以验证不继承。"""
    root = tmp_path / "root"
    for name in ("src/example.py", ".env", "qa-frontend/.env", "snapshot.json", "source.json"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
    qualification_path = comparison / "01_冻结准备/运行资格草案.json"
    qualification = read_json(qualification_path)
    candidate = {
        "AGENT_PLANNER_BACKEND": "langgraph", "AGENT_LANGGRAPH_MULTI_AGENT": True,
        "AGENT_RELIABILITY_ENABLED": True, "AGENT_CONTRACT_SHADOW": False,
        "ADAPTIVE_EVIDENCE_ENABLED": False, "QUERY_CACHE_ENABLED": False, "SEMANTIC_CACHE_ENABLED": False,
        "FINANCIAL_SOURCE_MANIFEST_PATH": "source.json",
        "FINANCIAL_SOURCE_MANIFEST_SHA256": file_sha256(root / "source.json"),
    }
    question = "还是这家公司，2024年全年同一指标是多少？与刚才那年相比增加或减少多少元？"
    task = next(item for item in qualification["public_tasks"] if item["task_id"] == "HOLD41")
    task["turns"][1] = question
    record_path = next((comparison / "03_批准执行/F0_F1_real/tasks").glob("*_HOLD41_*.json"))
    record = read_json(record_path)
    record["turns"][1]["request"]["question"] = question
    record_path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    qualification.update(
        arms={"F1_reliability": candidate}, sql_snapshot_path="snapshot.json",
        snapshot_sha256=file_sha256(root / "snapshot.json"), implementation_sha256={},
    )
    qualification_path.write_text(json.dumps(qualification, ensure_ascii=False), encoding="utf-8")
    write_json(comparison / "03_批准执行/comparison_budget.json", {"approved": True, "checked_at": "2026-12-08"})
    prepared = comparison / "07_本机交付准备"
    prepare_delivery(comparison, prepared)
    return root, prepared, SimpleNamespace(AGENT_RELIABILITY_ENABLED=False, QUERY_CACHE_ENABLED=True)


def test_clarification_preparation_freezes_new_scope_without_old_authorization(
    clarification_assets: tuple[Path, Path, SimpleNamespace],
) -> None:
    root, prepared, config = clarification_assets
    output = prepared.parent / "10_澄清验收准备"
    result = prepare_clarification(prepared, output, root, config)
    fixture = load_clarification(output)
    assert result["model_calls"] == 0 and result["services_started"] is False
    assert result["proposal"]["approved"] is False and result["proposal"]["api_turns"] == 2
    assert result["proposal"]["max_cost_cny"] == 1 and result["proposal"]["max_provider_requests"] == 30
    assert result["proposal"]["old_budgets_reused"] is False
    assert result["proposal"]["first_turn_provider_calls_allowed"] is False
    assert len(fixture["schedule"]) == 2
    assert len({item["session_group"] for item in fixture["schedule"]}) == 1
    assert all("responses" not in item and "gold" not in item for item in fixture["schedule"])
    assert not (output.parent / "11_澄清真实验收").exists()
    assert result["configuration_difference"]["AGENT_RELIABILITY_ENABLED"] == {
        "ordinary_start": False, "candidate": True,
    }
    with pytest.raises(ValueError, match="output_must_be_new"):
        prepare_clarification(prepared, output, root, config)


@pytest.mark.parametrize("target", ["prepared", "original"])
def test_clarification_preparation_detects_modified_scope_or_source(
    clarification_assets: tuple[Path, Path, SimpleNamespace], target: str,
) -> None:
    root, prepared, config = clarification_assets
    output = prepared.parent / "10_澄清验收准备"
    prepare_clarification(prepared, output, root, config)
    changed = output / "两轮公开请求.json" if target == "prepared" else root / "snapshot.json"
    changed.write_text("{}\nchanged", encoding="utf-8")
    with pytest.raises(ValueError, match="file_changed|input_changed"):
        load_clarification(output)


@pytest.mark.parametrize("change", ["modify", "add"])
def test_clarification_new_source_change_blocks_authorization_before_output(
    clarification_assets: tuple[Path, Path, SimpleNamespace], monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    from eval.delivery import local_delivery_live

    root, prepared, config = clarification_assets
    output = prepared.parent / "10_澄清验收准备"
    prepare_clarification(prepared, output, root, config)
    (root / ("src/example.py" if change == "modify" else "src/new.py")).write_text("changed\n", encoding="utf-8")
    monkeypatch.setattr(local_delivery_live, "ROOT", root)
    execution = prepared.parent / "11_澄清真实验收"
    with pytest.raises(ValueError, match="implementation_changed"):
        local_delivery_live.authorize_delivery(output, execution)
    assert not execution.exists()
