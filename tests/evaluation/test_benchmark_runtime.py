"""评测资格离线回归：冻结数据、评分绑定及实际API身份不能互相冒充。"""

import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from eval.benchmark_assets import file_sha256
from eval.benchmark_runtime import (
    TABLES, qualify_sql_runtime, snapshot_tables, verify_live_snapshot, verify_scoring_binding,
    install_runtime_capture,
)
from eval.pipeline.pipeline_benchmark import PreflightError, preflight, run_ablation, run_current
from types import SimpleNamespace


def test_runtime_capture_preserves_generation_and_tool_execution(tmp_path: Path) -> None:
    generator = Mock()
    generator.generate.return_value = "真实返回"
    planner = SimpleNamespace(_run_financial=Mock(return_value={"content": "查数返回"}))
    pipeline = SimpleNamespace(generator=generator, _get_agent_planner=lambda: planner)
    install_runtime_capture(pipeline, tmp_path)
    assert pipeline.generator.generate(query="公开问题", contexts=["原文"]) == "真实返回"
    assert pipeline._get_agent_planner()._run_financial("公开查数", "user") == {"content": "查数返回"}
    pipeline._get_agent_planner()
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 4
    records = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    assert any(row.get("kwargs", {}).get("contexts") == ["原文"] for row in records)
    assert any(row.get("result") == "真实返回" for row in records)


def test_runtime_capture_records_failure_without_swallowing_it(tmp_path: Path) -> None:
    generator = SimpleNamespace(generate=Mock(side_effect=RuntimeError("upstream")))
    pipeline = SimpleNamespace(generator=generator, _get_agent_planner=Mock())
    install_runtime_capture(pipeline, tmp_path)
    with pytest.raises(RuntimeError, match="upstream"):
        pipeline.generator.generate(query="问题", contexts=[])
    outputs = list(tmp_path.glob("*_output.json"))
    assert json.loads(outputs[0].read_text(encoding="utf-8"))["error_type"] == "RuntimeError"


@pytest.mark.parametrize("positional", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_runtime_capture_preserves_stream_callback_and_original_evidence(
    tmp_path: Path, positional: bool, failure: bool,
) -> None:
    """回调只在业务生成时执行，实际参数、流片段和原始异常不因记录而改变。"""
    contexts = ["原表：2024A收入12.30百万元；2025E收入14.00百万元。"]
    chunks = []
    received = []

    def on_chunk(text: str) -> None:
        chunks.append(text)

    def generate(query: str, materials: list[str], callback: object) -> str:
        received.append((query, materials, callback))
        if failure:
            raise TimeoutError("original_generator_timeout")
        callback("原值12.30百万元")
        return "原值12.30百万元"

    pipeline = SimpleNamespace(
        generator=SimpleNamespace(generate=generate), _get_agent_planner=Mock(),
    )
    install_runtime_capture(pipeline, tmp_path)

    def invoke() -> str:
        if positional:
            return pipeline.generator.generate("公开问题", contexts, on_chunk)
        return pipeline.generator.generate(
            query="公开问题", materials=contexts, callback=on_chunk,
        )

    if failure:
        with pytest.raises(TimeoutError, match="original_generator_timeout"):
            invoke()
    else:
        assert invoke() == "原值12.30百万元"
    assert received == [("公开问题", contexts, on_chunk)]
    assert received[0][1] is contexts and received[0][2] is on_chunk
    assert chunks == ([] if failure else ["原值12.30百万元"])
    inputs = json.loads(next(tmp_path.glob("*_input.json")).read_text(encoding="utf-8"))
    marker = inputs["args"][2] if positional else inputs["kwargs"]["callback"]
    assert marker["capture_type"] == "runtime_callback"
    assert marker["model_evidence"] is False
    assert (inputs["args"][1] if positional else inputs["kwargs"]["materials"]) == contexts
    output = json.loads(next(tmp_path.glob("*_output.json")).read_text(encoding="utf-8"))
    assert output.get("error_type") == "TimeoutError" if failure else output["result"] == chunks[0]


def test_runtime_capture_does_not_stringify_unknown_business_values(tmp_path: Path) -> None:
    generate = Mock()
    pipeline = SimpleNamespace(
        generator=SimpleNamespace(generate=generate), _get_agent_planner=Mock(),
    )
    install_runtime_capture(pipeline, tmp_path)
    with pytest.raises(TypeError, match="not JSON serializable"):
        pipeline.generator.generate(query="公开问题", contexts=[object()])
    generate.assert_not_called()


def test_runtime_capture_preserves_full_rerank_inputs_outputs_and_exceptions(tmp_path: Path) -> None:
    """实际精排结果完整保存，不以最终入选候选重建供应商排序。"""
    original = [{"index": 1, "relevance_score": 0.71}, {"index": 0, "relevance_score": 0.12}]
    ranker = SimpleNamespace(rerank=Mock(return_value=original))
    pipeline = SimpleNamespace(
        generator=SimpleNamespace(generate=Mock()), reranker=ranker,
        _get_agent_planner=Mock(),
    )
    install_runtime_capture(pipeline, tmp_path)
    assert pipeline.reranker.rerank(query="公开问题", documents=["原行", "原表"], top_n=2) is original
    records = [json.loads(path.read_text(encoding="utf-8")) for path in tmp_path.glob("*.json")]
    assert any(row.get("result") == original and row["stage"] == "rag_rerank" for row in records)
    assert any(row.get("kwargs", {}).get("documents") == ["原行", "原表"] for row in records)
    pipeline.reranker.rerank.__wrapped__.side_effect = TimeoutError("原始错误")
    with pytest.raises(TimeoutError):
        pipeline.reranker.rerank(query="另一个问题", documents=[], top_n=2)
    outputs = [json.loads(path.read_text(encoding="utf-8")) for path in tmp_path.glob("*_output.json")]
    assert any(row.get("error_type") == "TimeoutError" for row in outputs)


@pytest.mark.parametrize("failure", [False, True])
def test_runtime_capture_preserves_adaptive_judgment_and_failure(tmp_path: Path, failure: bool) -> None:
    request = {"question": "公开问题", "materials": [{"candidate_id": "C1", "text": "2025年收入12亿元"}]}
    raw = '{"sufficient":false,"selected":[],"missing":["利润"]}'
    judge = Mock(side_effect=TimeoutError("upstream")) if failure else Mock(return_value=raw)
    pipeline = SimpleNamespace(
        generator=SimpleNamespace(generate=Mock()), _get_agent_planner=Mock(),
        _judge_adaptive_evidence=judge,
    )
    install_runtime_capture(pipeline, tmp_path)
    if failure:
        with pytest.raises(TimeoutError):
            pipeline._judge_adaptive_evidence(request, 30)
    else:
        assert pipeline._judge_adaptive_evidence(request, 30) == raw
    judge.assert_called_once_with(request, 30)
    records = [json.loads(path.read_text(encoding="utf-8")) for path in tmp_path.glob("*.json")]
    assert len(records) == 2 and all(row["stage"] == "rag_evidence_judge" for row in records)
    assert any(row.get("args") == [request, 30] for row in records)
    assert any(row.get("error_type") == "TimeoutError" for row in records) if failure else any(
        row.get("result") == raw for row in records
    )


def test_preflight_guard_blocks_paid_calls_before_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    """预检意外触发请求也不能消费供应商预算，本机健康请求仍可访问。"""
    import asyncio
    import requests
    from eval.benchmark_runtime import install_preflight_network_guard

    sent = []

    def dispatch(client: object, request: httpx.Request, **kwargs: object) -> httpx.Response:
        sent.append(str(request.url))
        return httpx.Response(200, request=request)

    monkeypatch.setattr(httpx.Client, "send", dispatch)
    monkeypatch.setattr(httpx.AsyncClient, "send", httpx.AsyncClient.send)
    monkeypatch.setattr(requests.Session, "send", requests.Session.send)
    install_preflight_network_guard()
    with httpx.Client() as client:
        client.get("http://127.0.0.1:18020/health")
        with pytest.raises(RuntimeError, match="external_http"):
            client.post("https://dashscope.aliyuncs.com/test", json={})
    with pytest.raises(RuntimeError, match="external_http"):
        requests.get("https://dashscope.aliyuncs.com/test")

    async def send_paid() -> None:
        async with httpx.AsyncClient() as client:
            await client.post("https://dashscope.aliyuncs.com/test", json={})

    with pytest.raises(RuntimeError, match="external_http"):
        asyncio.run(send_paid())
    assert sent == ["http://127.0.0.1:18020/health"]


def write_json(path: Path, value: dict) -> None:
    """生成隔离的测试参考资产。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    """四表只用虚构公司，测试不连接外部数据库。"""
    path = tmp_path / "four_tables.json"
    write_json(path, {
        table: [{"stock_code": "600000", "report_year": 2025, "report_period": "Q3", "value": "1.00"}]
        for table in TABLES
    })
    return path


@pytest.mark.parametrize("failure", ["writable", "drift", "missing"])
def test_readonly_and_every_table_must_match(
    snapshot: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    """任一表差异、表缺失或可写权限均不能用旧通过记录放行。"""
    probe = {"available": True, "readonly_verified": True, "tables": snapshot_tables(snapshot)}
    if failure == "writable":
        probe["readonly_verified"] = False
    elif failure == "drift":
        probe["tables"]["income_sheet"]["sha256"] = "changed"
    else:
        del probe["tables"]["balance_sheet"]
    inspect = Mock(return_value=probe)
    monkeypatch.setattr("eval.benchmark_runtime.inspect_mysql", inspect)
    assert verify_live_snapshot(Mock(), snapshot)["verified"] is False
    inspect.assert_called_once()


@pytest.mark.parametrize("stale", [False, True])
def test_runtime_proof_and_current_snapshot_both_required(
    snapshot: Path, monkeypatch: pytest.MonkeyPatch, stale: bool,
) -> None:
    """终端核验成功不能替代当前API同进程启动证明。"""
    digest = file_sha256(snapshot)
    monkeypatch.setattr("eval.benchmark_runtime.verify_live_snapshot", Mock(return_value={
        "verified": True, "snapshot_sha256": digest,
    }))
    runtime = {
        "runtime_id": "runtime-a", "startup_verified": True, "url": "http://local",
        "sql_runtime": {"verified": True, "snapshot_sha256": "old" if stale else digest},
    }
    result = qualify_sql_runtime(Mock(), snapshot, runtime, "http://local", {"snapshot_sha256": digest})
    assert result["verified"] is (not stale)
    assert qualify_sql_runtime(Mock(), None, runtime, "http://local", None)["verified"] is False


def make_binding(tmp_path: Path, snapshot: Path) -> tuple[Path, Path]:
    """生成完整绑定，保留一个未解决参考，不把它伪造为人工通过。"""
    dataset = tmp_path / "development.json"
    write_json(dataset, {"items": [], "PRIVATE_GOLD": "never_to_inference"})
    directory = tmp_path / "scoring"
    population = directory / "population.json"
    write_json(population, {"count": 73, "source_sha256": file_sha256(snapshot)})
    rules = directory / "rules.json"
    write_json(rules, {
        "original_inputs_sha256": {dataset.name: file_sha256(dataset)},
        "population": {"file": population.name, "sha256": file_sha256(population)},
    })
    reference = directory / "reference.json"
    write_json(reference, {
        "status": "partial_reference", "DEV11_complete_reference_ready": False,
        "private_facts": ["NEVER_SEND"],
    })
    binding = directory / "binding.json"
    write_json(binding, {
        "version": "scoring_reference_binding_v2_20261129",
        "extends_rules": {"file": rules.name, "sha256": file_sha256(rules)},
        "reference": {"file": reference.name, "sha256": file_sha256(reference)},
        "remaining_reference_gap": {"code": "000423"},
    })
    return binding, dataset


def test_binding_preserves_pending_and_does_not_return_private_facts(
    tmp_path: Path, snapshot: Path,
) -> None:
    """允许采集答案，但不能把未闭合参考说成最终评分就绪。"""
    binding, dataset = make_binding(tmp_path, snapshot)
    result = verify_scoring_binding(binding, dataset, snapshot)
    assert result["complete_reference_ready"] is False
    assert result["automatic_business_scoring"] is False
    assert "NEVER_SEND" not in str(result)


def test_new_reference_cannot_claim_a_different_snapshot_with_valid_file_hashes(
    tmp_path: Path, snapshot: Path,
) -> None:
    binding, dataset = make_binding(tmp_path, snapshot)
    reference = binding.parent / "reference.json"
    data = json.loads(reference.read_text(encoding="utf-8"))
    data["snapshot_sha256"] = "old_snapshot"
    write_json(reference, data)
    record = json.loads(binding.read_text(encoding="utf-8"))
    record["reference"]["sha256"] = file_sha256(reference)
    write_json(binding, record)
    with pytest.raises(ValueError, match="reference_snapshot_mismatch"):
        verify_scoring_binding(binding, dataset, snapshot)


@pytest.mark.parametrize("changed", ["reference", "dataset", "snapshot"])
def test_binding_rejects_changed_files(
    tmp_path: Path, snapshot: Path, changed: str,
) -> None:
    """评分文件、原题或运行快照变更都不能继续用旧版本名。"""
    binding, dataset = make_binding(tmp_path, snapshot)
    target = {
        "reference": binding.parent / "reference.json",
        "dataset": dataset, "snapshot": snapshot,
    }[changed]
    target.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="changed|mismatch|not_bound"):
        verify_scoring_binding(binding, dataset, snapshot)


@pytest.mark.parametrize("identity", ["runtime-a", "another-process"])
def test_agent_preflight_checks_actual_http_runtime(identity: str) -> None:
    """SQL证明齐全仍需真实健康响应属于该API进程。"""
    def handle(request: httpx.Request) -> httpx.Response:
        """健康和缓存端点全部走本地Mock。"""
        data = (
            {"status": "ok", "collection": "research_reports_v3_full"}
            if request.url.path == "/health" else {"exact": None, "semantic": None}
        )
        return httpx.Response(200, json=data, headers={"X-Benchmark-Runtime": identity})

    runtime = {
        "runtime_id": "runtime-a",
        "process_overrides": {"QUERY_CACHE_ENABLED": "false", "SEMANTIC_CACHE_ENABLED": "false"},
    }
    with httpx.Client(base_url="http://local", transport=httpx.MockTransport(handle)) as client:
        result = preflight(
            client, {"collection": "research_reports_v3_full", "reported_points": 57178},
            "current", runtime, tasks=[{"mode": "agent", "split": "development"}],
            sql_qualification={"verified": True},
        )
    assert result["runtime_ready"] is (identity == "runtime-a")


def test_runtime_change_stops_later_turns() -> None:
    """请求过程中服务更换后保留失败，不能继续把另一进程当原配置。"""
    client = Mock()
    client.post.return_value = httpx.Response(
        200, json={"content": "answer"}, headers={"X-Benchmark-Runtime": "different"},
    )
    task = {"task_id": "DEV09", "mode": "agent", "category": "sql", "turns": ["first", "next"]}
    result = run_current(task, client, "run", "expected")
    assert result["turns"][0]["error_type"] == "UnexpectedRuntime"
    assert result["remaining_turns_not_attempted"] == 1
    assert result["business_success"] is None
    client.post.assert_called_once()


def test_agent_task_cannot_be_relabelled_as_rag_ablation() -> None:
    """SQL资格通过也不能把原Agent任务偷偷换成纯检索实验。"""
    task = {
        "task_id": "DEV07", "mode": "agent",
        "category": "cross_period_or_table", "turns": ["question"],
    }
    with pytest.raises(PreflightError, match="ablation_requires"):
        run_ablation(Mock(), task, "R0", Mock())
