"""两份既有财报的无网络抽取验收准备，不执行模型或数据库写入。"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from datetime import datetime
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Sequence
from unittest.mock import patch
from zoneinfo import ZoneInfo

from eval.foundation.foundation_trace import file_hash, read_record, write_record


REPORTS = (
    ("600129_2025_Q3", "第三季度报告"),
    ("600436_2024_Q1", "第一季度报告"),
)
SHEETS = ("资产负债表", "利润表", "现金流量表", "核心业绩指标表")


def placeholder_response(fields: Sequence[str]) -> str:
    """构造显式空值的离线接线占位，绝不伪造模型抽取结果或真实数值。"""
    return json.dumps({
        **{field: None for field in fields},
        "extraction_notes": "离线请求捕获占位；不是模型结果，不用于验收通过或入库。",
    }, ensure_ascii=False)


def bounded_request(payload: dict[str, Any], title_model: str) -> dict[str, Any]:
    """为原先未限输出的标题请求提出512Token执行上限，不发送请求。"""
    result = dict(payload)
    if result.get("model") == title_model:
        if "max_tokens" in result and result["max_tokens"] != 512:
            raise ValueError("unexpected_title_token_limit")
        result["max_tokens"] = 512
    if type(result.get("max_tokens")) is not int or result["max_tokens"] <= 0:
        raise ValueError("extraction_explicit_output_limit_required")
    if not isinstance(result.get("messages"), list) or result.get("stream") is True:
        raise ValueError("extraction_nonstream_messages_required")
    return result


class ExtractionPreview:
    """捕获原入口实际构造的请求，只用空占位继续离线接线。"""

    def __init__(self, schemas: list[list[str]], title_model: str, extraction_model: str) -> None:
        self.schemas = schemas
        self.title_model = title_model
        self.extraction_model = extraction_model
        self.report_id = ""
        self.requests: list[dict[str, Any]] = []
        self.generated_in_report = 0

    def create(self, **payload: Any) -> SimpleNamespace:
        """返回显式合成占位，候选标题暂设true只为捕获该固定分支。"""
        if len(self.requests) >= 64:
            raise ValueError("extraction_preview_candidate_limit")
        model = payload.get("model")
        if model == self.title_model:
            stage, sheet = "title_candidate", None
            content = '{"is_title":true,"extraction":"仅离线候选分支占位，不是模型判断。"}'
        elif model == self.extraction_model and self.generated_in_report < len(self.schemas):
            sheet = SHEETS[self.generated_in_report]
            stage = "field_extraction"
            content = placeholder_response(self.schemas[self.generated_in_report])
            self.generated_in_report += 1
        else:
            raise ValueError("unexpected_extraction_preview_call")
        self.requests.append({
            "request_id": f"{self.report_id}-{len(self.requests) + 1:02d}",
            "report_id": self.report_id, "stage": stage, "sheet": sheet,
            "original_payload": payload,
            "execution_payload_proposal": bounded_request(payload, self.title_model),
            "synthetic_response_used_only_for_preview": True,
        })
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    def client(self, **kwargs: Any) -> SimpleNamespace:
        """忽略客户端凭据，仅返回内存捕获器，凭据不进入记录。"""
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.create)))


def prepare_extraction_acceptance(root: Path, review_dir: Path, output: Path) -> dict[str, Any]:
    """读取两份原PDF并捕获入口请求，网络和数据库连接均硬阻断。

    返回固定候选路径准备结果。标题true及字段null均为Mock占位，
    真实标题判断改变路径时必须停止并另行登记，不擅自续造新请求。
    """
    root, review_dir, output = root.resolve(), review_dir.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(review_dir) or review_dir.is_relative_to(output):
        raise ValueError("extraction_preview_output_must_be_new_and_separate")
    reviews = []
    for report_id, pdf_type in REPORTS:
        review_path = review_dir / f"{report_id}.json"
        review = read_record(review_path)
        source = (root / review["source_path"]).resolve()
        if not source.is_relative_to(root) or file_hash(source) != review["source_sha256"]:
            raise ValueError("extraction_pdf_binding_changed")
        if review.get("key") != report_id.split("_"):
            recorded_key = [str(value) for value in review.get("key", [])]
            if recorded_key != report_id.split("_"):
                raise ValueError("extraction_report_identity_mismatch")
        reviews.append((report_id, pdf_type, source, review_path, review))
    entry_path = root / "src/tools/data_scripts/pdf处理+校验入库.py"
    spec = importlib.util.spec_from_file_location("foundation_extraction_preview_entry", entry_path)
    if spec is None or spec.loader is None:
        raise ValueError("extraction_entrypoint_not_loadable")
    output.mkdir(parents=True)
    requests_dir = output / "runtime_requests"
    requests_dir.mkdir()
    source_hashes = {str(entry_path): file_hash(entry_path)}
    with (output / "offline_entrypoint_log.txt").open("x", encoding="utf-8", newline="\n") as log:
        with ExitStack() as stack, redirect_stdout(log):
            for target in ("socket.socket.connect", "socket.create_connection", "pymysql.connect"):
                stack.enter_context(patch(target, side_effect=RuntimeError("offline_extraction_external_access_forbidden")))
            entry = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(entry)
            import pandas as pd

            rules_path = root / entry.FIELDS_XLSX
            source_hashes[str(rules_path)] = file_hash(rules_path)
            rules = [pd.read_excel(rules_path, sheet_name=sheet) for sheet in SHEETS]
            schemas = [rule["字段名称"].dropna().tolist() for rule in rules]
            preview = ExtractionPreview(schemas, entry.AI_MODEL_TITLE, entry.AI_MODEL_EXTRACT)
            stack.enter_context(patch.object(entry, "OpenAI", preview.client))
            for report_id, pdf_type, source, review_path, review in reviews:
                preview.report_id = report_id
                preview.generated_in_report = 0
                stock_code = report_id.split("_")[0]
                entry.process_table(list(SHEETS[:3]), pdf_type, str(source), rules, stock_code, entry.CODE2NAME[stock_code])
                if preview.generated_in_report != 4:
                    raise ValueError("extraction_preview_four_tables_required")
                source_hashes[str(source)] = file_hash(source)
                source_hashes[str(review_path)] = file_hash(review_path)
            for relative in ("src/prompts/extraction.py", "src/tools/financial_extraction.py"):
                source_hashes[str(root / relative)] = file_hash(root / relative)
    for request in preview.requests:
        write_record(requests_dir / f"{request['request_id']}.json", request)
    summary = {
        "version": "foundation_two_report_extraction_preview_v1",
        "recorded_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "status": "offline_requests_prepared_not_real_extraction",
        "reports": [{"report_id": item[0], "source_path": str(item[2]), "source_sha256": file_hash(item[2])} for item in reviews],
        "request_counts": dict(Counter(request["stage"] for request in preview.requests)),
        "model_counts": dict(Counter(request["original_payload"]["model"] for request in preview.requests)),
        "request_count": len(preview.requests), "source_files_sha256": source_hashes,
        "runtime_request_files": [str((requests_dir / f"{request['request_id']}.json").relative_to(output)) for request in preview.requests],
        "title_results_are_synthetic": True, "extraction_results_are_synthetic_nulls": True,
        "title_rejection_policy": "真实判断任一候选非标题则停止，不自动换页、重试或执行另一路径。",
        "dispatch_difference": "标题请求增加512Token上限；其他Prompt及原表取自当前原入口。",
        "reference_not_in_request_payload": True,
        "paid_execution_authorized": False, "new_budget_required": True,
        "model_calls": 0, "database_calls": 0, "database_writes": 0,
    }
    write_record(output / "summary.json", summary)
    files = [path for path in sorted(output.rglob("*")) if path.is_file()]
    write_record(output / "manifest.json", {"files": [
        {"file": str(path.relative_to(output)), "sha256": file_hash(path)} for path in files
    ]})
    return summary


def cmd_extraction_acceptance_prepare(args: argparse.Namespace) -> int:
    """统一eval入口，仅准备两份PDF的实际请求，不向供应商发送。"""
    result = prepare_extraction_acceptance(Path(__file__).resolve().parents[2], Path(args.review_dir), Path(args.out_dir))
    print(json.dumps({key: result[key] for key in ("status", "request_count", "request_counts", "model_counts", "model_calls", "database_writes")}, ensure_ascii=False))
    return 0


def build_execution_proposal(prepared: Path) -> dict[str, Any]:
    """在保留原请求的前提下提出限额执行配置，仍需人工批准，不发送请求。"""
    summary = read_record(prepared / "summary.json")
    manifest = read_record(prepared / "manifest.json")
    for item in manifest["files"]:
        path = (prepared / item["file"]).resolve()
        if not path.is_relative_to(prepared.resolve()) or file_hash(path) != item["sha256"]:
            raise ValueError("extraction_prepared_file_changed")
    for name, digest in summary["source_files_sha256"].items():
        if file_hash(Path(name)) != digest:
            raise ValueError("extraction_source_changed_since_prepare")
    requests = []
    for relative in summary["runtime_request_files"]:
        path = (prepared / relative).resolve()
        if not path.is_relative_to(prepared.resolve()):
            raise ValueError("extraction_request_outside_prepared_directory")
        record = read_record(path)
        payload = deepcopy(record["execution_payload_proposal"])
        if record["stage"] == "title_candidate" and payload.get("model") == "qwen-long-latest":
            payload["model"] = "qwen-long"
        elif record["stage"] == "field_extraction" and payload.get("model") == "qwen3.5-flash":
            payload["extra_body"] = {"enable_thinking": False}
        else:
            raise ValueError("extraction_unexpected_stage_or_model")
        requests.append({
            "request_id": record["request_id"], "report_id": record["report_id"],
            "stage": record["stage"], "sheet": record["sheet"], "payload": payload,
            "prepared_request_sha256": file_hash(path),
        })
    if (
        len(requests) != 14 or len({record["request_id"] for record in requests}) != 14
        or Counter(record["stage"] for record in requests) != {"title_candidate": 6, "field_extraction": 8}
        or {record["report_id"] for record in requests} != {item[0] for item in REPORTS}
    ):
        raise ValueError("extraction_fixed_two_report_14_request_scope_required")
    return {
        "version": "two_report_extraction_execution_proposal_v1",
        "implementation_sha256": file_hash(Path(__file__)),
        "prepared_summary_sha256": file_hash(prepared / "summary.json"),
        "requests": requests, "request_count": len(requests), "approved": False,
        "changes_requiring_confirmation": [
            "标题识别模型从官方当前价格页未列出的qwen-long-latest改为列出的qwen-long；不声称两者同版。",
            "标题识别max_tokens=512；qwen3.5-flash保留max_tokens=5000并显式关闭默认思考。",
        ],
        "scope": "固定首候选的PDF定位及模型字段抽取，不是原默认配置的全自动批处理验收。",
        "stop_policy": "任何标题否定、响应格式错误、调用失败即停止；不换页、不重试、不入库。",
        "model_calls": 0, "database_writes": 0,
    }


def replay_extraction_dispatch(
    requests: list[dict[str, Any]], invoke: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[dict[str, Any]]:
    """对固定请求逐个调用适配器；保留失败原件，同样支持纯离线Mock验收。"""
    results = []
    for request in requests:
        try:
            response = invoke(deepcopy(request["payload"]))
            result = {"request_id": request["request_id"], "response": response, "error_type": None}
            if request["stage"] == "title_candidate":
                content = response["content"].strip()
                if content.startswith("```json") and content.endswith("```"):
                    content = content[7:-3].strip()
                title = json.loads(content)
                if title.get("is_title") is not True:
                    result["error_type"] = "PreparedTitleBranchRejected"
        except Exception as error:
            result = {"request_id": request["request_id"], "error_type": type(error).__name__}
        results.append(result)
        if result["error_type"]:
            break
    return results


def cmd_extraction_execution_proposal(args: argparse.Namespace) -> int:
    """统一eval入口输出待批准的14份限额请求，不把Mock计为真实抽取。"""
    prepared, output = Path(args.prepared_dir).resolve(), Path(args.out_dir).resolve()
    if output.exists() or output.is_relative_to(prepared) or prepared.is_relative_to(output):
        raise ValueError("extraction_execution_output_must_be_new_and_separate")
    proposal = build_execution_proposal(prepared)
    output.mkdir(parents=True)
    write_record(output / "执行请求提案.json", proposal)
    mock = replay_extraction_dispatch(proposal["requests"], lambda payload: {
        "content": '{"is_title":true}' if payload["model"] == "qwen-long" else "{}",
        "synthetic_mock_only": True,
    })
    write_record(output / "离线Mock调度.json", {
        "results": mock, "model_calls": 0, "not_real_extraction_or_field_validation": True,
    })
    write_record(output / "manifest.json", {"files": [
        {"file": path.name, "sha256": file_hash(path)} for path in sorted(output.iterdir()) if path.is_file()
    ]})
    print({"request_count": proposal["request_count"], "approved": False, "model_calls": 0})
    return 0
