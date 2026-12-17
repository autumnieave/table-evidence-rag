"""S2独立同步出口：固定URL、模型和用途，逐次预留预算，不使用SDK隐式重试。"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import httpx

from eval.benchmark_budget import ProviderMeter, validate_s2_budget
from prompts.retrieval_routes import QUERY_DECOMPOSITION_PROMPT


ENDPOINTS = {
    "text-embedding-v2": "https://dashscope.aliyuncs.com/api/v1/services/embeddings/text-embedding/text-embedding",
    "qwen3-rerank": "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
    "qwen-flash": "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
}


class RouteProviderError(RuntimeError):
    """供应商响应无法验收；错误消息不携带Key或请求正文。"""


class DecompositionValidationError(RouteProviderError):
    """携带固定原因码，具体响应仅保存在本地脱敏原件。"""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"invalid_decomposition_response:{reason}")


def validate_decomposition(question: str, data: Any) -> list[str]:
    """按冻结规则验收拆解；不修补JSON、不改写子问题、不调用模型。"""
    try:
        choice = data["choices"][0]
        content = choice["message"]["content"]
        finish_reason = choice.get("finish_reason")
    except (KeyError, IndexError, TypeError):
        raise DecompositionValidationError("response_shape") from None
    if finish_reason not in (None, "stop"):
        raise DecompositionValidationError("incomplete_completion")
    if not isinstance(content, str):
        raise DecompositionValidationError("content_not_text")
    try:
        parsed = json.loads(content)
    except (ValueError, RecursionError):
        raise DecompositionValidationError("invalid_json") from None
    if not isinstance(parsed, dict) or set(parsed) != {"queries"}:
        raise DecompositionValidationError("json_object_keys")
    queries = parsed["queries"]
    if not isinstance(queries, list):
        raise DecompositionValidationError("queries_not_list")
    if len(queries) > 2:
        raise DecompositionValidationError("too_many_queries")
    titles = set(re.findall(r"《([^《》]+)》", question))
    numbers = set(re.findall(r"\d+(?:\.\d+)?", question))
    for query in queries:
        if not isinstance(query, str):
            raise DecompositionValidationError("query_not_text")
        if not query.strip():
            raise DecompositionValidationError("empty_query")
        if len(query.encode("utf-8")) > 512:
            raise DecompositionValidationError("query_utf8_limit")
        if not set(re.findall(r"《([^《》]+)》", query)).issubset(titles):
            raise DecompositionValidationError("new_report_title")
        if not set(re.findall(r"\d+(?:\.\d+)?", query)).issubset(numbers):
            raise DecompositionValidationError("new_numeric_literal")
    return list(dict.fromkeys([question, *queries]))


class RouteProvider:
    """真实与Mock共用同一计量路径；Mock必须同时提供MockTransport。"""

    def __init__(
        self, budget: dict[str, Any], directory: Path, api_key: str,
        document_byte_limit: int, quotas: dict[str, int],
        mock: bool = False, transport: httpx.BaseTransport | None = None,
        prior_requests: int = 0, prior_reserved_cny: float = 0,
    ) -> None:
        if mock:
            if not isinstance(transport, httpx.MockTransport):
                raise ValueError("mock_requires_local_mock_transport")
        elif not api_key or transport is not None:
            raise ValueError("live_requires_key_and_fixed_transport")
        if not 0 < document_byte_limit <= 4096:
            raise ValueError("unsupported_frozen_document_length")
        ceilings = {"build_embedding": 116, "query_embedding": 3, "rerank": 48, "decomposition": 18}
        if set(quotas) != set(ceilings) or any(
            type(value) is not int or not 0 <= value <= ceilings[purpose] for purpose, value in quotas.items()
        ):
            raise ValueError("invalid_S2_logical_call_quotas")
        effective = {**budget, "approved": True} if mock else budget
        validate_s2_budget(effective)
        if (
            type(prior_requests) is not int or not 0 <= prior_requests <= effective["max_provider_requests"]
            or type(prior_reserved_cny) not in (int, float) or not math.isfinite(prior_reserved_cny)
            or not 0 <= prior_reserved_cny <= effective["max_cost_cny"]
        ):
            raise ValueError("invalid_prior_S2_consumption")
        self.mock, self.document_byte_limit, self.quotas = mock, document_byte_limit, dict(quotas)
        self.logical_calls = {purpose: 0 for purpose in quotas}
        self.meter = ProviderMeter(effective, directory)
        self.meter.requests = prior_requests
        self.meter.reserved_cny = prior_reserved_cny
        self.last_decomposition_call: str | None = None
        self.client = httpx.Client(
            transport=transport if mock else httpx.HTTPTransport(retries=0),
            follow_redirects=False, trust_env=False, timeout=120,
            headers={"Authorization": "Bearer " + ("MOCK_ONLY" if mock else api_key)},
        )

    def close(self) -> None:
        """关闭本阶段HTTP客户端，不修改全局HTTP函数。"""
        self.client.close()

    def _archive_decomposition(self, record: dict[str, Any], response: httpx.Response) -> None:
        """仅留存拆解响应；移除实际凭证并限制展示长度，不保存请求头或原问。"""
        body = response.text
        secret = self.client.headers.get("Authorization", "").removeprefix("Bearer ")
        sanitized = body.replace(secret, "[REDACTED]") if secret else body
        sanitized = re.sub(r"sk-[A-Za-z0-9_-]{6,}", "[REDACTED]", sanitized)
        sanitized = re.sub(r"(?i)Bearer\s+[A-Za-z0-9_.-]+", "Bearer [REDACTED]", sanitized)
        directory = self.meter.directory / "decomposition_responses"
        directory.mkdir(exist_ok=True)
        self.last_decomposition_call = record["call_id"]
        artifact = {
            "call_id": record["call_id"], "payload_sha256": record["payload_sha256"],
            "execution_mode": record["execution_mode"], "http_status": response.status_code,
            "response_sha256": hashlib.sha256(response.content).hexdigest(),
            "sanitized_response": sanitized[:65536],
            "redacted": sanitized != body, "display_truncated": len(sanitized) > 65536,
        }
        with (directory / f"{record['call_id']}.json").open("x", encoding="utf-8") as stream:
            json.dump(artifact, stream, ensure_ascii=False, indent=2)

    def _archive_validation(self, reason: str) -> None:
        """追加固定原因码，不覆盖响应原件或将模型文本写入错误消息。"""
        if self.last_decomposition_call is None:
            raise RuntimeError("decomposition_response_archive_missing")
        directory = self.meter.directory / "decomposition_responses"
        with (directory / f"{self.last_decomposition_call}.validation.json").open("x", encoding="utf-8") as stream:
            json.dump({"call_id": self.last_decomposition_call, "reason": reason}, stream)

    def request(self, url: str, payload: dict[str, Any], purpose: str) -> dict[str, Any]:
        """只有指定用途可进入出口；400及重定向不重试，429和5xx最多两次尝试。"""
        model = payload.get("model")
        expected = {
            "build_embedding": "text-embedding-v2", "query_embedding": "text-embedding-v2",
            "rerank": "qwen3-rerank", "decomposition": "qwen-flash",
        }
        if purpose not in self.quotas or expected.get(purpose) != model or ENDPOINTS.get(model) != url:
            raise ValueError("unapproved_S2_endpoint_model_or_purpose")
        if payload.get("stream") or any(key in payload for key in ("tools", "functions", "tool_choice")):
            raise ValueError("S2_generation_or_tools_forbidden")
        if model in {"text-embedding-v2", "qwen3-rerank"}:
            if set(payload) != {"model", "input", "parameters"}:
                raise ValueError("unapproved_provider_payload_fields")
            content, parameters = payload["input"], payload["parameters"]
            if not isinstance(content, dict) or not isinstance(parameters, dict):
                raise ValueError("invalid_provider_input_shape")
            if model == "text-embedding-v2":
                texts = content.get("texts")
                limit = 512 if purpose == "query_embedding" else self.document_byte_limit
                if (
                    set(content) != {"texts"} or not isinstance(texts, list) or not 1 <= len(texts) <= 25
                    or parameters != {"text_type": "query" if purpose == "query_embedding" else "document"}
                    or any(not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > limit for text in texts)
                ):
                    raise ValueError("invalid_embedding_payload")
            else:
                documents, query = content.get("documents"), content.get("query")
                if (
                    set(content) != {"query", "documents"} or not isinstance(documents, list)
                    or not 1 <= len(documents) <= 50 or not isinstance(query, str)
                    or not query.strip() or len(query.encode("utf-8")) > 512
                    or set(parameters) != {"top_n", "return_documents"}
                    or type(parameters["top_n"]) is not int or not 1 <= parameters["top_n"] <= min(10, len(documents))
                    or parameters["return_documents"] is not False
                    or any(not isinstance(text, str) or not text or len(text.encode("utf-8")) > self.document_byte_limit for text in documents)
                ):
                    raise ValueError("invalid_rerank_payload")
        if model == "qwen-flash":
            messages = payload.get("messages", [])
            if (
                len(messages) != 2 or messages[0] != {"role": "system", "content": QUERY_DECOMPOSITION_PROMPT}
                or messages[1].get("role") != "user" or not isinstance(messages[1].get("content"), str)
                or len(messages[1]["content"].encode("utf-8")) > 512
            ):
                raise ValueError("decomposition_original_question_only")
        if self.logical_calls[purpose] >= self.quotas[purpose]:
            raise ValueError("S2_component_logical_call_limit")
        self.logical_calls[purpose] += 1
        for attempt in range(2):
            record = self.meter.reserve(payload)
            record.update({
                "execution_mode": "mock" if self.mock else "live", "purpose": purpose,
                "attempt": attempt + 1,
                "payload_sha256": hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest(),
            })
            try:
                response = self.client.post(url, json=payload)
            except (httpx.TimeoutException, httpx.NetworkError) as error:
                self.meter.finish(record, error=type(error).__name__)
                if attempt == 0:
                    continue
                raise RouteProviderError("provider_transport_failed") from None
            except Exception as error:
                self.meter.finish(record, error=type(error).__name__)
                raise RouteProviderError("provider_transport_failed") from None
            try:
                data = response.json()
            except ValueError:
                data = None
            usage = data.get("usage") if isinstance(data, dict) else None
            self.meter.finish(record, usage=usage, status=response.status_code)
            if purpose == "decomposition":
                self._archive_decomposition(record, response)
            if response.status_code == 200:
                if not isinstance(data, dict):
                    if purpose == "decomposition":
                        self._archive_validation("response_not_json_object")
                    raise RouteProviderError("provider_invalid_json")
                return data
            if purpose == "decomposition":
                self._archive_validation("http_error")
            if attempt == 0 and (response.status_code == 429 or response.status_code >= 500):
                continue
            raise RouteProviderError(f"provider_http_{response.status_code}_no_silent_fallback")
        raise RouteProviderError("provider_attempts_exhausted")

    def embed(self, texts: list[str], purpose: str) -> list[list[float]]:
        """保持原文、不截断；供应商若因Token长度返回400则整轮停止。"""
        if purpose not in {"build_embedding", "query_embedding"} or not 1 <= len(texts) <= 25:
            raise ValueError("invalid_embedding_purpose_or_batch")
        limit = 512 if purpose == "query_embedding" else self.document_byte_limit
        if any(not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > limit for text in texts):
            raise ValueError("embedding_input_outside_frozen_length")
        data = self.request(ENDPOINTS["text-embedding-v2"], {
            "model": "text-embedding-v2", "input": {"texts": texts},
            "parameters": {"text_type": "query" if purpose == "query_embedding" else "document"},
        }, purpose)
        rows = data.get("output", {}).get("embeddings", [])
        if len(rows) != len(texts) or {row.get("text_index") for row in rows} != set(range(len(texts))):
            raise RouteProviderError("embedding_response_count_or_identity")
        values = [row.get("embedding") for row in sorted(rows, key=lambda row: row["text_index"])]
        if any(
            not isinstance(vector, list) or len(vector) != 1536
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in vector)
            or not any(value != 0 for value in vector)
            for vector in values
        ):
            raise RouteProviderError("embedding_response_dimension_or_value")
        return values

    def decompose(self, question: str) -> list[str]:
        """解析最多两条子查询；异常响应不通过额外模型调用修复。"""
        data = self.request(ENDPOINTS["qwen-flash"], {
            "model": "qwen-flash", "messages": [
                {"role": "system", "content": QUERY_DECOMPOSITION_PROMPT},
                {"role": "user", "content": question},
            ], "temperature": 0, "max_tokens": 512, "enable_thinking": False,
            "response_format": {"type": "json_object"},
        }, "decomposition")
        try:
            queries = validate_decomposition(question, data)
        except DecompositionValidationError as error:
            self._archive_validation(error.reason)
            raise
        self._archive_validation("accepted")
        return queries

    def rerank(
        self, query: str, documents: list[str], top_n: int | None = None,
    ) -> list[dict[str, Any]]:
        """验收有界精排，拒绝越界、重复下标及非有限分数。"""
        if (
            not 1 <= len(documents) <= 50 or len(query.encode("utf-8")) > 512
            or any(not document or len(document.encode("utf-8")) > self.document_byte_limit for document in documents)
        ):
            raise ValueError("rerank_input_limit")
        limit = min(10 if top_n is None else top_n, len(documents))
        if not 1 <= limit <= 10:
            raise ValueError("rerank_top_n_limit")
        data = self.request(ENDPOINTS["qwen3-rerank"], {
            "model": "qwen3-rerank", "input": {"query": query, "documents": documents},
            "parameters": {"top_n": limit, "return_documents": False},
        }, "rerank")
        rows = data.get("output", {}).get("results", [])
        if len(rows) != limit:
            raise RouteProviderError("rerank_response_count")
        seen = set()
        for row in rows:
            index, score = row.get("index"), row.get("relevance_score")
            if (
                type(index) is not int or not 0 <= index < len(documents) or index in seen
                or type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1
            ):
                raise RouteProviderError("rerank_response_index_or_score")
            seen.add(index)
        return rows


def mock_transport() -> httpx.MockTransport:
    """提供确定性的本地响应，只用于机械验收，不能计算路线效果。"""
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        model = payload["model"]
        usage = {"simulation": True, "not_provider_usage": True}
        if model == "text-embedding-v2":
            rows = []
            for index, text in enumerate(payload["input"]["texts"]):
                digest = hashlib.sha256(text.encode("utf-8")).digest()
                values = [(value - 127.5) / 128 for value in digest] * 48
                rows.append({"text_index": index, "embedding": values})
            return httpx.Response(200, json={"output": {"embeddings": rows}, "usage": usage})
        if model == "qwen-flash":
            question = payload["messages"][1]["content"]
            queries = [question + " 数据", question + " 口径"]
            return httpx.Response(200, json={
                "choices": [{"message": {"content": json.dumps({"queries": queries}, ensure_ascii=False)}}],
                "usage": usage,
            })
        results = [
            {"index": index, "relevance_score": 1 - index / 100}
            for index in range(payload["parameters"]["top_n"])
        ]
        return httpx.Response(200, json={"output": {"results": results}, "usage": usage})
    return httpx.MockTransport(handler)
