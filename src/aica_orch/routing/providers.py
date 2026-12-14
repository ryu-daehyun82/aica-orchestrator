"""Thin async inference adapters. No tools or side effects are dispatched."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
import time
from typing import Any, Protocol
import httpx
from aica_orch.routing.registry import ModelSpec
from aica_orch.security.exec_audit import redact


@dataclass(frozen=True)
class LLMRequest:
    instruction: str
    context: Any = None
    task_type: str = "general"
    max_tokens: int = 2048
    temperature: float = 0.0
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.instruction.strip() or self.max_tokens <= 0 or not math.isfinite(self.temperature):
            raise ValueError("Invalid inference request")


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    latency_ms: float = 0.0

    def __post_init__(self):
        if self.input_tokens < 0 or self.output_tokens < 0 or not math.isfinite(self.cost) or self.cost < 0 or not math.isfinite(self.latency_ms) or self.latency_ms < 0:
            raise ValueError("Invalid provider usage")


class LLMProvider(Protocol):
    async def complete(self, request: LLMRequest) -> LLMResponse: ...


def messages(request: LLMRequest) -> list[dict[str, str]]:
    result = []
    if request.context is not None:
        context = request.context if isinstance(request.context, str) else json.dumps(request.context, ensure_ascii=False, allow_nan=False)
        result.append({"role": "system", "content": context})
    result.append({"role": "user", "content": request.instruction})
    return result


class ProviderError(RuntimeError):
    """Safe provider failure without credentials, response bodies or raw URLs."""


class _HTTPAdapter:
    def __init__(self, spec: ModelSpec, *, client: httpx.AsyncClient | None = None, timeout: float | None = None):
        self.spec, self.client = spec, client
        self.timeout = spec.timeout_seconds if timeout is None else timeout
        if isinstance(self.timeout, bool) or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Provider timeout must be finite and positive")

    async def _request(self, method: str, url: str, *, payload: dict | None = None,
                       headers: dict | None = None) -> dict:
        try:
            if self.client is not None:
                response = await self.client.request(method, url, json=payload, headers=headers, timeout=self.timeout)
            else:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.request(method, url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            # Raw exceptions can contain credential-bearing URLs; do not retain their traceback chain.
            raise ProviderError(redact(f"Provider HTTP request failed (status {exc.response.status_code})")) from None
        except httpx.RequestError as exc:
            raise ProviderError(redact(f"Provider network request failed ({type(exc).__name__})")) from None
        except ValueError:
            raise ProviderError("Provider returned invalid JSON") from None
        if not isinstance(data, dict):
            raise ProviderError("Provider returned a non-object JSON response")
        return data

    async def _post(self, url: str, payload: dict, headers: dict | None = None) -> dict:
        return await self._request("POST", url, payload=payload, headers=headers)

    async def _get(self, url: str, headers: dict | None = None) -> dict:
        return await self._request("GET", url, headers=headers)

    def _result(self, text: str, input_tokens: int, output_tokens: int, start: float) -> LLMResponse:
        cost = (input_tokens * self.spec.cost_per_1k_input + output_tokens * self.spec.cost_per_1k_output) / 1000
        return LLMResponse(text, self.spec.name, self.spec.provider, input_tokens, output_tokens, cost,
                           (time.perf_counter() - start) * 1000)


class OpenAICompatAdapter(_HTTPAdapter):
    def _base(self) -> str:
        return (self.spec.base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")

    def _headers(self) -> dict[str, str]:
        key = os.getenv(self.spec.api_key_env or "OPENAI_API_KEY", "")
        return {"Authorization": "Bearer " + key} if key else {}

    async def health_check(self) -> bool:
        try:
            await self._get(self._base() + "/models", self._headers())
            return True
        except ProviderError:
            return False

    async def complete(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        data = await self._post(self._base() + "/chat/completions", {
            "model": self.spec.model_id, "messages": messages(request),
            "max_tokens": request.max_tokens, "temperature": request.temperature,
        }, self._headers())
        usage = data.get("usage") or {}
        if not isinstance(usage, dict):
            raise ProviderError("Provider returned invalid usage")
        try:
            content = data["choices"][0]["message"].get("content")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ProviderError("Provider returned invalid choices") from None
        return self._result(content if isinstance(content, str) else "",
                            usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0, start)


class OllamaAdapter(_HTTPAdapter):
    def _base(self) -> str:
        return (self.spec.base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")

    async def list_models(self) -> list[str]:
        data = await self._get(self._base() + "/api/tags")
        models = data.get("models")
        if not isinstance(models, list):
            raise ProviderError("Ollama returned an invalid model list")
        return [model["name"] for model in models if isinstance(model, dict)
                and isinstance(model.get("name"), str) and model["name"]]

    async def health_check(self) -> bool:
        try:
            await self.list_models()
            return True
        except ProviderError:
            return False

    async def complete(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()
        data = await self._post(self._base() + "/api/chat", {
            "model": self.spec.model_id, "messages": messages(request), "stream": False,
            "options": {"num_predict": request.max_tokens, "temperature": request.temperature},
        })
        return self._result(data["message"]["content"], data.get("prompt_eval_count", 0),
                            data.get("eval_count", 0), start)


class FakeProvider:
    """Deterministic offline adapter; all usage and costs here are simulated."""
    def __init__(self, spec: ModelSpec, *, fail: bool = False, cost: float = 0.0):
        self.spec, self.fail, self.cost = spec, fail, cost

    async def complete(self, request: LLMRequest) -> LLMResponse:
        if self.fail:
            raise RuntimeError("Simulated provider failure")
        text = json.dumps({"instruction": request.instruction, "context": request.context}, sort_keys=True, ensure_ascii=False)
        return LLMResponse(text, self.spec.name, self.spec.provider, cost=self.cost)


class LiteLLMAdapter(_HTTPAdapter):
    async def complete(self, request: LLMRequest) -> LLMResponse:
        try:
            from litellm import acompletion
        except ImportError as exc:
            raise RuntimeError("Install the litellm extra to use this adapter") from exc
        start = time.perf_counter()
        kwargs = {"model": self.spec.model_id, "messages": messages(request),
                  "max_tokens": request.max_tokens, "temperature": request.temperature}
        if self.spec.base_url:
            kwargs["api_base"] = self.spec.base_url
        if self.spec.api_key_env:
            kwargs["api_key"] = os.getenv(self.spec.api_key_env, "")
        data = await acompletion(**kwargs)
        usage = data.get("usage", {})
        return self._result(data["choices"][0]["message"]["content"],
                            usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), start)
