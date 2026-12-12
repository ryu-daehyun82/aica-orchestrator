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


class _HTTPAdapter:
    def __init__(self, spec: ModelSpec, *, client: httpx.AsyncClient | None = None, timeout: float = 60.0):
        self.spec, self.client, self.timeout = spec, client, timeout

    async def _post(self, url: str, payload: dict, headers: dict | None = None) -> dict:
        if self.client is not None:
            response = await self.client.post(url, json=payload, headers=headers, timeout=self.timeout)
        else:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        return response.json()

    def _result(self, text: str, input_tokens: int, output_tokens: int, start: float) -> LLMResponse:
        cost = (input_tokens * self.spec.cost_per_1k_input + output_tokens * self.spec.cost_per_1k_output) / 1000
        return LLMResponse(text, self.spec.name, self.spec.provider, input_tokens, output_tokens, cost,
                           (time.perf_counter() - start) * 1000)


class OpenAICompatAdapter(_HTTPAdapter):
    async def complete(self, request: LLMRequest) -> LLMResponse:
        base = self.spec.base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        key = os.getenv(self.spec.api_key_env or "OPENAI_API_KEY", "")
        start = time.perf_counter()
        data = await self._post(base.rstrip("/") + "/chat/completions", {
            "model": self.spec.model_id, "messages": messages(request),
            "max_tokens": request.max_tokens, "temperature": request.temperature,
        }, {"Authorization": "Bearer " + key} if key else {})
        usage = data.get("usage", {})
        return self._result(data["choices"][0]["message"]["content"],
                            usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), start)


class OllamaAdapter(_HTTPAdapter):
    async def complete(self, request: LLMRequest) -> LLMResponse:
        base = self.spec.base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434"
        start = time.perf_counter()
        data = await self._post(base.rstrip("/") + "/api/chat", {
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
