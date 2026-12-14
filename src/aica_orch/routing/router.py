"""Pure inference routing: preferred model, local candidates, cloud fallback."""
from __future__ import annotations

from aica_orch.routing.providers import (FakeProvider, LLMProvider, LLMRequest, LLMResponse,
                                         LiteLLMAdapter, OllamaAdapter, OpenAICompatAdapter)
from aica_orch.routing.registry import ModelRegistry
from aica_orch.security.exec_audit import redact


class RoutingError(RuntimeError):
    pass


class ModelRouter:
    def __init__(self, registry: ModelRegistry, providers: dict[str, LLMProvider] | None = None):
        self.registry = registry
        self.providers = dict(providers or {})

    async def route(self, request: LLMRequest, *, prefer_model: str | None = None,
                    allow_cloud_fallback: bool = True) -> LLMResponse:
        tier = request.metadata.get("tier")
        if tier not in {None, "local", "cloud"}:
            raise RoutingError("Unknown requested tier")
        available = [model for model in self.registry.models.values() if model.enabled and
                     (not model.task_types or request.task_type in model.task_types) and
                     (tier is None or model.tier == tier)]
        preferred = next((model for model in available if model.name == prefer_model), None)
        if prefer_model is not None and preferred is None:
            raise RoutingError("Preferred model is unavailable for this request")
        candidates = ([preferred] if preferred else []) + [model for model in available if model.tier == "local"]
        if allow_cloud_fallback:
            candidates += [model for model in available if model.tier == "cloud"]
        seen = set()
        last_error: Exception | None = None
        adapters = {"fake": FakeProvider, "ollama": OllamaAdapter,
                    "openai_compat": OpenAICompatAdapter, "litellm": LiteLLMAdapter}
        for spec in candidates:
            if spec.name in seen:
                continue
            seen.add(spec.name)
            provider = self.providers.get(spec.name)
            if provider is None:
                provider = adapters[spec.provider](spec)
            try:
                return await provider.complete(request)
            except Exception as exc:
                # Preserve useful diagnostics without retaining an unsafe upstream traceback.
                last_error = RoutingError(redact(str(exc)))
        raise RoutingError("No model completed the inference request") from last_error
