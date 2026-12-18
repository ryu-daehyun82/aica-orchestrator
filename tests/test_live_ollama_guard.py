"""Offline checks that unavailable endpoints skip and inference regressions fail."""
from unittest.mock import AsyncMock

import pytest

import test_live_ollama as live_tests
from aica_orch.routing.providers import LLMResponse, OllamaAdapter, OpenAICompatAdapter
from aica_orch.routing.registry import ModelSpec


@pytest.fixture
def guard_spec():
    return ModelSpec(name="guard", provider="ollama", model_id="guard-model",
                     base_url="http://127.0.0.1:19999")


async def test_openai_compat_unavailable_skips_without_inference(monkeypatch, guard_spec):
    health_check = AsyncMock(return_value=False)
    complete = AsyncMock()
    monkeypatch.setattr(OpenAICompatAdapter, "health_check", health_check)
    monkeypatch.setattr(OpenAICompatAdapter, "complete", complete)

    with pytest.raises(pytest.skip.Exception,
                       match=r"^Ollama OpenAI-compatible /v1 endpoint unavailable$"):
        await live_tests.test_live_openai_compat_health_and_response(guard_spec)

    health_check.assert_awaited_once()
    complete.assert_not_called()


async def test_openai_compat_wrong_response_still_fails(monkeypatch, guard_spec):
    health_check = AsyncMock(return_value=True)
    complete = AsyncMock(return_value=LLMResponse(
        text="WRONG", model=guard_spec.model_id, provider="openai_compat",
        input_tokens=1, output_tokens=1, latency_ms=1,
    ))
    monkeypatch.setattr(OpenAICompatAdapter, "health_check", health_check)
    monkeypatch.setattr(OpenAICompatAdapter, "complete", complete)

    with pytest.raises(AssertionError):
        await live_tests.test_live_openai_compat_health_and_response(guard_spec)

    health_check.assert_awaited_once()
    complete.assert_awaited_once()


async def test_ollama_endpoint_oserror_skips(monkeypatch):
    list_models = AsyncMock(side_effect=OSError("network unavailable"))
    monkeypatch.setattr(OllamaAdapter, "list_models", list_models)

    with pytest.raises(pytest.skip.Exception,
                       match=r"^Ollama unavailable or inaccessible: network unavailable$"):
        await live_tests.ollama_endpoint.__wrapped__()

    list_models.assert_awaited_once()
