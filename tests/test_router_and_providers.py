import json
from pathlib import Path
import httpx
import pytest
from aica_orch.routing.registry import ModelRegistry
from aica_orch.routing.providers import FakeProvider, LLMRequest, OllamaAdapter, OpenAICompatAdapter
from aica_orch.routing.router import ModelRouter, RoutingError


@pytest.mark.parametrize("provider,adapter,path", [("openai_compat", OpenAICompatAdapter, "/v1/chat/completions"), ("ollama", OllamaAdapter, "/api/chat")])
async def test_context_reaches_http_payload(provider, adapter, path):
    registry = ModelRegistry.from_dict({"model": {"provider": provider, "model_id": "fixture", "tier": "local",
                                               "base_url": "http://localhost" + ("/v1" if provider == "openai_compat" else ""),
                                               "cost_per_1k_input": 1, "cost_per_1k_output": 2}})
    captured = []
    def handle(request):
        assert request.url.path == path
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "answer"}}],
                                         "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                                         "message": {"content": "answer"}, "prompt_eval_count": 10, "eval_count": 5})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        router = ModelRouter(registry, {"model": adapter(registry.models["model"], client=client)})
        result = await router.route(LLMRequest("instruction", context={"reference": "context survives"}))
    assert captured[0]["messages"][0] == {"role": "system", "content": '{"reference": "context survives"}'}
    assert captured[0]["messages"][1]["content"] == "instruction"
    assert result.input_tokens == 10 and result.output_tokens == 5
    assert result.cost == 0.02


async def test_fallback_preference_tier_and_context():
    registry = ModelRegistry.from_dict({name: {"provider": "fake", "model_id": name, "tier": tier} for name, tier in [("local", "local"), ("cloud", "cloud")]})
    providers = {name: FakeProvider(spec, fail=name == "local") for name, spec in registry.models.items()}
    router = ModelRouter(registry, providers)
    assert (await router.route(LLMRequest("test", "kept"))).model == "cloud"
    assert "kept" in (await router.route(LLMRequest("test", "kept"))).text
    with pytest.raises(RoutingError):
        await router.route(LLMRequest("test"), allow_cloud_fallback=False)
    with pytest.raises(RoutingError):
        await router.route(LLMRequest("test", metadata={"tier": "local"}))
    with pytest.raises(RoutingError):
        await router.route(LLMRequest("test"), prefer_model="absent")
    assert (await router.route(LLMRequest("test"), prefer_model="cloud", allow_cloud_fallback=False)).model == "cloud"


def test_yaml_registry_and_validation(tmp_path):
    registry = ModelRegistry.from_yaml(Path(__file__).resolve().parents[1] / "config/models.example.yaml")
    assert registry.models["local_qwen"].provider == "ollama"
    with pytest.raises(ValueError):
        ModelRegistry.from_dict({"bad": {"provider": "unsupported", "model_id": "fixture"}})
    with pytest.raises(ValueError):
        ModelRegistry.from_dict({"bad": {"provider": "fake", "model_id": "fixture", "cost_per_1k_input": -1}})


async def test_task_type_filter_and_disabled():
    registry = ModelRegistry.from_dict({"offline": {"provider": "fake", "model_id": "fixture", "task_types": ["code"]},
                                       "disabled": {"provider": "fake", "model_id": "fixture", "enabled": False}})
    with pytest.raises(RoutingError):
        await ModelRouter(registry).route(LLMRequest("test"))
    assert (await ModelRouter(registry).route(LLMRequest("test", task_type="code"))).model == "offline"
