import json
from pathlib import Path
import traceback
import httpx
import pytest
from aica_orch.routing.registry import ModelRegistry, ModelSpec
from aica_orch.routing.providers import FakeProvider, LLMRequest, OllamaAdapter, OpenAICompatAdapter, ProviderError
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


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), -float("inf")])
def test_invalid_model_timeout(timeout):
    with pytest.raises(ValueError):
        ModelSpec(name="test", provider="ollama", model_id="fixture", timeout_seconds=timeout)


@pytest.mark.parametrize("override,expected", [(None, 12.5), (4.0, 4.0)])
async def test_configured_timeout_reaches_transport(override, expected):
    spec = ModelSpec(name="test", provider="ollama", model_id="fixture", timeout_seconds=12.5)
    def handle(request):
        assert request.extensions["timeout"] == dict.fromkeys(("connect", "read", "write", "pool"), expected)
        return httpx.Response(200, json={"models": []})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        adapter = OllamaAdapter(spec, client=client, timeout=override)
        assert await adapter.health_check()
    assert ModelSpec(name="test", provider="ollama", model_id="fixture").timeout_seconds == 60.0


async def test_ollama_model_discovery_and_empty_health():
    spec = ModelSpec(name="test", provider="ollama", model_id="fixture", base_url="http://localhost/")
    responses = [[{"name": "chat-model"}, {"name": "embedding-model"}, {}, {"name": None}], []]
    def handle(request):
        assert request.method == "GET" and request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": responses.pop(0)})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        adapter = OllamaAdapter(spec, client=client)
        assert await adapter.list_models() == ["chat-model", "embedding-model"]
        assert await adapter.health_check()  # An empty installation is still reachable.


async def test_openai_health_headers(monkeypatch):
    monkeypatch.setenv("AICA_TEST_API_KEY", "synthetic-provider-key")
    spec = ModelSpec(name="test", provider="openai_compat", model_id="fixture", base_url="http://localhost/v1/",
                     api_key_env="AICA_TEST_API_KEY")
    def handle(request):
        assert request.method == "GET" and request.url.path == "/v1/models"
        assert request.headers["authorization"] == "Bearer synthetic-provider-key"
        return httpx.Response(200, json={"data": []})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        assert await OpenAICompatAdapter(spec, client=client).health_check()


@pytest.mark.parametrize("adapter,provider", [(OllamaAdapter, "ollama"), (OpenAICompatAdapter, "openai_compat")])
@pytest.mark.parametrize("failure", ["http", "network", "invalid_json", "non_object"])
async def test_health_failures_are_false(adapter, provider, failure):
    spec = ModelSpec(name="test", provider=provider, model_id="fixture", base_url="http://localhost")
    def handle(request):
        if failure == "network":
            raise httpx.ConnectError("synthetic failure", request=request)
        if failure == "http":
            return httpx.Response(503)
        if failure == "invalid_json":
            return httpx.Response(200, text="not json")
        return httpx.Response(200, json=[])
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        assert not await adapter(spec, client=client).health_check()


async def test_ollama_invalid_tags_not_healthy():
    spec = ModelSpec(name="test", provider="ollama", model_id="fixture")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"models": None}))) as client:
        adapter = OllamaAdapter(spec, client=client)
        assert not await adapter.health_check()
        with pytest.raises(ProviderError):
            await adapter.list_models()


@pytest.mark.parametrize("content", [None, 7, {"text": "structured"}, [{"text": "structured"}], "answer"])
async def test_openai_null_usage_and_non_string_content(content):
    spec = ModelSpec(name="test", provider="openai_compat", model_id="fixture")
    def handle(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}], "usage": None})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        response = await OpenAICompatAdapter(spec, client=client).complete(LLMRequest("hello"))
    assert response.text == (content if isinstance(content, str) else "")
    assert (response.input_tokens, response.output_tokens, response.cost) == (0, 0, 0)


@pytest.mark.parametrize("adapter,provider", [(OllamaAdapter, "ollama"), (OpenAICompatAdapter, "openai_compat")])
@pytest.mark.parametrize("failure", ["http", "network"])
async def test_provider_errors_hide_credentials_in_traceback(adapter, provider, failure, monkeypatch):
    synthetic = "synthetic-credential-do-not-expose"
    monkeypatch.setenv("AICA_TEST_API_KEY", synthetic)
    spec = ModelSpec(name="test", provider=provider, model_id="fixture", api_key_env="AICA_TEST_API_KEY",
                     base_url="http://localhost/api_key=" + synthetic)
    def handle(request):
        if failure == "network":
            raise httpx.ConnectError("Bearer " + synthetic + " api_key=" + synthetic, request=request)
        return httpx.Response(401, text="Bearer " + synthetic, headers={"X-API-Key": synthetic})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(ProviderError) as caught:
            await adapter(spec, client=client).complete(LLMRequest("hello"))
    assert synthetic not in str(caught.value)
    assert synthetic not in "".join(traceback.format_exception(caught.value))


async def test_router_masks_upstream_exception_chain():
    registry = ModelRegistry.from_dict({"test": {"provider": "fake", "model_id": "fixture"}})
    class UnsafeFailure:
        async def complete(self, request):
            raise RuntimeError("Bearer synthetic-credential api_key=synthetic-key")
    with pytest.raises(RoutingError) as caught:
        await ModelRouter(registry, {"test": UnsafeFailure()}).route(LLMRequest("hello"))
    rendered = "".join(traceback.format_exception(caught.value))
    assert "synthetic-credential" not in rendered and "synthetic-key" not in rendered
    assert "[REDACTED]" in rendered
