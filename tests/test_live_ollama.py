"""Opt-in local inference; unreachable endpoints skip, inference regressions fail."""
import json
import os

import pytest

from aica_orch.kernel.policy import PolicyEngine
from aica_orch.ledger.sqlite_store import SQLiteLedgerStore
from aica_orch.routing.providers import LLMRequest, OllamaAdapter, OpenAICompatAdapter, ProviderError
from aica_orch.routing.registry import ModelRegistry, ModelSpec
from aica_orch.routing.router import ModelRouter
from aica_orch.runtime.engine import ExecuteInput, OrchestratorEngine
from aica_orch.security.exec_audit import ExecAudit
from aica_orch.security.path_guard import PathGuard

pytestmark = pytest.mark.live_ollama


@pytest.fixture
async def ollama_endpoint():
    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    discovery = OllamaAdapter(ModelSpec(name="discovery", provider="ollama", model_id="discovery",
                                        base_url=base, timeout_seconds=3))
    try:
        models = await discovery.list_models()
    except (ProviderError, OSError) as exc:
        pytest.skip(f"Ollama unavailable or inaccessible: {exc}")
    return base, models


@pytest.fixture
def live_spec(ollama_endpoint):
    base, models = ollama_endpoint
    selected = os.getenv("AICA_LIVE_OLLAMA_MODEL")
    if selected:
        assert selected in models, "AICA_LIVE_OLLAMA_MODEL is not installed"
    else:
        candidates = [name for name in models if not any(
            marker in name.casefold() for marker in ("embed", "bge", "nomic", "e5-", "arctic")
        )]
        selected = next((name for name in ("gemma3:4b", "qwen2.5:7b-instruct") if name in candidates),
                        next(iter(candidates), None))
    if not selected:
        pytest.skip("Ollama has no installed chat model")
    return ModelSpec(name="live-native", provider="ollama", model_id=selected, base_url=base, timeout_seconds=180)


async def test_live_list_models_and_health(ollama_endpoint):
    base, installed = ollama_endpoint
    adapter = OllamaAdapter(ModelSpec(name="discovery", provider="ollama", model_id="discovery", base_url=base))
    assert await adapter.health_check()
    assert await adapter.list_models() == installed


async def test_live_engine_context_usage_and_replay(live_spec, tmp_path, authority, monkeypatch):
    adapter = OllamaAdapter(live_spec)
    responses = []
    complete = adapter.complete
    async def measured(request):
        response = await complete(request)
        responses.append(response)
        return response
    monkeypatch.setattr(adapter, "complete", measured)
    ledger = SQLiteLedgerStore(tmp_path / "ledger.db")
    registry = ModelRegistry([live_spec])
    engine = OrchestratorEngine(ledger, PolicyEngine(("llm.invoke",), PathGuard([tmp_path])), authority,
                                ModelRouter(registry, {live_spec.name: adapter}), ExecAudit(tmp_path / "audit.jsonl"),
                                permit_ttl_seconds=240)
    request = ExecuteInput("Follow the response rule from the system context.", "live-context-replay",
                           context="Reply with exactly AICA_CONTEXT_OK and no other text.",
                           estimated_cost=0, max_cost=0, metadata={"allow_cloud_fallback": False})
    first = await engine.execute(request)
    assert first.status == "COMPLETED", first.error
    assert first.output.strip() == "AICA_CONTEXT_OK"
    assert not first.replayed
    assert len(responses) == 1
    usage = responses[0]
    assert usage.input_tokens > 0 and usage.output_tokens > 0 and usage.latency_ms > 0
    replay = await engine.execute(request)
    assert replay.replayed and replay.output == first.output and replay.status == first.status
    assert len(responses) == 1, "Replay must not call the model again"
    assert ledger.budget_summary()["active_reserved"] == 0
    print(json.dumps({"route": "native", "model": live_spec.model_id, "output": first.output,
                      "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                      "latency_ms": usage.latency_ms, "replayed": replay.replayed, "model_calls": len(responses)}))


async def test_live_openai_compat_health_and_response(live_spec):
    spec = live_spec.model_copy(update={"name": "live-compat", "provider": "openai_compat",
                                        "base_url": live_spec.base_url + "/v1"})
    adapter = OpenAICompatAdapter(spec)
    if not await adapter.health_check():
        pytest.skip("Ollama OpenAI-compatible /v1 endpoint unavailable")
    response = await adapter.complete(LLMRequest("Follow the system response rule.",
                                                context="Reply with exactly AICA_COMPAT_OK and no other text.", max_tokens=32))
    assert response.text.strip() == "AICA_COMPAT_OK"
    assert response.input_tokens > 0 and response.output_tokens > 0 and response.latency_ms > 0
    print(json.dumps({"route": "openai_compat", "model": spec.model_id, "output": response.text,
                      "input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
                      "latency_ms": response.latency_ms}))
