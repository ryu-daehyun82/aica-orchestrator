"""Measure native/compatible Ollama inference and ledger replay; no server needed."""
import asyncio
import json
import os
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory

from aica_orch.kernel.permit import PermitAuthority
from aica_orch.kernel.policy import PolicyEngine
from aica_orch.ledger.sqlite_store import SQLiteLedgerStore
from aica_orch.routing.providers import LLMRequest, OllamaAdapter, OpenAICompatAdapter, ProviderError
from aica_orch.routing.registry import ModelRegistry, ModelSpec
from aica_orch.routing.router import ModelRouter
from aica_orch.runtime.engine import ExecuteInput, OrchestratorEngine
from aica_orch.security.exec_audit import ExecAudit
from aica_orch.security.path_guard import PathGuard


async def main():
    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    discovery = OllamaAdapter(ModelSpec(name="discovery", provider="ollama", model_id="discovery",
                                        base_url=base, timeout_seconds=3))
    try:
        models = await discovery.list_models()
    except ProviderError as exc:
        print(f"Ollama is unavailable or inaccessible; start the local service and retry. {exc}")
        return
    selected = os.getenv("AICA_LIVE_OLLAMA_MODEL")
    if selected:
        if selected not in models:
            raise ValueError("AICA_LIVE_OLLAMA_MODEL is not installed")
    else:
        candidates = [name for name in models if not any(
            marker in name.casefold() for marker in ("embed", "bge", "nomic", "e5-", "arctic")
        )]
        selected = next((name for name in ("gemma3:4b", "qwen2.5:7b-instruct") if name in candidates),
                        next(iter(candidates), None))
    if not selected:
        print("No chat model found. Install one or set AICA_LIVE_OLLAMA_MODEL.")
        return
    spec = ModelSpec(name="live-native", provider="ollama", model_id=selected, base_url=base, timeout_seconds=180)
    measurements = []
    class MeasuredOllama(OllamaAdapter):
        async def complete(self, request):
            response = await super().complete(request)
            measurements.append(response)
            return response

    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
        root = Path(folder)
        adapter = MeasuredOllama(spec)
        engine = OrchestratorEngine(SQLiteLedgerStore(root / "ledger.db"),
                                    PolicyEngine(("llm.invoke",), PathGuard([root])),
                                    PermitAuthority({"v1": secrets.token_bytes(32)}, ephemeral=True),
                                    ModelRouter(ModelRegistry([spec]), {spec.name: adapter}),
                                    ExecAudit(root / "audit.jsonl"), permit_ttl_seconds=240)
        request = ExecuteInput("Follow the response rule from the system context.", "live-demo",
                               context="Reply with exactly AICA_CONTEXT_OK and no other text.",
                               estimated_cost=0, max_cost=0, metadata={"allow_cloud_fallback": False})
        first = await engine.execute(request)
        if first.status != "COMPLETED":
            raise RuntimeError(f"Native inference failed: {first.error}")
        replay = await engine.execute(request)
        assert first.output.strip() == "AICA_CONTEXT_OK", "Model did not follow context"
        assert replay.replayed and replay.output == first.output and len(measurements) == 1
        usage = measurements[0]
        print(json.dumps({"route": "native", "model": selected, "output": first.output,
                          "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
                          "latency_ms": round(usage.latency_ms, 2), "replayed": replay.replayed,
                          "native_model_calls": len(measurements)}, ensure_ascii=False))

        compat_spec = spec.model_copy(update={"name": "live-compat", "provider": "openai_compat", "base_url": base + "/v1"})
        compat = OpenAICompatAdapter(compat_spec)
        if not await compat.health_check():
            raise RuntimeError("Ollama OpenAI-compatible /v1/models health check failed")
        response = await compat.complete(LLMRequest("Follow the system response rule.",
                                                    context="Reply with exactly AICA_COMPAT_OK and no other text.", max_tokens=32))
        assert response.text.strip() == "AICA_COMPAT_OK", "Compatible route did not follow context"
        print(json.dumps({"route": "openai_compat", "model": selected, "output": response.text,
                          "input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
                          "latency_ms": round(response.latency_ms, 2)}, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
