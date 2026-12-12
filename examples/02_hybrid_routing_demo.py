"""Offline simulation of local failure, cloud fallback and budget settlement."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from aica_orch.kernel.permit import PermitAuthority
from aica_orch.kernel.policy import PolicyEngine
from aica_orch.ledger.sqlite_store import SQLiteLedgerStore
from aica_orch.routing.providers import FakeProvider
from aica_orch.routing.registry import ModelRegistry
from aica_orch.routing.router import ModelRouter
from aica_orch.runtime.engine import ExecuteInput, OrchestratorEngine
from aica_orch.security.exec_audit import ExecAudit
from aica_orch.security.path_guard import PathGuard


async def main():
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
        root = Path(folder)
        registry = ModelRegistry.from_dict({name: {"provider": "fake", "model_id": "demo", "tier": tier}
                                             for name, tier in (("local", "local"), ("cloud", "cloud"))})
        providers = {name: FakeProvider(spec, fail=name == "local", cost=0.02) for name, spec in registry.models.items()}
        ledger = SQLiteLedgerStore(root / "ledger.db")
        observed = []
        class ObservedCloud:
            async def complete(self, request):
                observed.append(ledger.budget_summary()["active_reserved"])
                return await providers["cloud"].complete(request)
        router = ModelRouter(registry, {"local": providers["local"], "cloud": ObservedCloud()})
        engine = OrchestratorEngine(ledger, PolicyEngine(path_guard=PathGuard([root])),
                                    PermitAuthority.from_env(), router, ExecAudit(root / "audit.jsonl"))
        result = await engine.execute(ExecuteInput("Hybrid demo", "hybrid-key", context="Preserved context"))
        assert result.model == "cloud" and observed == [0.5]
        summary = ledger.budget_summary()
        assert summary["daily_spent"] == 0.02 and summary["active_reserved"] == 0
        print("SIMULATED fallback:", result.model, "reserved:", observed[0], "settlement:", summary)


if __name__ == "__main__":
    asyncio.run(main())
