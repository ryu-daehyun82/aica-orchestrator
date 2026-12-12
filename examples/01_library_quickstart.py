"""Offline library execution and replay; all temporary files stay in this checkout."""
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
        registry = ModelRegistry.from_dict({"offline": {"provider": "fake", "model_id": "demo", "tier": "local"}})
        engine = OrchestratorEngine(SQLiteLedgerStore(root / "ledger.db"),
                                    PolicyEngine(path_guard=PathGuard([root])),
                                    PermitAuthority.from_env(),
                                    ModelRouter(registry, {"offline": FakeProvider(registry.models["offline"])}),
                                    ExecAudit(root / "audit.jsonl"))
        request = ExecuteInput("Say hello", "demo-key", context="Offline example")
        first, second = await engine.execute(request), await engine.execute(request)
        assert first.status == "COMPLETED" and second.replayed
        print(first.status, "replayed:", second.replayed)
        print(first.output)


if __name__ == "__main__":
    asyncio.run(main())
