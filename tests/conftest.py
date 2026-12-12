import pytest
from aica_orch.kernel.permit import PermitAuthority
from aica_orch.kernel.policy import PolicyEngine
from aica_orch.ledger.sqlite_store import SQLiteLedgerStore
from aica_orch.routing.registry import ModelRegistry
from aica_orch.routing.providers import FakeProvider
from aica_orch.routing.router import ModelRouter
from aica_orch.runtime.engine import OrchestratorEngine
from aica_orch.security.exec_audit import ExecAudit
from aica_orch.security.path_guard import PathGuard


@pytest.fixture
def authority():
    return PermitAuthority({"v1": b"synthetic-test-signing-material"})


@pytest.fixture
def engine_factory(tmp_path, authority):
    def make(*, cost=0.05, fail=False, **limits):
        registry = ModelRegistry.from_dict({"offline": {"provider": "fake", "model_id": "fixture", "tier": "local"}})
        router = ModelRouter(registry, {"offline": FakeProvider(registry.models["offline"], cost=cost, fail=fail)})
        return OrchestratorEngine(SQLiteLedgerStore(tmp_path / "ledger.db"),
                                  PolicyEngine(("llm.invoke", "file.write", "file.move", "file.delete", "exec.command"), PathGuard([tmp_path])),
                                  authority, router, ExecAudit(tmp_path / "audit.jsonl"), **limits)
    return make
