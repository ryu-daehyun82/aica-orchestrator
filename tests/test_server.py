from fastapi.testclient import TestClient
import pytest
from aica_orch.server.app import create_app
from aica_orch.security.scope_guard import ScopeGuard


@pytest.fixture
def client(engine_factory):
    guard = ScopeGuard(tokens={"synthetic-ai": {"ai"}, "synthetic-read": {"read"}, "synthetic-admin": {"admin"}})
    with TestClient(create_app(engine_factory(), guard, ["http://localhost:3000"])) as test_client:
        yield test_client


def auth(scope="ai"):
    return {"Authorization": "Bearer synthetic-" + scope}


def test_health_auth_and_unknown_routes(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/healthz").status_code == 200
    body = {"instruction": "hello", "idempotency_key": "key"}
    assert client.post("/v1/execute", json=body).status_code == 401
    assert client.post("/v1/execute", json=body, headers=auth("read")).status_code == 403
    assert client.get("/docs").status_code == 401
    assert client.get("/openapi.json", headers=auth("read")).status_code == 403
    assert client.get("/unknown", headers=auth()).status_code == 403
    assert client.get("/unknown", headers=auth("admin")).status_code == 404


def test_execute_replay_contract_and_audit(client):
    body = {"instruction": "hello", "idempotency_key": "key", "context": "http context"}
    assert client.post("/v1/execute", json={**body, "extra": 1}, headers=auth()).status_code == 422
    assert client.post("/v1/execute", json={**body, "instruction": " "}, headers=auth()).status_code == 422
    result = client.post("/v1/execute", json=body, headers={**auth(), "X-Trace-ID": "http-trace"})
    assert result.status_code == 200 and result.json()["trace_id"] == "http-trace"
    assert result.headers["x-trace-id"] == "http-trace"
    assert "http context" in result.json()["output"]
    assert client.post("/v1/execute", json=body, headers=auth()).json()["replayed"]
    assert client.post("/v1/execute", json={**body, "instruction": "different"}, headers=auth()).status_code == 409
    assert client.get("/v1/executions/key", headers=auth("read")).json()["status"] == "COMPLETED"
    assert client.get("/v1/audit", headers=auth()).status_code == 403
    assert client.get("/v1/audit", headers=auth("admin")).json()["entries"]


def test_cors_and_duplicate_headers(client, engine_factory):
    response = client.options("/v1/execute", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "Authorization"})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
    denied = client.options("/v1/execute", headers={"Origin": "https://example.invalid", "Access-Control-Request-Method": "POST"})
    assert denied.status_code == 400
    assert client.get("/v1/audit", headers=[("Authorization", "Bearer synthetic-admin"), ("Authorization", "Bearer synthetic-read")]).status_code == 403
    with pytest.raises(ValueError):
        create_app(engine_factory(), cors_origins=["*"])


def test_loopback_no_tokens(engine_factory):
    with TestClient(create_app(engine_factory(), ScopeGuard(tokens={})), client=("127.0.0.1", 12345)) as client:
        assert client.post("/v1/execute", json={"instruction": "hello", "idempotency_key": "key"}).status_code == 200
        assert client.get("/v1/audit", headers={"X-Forwarded-For": "127.0.0.1"}).status_code == 403


def test_default_factory_lifespan_and_production_fail_closed(tmp_path, monkeypatch):
    import json
    from aica_orch.kernel.permit import PermitError
    monkeypatch.setenv("AICA_ENV", "test")
    monkeypatch.delenv("AICA_PERMIT_SECRET", raising=False)
    models = tmp_path / "models.yaml"
    models.write_text(json.dumps({"models": {"offline": {"provider": "fake", "model_id": "fixture"}}}))
    policy = tmp_path / "policy.yaml"
    policy.write_text(json.dumps({"allowed_capabilities": ["llm.invoke"]}))
    monkeypatch.setenv("AICA_MODELS_PATH", str(models))
    monkeypatch.setenv("AICA_POLICY_PATH", str(policy))
    monkeypatch.setenv("AICA_LEDGER_PATH", str(tmp_path / "ledger.db"))
    monkeypatch.setenv("AICA_EXEC_AUDIT", str(tmp_path / "audit.jsonl"))
    monkeypatch.setenv("AICA_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.setenv("AICA_API_TOKENS", "synthetic-ai:ai")
    monkeypatch.setenv("AICA_CORS_ORIGINS", "http://localhost:3000")
    app = create_app()
    assert not (tmp_path / "ledger.db").exists()
    with TestClient(app) as client:
        result = client.post("/v1/execute", headers=auth(), json={"instruction": "hello", "idempotency_key": "key"})
        assert result.status_code == 200
    monkeypatch.setenv("AICA_ENV", "production")
    monkeypatch.setenv("AICA_LEDGER_PATH", str(tmp_path / "never-created.db"))
    with pytest.raises(PermitError), TestClient(create_app()):
        pass
    assert not (tmp_path / "never-created.db").exists()
