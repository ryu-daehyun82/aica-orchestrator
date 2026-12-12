import pytest
from aica_orch.security.scope_guard import ScopeGuard


@pytest.mark.parametrize("path,scope", [("/docs", "admin"), ("/openapi.json", "admin"), ("/v1/execute-extra", "admin"), ("/new", "admin"), ("/v1/execute", "ai"), ("/v1/executions/key", "read")])
def test_default_scopes(path, scope):
    assert ScopeGuard.required_scope(path) == scope


@pytest.mark.parametrize("host", ["", "testclient", "example.invalid"])
def test_no_tokens_nonloopback(host):
    assert ScopeGuard(tokens={}).check("/v1/execute", {}, host)[1] == 403


def test_loopback_proxy_spoofing_and_trust():
    guard = ScopeGuard(tokens={})
    assert guard.check("/v1/execute", {}, "::1")[0]
    headers = {"X-Forwarded-For": "127.0.0.1"}
    assert not guard.check("/v1/execute", headers, "127.0.0.1")[0]
    trusted = ScopeGuard(tokens={}, trusted_proxies={"127.0.0.1"})
    assert trusted.check("/v1/execute", headers, "127.0.0.1")[0]
    assert not trusted.check("/v1/execute", {"Forwarded": "for=example.invalid"}, "127.0.0.1")[0]
    assert not trusted.check("/v1/execute", {"X-Real-IP": "example.invalid"}, "127.0.0.1")[0]
    assert not trusted.check("/v1/execute", {"Forwarded": "proto=https"}, "127.0.0.1")[0]
    assert trusted.check("/v1/execute", {"Forwarded": "for=\"[::1]\""}, "127.0.0.1")[0]


def test_auth_hierarchy_env_and_constant_compare(monkeypatch):
    monkeypatch.setenv("AICA_API_TOKENS", "synthetic-ai:ai,read; synthetic-admin:admin; synthetic-read:read")
    guard = ScopeGuard()
    assert guard.check("/v1/execute", {}, "127.0.0.1")[1] == 401
    assert guard.check("/v1/execute", {"authorization": "Bearer synthetic-read"}, "127.0.0.1")[1] == 403
    assert guard.check("/v1/execute", {"authorization": "Bearer synthetic-ai"}, "127.0.0.1")[0]
    assert guard.check("/v1/audit", {"authorization": "Bearer synthetic-admin"}, "127.0.0.1")[0]
    assert guard.check("/v1/execute", {"authorization": "Bearer synthetic-a"}, "127.0.0.1")[1] == 401
    assert guard.check("/health", {}, "example.invalid")[0]
