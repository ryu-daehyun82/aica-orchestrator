import base64
import hashlib
import hmac
import json
import time
import pytest
from aica_orch.kernel.permit import Decision, PermitAuthority, PermitError, PermitExpired, PermitInvalid
from aica_orch.kernel.enforce import NotPermitted, PermitEnforcer
from aica_orch.kernel.policy import PolicyEngine
from aica_orch.security.path_guard import PathGuard


def issue(authority, **kwargs):
    data = dict(request_id="request", allowed_capabilities=("llm.invoke",), side_effect_scope=("inference",))
    return authority.issue(**{**data, **kwargs})


def test_issue_verify_and_immutability(authority):
    permit = authority.verify(issue(authority))
    assert permit.request_id == "request"
    assert permit.allows("llm.invoke", "inference")
    with pytest.raises(AttributeError):
        permit.max_cost = 7


@pytest.mark.parametrize("decision", [Decision.REJECT, Decision.DEFER])
def test_no_noncommit_token(authority, decision):
    assert issue(authority, decision=decision) is None


@pytest.mark.parametrize("token", ["invalid", "x.y.z", "{}.eA", "AA.AA", "*.**"])
def test_malformed(authority, token):
    with pytest.raises(PermitInvalid):
        authority.verify(token)


def test_tamper_and_unknown_key(authority):
    token = issue(authority)
    payload, signature = token.split(".")
    altered = ("A" if payload[0] != "A" else "B") + payload[1:]
    with pytest.raises(PermitInvalid):
        authority.verify(altered + "." + signature)
    with pytest.raises(PermitInvalid):
        PermitAuthority({"other": b"synthetic-other"}, "other").verify(token)


def test_expiry(authority):
    with pytest.raises(PermitExpired):
        authority.verify(issue(authority, expires_at=time.time()))


def test_rotation_and_env(monkeypatch, authority):
    old = issue(authority)
    rotated = PermitAuthority({**authority.keys, "v2": b"synthetic-next"}, "v2")
    assert rotated.verify(old).kid == "v1"
    assert rotated.verify(issue(rotated)).kid == "v2"
    monkeypatch.setenv("AICA_PERMIT_SECRET", "v2:synthetic-next,v1:synthetic-old")
    assert PermitAuthority.from_env().active_kid == "v2"
    monkeypatch.setenv("AICA_PERMIT_SECRET", "synthetic-single")
    assert not PermitAuthority.from_env().ephemeral


@pytest.mark.parametrize("environment", ["production", "staging"])
def test_fail_closed(monkeypatch, environment):
    monkeypatch.delenv("AICA_PERMIT_SECRET", raising=False)
    monkeypatch.setenv("AICA_ENV", environment)
    with pytest.raises(PermitError):
        PermitAuthority.from_env()


@pytest.mark.parametrize("environment", ["development", "test"])
def test_development_ephemeral(monkeypatch, environment):
    monkeypatch.delenv("AICA_PERMIT_SECRET", raising=False)
    monkeypatch.setenv("AICA_ENV", environment)
    assert PermitAuthority.from_env().ephemeral


def test_empty_scope_and_path_prefix(authority, tmp_path):
    permit = authority.verify(issue(authority, side_effect_scope=()))
    assert not permit.allows("llm.invoke", "inference")
    permit = authority.verify(issue(authority, allowed_capabilities=("file.write",), side_effect_scope=(str(tmp_path / "safe"),)))
    assert permit.allows("file.write", str(tmp_path / "safe" / "file"))
    assert not permit.allows("file.write", str(tmp_path / "safe-escape" / "file"))
    assert not permit.allows("file.write", str(tmp_path / "safe" / ".env"))


@pytest.mark.parametrize("field,value", [("max_cost", -1), ("expires_at", float("nan")), ("allowed_capabilities", "all"), ("unknown", True)])
def test_signed_schema_rejected(authority, field, value):
    token = issue(authority)
    data = json.loads(base64.urlsafe_b64decode(token.split(".")[0] + "=="))
    data[field] = value
    payload = base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=")
    sig = base64.urlsafe_b64encode(hmac.digest(authority.keys["v1"], payload, hashlib.sha256)).rstrip(b"=")
    with pytest.raises(PermitInvalid):
        authority.verify(payload.decode() + "." + sig.decode())


def test_enforcer_checks_existing_token_and_cost(authority, tmp_path):
    enforcer = PermitEnforcer(authority, PolicyEngine(path_guard=PathGuard([tmp_path])))
    token = issue(authority, max_cost=0.1)
    assert enforcer.require_permit("llm.invoke", request_id="request", token=token).kid == "v1"
    for kwargs in ({"max_cost": 0.2}, {"request_id": "wrong"}, {"target": str(tmp_path / "unscoped")}):
        with pytest.raises(NotPermitted):
            enforcer.require_permit("llm.invoke", token=token, **kwargs)
    with pytest.raises(NotPermitted):
        enforcer.require_permit("unknown")
    assert enforcer.require_permit("llm.invoke").decision == "COMMIT"
