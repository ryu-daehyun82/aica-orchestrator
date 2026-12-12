"""Instance-owned, rotating HMAC execution permits."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import time
from dataclasses import asdict, dataclass, fields
from enum import Enum


class Decision(str, Enum):
    COMMIT = "COMMIT"
    DEFER = "DEFER"
    REJECT = "REJECT"


class PermitError(ValueError):
    pass


class PermitInvalid(PermitError):
    pass


class PermitExpired(PermitError):
    pass


@dataclass(frozen=True)
class ExecutionPermit:
    request_id: str
    allowed_capabilities: tuple[str, ...]
    side_effect_scope: tuple[str, ...]
    max_cost: float
    expires_at: float
    policy_version: str
    approval_snapshot_hash: str = ""
    decision: str = "COMMIT"
    kid: str = "v1"

    def allows(self, capability: str, scope: str = "") -> bool:
        if self.decision != Decision.COMMIT or self.expires_at <= time.time():
            return False
        if capability not in self.allowed_capabilities or not self.side_effect_scope or not scope:
            return False
        if capability.startswith("file.") or capability == "exec.command":
            from aica_orch.security.path_guard import PathGuard, PathNotAllowed
            try:
                PathGuard([Path(root) for root in self.side_effect_scope]).ensure_allowed(scope)
                return True
            except (PathNotAllowed, ValueError, OSError, RuntimeError):
                return False
        return scope in self.side_effect_scope


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _decode(value: str) -> bytes:
    return base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)


def _validated(data: dict) -> ExecutionPermit:
    names = {field.name for field in fields(ExecutionPermit)}
    if set(data) != names:
        raise PermitInvalid("Invalid permit fields")
    for name in ("request_id", "policy_version", "approval_snapshot_hash", "decision", "kid"):
        if not isinstance(data[name], str):
            raise PermitInvalid("Invalid permit string field")
    for name in ("allowed_capabilities", "side_effect_scope"):
        if not isinstance(data[name], (list, tuple)) or any(not isinstance(item, str) for item in data[name]):
            raise PermitInvalid("Invalid permit scope")
        data[name] = tuple(data[name])
    for name in ("max_cost", "expires_at"):
        if type(data[name]) not in (int, float) or not math.isfinite(data[name]) or data[name] < 0:
            raise PermitInvalid("Invalid permit numeric field")
    if data["decision"] != Decision.COMMIT or not data["kid"]:
        raise PermitInvalid("Permit must authorize COMMIT")
    return ExecutionPermit(**data)


class PermitAuthority:
    def __init__(self, keys: dict[str, bytes], active_kid: str = "v1", ephemeral: bool = False):
        if active_kid not in keys or any(not kid or not isinstance(key, bytes) or not key for kid, key in keys.items()):
            raise PermitError("Nonempty signing keys and an active key are required")
        self.keys = dict(keys)
        self.active_kid = active_kid
        self.ephemeral = ephemeral

    @classmethod
    def from_env(cls) -> PermitAuthority:
        raw = os.getenv("AICA_PERMIT_SECRET", "").strip()
        if not raw:
            if os.getenv("AICA_ENV", "development").lower() not in {"development", "test"}:
                raise PermitError("AICA_PERMIT_SECRET is required outside development/test")
            return cls({"v1": secrets.token_bytes(32)}, ephemeral=True)
        if ":" not in raw:
            return cls({"v1": raw.encode()})
        keys: dict[str, bytes] = {}
        for entry in raw.split(","):
            kid, separator, secret = entry.strip().partition(":")
            if not separator or not kid or not secret or kid in keys:
                raise PermitError("Invalid signing key map")
            keys[kid] = secret.encode()
        return cls(keys, active_kid=next(iter(keys)))

    def issue(self, *, request_id: str, allowed_capabilities: tuple[str, ...],
              side_effect_scope: tuple[str, ...], max_cost: float = 0.0,
              expires_at: float | None = None, ttl_seconds: float = 60.0,
              policy_version: str = "v1", approval_snapshot_hash: str = "",
              decision: Decision = Decision.COMMIT) -> str | None:
        if decision != Decision.COMMIT:
            return None
        permit = _validated(asdict(ExecutionPermit(
            request_id, allowed_capabilities, side_effect_scope, max_cost,
            time.time() + ttl_seconds if expires_at is None else expires_at,
            policy_version, approval_snapshot_hash, Decision.COMMIT.value, self.active_kid,
        )))
        payload = _encode(json.dumps(asdict(permit), sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
        signature = hmac.digest(self.keys[self.active_kid], payload.encode(), hashlib.sha256)
        return payload + "." + _encode(signature)

    def verify(self, token: str) -> ExecutionPermit:
        try:
            if not isinstance(token, str) or len(token) > 65536:
                raise PermitInvalid("Invalid token length")
            payload, signature = token.split(".")
            data = json.loads(_decode(payload))
            if not isinstance(data, dict):
                raise PermitInvalid("Invalid permit payload")
            key = self.keys.get(data.get("kid"))
            if key is None or not hmac.compare_digest(hmac.digest(key, payload.encode(), hashlib.sha256), _decode(signature)):
                raise PermitInvalid("Invalid permit signature or key")
            permit = _validated(data)
        except (ValueError, TypeError, KeyError, UnicodeError) as exc:
            raise PermitInvalid("Invalid signed permit") from exc
        if permit.expires_at <= time.time():
            raise PermitExpired("Permit has expired")
        return permit
