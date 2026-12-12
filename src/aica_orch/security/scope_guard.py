"""HTTP authentication without requiring the optional server dependencies."""
from __future__ import annotations

import hmac
import ipaddress
import json
import os
from collections.abc import Mapping

PUBLIC_PATHS = frozenset({"/health", "/healthz"})
SCOPE_RULES = (("/v1/execute", "ai"), ("/v1/executions", "read"),
               ("/v1/audit", "admin"), ("/v1/models", "read"))
PROXY_HEADERS = frozenset({"x-forwarded-for", "forwarded", "x-real-ip"})


def _loopback(host: str) -> bool:
    try:
        return host in {"127.0.0.1", "::1"} and ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class ScopeGuard:
    def __init__(self, tokens: dict[str, set[str]] | None = None, trusted_proxies: set[str] | None = None):
        if tokens is None:
            tokens = {}
            for entry in os.getenv("AICA_API_TOKENS", "").split(";"):
                if not entry.strip():
                    continue
                token, separator, scopes = entry.strip().partition(":")
                if not separator or not token or not scopes:
                    raise ValueError("Invalid AICA_API_TOKENS configuration")
                tokens[token] = {scope.strip() for scope in scopes.split(",") if scope.strip()}
        self.tokens = {key: set(value) for key, value in tokens.items()}
        self.trusted_proxies = set(trusted_proxies) if trusted_proxies is not None else {
            part.strip() for part in os.getenv("AICA_TRUSTED_PROXIES", "").split(",") if part.strip()
        }

    @staticmethod
    def required_scope(path: str) -> str:
        return next((scope for prefix, scope in SCOPE_RULES if path == prefix or path.startswith(prefix + "/")), "admin")

    def check(self, path: str, headers: Mapping[str, str], client_host: str) -> tuple[bool, int, str]:
        if path in PUBLIC_PATHS:
            return True, 200, "Public health endpoint"
        headers = {key.lower(): value for key, value in headers.items()}
        forwarded = any(key in headers for key in PROXY_HEADERS)
        if forwarded and client_host not in self.trusted_proxies:
            return False, 403, "Untrusted proxy headers"
        if not self.tokens:
            if not _loopback(client_host):
                return False, 403, "Unauthenticated access requires loopback"
            # Trusted forwarding is accepted only when every forwarded origin is also loopback.
            origins = []
            if "x-forwarded-for" in headers:
                origins.extend(part.strip() for part in headers["x-forwarded-for"].split(","))
            if "x-real-ip" in headers:
                origins.append(headers["x-real-ip"].strip())
            if "forwarded" in headers:
                for element in headers["forwarded"].split(","):
                    values = [part.strip()[4:].strip('"').strip("[]") for part in element.split(";") if part.strip().lower().startswith("for=")]
                    if not values:
                        return False, 403, "Invalid forwarded origin"
                    origins.extend(values)
            if any(not _loopback(origin) for origin in origins):
                return False, 403, "Unauthenticated forwarded origin requires loopback"
            return True, 200, "Loopback development access"
        scheme, separator, candidate = headers.get("authorization", "").partition(" ")
        matched: set[str] | None = None
        for token, scopes in self.tokens.items():
            equal = hmac.compare_digest(token.encode(), candidate.encode())
            if equal and separator and scheme.lower() == "bearer":
                matched = scopes
        if matched is None:
            return False, 401, "Bearer authentication required"
        required = self.required_scope(path)
        effective = set(matched)
        if "admin" in matched:
            effective.update({"ai", "read", "admin"})
        if "ai" in matched:
            effective.add("read")
        if required not in effective:
            return False, 403, "Insufficient scope"
        return True, 200, "Authorized"


class ScopeGuardMiddleware:
    def __init__(self, app, guard: ScopeGuard):
        self.app, self.guard = app, guard

    async def __call__(self, scope, receive, send):
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        # Duplicate forwarding/auth headers are rejected rather than silently overwritten.
        pairs = [(key.decode("latin-1").lower(), value.decode("latin-1")) for key, value in scope.get("headers", [])]
        sensitive = PROXY_HEADERS | {"authorization"}
        duplicate = any(sum(key == name for key, _ in pairs) > 1 for name in sensitive)
        headers = dict(pairs)
        client = scope.get("client")
        allowed, status, reason = (False, 403, "Ambiguous authentication headers") if duplicate else self.guard.check(scope["path"], headers, client[0] if client else "")
        if allowed:
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            body = json.dumps({"detail": reason}).encode()
            response_headers = [(b"content-type", b"application/json")]
            if status == 401:
                response_headers.append((b"www-authenticate", b"Bearer"))
            await send({"type": "http.response.start", "status": status, "headers": response_headers})
            await send({"type": "http.response.body", "body": body})
