"""Request-local envelopes and explicitly instantiated event traces."""
from __future__ import annotations

from collections import Counter
from contextvars import ContextVar, Token
from dataclasses import dataclass
import threading
import time
from typing import Callable, Mapping
from uuid import uuid4
from aica_orch.security.exec_audit import redact


@dataclass(frozen=True)
class OrchestrationEnvelope:
    request_id: str
    trace_id: str
    source: str = "library"
    traceparent: str = ""

    @classmethod
    def from_dict(cls, data: Mapping) -> OrchestrationEnvelope:
        return cls(str(data.get("request_id") or uuid4().hex), str(data.get("trace_id") or uuid4().hex),
                   str(data.get("source", "library")), str(data.get("traceparent", "")))

    @classmethod
    def from_http(cls, headers: Mapping[str, str]) -> OrchestrationEnvelope:
        normalized = {key.lower(): value for key, value in headers.items()}
        return cls.from_dict({"request_id": normalized.get("x-request-id"),
                              "trace_id": normalized.get("x-trace-id"), "source": "http",
                              "traceparent": normalized.get("traceparent", "")})

    def set_current(self) -> Token:
        return set_current(self)

    @staticmethod
    def reset_current(token: Token) -> None:
        reset_current(token)


# A ContextVar is only a binding slot; no resource or singleton engine is created.
_current: ContextVar[OrchestrationEnvelope | None] = ContextVar("aica_envelope", default=None)


def get_current() -> OrchestrationEnvelope | None:
    return _current.get()


def set_current(envelope: OrchestrationEnvelope) -> Token:
    return _current.set(envelope)


def reset_current(token: Token) -> None:
    _current.reset(token)


class PolicyTrace:
    def __init__(self, sink: Callable[[dict], None] | None = None):
        self.sink = sink
        self._counts: Counter = Counter()
        self._sink_errors = 0
        self._lock = threading.Lock()

    def record_event(self, event: str, **fields) -> dict:
        envelope = get_current()
        entry = redact({**fields, "event": event, "timestamp": time.time(),
                        "trace_id": envelope.trace_id if envelope else "",
                        "request_id": envelope.request_id if envelope else ""})
        with self._lock:
            self._counts[event] += 1
        if self.sink is not None:
            try:
                self.sink(entry)
            except Exception:
                with self._lock:
                    self._sink_errors += 1
        return entry

    def stats(self) -> dict:
        with self._lock:
            return {"total": sum(self._counts.values()), "events": dict(self._counts), "sink_errors": self._sink_errors}


class EnvelopeMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {key.decode("latin-1"): value.decode("latin-1") for key, value in scope.get("headers", [])}
        envelope = OrchestrationEnvelope.from_http(headers)
        token = set_current(envelope)

        async def send_with_trace(message):
            if message["type"] == "http.response.start":
                message = {**message, "headers": list(message.get("headers", [])) + [
                    (b"x-request-id", envelope.request_id.encode("latin-1", errors="replace")),
                    (b"x-trace-id", envelope.trace_id.encode("latin-1", errors="replace"))]}
            await send(message)

        try:
            await self.app(scope, receive, send_with_trace)
        finally:
            reset_current(token)
