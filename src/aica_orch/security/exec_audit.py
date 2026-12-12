"""Best-effort JSONL audit storage with recursive credential redaction."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import threading
import time
from collections import deque
from typing import Any


def redact(value: Any) -> Any:
    if isinstance(value, str):
        value = re.sub(r"\b(?:sk-|tok_)[A-Za-z0-9_.-]+", "[REDACTED]", value)
        value = re.sub(r"(?i)\bBearer\s+[^\s\"',;]+", "Bearer [REDACTED]", value)
        return re.sub(r"(?i)\b(password|api[_-]?key|secret|access_token)\s*[=:]\s*(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)", r"\1=[REDACTED]", value)
    if isinstance(value, dict):
        return {key: "[REDACTED]" if str(key).lower() in {"password", "api_key", "authorization", "secret", "token", "access_token"}
                else redact(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [redact(item) for item in value]
    return value


class ExecAudit:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(self, *, command: Any = "", error: str = "", **fields: Any) -> bool:
        try:
            entry = redact({"timestamp": time.time(), "command": command, "error": error, **fields})
            line = json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n"
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
                descriptor = os.open(self.path, flags, 0o600)
                with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
                    try:
                        os.chmod(self.path, 0o600)
                    except OSError:
                        pass
                    stream.write(line)
            return True
        except (OSError, ValueError, TypeError):
            return False

    def tail(self, n: int = 50) -> list[dict]:
        if n <= 0:
            return []
        try:
            with self._lock, self.path.open(encoding="utf-8") as stream:
                lines = deque(stream, maxlen=n)
            entries = []
            for line in lines:
                try:
                    value = json.loads(line)
                    if isinstance(value, dict):
                        entries.append(redact(value))
                except (ValueError, TypeError):
                    continue
            return entries
        except (OSError, UnicodeError):
            return []
