"""Guarded local operations; this is not an OS isolation boundary."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import subprocess
import time
from typing import Protocol
from aica_orch.kernel.enforce import PermitEnforcer
from aica_orch.security.exec_audit import ExecAudit
from aica_orch.security.path_guard import PathGuard


@dataclass(frozen=True)
class SandboxResult:
    args: tuple[str, ...]
    returncode: int
    stdout: str = ""
    stderr: str = ""
    latency_ms: float = 0.0


class SandboxRunner(Protocol):
    def run(self, args: Sequence[str], *, cwd: Path | str, token: str | None = None,
            timeout: float = 30.0) -> SandboxResult: ...


class LocalGuardedRunner:
    def __init__(self, enforcer: PermitEnforcer, path_guard: PathGuard, audit: ExecAudit):
        self.enforcer, self.path_guard, self.audit = enforcer, path_guard, audit

    def _audit(self, **fields) -> None:
        if not self.audit.record(**fields):
            raise PermissionError("A durable audit record is required before local operations")

    def run(self, args: Sequence[str], *, cwd: Path | str, token: str | None = None,
            timeout: float = 30.0) -> SandboxResult:
        if isinstance(args, (str, bytes)) or not isinstance(args, Sequence) or not args or any(not isinstance(arg, str) or "\0" in arg for arg in args):
            raise TypeError("Commands must be a nonempty argument sequence")
        directory = self.path_guard.ensure_allowed(cwd)
        permit = self.enforcer.require_permit("exec.command", target=str(directory), token=token)
        self._audit(event="exec.start", command=list(args), request_id=permit.request_id, cwd=str(directory))
        start = time.perf_counter()
        try:
            completed = subprocess.run(list(args), cwd=directory, shell=False, capture_output=True,
                                       text=True, timeout=timeout, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            self.audit.record(event="exec.failed", command=list(args), error=str(exc), request_id=permit.request_id)
            raise
        result = SandboxResult(tuple(args), completed.returncode, completed.stdout, completed.stderr,
                               (time.perf_counter() - start) * 1000)
        self._audit(event="exec.completed", command=list(args), returncode=result.returncode, request_id=permit.request_id)
        return result

    def write_file(self, target: Path | str, content: str | bytes, *, token: str | None = None) -> Path:
        path = self.path_guard.ensure_allowed(target)
        permit = self.enforcer.require_permit("file.write", target=str(path), token=token)
        self._audit(event="file.write", target=str(path), request_id=permit.request_id)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
        return path

    def move_file(self, source: Path | str, target: Path | str, *, token: str | None = None) -> Path:
        origin = self.path_guard.ensure_deletable(source)
        destination = self.path_guard.ensure_allowed(target)
        permit = self.enforcer.require_permit("file.move", target=str(origin), token=token)
        self.enforcer.require_permit("file.move", target=str(destination), token=token)
        self._audit(event="file.move", source=str(origin), target=str(destination), request_id=permit.request_id)
        origin.rename(destination)
        return destination

    def delete_file(self, target: Path | str, *, token: str | None = None) -> None:
        path = self.path_guard.ensure_deletable(target)
        permit = self.enforcer.require_permit("file.delete", target=str(path), token=token)
        self._audit(event="file.delete", target=str(path), request_id=permit.request_id)
        if path.is_dir():
            # Recursive directory deletion could include sensitive descendants. Reject it here.
            path.rmdir()
        else:
            path.unlink()
