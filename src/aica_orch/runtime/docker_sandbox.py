"""Explicit, permit-gated container execution with restricted defaults."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import time
import unicodedata
from uuid import uuid4

from aica_orch.kernel.enforce import PermitEnforcer
from aica_orch.runtime.sandbox import SandboxResult
from aica_orch.security.exec_audit import ExecAudit
from aica_orch.security.path_guard import PathGuard


class SandboxUnavailableError(RuntimeError):
    """The configured container CLI or daemon is unavailable."""


def _word(value: str) -> bool:
    return isinstance(value, str) and bool(value) and not any(
        char.isspace() or unicodedata.category(char).startswith("C") for char in value
    )


@dataclass(frozen=True)
class DockerSandboxConfig:
    image: str = "python:3.11-slim"
    runtime_bin: str = "docker"
    network_mode: str = "none"
    memory: str = "512m"
    cpus: str = "1.0"
    pids_limit: int = 64
    read_only_root: bool = True
    mount_read_only: bool = True
    tmpfs_size: str = "64m"
    user: str = "65534:65534"
    workdir: str = "/workspace"

    def __post_init__(self):
        if not _word(self.image) or self.image.startswith("-"):
            raise ValueError("Image must be a nonempty reference without whitespace, controls or leading '-' ")
        if not _word(self.runtime_bin) or Path(self.runtime_bin).name not in {"docker", "podman", "nerdctl"}:
            raise ValueError("Runtime basename must be docker, podman or nerdctl")
        if not isinstance(self.network_mode, str) or self.network_mode not in {"none", "bridge", "host"}:
            raise ValueError("Network mode must be none, bridge or host")
        for value in (self.memory, self.tmpfs_size):
            if not isinstance(value, str) or not re.fullmatch(r"[1-9][0-9]*[bkmg]?", value, re.IGNORECASE):
                raise ValueError("Memory and tmpfs sizes must be positive byte quantities (optional b/k/m/g)")
        if (not isinstance(self.cpus, str) or not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)", self.cpus)
                or not math.isfinite(float(self.cpus)) or float(self.cpus) <= 0):
            raise ValueError("CPUs must be a finite positive decimal string")
        if type(self.pids_limit) is not int or self.pids_limit <= 0:
            raise ValueError("PID limit must be a positive integer")
        if type(self.read_only_root) is not bool or type(self.mount_read_only) is not bool:
            raise ValueError("Read-only settings must be booleans")
        if not isinstance(self.user, str) or not re.fullmatch(r"[0-9]+(?::[0-9]+)?", self.user):
            raise ValueError("Container user must be a numeric UID or UID:GID")
        if (not _word(self.workdir) or not self.workdir.startswith("/") or self.workdir.startswith("//")
                or PurePosixPath(self.workdir) == PurePosixPath("/") or ".." in PurePosixPath(self.workdir).parts
                or any(char in self.workdir for char in ",:")):
            raise ValueError("Workdir must be an absolute container directory without mount delimiters")


class DockerSandboxRunner:
    def __init__(self, enforcer: PermitEnforcer, path_guard: PathGuard, audit: ExecAudit,
                 config: DockerSandboxConfig | None = None):
        self.enforcer, self.path_guard, self.audit = enforcer, path_guard, audit
        self.config = config if config is not None else DockerSandboxConfig()

    def is_available(self) -> bool:
        if shutil.which(self.config.runtime_bin) is None:
            return False
        try:
            result = subprocess.run([self.config.runtime_bin, "info"], shell=False, capture_output=True,
                                    text=True, timeout=3.0, check=False)
            return result.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    @staticmethod
    def _args(args: Sequence[str]) -> tuple[str, ...]:
        if isinstance(args, (str, bytes)) or not isinstance(args, Sequence) or not args:
            raise TypeError("Commands must be a nonempty argument sequence")
        command = tuple(args)
        if any(not isinstance(arg, str) or "\0" in arg for arg in command):
            raise TypeError("Commands must contain strings without NUL characters")
        return command

    def _directory(self, cwd: Path | str) -> Path:
        directory = self.path_guard.ensure_allowed(cwd)
        if not directory.is_dir():
            raise NotADirectoryError("Sandbox cwd must be an existing directory")
        # --mount parses comma-separated fields even when shell=False.
        if "," in str(directory) or any(unicodedata.category(char).startswith("C") for char in str(directory)):
            raise ValueError("Sandbox cwd contains container mount delimiters or controls")
        return directory

    def build_command(self, args: Sequence[str], *, cwd: Path, container_name: str) -> list[str]:
        command = self._args(args)
        directory = self._directory(cwd)
        if not isinstance(container_name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", container_name):
            raise ValueError("Invalid container name")
        cfg = self.config
        result = [cfg.runtime_bin, "run", "--rm", "--init", "--name", container_name,
                  "--network", cfg.network_mode, "--cap-drop=ALL", "--security-opt=no-new-privileges",
                  "--pids-limit", str(cfg.pids_limit), "--memory", cfg.memory, "--cpus", cfg.cpus,
                  "--user", cfg.user, "--workdir", cfg.workdir]
        if cfg.read_only_root:
            result.append("--read-only")
        result += ["--tmpfs", f"/tmp:rw,noexec,nosuid,size={cfg.tmpfs_size}",
                   "--mount", f"type=bind,source={directory},target={cfg.workdir}" + (",readonly" if cfg.mount_read_only else ""),
                   cfg.image, *command]
        return result

    def _audit(self, **fields) -> None:
        if not self.audit.record(**fields):
            raise PermissionError("A durable audit record is required for container execution")

    def run(self, args: Sequence[str], *, cwd: Path | str, token: str | None = None,
            timeout: float = 30.0) -> SandboxResult:
        command = self._args(args)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Timeout must be finite and positive")
        directory = self._directory(cwd)
        permit = self.enforcer.require_permit("exec.command", target=str(directory), token=token)
        if not self.is_available():
            self.audit.record(event="exec.container.unavailable", command=list(command),
                              request_id=permit.request_id, cwd=str(directory), error="Container runtime unavailable")
            raise SandboxUnavailableError("Container runtime binary or daemon is unavailable")
        name = "aica-sandbox-" + uuid4().hex
        cmd = self.build_command(command, cwd=directory, container_name=name)
        fields = {"command": cmd, "container_name": name, "request_id": permit.request_id, "cwd": str(directory)}
        self._audit(event="exec.container.start", **fields)
        start = time.perf_counter()
        try:
            completed = subprocess.run(cmd, shell=False, capture_output=True, text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            cleanup = "removed"
            try:
                removed = subprocess.run([self.config.runtime_bin, "rm", "-f", name], shell=False,
                                         capture_output=True, text=True, timeout=5.0, check=False)
                if removed.returncode != 0:
                    cleanup = "failed"
            except (OSError, subprocess.SubprocessError):
                cleanup = "failed"
            self.audit.record(event="exec.container.timeout", error="Container command timed out",
                              cleanup=cleanup, **fields)
            raise
        except (OSError, subprocess.SubprocessError) as exc:
            self.audit.record(event="exec.container.failed", error=str(exc), **fields)
            raise
        result = SandboxResult(command, completed.returncode, completed.stdout, completed.stderr,
                               (time.perf_counter() - start) * 1000)
        self._audit(event="exec.container.completed", returncode=result.returncode, **fields)
        return result
