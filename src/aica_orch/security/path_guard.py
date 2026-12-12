"""Resolve paths before checking containment and sensitive components."""
from __future__ import annotations

import fnmatch
import os
from pathlib import Path
from typing import Sequence


class PathNotAllowed(ValueError):
    pass


class PathGuard:
    def __init__(self, roots: Sequence[Path] | None = None):
        selected = roots if roots is not None else [Path.cwd()]
        if not selected:
            raise ValueError("At least one allowed root is required")
        self.roots = tuple(Path(root).expanduser().resolve() for root in selected)

    @classmethod
    def from_env(cls) -> PathGuard:
        raw = os.getenv("AICA_ALLOWED_ROOTS", "")
        return cls([Path(part) for part in raw.split(os.pathsep) if part] or None)

    @staticmethod
    def _sensitive(path: Path) -> bool:
        parts = tuple(part.casefold() for part in path.parts)
        patterns = (".env", ".env.*", "*.pem", "*.key", "id_rsa", "id_ed25519")
        return any(fnmatch.fnmatchcase(part, pattern) for part in parts for pattern in patterns) or any(
            parts[index:index + 2] == (".git", "hooks") for index in range(len(parts) - 1)
        )

    def ensure_allowed(self, candidate: Path | str) -> Path:
        try:
            lexical = Path(candidate).expanduser().absolute()
            resolved = lexical.resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise PathNotAllowed("Path cannot be resolved") from exc
        if self._sensitive(lexical) or self._sensitive(resolved):
            raise PathNotAllowed("Sensitive path is blocked")
        if not any(resolved.is_relative_to(root) for root in self.roots):
            raise PathNotAllowed("Path is outside allowed roots")
        return resolved

    def ensure_deletable(self, candidate: Path | str) -> Path:
        resolved = self.ensure_allowed(candidate)
        if resolved in self.roots:
            raise PathNotAllowed("Deleting an allowed root is blocked")
        return resolved
