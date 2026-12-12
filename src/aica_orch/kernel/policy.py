"""Deterministic capability and path decisions."""
from __future__ import annotations

from dataclasses import dataclass
from aica_orch.kernel.permit import Decision
from aica_orch.security.path_guard import PathGuard, PathNotAllowed


@dataclass(frozen=True)
class PolicyDecision:
    decision: Decision
    reason: str
    allowed_capabilities: tuple[str, ...]
    side_effect_scope: tuple[str, ...]


class PolicyEngine:
    def __init__(self, allowed_capabilities: tuple[str, ...] = ("llm.invoke",),
                 path_guard: PathGuard | None = None, require_target_for_file_ops: bool = True):
        self.allowed_capabilities = tuple(allowed_capabilities)
        self.path_guard = path_guard if path_guard is not None else PathGuard.from_env()
        self.require_target_for_file_ops = require_target_for_file_ops

    def evaluate(self, capability: str, *, target: str | None = None) -> PolicyDecision:
        if capability not in self.allowed_capabilities:
            return PolicyDecision(Decision.REJECT, "Capability is not allowed", (), ())
        file_op = capability in {"file.write", "file.move", "file.delete"}
        if file_op and not target and self.require_target_for_file_ops:
            return PolicyDecision(Decision.DEFER, "A file target is required", (), ())
        if target is not None:
            try:
                check = self.path_guard.ensure_deletable if capability == "file.delete" else self.path_guard.ensure_allowed
                scope = (str(check(target)),)
            except PathNotAllowed:
                return PolicyDecision(Decision.REJECT, "Target is not allowed", (), ())
        elif capability == "exec.command" or file_op:
            scope = tuple(str(root) for root in self.path_guard.roots)
        else:
            scope = ("inference",)
        return PolicyDecision(Decision.COMMIT, "Allowed by policy", (capability,), scope)
