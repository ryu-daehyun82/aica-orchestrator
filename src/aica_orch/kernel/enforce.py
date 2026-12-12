"""Verify every permit immediately before a guarded operation."""
from __future__ import annotations

import math
from uuid import uuid4
from aica_orch.kernel.permit import Decision, ExecutionPermit, PermitAuthority, PermitError
from aica_orch.kernel.policy import PolicyEngine
from aica_orch.security.exec_audit import ExecAudit


class NotPermitted(PermissionError):
    def __init__(self, decision: Decision, reason: str):
        self.decision, self.reason = decision, reason
        super().__init__(reason)


class PermitEnforcer:
    def __init__(self, authority: PermitAuthority, policy: PolicyEngine, audit: ExecAudit | None = None):
        self.authority, self.policy, self.audit = authority, policy, audit

    def require_permit(self, capability: str, *, target: str | None = None,
                       request_id: str = "", max_cost: float = 0.0,
                       token: str | None = None) -> ExecutionPermit:
        decision, reason = Decision.REJECT, "Permit does not allow this operation"
        try:
            if isinstance(max_cost, bool) or not isinstance(max_cost, (int, float)) or not math.isfinite(max_cost) or max_cost < 0:
                raise NotPermitted(Decision.REJECT, "Invalid cost limit")
            if token is None:
                result = self.policy.evaluate(capability, target=target)
                decision, reason = result.decision, result.reason
                if decision != Decision.COMMIT:
                    raise NotPermitted(decision, reason)
                token = self.authority.issue(request_id=request_id or uuid4().hex,
                                             allowed_capabilities=result.allowed_capabilities,
                                             side_effect_scope=result.side_effect_scope, max_cost=max_cost)
            permit = self.authority.verify(token)
            scope = target or (str(self.policy.path_guard.roots[0]) if capability == "exec.command" else "inference")
            if not permit.allows(capability, scope) or max_cost > permit.max_cost:
                raise NotPermitted(Decision.REJECT, "Permit scope or cost limit exceeded")
            if request_id and request_id != permit.request_id:
                raise NotPermitted(Decision.REJECT, "Permit request does not match")
            return permit
        except (PermitError, NotPermitted) as exc:
            if self.audit is not None:
                self.audit.record(event="permit.denied", capability=capability, request_id=request_id, error=str(exc))
            if isinstance(exc, NotPermitted):
                raise
            raise NotPermitted(Decision.REJECT, "Invalid or expired permit") from exc
