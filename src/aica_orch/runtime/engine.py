"""One library-first orchestration pipeline; inference never dispatches tools."""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
import os
from pathlib import Path
from uuid import uuid4
import yaml
from pydantic import BaseModel, ConfigDict, Field
from aica_orch.kernel.enforce import PermitEnforcer
from aica_orch.kernel.permit import Decision, PermitAuthority
from aica_orch.kernel.policy import PolicyEngine
from aica_orch.ledger.base import LedgerStore
from aica_orch.ledger.sqlite_store import SQLiteLedgerStore
from aica_orch.routing.providers import LLMRequest
from aica_orch.routing.registry import ModelRegistry
from aica_orch.routing.router import ModelRouter
from aica_orch.runtime.observability import (OrchestrationEnvelope, PolicyTrace, get_current,
                                            reset_current, set_current)
from aica_orch.security.exec_audit import ExecAudit, redact
from aica_orch.security.path_guard import PathGuard


@dataclass(frozen=True)
class ExecuteInput:
    instruction: str
    idempotency_key: str
    context: object = None
    task_type: str = "general"
    prefer_model: str | None = None
    estimated_cost: float = 0.01
    max_cost: float = 0.5
    capability: str | None = None
    target: str | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.instruction.strip() or not self.idempotency_key.strip():
            raise ValueError("Instruction and idempotency key are required")
        for value in (self.estimated_cost, self.max_cost):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Costs must be finite and nonnegative")
        if self.estimated_cost > self.max_cost:
            raise ValueError("Estimated cost exceeds the permit maximum")
        json.dumps(asdict(self), allow_nan=False)


@dataclass(frozen=True)
class ExecuteResult:
    status: str
    execution_key: str
    decision: str
    permit_id: str | None = None
    model: str | None = None
    provider: str | None = None
    output: str = ""
    cost: float = 0.0
    replayed: bool = False
    error: str | None = None
    trace_id: str = ""


class _PolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    allowed_capabilities: tuple[str, ...] = ("llm.invoke",)
    daily_limit: float = Field(default=10.0, ge=0)
    monthly_limit: float = Field(default=100.0, ge=0)
    per_request_limit: float = Field(default=0.5, ge=0)
    permit_ttl_seconds: float = Field(default=60.0, gt=0)


class OrchestratorEngine:
    def __init__(self, ledger: LedgerStore, policy: PolicyEngine, authority: PermitAuthority,
                 router: ModelRouter, audit: ExecAudit, *, enforcer: PermitEnforcer | None = None,
                 daily_limit: float = 10.0, monthly_limit: float = 100.0,
                 per_request_limit: float = 0.5, permit_ttl_seconds: float = 60.0,
                 trace: PolicyTrace | None = None):
        for value in (daily_limit, monthly_limit, per_request_limit, permit_ttl_seconds):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Limits must be finite and nonnegative")
        if permit_ttl_seconds == 0:
            raise ValueError("Permit TTL must be positive")
        self.ledger, self.policy, self.authority, self.router, self.audit = ledger, policy, authority, router, audit
        self.enforcer = enforcer if enforcer is not None else PermitEnforcer(authority, policy, audit)
        self.daily_limit, self.monthly_limit = daily_limit, monthly_limit
        self.per_request_limit, self.permit_ttl_seconds = per_request_limit, permit_ttl_seconds
        self.trace = trace if trace is not None else PolicyTrace()

    @classmethod
    def from_config(cls, models_path: Path | str | None = None, policy_path: Path | str | None = None) -> OrchestratorEngine:
        authority = PermitAuthority.from_env()  # Fail before creating any persistent resources.
        registry = ModelRegistry.from_yaml(models_path or os.getenv("AICA_MODELS_PATH", "config/models.example.yaml"))
        selected_policy = policy_path or os.getenv("AICA_POLICY_PATH", "config/policy.example.yaml")
        with Path(selected_policy).open(encoding="utf-8") as stream:
            config = _PolicyConfig.model_validate(yaml.safe_load(stream))
        policy = PolicyEngine(config.allowed_capabilities, PathGuard.from_env())
        return cls(SQLiteLedgerStore(os.getenv("AICA_LEDGER_PATH", "./aica_ledger.db")), policy, authority,
                   ModelRouter(registry), ExecAudit(Path(os.getenv("AICA_EXEC_AUDIT", "./logs/exec_audit.jsonl"))),
                   daily_limit=config.daily_limit, monthly_limit=config.monthly_limit,
                   per_request_limit=config.per_request_limit, permit_ttl_seconds=config.permit_ttl_seconds)

    async def execute(self, request: ExecuteInput) -> ExecuteResult:
        envelope = get_current() or OrchestrationEnvelope.from_dict({})
        binding = set_current(envelope)
        try:
            return await self._execute(request, envelope)
        finally:
            reset_current(binding)

    async def _execute(self, request: ExecuteInput, envelope: OrchestrationEnvelope) -> ExecuteResult:
        digest = hashlib.sha256(json.dumps(asdict(request), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        key = request.idempotency_key
        state, response = self.ledger.begin_execution(key, digest)
        self.trace.record_event("execution.begin", state=state)
        if state == "REPLAY":
            return replace(ExecuteResult(**response), replayed=True)
        if state in {"CONFLICT", "IN_PROGRESS"}:
            return ExecuteResult(state, key, Decision.REJECT.value if state == "CONFLICT" else Decision.DEFER.value,
                                 error="Idempotency conflict" if state == "CONFLICT" else "Execution is running", trace_id=envelope.trace_id)
        reservation_id: str | None = None
        try:
            capability = request.capability or "llm.invoke"
            policy = self.policy.evaluate(capability, target=request.target)
            self.trace.record_event("policy.decision", decision=policy.decision.value)
            if policy.decision != Decision.COMMIT:
                result = ExecuteResult(policy.decision.value, key, policy.decision.value, error=policy.reason, trace_id=envelope.trace_id)
                self.ledger.complete_execution(key, asdict(result))
                self.audit.record(event="policy.denied", decision=policy.decision.value, request_id=envelope.request_id, error=policy.reason)
                return result
            reservation_id = uuid4().hex
            # Reserve the entire permit ceiling, so estimates cannot under-reserve concurrent spend.
            reserved = self.ledger.reserve_budget(reservation_id, request.max_cost, self.daily_limit,
                                                  self.monthly_limit, self.per_request_limit)
            if not reserved:
                reservation_id = None
                self.ledger.fail_execution(key, "Budget exceeded")
                return ExecuteResult("BUDGET_EXCEEDED", key, Decision.REJECT.value, error="Budget exceeded", trace_id=envelope.trace_id)
            self.trace.record_event("budget.reserved", amount=request.max_cost)
            token = self.authority.issue(request_id=envelope.request_id,
                                         allowed_capabilities=policy.allowed_capabilities,
                                         side_effect_scope=policy.side_effect_scope, max_cost=request.max_cost,
                                         ttl_seconds=self.permit_ttl_seconds, decision=policy.decision)
            self.enforcer.require_permit(capability, target=request.target, request_id=envelope.request_id,
                                         max_cost=request.max_cost, token=token)
            permit_id = hashlib.sha256(token.encode()).hexdigest()
            response = await self.router.route(LLMRequest(request.instruction, request.context,
                                                         request.task_type, metadata=request.metadata),
                                               prefer_model=request.prefer_model,
                                               allow_cloud_fallback=request.metadata.get("allow_cloud_fallback", True))
            overrun = response.cost > request.max_cost
            result = ExecuteResult("COST_EXCEEDED" if overrun else "COMPLETED", key, Decision.COMMIT.value,
                                   permit_id, response.model, response.provider, response.text, response.cost,
                                   error="Provider reported cost above the permit ceiling" if overrun else None,
                                   trace_id=envelope.trace_id)
            # Atomic cost settlement + execution completion. Preserve actual spend even on overrun.
            self.ledger.complete_execution(key, asdict(result), reservation_id=reservation_id, actual_cost=response.cost)
        except asyncio.CancelledError:
            self.ledger.fail_execution(key, "Execution cancelled", reservation_id=reservation_id)
            self.trace.record_event("execution.cancelled")
            raise
        except Exception as exc:
            error = redact(str(exc))
            self.ledger.fail_execution(key, error, reservation_id=reservation_id)
            self.audit.record(event="execution.failed", request_id=envelope.request_id, error=error)
            self.trace.record_event("execution.failed", error=error)
            return ExecuteResult("FAILED", key, Decision.REJECT.value, error=error, trace_id=envelope.trace_id)
        # Telemetry failure must not turn completed inference into a billable retry.
        try:
            self.ledger.record_metric(response.model, response.provider, latency_ms=response.latency_ms, cost=response.cost)
        except Exception:
            self.trace.record_event("metric.failed")
        self.audit.record(event="execution.completed", request_id=envelope.request_id,
                          model=response.model, cost=response.cost, permit_id=permit_id)
        self.trace.record_event("execution.completed", model=response.model, cost=response.cost)
        return result
