"""Strict HTTP contracts shared with the library pipeline."""
from typing import Any
from pydantic import BaseModel, ConfigDict, Field, model_validator
from aica_orch.runtime.engine import ExecuteInput


class ExecuteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    instruction: str = Field(min_length=1, max_length=100000)
    idempotency_key: str = Field(min_length=1, max_length=256)
    context: Any = None
    task_type: str = "general"
    prefer_model: str | None = None
    estimated_cost: float = Field(default=0.01, ge=0)
    max_cost: float = Field(default=0.5, ge=0)
    capability: str | None = None
    target: str | None = None
    metadata: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_library_input(self):
        ExecuteInput(**self.model_dump())
        return self


class ExecuteResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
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


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: str = "ok"
