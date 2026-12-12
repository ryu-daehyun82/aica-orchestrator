"""Optional FastAPI factory; importing this module starts no engine or files."""
from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict
import os
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from aica_orch.runtime.engine import ExecuteInput, OrchestratorEngine
from aica_orch.runtime.observability import EnvelopeMiddleware
from aica_orch.security.scope_guard import ScopeGuard, ScopeGuardMiddleware
from aica_orch.server.schemas import ExecuteRequest, ExecuteResponse, HealthResponse


def create_app(engine: OrchestratorEngine | None = None, scope_guard: ScopeGuard | None = None,
               cors_origins: list[str] | None = None) -> FastAPI:
    origins = cors_origins if cors_origins is not None else [origin.strip() for origin in os.getenv("AICA_CORS_ORIGINS", "").split(",") if origin.strip()]
    if any("*" in origin for origin in origins):
        raise ValueError("CORS requires explicit origins")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine if engine is not None else OrchestratorEngine.from_config()
        yield

    app = FastAPI(title="AICA Orchestrator", version="0.1.0", lifespan=lifespan)
    app.state.engine = engine

    def current_engine() -> OrchestratorEngine:
        if app.state.engine is None:
            raise HTTPException(503, "Engine has not started")
        return app.state.engine

    @app.get("/health", response_model=HealthResponse)
    @app.get("/healthz", response_model=HealthResponse, include_in_schema=False)
    def health():
        return HealthResponse()

    @app.post("/v1/execute", response_model=ExecuteResponse)
    async def execute(request: ExecuteRequest):
        result = await current_engine().execute(ExecuteInput(**request.model_dump()))
        statuses = {"CONFLICT": 409, "IN_PROGRESS": 409, "REJECT": 403,
                    "DEFER": 202, "BUDGET_EXCEEDED": 429, "FAILED": 502, "COST_EXCEEDED": 502}
        return JSONResponse(asdict(result), status_code=statuses.get(result.status, 200))

    @app.get("/v1/executions/{key}")
    def execution(key: str):
        result = current_engine().ledger.get_execution(key)
        if result is None:
            raise HTTPException(404, "Execution not found")
        return result

    @app.get("/v1/audit")
    def audit(n: int = Query(default=50, ge=1, le=1000)):
        return {"entries": current_engine().audit.tail(n)}

    # CORS handles browser preflight before authentication; actual requests always reach ScopeGuard.
    app.add_middleware(ScopeGuardMiddleware, guard=scope_guard if scope_guard is not None else ScopeGuard())
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                       allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type", "X-Request-ID", "X-Trace-ID"])
    app.add_middleware(EnvelopeMiddleware)
    return app
