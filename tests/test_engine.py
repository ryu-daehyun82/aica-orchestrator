import asyncio
from dataclasses import replace
import pytest
from aica_orch.runtime.engine import ExecuteInput
from aica_orch.runtime.observability import OrchestrationEnvelope, PolicyTrace, get_current, reset_current, set_current


async def test_full_pipeline_replay_and_hash_conflict(engine_factory):
    engine = engine_factory()
    request = ExecuteInput("hello", "key", context="context included")
    first = await engine.execute(request)
    replay = await engine.execute(request)
    assert first.status == "COMPLETED" and first.decision == "COMMIT"
    assert "context included" in first.output and first.permit_id
    assert replay.replayed and replay.permit_id == first.permit_id
    assert engine.ledger.budget_summary() == {"daily_spent": 0.05, "monthly_spent": 0.05, "active_reserved": 0.0}
    assert (await engine.execute(replace(request, instruction="different"))).status == "CONFLICT"
    assert get_current() is None


async def test_budget_exceed_no_model_call(engine_factory):
    engine = engine_factory(daily_limit=0.4)
    result = await engine.execute(ExecuteInput("hello", "key"))
    assert result.status == "BUDGET_EXCEEDED"
    assert engine.ledger.get_execution("key")["status"] == "FAILED"
    assert engine.ledger.budget_summary()["active_reserved"] == 0


@pytest.mark.parametrize("capability,target,status", [("file.write", None, "DEFER"), ("unknown", None, "REJECT"), ("file.write", "../outside", "REJECT")])
async def test_defer_reject(engine_factory, capability, target, status):
    engine = engine_factory()
    request = ExecuteInput("hello", "key", capability=capability, target=target)
    result = await engine.execute(request)
    assert result.status == status
    assert (await engine.execute(request)).replayed
    assert engine.ledger.budget_summary()["active_reserved"] == 0


async def test_failure_release_retry(engine_factory):
    engine = engine_factory(fail=True)
    result = await engine.execute(ExecuteInput("hello", "key"))
    assert result.status == "FAILED"
    assert engine.ledger.budget_summary()["active_reserved"] == 0
    assert engine.ledger.get_execution("key")["status"] == "FAILED"
    await engine.execute(ExecuteInput("hello", "key"))
    assert engine.ledger.get_execution("key")["attempt_count"] == 2


async def test_actual_cost_overrun_accounted_and_replayed(engine_factory):
    engine = engine_factory(cost=0.75)
    request = ExecuteInput("hello", "key")
    assert (await engine.execute(request)).status == "COST_EXCEEDED"
    assert engine.ledger.budget_summary()["daily_spent"] == 0.75
    assert (await engine.execute(request)).replayed


async def test_cancellation_releases_and_in_progress(engine_factory):
    engine = engine_factory()
    started = asyncio.Event()
    class Waiting:
        async def complete(self, request):
            started.set()
            await asyncio.Event().wait()
    engine.router.providers["offline"] = Waiting()
    request = ExecuteInput("hello", "key")
    task = asyncio.create_task(engine.execute(request))
    await started.wait()
    assert (await engine.execute(request)).status == "IN_PROGRESS"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert engine.ledger.budget_summary()["active_reserved"] == 0
    assert get_current() is None


async def test_telemetry_failure_does_not_retry_completed_call(engine_factory, monkeypatch):
    engine = engine_factory()
    def broken(*args, **kwargs):
        raise OSError("synthetic metric failure")
    monkeypatch.setattr(engine.ledger, "record_metric", broken)
    result = await engine.execute(ExecuteInput("hello", "key"))
    assert result.status == "COMPLETED"
    assert engine.trace.stats()["events"]["metric.failed"] == 1


async def test_envelope_and_sink(engine_factory):
    events = []
    engine = engine_factory()
    engine.trace = PolicyTrace(events.append)
    envelope = OrchestrationEnvelope.from_http({"X-Request-ID": "request", "X-Trace-ID": "trace", "traceparent": "example"})
    token = set_current(envelope)
    try:
        result = await engine.execute(ExecuteInput("hello", "key"))
        assert get_current() == envelope
    finally:
        reset_current(token)
    assert result.trace_id == "trace"
    assert all(event["request_id"] == "request" for event in events)
    assert engine.trace.stats()["total"] == len(events)


@pytest.mark.parametrize("kwargs", [{"estimated_cost": -1}, {"max_cost": float("inf")}, {"estimated_cost": 1, "max_cost": 0.1}, {"instruction": " "}])
def test_input_validation(kwargs):
    with pytest.raises(ValueError):
        ExecuteInput(**{"instruction": "hello", "idempotency_key": "key", **kwargs})


def test_policy_configurable_target_requirement(engine_factory, tmp_path):
    engine = engine_factory()
    assert engine.policy.evaluate("file.write").decision.value == "DEFER"
    engine.policy.require_target_for_file_ops = False
    decision = engine.policy.evaluate("file.write")
    assert decision.decision.value == "COMMIT"
    assert decision.side_effect_scope == (str(tmp_path),)


async def test_file_capability_only_gates_inference(engine_factory, tmp_path):
    engine = engine_factory()
    target = tmp_path / "not-created"
    result = await engine.execute(ExecuteInput("Suggest content", "file-key", capability="file.write", target=str(target)))
    assert result.status == "COMPLETED"
    assert not target.exists()
