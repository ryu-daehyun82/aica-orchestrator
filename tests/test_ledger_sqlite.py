from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
import pytest
from aica_orch.ledger import sqlite_store
from aica_orch.ledger.sqlite_store import SQLiteLedgerStore


def test_initialization_and_corruption(tmp_path):
    path = tmp_path / "ledger.db"
    store = SQLiteLedgerStore(path)
    with closing(store._connect()) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 10000
        assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert tables == {"executions", "budget_reservations", "model_metrics"}
    assert list(tmp_path.glob("*.db")) == [path]
    bad = tmp_path / "corrupt.db"
    bad.write_bytes(b"not a sqlite database")
    with pytest.raises(RuntimeError, match="integrity"):
        SQLiteLedgerStore(bad)


def test_execution_replay_conflict_retry_stale(tmp_path, monkeypatch):
    store = SQLiteLedgerStore(tmp_path / "ledger.db", stale_after=10)
    now = [100.0]
    monkeypatch.setattr(sqlite_store.time, "time", lambda: now[0])
    assert store.begin_execution("key", "hash") == ("NEW", None)
    assert store.begin_execution("key", "hash")[0] == "IN_PROGRESS"
    assert store.begin_execution("key", "different")[0] == "CONFLICT"
    now[0] += 11
    assert store.begin_execution("key", "hash")[0] == "NEW"
    assert store.get_execution("key")["attempt_count"] == 2
    store.fail_execution("key", "retry")
    assert store.begin_execution("key", "hash")[0] == "NEW"
    store.complete_execution("key", {"output": "done"})
    assert store.begin_execution("key", "hash") == ("REPLAY", {"output": "done"})
    assert store.get_execution("missing") is None


def test_budget_limits_expiry_release_and_actual(tmp_path, monkeypatch):
    store = SQLiteLedgerStore(tmp_path / "ledger.db", reservation_ttl=10)
    now = [100.0]
    monkeypatch.setattr(sqlite_store.time, "time", lambda: now[0])
    assert store.reserve_budget("one", 0.4, 1, 2, 0.5)
    assert not store.reserve_budget("one", 0.4, 1, 2, 0.5)
    assert not store.reserve_budget("request-limit", 0.6, 1, 2, 0.5)
    assert not store.reserve_budget("monthly-limit", 0.4, 1, 0.5, 0.5)
    store.commit_budget("one", 0.3)
    store.commit_budget("one", 0.3)
    assert store.reserve_budget("two", 0.5, 1, 2, 0.5)
    assert not store.reserve_budget("three", 0.3, 1, 2, 0.5)
    store.release_budget("two")
    assert store.reserve_budget("three", 0.3, 1, 2, 0.5)
    now[0] += 10
    assert store.budget_summary() == {"daily_spent": 0.3, "monthly_spent": 0.3, "active_reserved": 0.0}
    # Late actual usage is still counted after expiry.
    store.commit_budget("three", 0.2)
    assert store.budget_summary()["daily_spent"] == 0.5
    with pytest.raises(ValueError):
        store.reserve_budget("negative", -1, 1, 1, 1)


def test_budget_and_idempotency_concurrency(tmp_path):
    store = SQLiteLedgerStore(tmp_path / "ledger.db")
    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(lambda index: store.reserve_budget(str(index), 0.25, 1, 1, 0.5), range(20)))
        states = list(pool.map(lambda _: store.begin_execution("key", "hash")[0], range(20)))
    assert sum(outcomes) == 4
    assert states.count("NEW") == 1
    assert states.count("IN_PROGRESS") == 19


def test_atomic_settlement_rollback(tmp_path):
    store = SQLiteLedgerStore(tmp_path / "ledger.db")
    store.reserve_budget("budget", 0.5, 1, 1, 1)
    with pytest.raises(ValueError):
        store.complete_execution("nonexistent", {}, reservation_id="budget", actual_cost=0.1)
    assert store.budget_summary()["active_reserved"] == 0.5
    store.begin_execution("key", "hash")
    store.complete_execution("key", {"status": "ok"}, reservation_id="budget", actual_cost=0.1)
    assert store.budget_summary()["daily_spent"] == 0.1


def test_every_connection_closed_and_fd_stable(tmp_path, monkeypatch):
    store = SQLiteLedgerStore(tmp_path / "ledger.db")
    original = store._connect
    opened = []
    def tracked():
        conn = original()
        opened.append(conn)
        return conn
    monkeypatch.setattr(store, "_connect", tracked)
    fd_root = next((path for path in (Path("/dev/fd"), Path("/proc/self/fd")) if path.exists()), None)
    before = len(list(fd_root.iterdir())) if fd_root else None
    for index in range(100):
        store.begin_execution(str(index), "hash")
        store.complete_execution(str(index), {"done": True})
        store.budget_summary()
        store.get_execution(str(index))
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")
    if fd_root:
        assert len(list(fd_root.iterdir())) <= before + 2
