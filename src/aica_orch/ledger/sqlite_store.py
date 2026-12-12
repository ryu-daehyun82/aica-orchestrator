"""A single WAL ledger, with short-lived, explicitly closed connections."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import time
from typing import Any


SCHEMA = """
CREATE TABLE IF NOT EXISTS executions (
    execution_key TEXT PRIMARY KEY, request_hash TEXT NOT NULL,
    status TEXT NOT NULL, response_json TEXT, error TEXT,
    created_at REAL NOT NULL, updated_at REAL NOT NULL,
    attempt_count INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS budget_reservations (
    reservation_id TEXT PRIMARY KEY, amount REAL NOT NULL,
    actual_cost REAL NOT NULL DEFAULT 0, status TEXT NOT NULL,
    created_at REAL NOT NULL, expires_at REAL NOT NULL, committed_at REAL
);
CREATE TABLE IF NOT EXISTS model_metrics (
    id INTEGER PRIMARY KEY, model TEXT NOT NULL, provider TEXT NOT NULL,
    latency_ms REAL NOT NULL, cost REAL NOT NULL, success INTEGER NOT NULL,
    details_json TEXT NOT NULL, created_at REAL NOT NULL
);
"""


def _money(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("Costs and limits must be finite and nonnegative")
    return float(value)


def _periods(now: float) -> tuple[float, float]:
    current = datetime.fromtimestamp(now, timezone.utc)
    day = current.replace(hour=0, minute=0, second=0, microsecond=0)
    return day.timestamp(), day.replace(day=1).timestamp()


class SQLiteLedgerStore:
    def __init__(self, db_path: Path | str, *, stale_after: float = 300.0, reservation_ttl: float = 3600.0):
        if str(db_path) == ":memory:":
            raise ValueError("Use a temporary file: this ledger closes every connection")
        if stale_after <= 0 or reservation_ttl <= 0:
            raise ValueError("Lease and reservation TTL must be positive")
        self.db_path = Path(db_path)
        self.stale_after, self.reservation_ttl = stale_after, reservation_ttl
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with closing(self._connect()) as conn:
                result = conn.execute("PRAGMA quick_check").fetchall()
                if [row[0] for row in result] != ["ok"]:
                    raise RuntimeError("Ledger integrity check failed")
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript(SCHEMA)
        except sqlite3.DatabaseError as exc:
            raise RuntimeError("Ledger initialization or integrity check failed") from exc

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=10000")
            conn.execute("PRAGMA synchronous=NORMAL")
            return conn
        except sqlite3.DatabaseError:
            conn.close()
            raise

    def begin_execution(self, key: str, request_hash: str) -> tuple[str, dict | None]:
        if not key or not request_hash:
            raise ValueError("An execution key and request hash are required")
        now = time.time()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM executions WHERE execution_key = ?", (key,)).fetchone()
            if row is None:
                conn.execute("INSERT INTO executions (execution_key, request_hash, status, created_at, updated_at) VALUES (?, ?, 'RUNNING', ?, ?)",
                             (key, request_hash, now, now))
                return "NEW", None
            if row["request_hash"] != request_hash:
                return "CONFLICT", None
            if row["status"] == "COMPLETED":
                return "REPLAY", json.loads(row["response_json"])
            if row["status"] == "RUNNING" and now - row["updated_at"] < self.stale_after:
                return "IN_PROGRESS", None
            conn.execute("UPDATE executions SET status = 'RUNNING', response_json = NULL, error = NULL, updated_at = ?, attempt_count = attempt_count + 1 WHERE execution_key = ?", (now, key))
            return "NEW", None

    def complete_execution(self, key: str, response: dict, *, reservation_id: str | None = None,
                           actual_cost: float | None = None) -> None:
        payload = json.dumps(response, allow_nan=False, separators=(",", ":"))
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if reservation_id is not None:
                self._commit(conn, reservation_id, _money(actual_cost))
            result = conn.execute("UPDATE executions SET status = 'COMPLETED', response_json = ?, error = NULL, updated_at = ? WHERE execution_key = ? AND status = 'RUNNING'", (payload, time.time(), key))
            if result.rowcount != 1:
                raise ValueError("Execution is not running")

    def fail_execution(self, key: str, error: str, *, reservation_id: str | None = None) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if reservation_id is not None:
                conn.execute("UPDATE budget_reservations SET status = 'RELEASED' WHERE reservation_id = ? AND status = 'ACTIVE'", (reservation_id,))
            conn.execute("UPDATE executions SET status = 'FAILED', error = ?, updated_at = ? WHERE execution_key = ? AND status = 'RUNNING'", (error, time.time(), key))

    def get_execution(self, key: str) -> dict | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM executions WHERE execution_key = ?", (key,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["response"] = json.loads(result.pop("response_json")) if row["response_json"] else None
        return result

    @staticmethod
    def _expire(conn: sqlite3.Connection, now: float) -> None:
        conn.execute("UPDATE budget_reservations SET status = 'EXPIRED' WHERE status = 'ACTIVE' AND expires_at <= ?", (now,))

    @staticmethod
    def _summary(conn: sqlite3.Connection, now: float) -> dict[str, float]:
        day, month = _periods(now)
        row = conn.execute("""SELECT
            COALESCE(SUM(CASE WHEN status = 'COMMITTED' AND committed_at >= ? THEN actual_cost ELSE 0 END), 0) AS daily_spent,
            COALESCE(SUM(CASE WHEN status = 'COMMITTED' AND committed_at >= ? THEN actual_cost ELSE 0 END), 0) AS monthly_spent,
            COALESCE(SUM(CASE WHEN status = 'ACTIVE' THEN amount ELSE 0 END), 0) AS active_reserved
            FROM budget_reservations""", (day, month)).fetchone()
        return {key: float(row[key]) for key in row.keys()}

    def reserve_budget(self, reservation_id: str, amount: float, daily_limit: float,
                       monthly_limit: float, per_request_limit: float) -> bool:
        amount, daily_limit, monthly_limit, per_request_limit = map(_money, (amount, daily_limit, monthly_limit, per_request_limit))
        if not reservation_id:
            raise ValueError("A reservation ID is required")
        now = time.time()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._expire(conn, now)
            if conn.execute("SELECT 1 FROM budget_reservations WHERE reservation_id = ?", (reservation_id,)).fetchone():
                return False
            summary = self._summary(conn, now)
            if amount > per_request_limit or summary["daily_spent"] + summary["active_reserved"] + amount > daily_limit or summary["monthly_spent"] + summary["active_reserved"] + amount > monthly_limit:
                return False
            conn.execute("INSERT INTO budget_reservations (reservation_id, amount, status, created_at, expires_at) VALUES (?, ?, 'ACTIVE', ?, ?)",
                         (reservation_id, amount, now, now + self.reservation_ttl))
            return True

    @staticmethod
    def _commit(conn: sqlite3.Connection, reservation_id: str, actual_cost: float) -> None:
        row = conn.execute("SELECT status, actual_cost FROM budget_reservations WHERE reservation_id = ?", (reservation_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown budget reservation")
        if row["status"] == "COMMITTED" and row["actual_cost"] == actual_cost:
            return
        # An expired reservation can still have incurred a provider charge; never erase that spend.
        if row["status"] not in {"ACTIVE", "EXPIRED"}:
            raise ValueError("Budget reservation cannot be committed")
        conn.execute("UPDATE budget_reservations SET status = 'COMMITTED', actual_cost = ?, committed_at = ? WHERE reservation_id = ?", (actual_cost, time.time(), reservation_id))

    def commit_budget(self, reservation_id: str, actual_cost: float) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._commit(conn, reservation_id, _money(actual_cost))

    def release_budget(self, reservation_id: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("UPDATE budget_reservations SET status = 'RELEASED' WHERE reservation_id = ? AND status = 'ACTIVE'", (reservation_id,))

    def budget_summary(self) -> dict[str, float]:
        now = time.time()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._expire(conn, now)
            return self._summary(conn, now)

    def record_metric(self, model: str, provider: str, *, latency_ms: float = 0.0,
                      cost: float = 0.0, success: bool = True, **details: Any) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("INSERT INTO model_metrics (model, provider, latency_ms, cost, success, details_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                         (model, provider, _money(latency_ms), _money(cost), int(success), json.dumps(details, allow_nan=False), time.time()))
