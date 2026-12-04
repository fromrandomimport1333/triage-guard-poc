"""Store-and-forward queue for alerts, persisted in SQLite.

An event stays in the queue until the dashboard acknowledges it. The file
survives a broker outage and a process restart: a new Notifier on the same
file re-sends every un-acked event with the same event_id.

States: queued (never reached the broker) -> published (sent, waiting for ack) -> acked.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable

DEFAULT_ACK_TIMEOUT_S = 2.0
DEFAULT_BACKOFF_CAP_S = 60.0


def backoff_delay(attempt: int, base: float = DEFAULT_ACK_TIMEOUT_S, factor: float = 2.0,
                  cap: float = DEFAULT_BACKOFF_CAP_S) -> float:
    """Wait after publish attempt n (1-based) before re-sending: base * factor^(n-1), capped."""
    if attempt < 1:
        return 0.0
    return min(cap, base * factor ** (attempt - 1))


@dataclass(frozen=True)
class QueuedEvent:
    event_id: str
    event_key: str
    vehicle_id: str
    payload: dict
    state: str
    attempts: int
    next_attempt_at: float
    created_at: float
    last_published_at: float | None
    acked_at: float | None
    last_error: str | None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    event_key TEXT NOT NULL UNIQUE,
    vehicle_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'queued',
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL,
    created_at REAL NOT NULL,
    last_published_at REAL,
    acked_at REAL,
    last_error TEXT
);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
"""


class AlertStore:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")  # an accepted event must survive a crash
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ---------------------------------------------------------------- meta (open episode)
    def get_meta(self, k: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def set_meta(self, k: str, v: str | None) -> None:
        with self._lock:
            if v is None:
                self._db.execute("DELETE FROM meta WHERE k=?", (k,))
            else:
                self._db.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", (k, v))

    # ---------------------------------------------------------------- events
    def get_or_create(self, event_key: str, vehicle_id: str,
                      make_payload: Callable[[str], dict], now: float | None = None) -> tuple[str, bool]:
        """Return (event_id, created). Same event_key -> same event_id, never a second row."""
        now = time.time() if now is None else now
        with self._lock:
            row = self._db.execute("SELECT event_id FROM events WHERE event_key=?", (event_key,)).fetchone()
            if row:
                return row[0], False
            event_id = str(uuid.uuid4())
            payload = make_payload(event_id)
            self._db.execute(
                "INSERT INTO events(event_id, event_key, vehicle_id, payload, next_attempt_at, created_at)"
                " VALUES(?,?,?,?,?,?)",
                (event_id, event_key, vehicle_id, json.dumps(payload), now, now))
            return event_id, True

    def get(self, event_id: str) -> QueuedEvent | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM events WHERE event_id=?", (event_id,)).fetchone()
        return self._row(row) if row else None

    def due(self, now: float | None = None) -> list[QueuedEvent]:
        now = time.time() if now is None else now
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM events WHERE state!='acked' AND next_attempt_at<=? ORDER BY created_at",
                (now,)).fetchall()
        return [self._row(r) for r in rows]

    def pending(self) -> list[QueuedEvent]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM events WHERE state!='acked' ORDER BY created_at").fetchall()
        return [self._row(r) for r in rows]

    def all(self) -> list[QueuedEvent]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM events ORDER BY created_at").fetchall()
        return [self._row(r) for r in rows]

    def mark_published(self, event_id: str, now: float, ack_timeout_s: float = DEFAULT_ACK_TIMEOUT_S,
                       cap_s: float = DEFAULT_BACKOFF_CAP_S) -> int:
        """Record one publish attempt; schedule the next retry with exponential backoff."""
        with self._lock:
            row = self._db.execute("SELECT attempts, state FROM events WHERE event_id=?", (event_id,)).fetchone()
            if not row or row[1] == "acked":
                return row[0] if row else 0
            attempts = row[0] + 1
            nxt = now + backoff_delay(attempts, ack_timeout_s, 2.0, cap_s)
            self._db.execute(
                "UPDATE events SET state='published', attempts=?, last_published_at=?, next_attempt_at=?,"
                " last_error=NULL WHERE event_id=?", (attempts, now, nxt, event_id))
            return attempts

    def mark_acked(self, event_id: str, now: float | None = None) -> bool:
        """Return True only the first time an event is acked."""
        now = time.time() if now is None else now
        with self._lock:
            cur = self._db.execute(
                "UPDATE events SET state='acked', acked_at=? WHERE event_id=? AND state!='acked'",
                (now, event_id))
            return cur.rowcount == 1

    def mark_error(self, error: str, event_id: str | None = None) -> None:
        """Record why delivery is blocked (TLS refused, broker down...). Event stays queued."""
        with self._lock:
            if event_id:
                self._db.execute("UPDATE events SET last_error=? WHERE event_id=?", (error, event_id))
            else:
                self._db.execute("UPDATE events SET last_error=? WHERE state!='acked'", (error,))

    def make_all_due(self, now: float | None = None) -> None:
        """After a (re)connect, send every un-acked event now instead of waiting for the backoff."""
        now = time.time() if now is None else now
        with self._lock:
            self._db.execute("UPDATE events SET next_attempt_at=? WHERE state!='acked'", (now,))

    @staticmethod
    def _row(r) -> QueuedEvent:
        return QueuedEvent(r[0], r[1], r[2], json.loads(r[3]), r[4], r[5], r[6], r[7], r[8], r[9], r[10])
