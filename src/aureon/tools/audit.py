"""A permanent record of every action Aureon tried, whether it was allowed, and what happened."""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone

AUDIT_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    tool TEXT NOT NULL,
    risk TEXT NOT NULL,
    target TEXT,
    arguments TEXT,
    allowed INTEGER NOT NULL,
    asked INTEGER NOT NULL DEFAULT 0,
    reason TEXT,
    ok INTEGER,
    output TEXT,
    duration_ms INTEGER,
    context TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_at ON audit_log(at);
"""

SECRET_KEYS = ("password", "secret", "token", "api_key", "apikey")


@dataclass
class AuditEntry:
    id: int
    at: str
    tool: str
    risk: str
    target: str
    allowed: bool
    asked: bool
    reason: str
    ok: bool | None
    output: str
    duration_ms: int | None
    context: str


def _redact(arguments: dict) -> dict:
    clean = {}
    for key, value in arguments.items():
        if any(s in key.lower() for s in SECRET_KEYS):
            clean[key] = "[redacted]"
        elif isinstance(value, str) and len(value) > 2000:
            clean[key] = value[:2000] + f"... [{len(value)} chars]"
        else:
            clean[key] = value
    return clean


class AuditLog:
    """Writes to the ``audit_log`` table of Aureon's SQLite file (or any connection)."""

    def __init__(self, db: sqlite3.Connection, lock: threading.RLock | None = None) -> None:
        self.db = db
        self._lock = lock or threading.RLock()
        with self._lock:
            self.db.executescript(AUDIT_SCHEMA)
            self.db.commit()

    def record(
        self,
        tool: str,
        risk: str,
        target: str,
        arguments: dict,
        allowed: bool,
        reason: str,
        asked: bool = False,
        ok: bool | None = None,
        output: str = "",
        duration_ms: int | None = None,
        context: str = "",
    ) -> int:
        with self._lock:
            cur = self.db.execute(
                "INSERT INTO audit_log (at, tool, risk, target, arguments, allowed, asked, reason, ok,"
                " output,"
                " duration_ms, context) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    tool,
                    risk,
                    target,
                    json.dumps(_redact(arguments), ensure_ascii=False, default=str),
                    int(allowed),
                    int(asked),
                    reason,
                    None if ok is None else int(ok),
                    output[:2000],
                    duration_ms,
                    context,
                ),
            )
            self.db.commit()
            return int(cur.lastrowid)

    def recent(self, limit: int = 50) -> list[AuditEntry]:
        with self._lock:
            rows = self.db.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [
            AuditEntry(
                id=r[0],
                at=r[1],
                tool=r[2],
                risk=r[3],
                target=r[4] or "",
                allowed=bool(r[6]),
                asked=bool(r[7]),
                reason=r[8] or "",
                ok=None if r[9] is None else bool(r[9]),
                output=r[10] or "",
                duration_ms=r[11],
                context=r[12] or "",
            )
            for r in rows
        ]
