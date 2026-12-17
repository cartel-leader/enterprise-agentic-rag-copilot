import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from app.core.config import get_settings

settings = get_settings()


def init_db() -> None:
    Path(settings.audit_db_path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(settings.audit_db_path)) as con, con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS query_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                question TEXT NOT NULL,
                source_used TEXT NOT NULL,
                trace_json TEXT NOT NULL,
                trace_id TEXT,
                http_status INTEGER,
                latency_ms REAL
            )"""
        )
        columns = {row[1] for row in con.execute("PRAGMA table_info(query_audit)")}
        if "trace_id" not in columns:
            con.execute("ALTER TABLE query_audit ADD COLUMN trace_id TEXT")
        if "http_status" not in columns:
            con.execute("ALTER TABLE query_audit ADD COLUMN http_status INTEGER")
        if "latency_ms" not in columns:
            con.execute("ALTER TABLE query_audit ADD COLUMN latency_ms REAL")


def check_database() -> None:
    uri = Path(settings.audit_db_path).resolve().as_uri() + "?mode=rw"
    with closing(sqlite3.connect(uri, uri=True, timeout=0.25)) as con:
        con.execute("BEGIN IMMEDIATE")
        con.execute("SELECT trace_id, http_status, latency_ms FROM query_audit LIMIT 0")
        con.rollback()


def write_audit(
    question: str,
    source_used: str,
    trace: list[str],
    trace_id: str | None = None,
    *,
    http_status: int = 200,
    latency_ms: float | None = None,
) -> None:
    with closing(sqlite3.connect(settings.audit_db_path, timeout=1)) as con, con:
        con.execute(
            """INSERT INTO query_audit
               (created_at, question, source_used, trace_json, trace_id, http_status, latency_ms)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now(UTC).isoformat(),
                question,
                source_used,
                json.dumps(trace),
                trace_id,
                http_status,
                latency_ms,
            ),
        )
