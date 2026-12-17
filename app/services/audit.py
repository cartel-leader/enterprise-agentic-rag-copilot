import json
import sqlite3
from datetime import UTC, datetime

from app.core.config import get_settings

settings = get_settings()


def init_db() -> None:
    con = sqlite3.connect(settings.audit_db_path)
    con.execute(
        """CREATE TABLE IF NOT EXISTS query_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            question TEXT NOT NULL,
            source_used TEXT NOT NULL,
            trace_json TEXT NOT NULL
        )"""
    )
    columns = {row[1] for row in con.execute("PRAGMA table_info(query_audit)")}
    if "trace_id" not in columns:
        con.execute("ALTER TABLE query_audit ADD COLUMN trace_id TEXT")
    con.commit()
    con.close()


def write_audit(
    question: str, source_used: str, trace: list[str], trace_id: str | None = None
) -> None:
    con = sqlite3.connect(settings.audit_db_path)
    con.execute(
        "INSERT INTO query_audit(created_at, question, source_used, trace_json, trace_id) VALUES (?, ?, ?, ?, ?)",
        (datetime.now(UTC).isoformat(), question, source_used, json.dumps(trace), trace_id),
    )
    con.commit()
    con.close()
