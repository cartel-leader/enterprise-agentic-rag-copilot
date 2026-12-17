import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta

from app.services import audit


def test_audit_survives_reopening_and_reinitialization(local_settings, monkeypatch):
    monkeypatch.setattr(audit, "settings", local_settings)
    audit.init_db()
    question = "What's the VPN policy?"
    trace = ["Route: kb", "Private KB: 2 chunks", "Generated answer"]
    audit.write_audit(question, "private_kb", trace)
    audit.init_db()
    audit.write_audit("Hello", "direct", ["Direct answer"])

    with closing(sqlite3.connect(local_settings.audit_db_path)) as db:
        rows = db.execute(
            "SELECT question,source_used,trace_json,created_at FROM query_audit ORDER BY id"
        ).fetchall()
    assert len(rows) == 2
    assert rows[0][:2] == (question, "private_kb")
    assert json.loads(rows[0][2]) == trace
    assert datetime.fromisoformat(rows[0][3]).utcoffset() == timedelta(0)
    assert rows[1][:2] == ("Hello", "direct")


def test_upgrade_preserves_legacy_rows(local_settings, monkeypatch):
    monkeypatch.setattr(audit, "settings", local_settings)
    with closing(sqlite3.connect(local_settings.audit_db_path)) as db:
        db.executescript("""
        CREATE TABLE query_audit(id INTEGER PRIMARY KEY, created_at TEXT, question TEXT,
                                  source_used TEXT, trace_json TEXT);
        INSERT INTO query_audit VALUES (1,'old','Hi','direct','[]');
        """)
    audit.init_db()
    audit.init_db()
    audit.write_audit("Hello", "direct", [], "a" * 32)
    with closing(sqlite3.connect(local_settings.audit_db_path)) as db:
        assert db.execute("SELECT question, trace_id FROM query_audit ORDER BY id").fetchall() == [
            ("Hi", None),
            ("Hello", "a" * 32),
        ]
