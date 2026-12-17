"""One durable record per logical source and vector destination."""

import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass

from app.core.config import Settings


@dataclass(frozen=True)
class Record:
    source: str
    root: str
    version: str = ""
    fingerprint: str = ""
    active: tuple[str, ...] = ()
    pending: tuple[str, ...] = ()


class Manifest:
    def __init__(self, settings: Settings):
        self.path = settings.manifest_path
        if settings.vector_backend == "qdrant":
            destination = [
                "qdrant",
                str(settings.qdrant_path.resolve()),
                settings.qdrant_collection,
            ]
        else:
            destination = ["pinecone", settings.pinecone_index_name, settings.pinecone_namespace]
        self.scope = json.dumps(destination)

    @contextmanager
    def connection(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS documents (
                scope TEXT, source TEXT, root TEXT, version TEXT, fingerprint TEXT,
                active TEXT, pending TEXT, updated_at TEXT,
                PRIMARY KEY (scope, source))""")
            yield db

    def save(self, record: Record):
        if set(record.active).intersection(record.pending):
            raise ValueError("Active chunks cannot be scheduled for cleanup")
        with self.connection() as db:
            db.execute(
                """INSERT OR REPLACE INTO documents VALUES
                       (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)""",
                (
                    self.scope,
                    record.source,
                    record.root,
                    record.version,
                    record.fingerprint,
                    json.dumps(record.active),
                    json.dumps(record.pending),
                ),
            )

    def get(self, source: str) -> Record | None:
        with self.connection() as db:
            row = db.execute(
                """SELECT root,version,fingerprint,active,pending FROM documents
                           WHERE scope=? AND source=?""",
                (self.scope, source),
            ).fetchone()
        if row:
            root, version, config, active, pending = row
            return Record(
                source, root, version, config, tuple(json.loads(active)), tuple(json.loads(pending))
            )
        return None

    @contextmanager
    def reader(self):
        uri = self.path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            yield db

    def sources(self, root: str) -> set[str]:
        if not self.path.exists():
            return set()
        with self.reader() as db:
            return {
                row[0]
                for row in db.execute(
                    "SELECT source FROM documents WHERE scope=? AND root=?", (self.scope, root)
                )
            }

    def hidden_ids(self) -> set[str]:
        if not self.path.exists():
            return set()
        with self.reader() as db:
            rows = db.execute(
                "SELECT pending FROM documents WHERE scope=? AND pending!='[]'", (self.scope,)
            )
            return {uid for row in rows for uid in json.loads(row[0])}

    def forget(self, source: str):
        with self.connection() as db:
            db.execute("DELETE FROM documents WHERE scope=? AND source=?", (self.scope, source))
