"""Write and verify replacement vectors before retiring the previous version."""

from dataclasses import dataclass, replace
from pathlib import Path

from app.core.config import Settings
from app.core.exceptions import IngestionError, VectorStoreError
from app.rag.vectorstore import get_vectorstore, index_lock
from app.services.ingestion import chunk_documents, load_file
from app.services.manifest import Manifest, Record


@dataclass(frozen=True)
class Result:
    status: str
    chunks: int
    written: int


class Indexer:
    def __init__(self, settings: Settings, store=None):
        self.settings = settings
        self.manifest = Manifest(settings)
        self.store = store if store is not None else get_vectorstore()

    def _cleanup(self, record: Record) -> Record:
        if not record.pending:
            return record
        ids = list(record.pending)
        self.store.delete_ids(ids)
        if self.store.existing_ids(ids):
            raise VectorStoreError("Cleanup incomplete. Retry this import.")
        clean = replace(record, pending=())
        self.manifest.save(clean)
        return clean

    def ingest(self, path: Path, *, root: str, source: str | None = None) -> Result:
        docs = load_file(path, source=source)
        chunks = chunk_documents(docs, settings=self.settings)
        if not chunks:
            raise IngestionError("No chunks extracted")
        meta = chunks[0].metadata
        ids = tuple(chunk.id for chunk in chunks)
        new = Record(
            meta["source"], root, meta["document_version"], meta["chunking_fingerprint"], ids
        )
        with index_lock:
            old = self.manifest.get(new.source) or Record(new.source, root)
            if old.root != root:
                raise IngestionError("Source already managed by another import root")
            old = self._cleanup(old)
            found = self.store.existing_ids(list(ids))
            missing = [c for c in chunks if c.id not in found]
            if old == new and not missing:
                return Result("unchanged", len(ids), 0)

            # Pending always means safe to discard. A crash before activation keeps the old IDs.
            added = set(ids) - set(old.active) - found
            staged = replace(old, pending=tuple(sorted(added)))
            self.manifest.save(staged)
            try:
                if missing:
                    self.store.add_documents(missing)
                if self.store.existing_ids(list(ids)) != set(ids):
                    raise VectorStoreError("Replacement vectors could not be verified")
            except Exception:
                # Leave the journal intact if the database itself is unavailable.
                self._cleanup(staged)
                raise
            obsolete = set(old.active) - set(ids)
            activated = replace(new, pending=tuple(sorted(obsolete)))
            self.manifest.save(activated)
            self._cleanup(activated)
            return Result("repaired" if old.active == ids else "indexed", len(ids), len(missing))

    def prune(self, source: str, *, root: str):
        with index_lock:
            record = self.manifest.get(source)
            if not record or record.root != root or not root.startswith("directory:"):
                raise IngestionError("Pruning requires a managed source in this directory")
            retiring = replace(record, active=(), pending=record.pending + record.active)
            self.manifest.save(retiring)
            self._cleanup(retiring)
            self.manifest.forget(source)
