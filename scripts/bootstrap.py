"""Prepare the bundled sample KB before the API takes the Qdrant file lock."""

from contextlib import closing
from pathlib import Path

from app.core.config import get_settings
from app.rag.vectorstore import open_store
from app.services.indexing import Indexer
from scripts.ingest import logical_path

BUNDLED_FILES = (
    "change_control.md",
    "collaboration.md",
    "company_handbook.md",
    "device_lifecycle.md",
    "identity_recovery.md",
    "incident_response.md",
    "network_printing.md",
    "remote_access.md",
    "service_runbook.md",
    "storage_recovery.md",
)


def main():
    settings = get_settings()
    if settings.vector_backend != "qdrant":
        raise SystemExit("Container setup requires local Qdrant")
    folder = Path(settings.sample_kb_dir).resolve()
    root = "directory:" + logical_path(folder)
    with closing(open_store(settings, create=True)) as store:
        indexer = Indexer(settings, store=store)
        for name in BUNDLED_FILES:
            result = indexer.ingest(folder / name, root=root)
            print(f"{name}: {result.status}, vectors_written={result.written}")


if __name__ == "__main__":
    main()
