import argparse
from pathlib import Path

from app.core.config import BASE_DIR, get_settings
from app.core.exceptions import IngestionError, VectorStoreError
from app.services.indexing import Indexer
from app.services.ingestion import SUPPORTED, chunk_documents, load_file
from app.services.manifest import Manifest


def logical_path(path: Path) -> str:
    return (path.relative_to(BASE_DIR) if path.is_relative_to(BASE_DIR) else path).as_posix()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Import a directory of knowledge base documents")
    parser.add_argument("--path", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--prune", action="store_true", help="Retire missing files managed by this directory only"
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Permit potentially billable Pinecone operations",
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    folder = args.path.resolve()
    if not folder.is_dir():
        parser.error("Expected a directory")
    files = sorted(
        p
        for p in folder.iterdir()
        if not p.is_symlink() and p.is_file() and p.suffix.lower() in SUPPORTED
    )
    if not files and not args.dry_run:
        parser.error("Refusing to sync an empty directory")
    if settings.vector_backend == "pinecone" and not (args.dry_run or args.allow_remote):
        parser.error("Remote imports require --allow-remote")
    root = "directory:" + logical_path(folder)
    manifest = Manifest(settings)
    missing = manifest.sources(root) - {logical_path(p) for p in files}
    try:
        indexer = None if args.dry_run else Indexer(settings)
        for path in files:
            if args.dry_run:
                chunks = chunk_documents(load_file(path), settings=settings)
                print(f"{path.name}: dry-run, chunks={len(chunks)}")
            else:
                result = indexer.ingest(path, root=root)
                print(
                    f"{path.name}: {result.status}, chunks={result.chunks}, vectors_written={result.written}"
                )
        for source in sorted(missing):
            print(f"Missing: {source}")
            if args.prune and indexer:
                indexer.prune(source, root=root)
                print(f"Pruned: {source}")
    except (IngestionError, VectorStoreError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
