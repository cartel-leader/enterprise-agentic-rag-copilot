import argparse

from app.core.config import get_settings
from app.core.exceptions import VectorStoreError
from app.rag.embeddings import DIMENSION, METRIC
from app.rag.qdrant_store import QdrantStore
from app.rag.vectorstore import open_store


def main():
    parser = argparse.ArgumentParser(
        description="Create a missing collection or validate an existing one."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Show target without opening storage"
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Permit Pinecone provisioning (may incur charges)",
    )
    args = parser.parse_args()
    settings = get_settings()
    remote = settings.vector_backend == "pinecone"
    target = (
        settings.pinecone_index_name
        if remote
        else f"{settings.qdrant_path}/{settings.qdrant_collection}"
    )
    print(f"{settings.vector_backend}: {target}")
    print(f"{settings.embedding_model}@{settings.embedding_revision} ({DIMENSION}, {METRIC})")
    if args.dry_run:
        return
    if remote and not args.allow_remote:
        parser.error(
            "Pinecone provisioning requires --allow-remote. Use VECTOR_BACKEND=qdrant for local storage."
        )
    try:
        store = open_store(settings, create=True)
    except VectorStoreError as exc:
        parser.exit(1, f"{exc}\n")
    if isinstance(store, QdrantStore):
        store.close()
    print("Ready")


if __name__ == "__main__":
    main()
