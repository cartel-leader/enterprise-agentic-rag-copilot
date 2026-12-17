"""Stable identifiers shared by ingestion and retrieval."""

from hashlib import sha256
from json import dumps
from uuid import NAMESPACE_URL, UUID, uuid5


def document_id(source: str) -> str:
    if not source.strip():
        raise ValueError("A logical source is required")
    return str(uuid5(NAMESPACE_URL, f"it-kb/{source}"))


def document_version(content: bytes) -> str:
    return sha256(content).hexdigest()


def chunking_fingerprint(strategy: str, size: int, overlap: int) -> str:
    # Bump the format version when parsing or splitting semantics change.
    config = dumps(["v1", strategy, size, overlap])
    return sha256(config.encode()).hexdigest()


def chunk_id(document: str, version: str, fingerprint: str, page: int, index: int) -> str:
    return str(uuid5(UUID(document), dumps([version, fingerprint, page, index])))
