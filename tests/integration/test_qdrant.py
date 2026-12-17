import os
from contextlib import closing
from pathlib import Path

import pytest
from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from app.core.exceptions import CollectionNotFoundError, EmbeddingCompatibilityError
from app.rag import vectorstore
from app.rag.embeddings import DIMENSION, identity
from app.rag.qdrant_store import QdrantStore

pytestmark = pytest.mark.usefixtures("block_network")


def test_missing_storage(local_settings, embeddings):
    with pytest.raises(CollectionNotFoundError):
        QdrantStore(local_settings, embeddings)
    assert not local_settings.qdrant_path.exists()


def test_no_collection_creation_on_query(local_settings, embeddings):
    with closing(QdrantClient(path=str(local_settings.qdrant_path))) as client:
        assert not client.collection_exists(local_settings.qdrant_collection)
    with pytest.raises(CollectionNotFoundError):
        QdrantStore(local_settings, embeddings)
    with closing(QdrantClient(path=str(local_settings.qdrant_path))) as client:
        assert not client.collection_exists(local_settings.qdrant_collection)


def test_persistent_retrieval(local_settings, embeddings, monkeypatch):
    monkeypatch.setattr(vectorstore, "load_embeddings", lambda _: embeddings)
    monkeypatch.setattr(vectorstore, "get_settings", lambda: local_settings)
    docs = [
        Document(page_content="Password policy"),
        Document(page_content="VPN setup", metadata={"source": "handbook", "start_index": 12}),
    ]
    with closing(vectorstore.open_store(local_settings, create=True)) as store:
        assert store.similarity_search("VPN", k=1) == []
        ids = store.add_documents(docs)
    with closing(vectorstore.open_store(local_settings, create=True)) as reopened:
        hits = reopened.similarity_search("VPN access", k=2)
        assert [doc.id for doc in hits] == ids[::-1]
        assert hits[0].metadata == docs[1].metadata
    try:
        assert [d.id for d in vectorstore.get_retriever().invoke("VPN")] == ids[::-1]
        assert vectorstore.get_vectorstore().similarity_search("password", k=1)[0].id == ids[0]
    finally:
        if vectorstore._store.cache_info().currsize:
            vectorstore.get_vectorstore().close()
            vectorstore._store.cache_clear()


@pytest.mark.parametrize("mismatch", ["dimension", "metric", "revision", "missing", "model"])
def test_incompatible_collection_stays_intact(local_settings, embeddings, mismatch):
    path = str(local_settings.qdrant_path)
    name = local_settings.qdrant_collection
    dimension = 128 if mismatch == "dimension" else DIMENSION
    distance = models.Distance.DOT if mismatch == "metric" else models.Distance.COSINE
    metadata = identity(local_settings)
    if mismatch == "missing":
        metadata = None
    elif mismatch in ("revision", "model"):
        metadata[mismatch] = "other"
    with closing(QdrantClient(path=path)) as client:
        client.create_collection(
            name,
            vectors_config=models.VectorParams(size=dimension, distance=distance),
            metadata=metadata,
        )
        client.upsert(
            name,
            points=[models.PointStruct(id=1, vector=[1.0] * dimension, payload={"keep": True})],
        )
    for create in (False, True):
        with pytest.raises(EmbeddingCompatibilityError):
            QdrantStore(local_settings, embeddings, create=create)
    with closing(QdrantClient(path=path)) as client:
        assert client.retrieve(name, ids=[1])[0].payload == {"keep": True}
        assert client.get_collection(name).config.metadata == metadata


def test_local_dry_run(local_settings, monkeypatch):
    from scripts import provision_index

    monkeypatch.setattr(provision_index, "get_settings", lambda: local_settings)
    monkeypatch.setattr("sys.argv", ["provision_index", "--dry-run"])
    provision_index.main()
    assert not local_settings.qdrant_path.exists()


@pytest.mark.live
@pytest.mark.skipif(os.getenv("TEST_MINILM") != "1", reason="Requires a cached MiniLM snapshot")
def test_cached_minilm(local_settings, monkeypatch):
    from app.services.ingestion import chunk_documents, load_file

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    folder = Path(local_settings.sample_kb_dir)
    chunks = chunk_documents(
        [doc for path in sorted(folder.glob("*.md")) for doc in load_file(path)]
    )
    with closing(vectorstore.open_store(local_settings, create=True)) as store:
        store.add_documents(chunks)
        for query, expected in [
            ("How do I connect to the company VPN?", "company_handbook.md"),
            ("What priority is a company-wide outage?", "service_runbook.md"),
        ]:
            hit = store.similarity_search(query, k=1)[0]
            assert Path(hit.metadata["source"]).name == expected
            assert (
                (folder / expected)
                .read_text()
                .startswith(hit.page_content, hit.metadata["start_index"])
            )
