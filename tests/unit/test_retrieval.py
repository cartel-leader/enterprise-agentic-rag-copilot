from contextlib import closing
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from app.core.exceptions import VectorStoreError
from app.rag import retrieval, vectorstore
from app.rag.pinecone_store import ManagedPinecone
from app.rag.qdrant_store import QdrantStore


def test_score_and_rank_with_real_qdrant(local_settings, embeddings, monkeypatch, tmp_path):
    local_settings.manifest_path = tmp_path / "manifest.db"
    monkeypatch.setattr(vectorstore, "get_settings", lambda: local_settings)
    with closing(QdrantStore(local_settings, embeddings, create=True)) as store:
        monkeypatch.setattr(vectorstore, "get_vectorstore", lambda: store)
        ids = store.add_documents(
            [
                Document(page_content=t, metadata={"document_id": "doc", "source": "handbook"})
                for t in ("password", "VPN")
            ]
        )
        hits = retrieval.retrieve("VPN")
        assert [h.chunk_id for h in hits] == ids[::-1]
        assert [h.rank for h in hits] == [1, 2]
        assert [h.score for h in hits] == pytest.approx([1, 0])
        assert all(h.method == "dense" and h.document_id == "doc" for h in hits)


def test_pinecone_scores(monkeypatch):
    client = Mock()
    monkeypatch.setattr("app.rag.pinecone_store.PineconeVectorStore", client)
    adapter = ManagedPinecone(Mock(), Mock(), "offline")
    adapter.similarity_search_with_score("VPN", 2)
    client.return_value.similarity_search_with_score.assert_called_once_with("VPN", k=2)


def test_missing_identity_and_unavailable_store(monkeypatch):
    monkeypatch.setattr(
        retrieval,
        "scored_search",
        Mock(side_effect=[[(Document(page_content="vpn"), 0.9)], OSError()]),
    )
    for _ in range(2):
        with pytest.raises(VectorStoreError):
            retrieval.retrieve("vpn")
