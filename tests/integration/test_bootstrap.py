from contextlib import closing
from unittest.mock import Mock

import pytest

from app.rag import vectorstore
from scripts import bootstrap


def test_setup_releases_store_and_reuses_vectors(local_settings, embeddings, monkeypatch, capsys):
    monkeypatch.setattr(bootstrap, "get_settings", lambda: local_settings)
    monkeypatch.setattr(vectorstore, "load_embeddings", lambda _: embeddings)
    embed = Mock(wraps=embeddings.embed_documents)
    monkeypatch.setattr(embeddings, "embed_documents", embed)
    bootstrap.main()
    assert embed.call_count == 2
    capsys.readouterr()
    embed.reset_mock()
    bootstrap.main()
    assert capsys.readouterr().out.count("unchanged, vectors_written=0") == 2
    embed.assert_not_called()
    with closing(vectorstore.open_store(local_settings)) as store:
        assert (
            store.similarity_search("VPN", 1)[0].metadata["source"].endswith("company_handbook.md")
        )


def test_setup_refuses_remote_before_open(local_settings, monkeypatch):
    local_settings.vector_backend = "pinecone"
    monkeypatch.setattr(bootstrap, "get_settings", lambda: local_settings)
    store = Mock()
    monkeypatch.setattr(bootstrap, "open_store", store)
    with pytest.raises(SystemExit, match="local Qdrant"):
        bootstrap.main()
    store.assert_not_called()
