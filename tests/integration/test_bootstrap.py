from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from app.rag import vectorstore
from scripts import bootstrap


def test_docker_bundles_the_entire_sample_kb():
    root = Path(__file__).resolve().parents[2]
    sources = {p.name for p in (root / "data/sample_kb").glob("*.md")}
    rules = (root / ".dockerignore").read_text().splitlines()
    assert sources == set(bootstrap.BUNDLED_FILES)
    assert {
        line.removeprefix("!data/sample_kb/")
        for line in rules
        if line.startswith("!data/sample_kb/")
    } == sources
    assert not any(line.startswith("!evals") for line in rules)


def test_setup_releases_store_and_reuses_vectors(local_settings, embeddings, monkeypatch, capsys):
    monkeypatch.setattr(bootstrap, "get_settings", lambda: local_settings)
    monkeypatch.setattr(vectorstore, "load_embeddings", lambda _: embeddings)
    embed = Mock(wraps=embeddings.embed_documents)
    monkeypatch.setattr(embeddings, "embed_documents", embed)
    bootstrap.main()
    assert embed.call_count == len(bootstrap.BUNDLED_FILES)
    capsys.readouterr()
    embed.reset_mock()
    bootstrap.main()
    assert capsys.readouterr().out.count("unchanged, vectors_written=0") == len(
        bootstrap.BUNDLED_FILES
    )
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
