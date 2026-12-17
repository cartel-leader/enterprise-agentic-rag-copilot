import socket

import pytest

from app.core.config import Settings


@pytest.fixture
def offline_settings(monkeypatch, tmp_path):
    """Keep local API keys and developer overrides out of settings tests."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.chdir(tmp_path)
    return Settings(_env_file=None)


@pytest.fixture
def block_network(monkeypatch):
    def reject_connection(*args, **kwargs):
        pytest.fail("Smoke tests must run without a network connection")

    monkeypatch.setattr(socket.socket, "connect", reject_connection)
    monkeypatch.setattr(socket.socket, "connect_ex", reject_connection)


@pytest.fixture
def local_settings(offline_settings, tmp_path):
    return offline_settings.model_copy(update={"qdrant_path": tmp_path / "vectors"})


@pytest.fixture
def embeddings():
    from langchain_core.embeddings import Embeddings

    from app.rag.embeddings import DIMENSION

    class TopicEmbeddings(Embeddings):
        def embed_query(self, text):
            if "vpn" in text.lower():
                return [1.0, 0.0] + [0.0] * (DIMENSION - 2)
            return [0.0, 1.0] + [0.0] * (DIMENSION - 2)

        def embed_documents(self, texts):
            return [self.embed_query(text) for text in texts]

    return TopicEmbeddings()


@pytest.fixture
def scenario(offline_settings, block_network):
    """Queue model replies and KB results without starting external clients."""
    from unittest.mock import Mock

    from app.rag.providers import Inference, Reply
    from app.rag.workflow import build_graph

    def run(replies, searches=(), *, question="VPN setup?", web=None, **options):
        config = offline_settings.model_copy(update=options)
        fake = Mock()
        fake.complete.side_effect = [Reply(x) if isinstance(x, str) else x for x in replies]
        retrieve = Mock(side_effect=searches)
        search = Mock(return_value=web)
        graph = build_graph(
            Inference(config, fake), settings=config, retriever=retrieve, web_search=search
        )
        result = graph.invoke({"question": question})
        return result, retrieve, search

    return run
