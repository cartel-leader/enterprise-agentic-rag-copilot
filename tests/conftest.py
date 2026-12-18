import os
import socket
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from app.core.config import Settings, get_settings

_connect = socket.socket.connect
_resolve = socket.getaddrinfo


def _deny(*args, **kwargs):
    raise AssertionError("Network access is disabled for tests")


def pytest_configure(config):
    # Routes and the graph read settings at import time, before function fixtures run.
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    patch.setitem(Settings.model_config, "env_file", None)
    for name in list(os.environ):
        if name.lower() in Settings.model_fields or name.startswith(("LANGFUSE_", "OTEL_")):
            patch.delenv(name)
    for key in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING"):
        patch.setenv(key, "false")
    patch.setenv("HF_HUB_OFFLINE", "1")
    patch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    temp = TemporaryDirectory()
    config.add_cleanup(temp.cleanup)
    for key, filename in [
        ("AUDIT_DB_PATH", "audit.db"),
        ("MANIFEST_PATH", "manifest.db"),
        ("QDRANT_PATH", "vectors"),
        ("UPLOAD_DIR", "uploads"),
    ]:
        patch.setenv(key, str(Path(temp.name) / filename))
    get_settings.cache_clear()
    patch.setattr(socket.socket, "connect", _deny)
    patch.setattr(socket.socket, "connect_ex", _deny)
    patch.setattr(socket, "getaddrinfo", _deny)


def pytest_collection_modifyitems(items):
    for item in items:
        group = "integration" if item.path.parent.name == "integration" else "unit"
        item.add_marker(getattr(pytest.mark, group))


@pytest.fixture
def ollama_loopback(monkeypatch):
    def resolve(host, port, *args, **kwargs):
        if (host, port) != ("127.0.0.1", 11434):
            _deny()
        return _resolve(host, port, *args, **kwargs)

    def connect(sock, address):
        if address != ("127.0.0.1", 11434):
            _deny()
        return _connect(sock, address)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(socket.socket, "connect", connect)


@pytest.fixture
def offline_settings(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    # Original graph transition tests script Llama route, grade and answer calls.
    return Settings(_env_file=None, ollama_model="llama3.2:3b", chunk_size=900)


@pytest.fixture
def block_network():
    # Existing tests request this fixture explicitly. The session guard also covers imports.
    assert socket.socket.connect is _deny


@pytest.fixture
def local_settings(offline_settings, tmp_path):
    return offline_settings.model_copy(
        update={
            "qdrant_path": tmp_path / "vectors",
            "manifest_path": tmp_path / "manifest.db",
            "audit_db_path": str(tmp_path / "audit.db"),
            "upload_dir": str(tmp_path / "uploads"),
        }
    )


@pytest.fixture
def embeddings():
    from fakes.retrieval import TopicEmbeddings

    return TopicEmbeddings()


@pytest.fixture
def scenario(offline_settings):
    from fakes.providers import ScriptedModel, fake_web
    from fakes.retrieval import fake_retriever

    from app.rag.providers import Inference
    from app.rag.workflow import build_graph

    def run(replies, searches=(), *, question="VPN setup?", web=None, **options):
        config = offline_settings.model_copy(update=options)
        retrieve = fake_retriever(searches)
        search = fake_web(web)
        graph = build_graph(
            Inference(config, ScriptedModel(replies)),
            settings=config,
            retriever=retrieve,
            web_search=search,
        )
        return graph.invoke({"question": question}), retrieve, search

    return run
