from threading import Event
from unittest.mock import Mock

import pytest

from app.core.config import Settings
from app.services import readiness


@pytest.fixture
def dependencies(monkeypatch):
    database, model, search = Mock(), Mock(), Mock(return_value=[object()])
    monkeypatch.setattr(readiness, "check_database", database)
    monkeypatch.setattr(readiness.httpx, "post", model)
    monkeypatch.setattr(readiness, "retrieve", search)
    return database, model, search


def test_local_probe_checks_model_and_visible_chunks(dependencies):
    database, model, search = dependencies
    config = Settings(query_api_key="test")
    model.return_value.json.return_value = {"details": {"family": "llama"}}
    assert readiness.check_dependencies(config)
    database.assert_called_once()
    model.assert_called_once_with(
        "http://127.0.0.1:11434/api/show", json={"model": "llama3.2:3b"}, timeout=2, trust_env=False
    )
    search.return_value = []
    assert not readiness.check_dependencies(config)
    model.return_value.json.return_value = {}
    assert not readiness.check_dependencies(config)
    assert search.call_count == 2


def test_missing_key_and_remote_providers_do_no_network_work(dependencies):
    database, model, search = dependencies
    assert not readiness.check_dependencies(Settings())
    database.assert_not_called()
    assert readiness.check_dependencies(
        Settings(
            query_api_key="test",
            llm_provider="groq",
            groq_api_key="fake",
            vector_backend="pinecone",
            pinecone_api_key="fake",
        )
    )
    model.assert_not_called()
    search.assert_not_called()


def test_unavailable_probe_is_cached_and_can_recover(dependencies, caplog):
    database, model, search = dependencies
    config = Settings(query_api_key="test")
    probe = readiness.Readiness()
    try:
        database.side_effect = RuntimeError("hidden")
        assert not probe.ready(config)
        assert "hidden" not in caplog.text
        database.side_effect = None
        assert not probe.ready(config)
        database.assert_called_once()
        probe.expires = 0
        assert probe.ready(config)
    finally:
        probe.close()


def test_slow_probe_does_not_queue_more_work(monkeypatch):
    release = Event()
    check = Mock(side_effect=lambda _: release.wait(3))
    monkeypatch.setattr(readiness, "check_dependencies", check)
    probe = readiness.Readiness()
    try:
        config = Settings()
        for _ in range(2):
            assert not probe.ready(config, timeout=0.01)
        release.set()
        assert probe.ready(config)
        check.assert_called_once()
    finally:
        release.set()
        probe.close()


@pytest.mark.parametrize("base", ["http://127.0.0.1:11434", "http://host.docker.internal:11434"])
def test_readiness_and_chat_share_ollama_address(dependencies, base):
    from app.rag.providers import Ollama

    _, post, _ = dependencies
    config = Settings(query_api_key="test", ollama_base_url=base)
    post.return_value.json.return_value = {
        "details": {"family": "llama"},
        "message": {"content": "ok"},
    }
    assert readiness.check_dependencies(config)
    assert Ollama(config).complete("hello", None).text == "ok"
    assert [call.args[0] for call in post.call_args_list] == [
        base + "/api/show",
        base + "/api/chat",
    ]
    assert all(call.kwargs["trust_env"] is False for call in post.call_args_list)
