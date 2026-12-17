import socket
import time
from unittest.mock import Mock

import pytest
from fakes.providers import ScriptedModel
from fastapi.testclient import TestClient

from app.api import routes
from app.core.exceptions import (
    ProviderError,
    ProviderTimeout,
    VectorStoreError,
    VectorStoreTimeoutError,
)
from app.rag.providers import Inference
from app.rag.workflow import bounded, build_graph


def test_network_blocked_before_lookup():
    with pytest.raises(AssertionError, match="Network access"):
        socket.getaddrinfo("example.invalid", 443)
    with socket.socket() as sock, pytest.raises(AssertionError, match="Network access"):
        sock.connect(("127.0.0.1", 11434))


def test_expired_request_never_starts_work():
    task = Mock()
    with pytest.raises(ProviderTimeout):
        bounded(time.monotonic() - 1, task)
    task.assert_not_called()


@pytest.mark.parametrize(
    "failure,code",
    [
        (ProviderTimeout, 504),
        (VectorStoreTimeoutError, 504),
        (ProviderError, 503),
        (VectorStoreError, 503),
        (RuntimeError, 500),
    ],
)
def test_query_failure_hides_internal_details(monkeypatch, failure, code):
    from app.main import app

    monkeypatch.setattr(routes.settings, "query_api_key", "test-key")
    monkeypatch.setattr(routes, "ask", Mock(side_effect=failure("private token")))
    audit = Mock()
    monkeypatch.setattr(routes, "write_audit", audit)
    with TestClient(app) as client:
        response = client.post(
            "/query", headers={"X-API-Key": "test-key"}, json={"question": "VPN?"}
        )
    assert response.status_code == code
    assert "private token" not in response.text
    assert response.json()["trace_id"] == response.headers["X-Trace-ID"]
    assert routes.ask.call_args.kwargs["trace_id"] == response.json()["trace_id"]
    assert audit.call_args.args == ("", "error", [], response.json()["trace_id"])
    assert audit.call_args.kwargs["http_status"] == code


@pytest.mark.parametrize(
    "failure,expected",
    [(OSError("offline"), ProviderError), (ProviderTimeout("slow"), ProviderTimeout)],
)
def test_web_failure_does_not_trigger_generation(scenario, failure, expected):
    with pytest.raises(expected) as exc:
        scenario(
            ['{"route":"kb"}'],
            [[]],
            web=failure,
            question="How do I update Google Chrome?",
            rewrite_enabled=False,
            web_enabled=True,
        )
    assert type(exc.value) is expected


def test_unconfigured_web_tool_fails_without_network(offline_settings):
    offline_settings.web_enabled = True
    offline_settings.rewrite_enabled = False
    graph = build_graph(
        Inference(offline_settings, ScriptedModel(['{"route":"kb"}'])),
        settings=offline_settings,
        retriever=lambda _: [],
    )
    with pytest.raises(ProviderError, match="not configured"):
        graph.invoke({"question": "How do I update Google Chrome?"})


def test_submit_failure_returns_worker_slot(monkeypatch):
    from threading import BoundedSemaphore

    from app.rag import workflow

    slots = BoundedSemaphore(1)
    monkeypatch.setattr(workflow, "_slots", slots)
    with monkeypatch.context() as patch:
        patch.setattr(workflow._workers, "submit", Mock(side_effect=RuntimeError("shutdown")))
        with pytest.raises(RuntimeError, match="shutdown"):
            bounded(time.monotonic() + 2, lambda: None)
    assert bounded(time.monotonic() + 2, lambda: "ready") == "ready"
