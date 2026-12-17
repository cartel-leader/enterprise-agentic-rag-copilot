from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.api import routes
from app.core.config import Settings
from app.main import app
from app.services import audit

HEADERS = {"X-API-Key": "reader-key"}
BODY = {"question": " VPN? "}


@pytest.fixture
def api(monkeypatch, local_settings):
    local_settings.query_api_key = HEADERS["X-API-Key"]
    local_settings.admin_api_key = "writer-key"
    monkeypatch.setattr(routes, "settings", local_settings)
    monkeypatch.setattr(audit, "settings", local_settings)
    audit.init_db()
    model = Mock(
        return_value={"answer": "Hello", "source_used": "direct", "evidence": ["private raw text"]}
    )
    monkeypatch.setattr(routes, "ask", model)
    with TestClient(app) as client:
        yield client, model


@pytest.mark.parametrize("path", ["/query", "/api/chat"])
def test_query_contract_and_separate_keys(api, path):
    client, model = api
    for headers in ({}, {"X-API-Key": "writer-key"}, {"X-Admin-Key": "writer-key"}):
        response = client.post(path, json=BODY, headers=headers)
        assert response.status_code == 401
        assert response.json()["code"] == "unauthorized"
    model.assert_not_called()
    response = client.post(path, json=BODY, headers=HEADERS)
    assert response.status_code == 200
    model.assert_called_once_with("VPN?", trace_id=response.headers["X-Trace-ID"])
    assert "private raw text" not in response.text
    assert response.json()["trace_id"] == response.headers["X-Trace-ID"]
    assert response.headers["Cache-Control"] == "no-store"
    assert (
        client.post(
            "/api/ingest",
            files={"file": ("doc.md", b"test")},
            headers={"X-Admin-Key": "reader-key"},
        ).status_code
        == 401
    )


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": "  "},
        {"question": "x" * 3001},
        {"question": 7},
        {"question": "private question", "extra": "secret"},
    ],
)
def test_bad_input_never_reaches_graph_or_echoes_payload(api, body):
    client, model = api
    response = client.post("/query", json=body, headers=HEADERS)
    assert response.status_code == 422
    assert response.json() == {
        "code": "invalid_input",
        "message": "Request validation failed",
        "trace_id": response.headers["X-Trace-ID"],
    }
    model.assert_not_called()


def test_reject_invalid_graph_response(api):
    client, model = api
    model.return_value["source_used"] = "private invalid source"
    response = client.post("/query", headers=HEADERS, json=BODY)
    assert response.status_code == 500
    assert "private" not in response.text


def test_key_configuration(api):
    client, model = api
    routes.settings.query_api_key = ""
    assert client.post("/query", headers=HEADERS, json=BODY).status_code == 401
    model.assert_not_called()
    assert not Settings(query_api_key="change-me").query_api_key
    with pytest.raises(ValidationError, match="separate"):
        Settings(query_api_key="shared", admin_api_key="shared")


def test_openapi_contract(api):
    client, _ = api
    schema = client.get("/openapi.json").json()
    query = schema["paths"]["/query"]["post"]
    assert query["security"] == [{"QueryKey": []}]
    assert schema["paths"]["/api/ingest"]["post"]["security"] == [{"AdminKey": []}]
    for status, name in [("200", "QueryResponse"), ("422", "ApiError")]:
        assert query["responses"][status]["content"]["application/json"]["schema"]["$ref"].endswith(
            name
        )


def test_liveness_independent_of_readiness(api, monkeypatch):
    client, _ = api
    probe = Mock(return_value=False)
    monkeypatch.setattr(app.state.readiness, "ready", probe)
    for path in ("/health", "/api/health"):
        assert client.get(path).json()["status"] == "ok"
    probe.assert_not_called()
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["code"] == "unavailable"
    probe.return_value = True
    assert client.get("/ready").json() == {
        "status": "ready",
        "retrieval": "checked",
        "inference": "checked",
    }


def test_capacity_is_shared_and_recovers_after_timeout(api, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import BoundedSemaphore, Event

    from app.core.exceptions import ProviderTimeout

    client, model = api
    started, release = Event(), Event()
    monkeypatch.setattr(app.state, "query_slots", BoundedSemaphore(1))

    def wait(*args, **kwargs):
        started.set()
        assert release.wait(5)
        raise ProviderTimeout("private")

    model.side_effect = wait
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(client.post, "/query", headers=HEADERS, json=BODY)
        try:
            assert started.wait(5)
            busy = client.post("/api/chat", headers=HEADERS, json=BODY)
            assert busy.status_code == 429
            assert busy.headers["Retry-After"] == "1"
            assert model.call_count == 1
            assert client.get("/health").status_code == 200
        finally:
            release.set()
        failure = first.result()
        assert failure.status_code == 504
    model.side_effect = None
    assert client.post("/query", headers=HEADERS, json=BODY).status_code == 200
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(audit.settings.audit_db_path)) as db:
        rows = db.execute(
            "SELECT trace_id,question,http_status,latency_ms FROM query_audit ORDER BY id"
        ).fetchall()
    assert len(rows) == 2
    assert rows[0][:3] == (failure.json()["trace_id"], "", 504)
    assert rows[1][1:3] == ("VPN?", 200)
    assert all(row[3] >= 0 for row in rows)


def test_audit_failure_blocks_success_and_preserves_timeout(api, monkeypatch):
    import sqlite3

    from app.core.exceptions import ProviderTimeout

    client, model = api
    monkeypatch.setattr(
        routes, "write_audit", Mock(side_effect=sqlite3.OperationalError("private"))
    )
    result = client.post("/query", headers=HEADERS, json=BODY)
    assert result.status_code == 503
    assert "private" not in result.text
    model.side_effect = ProviderTimeout("private")
    assert client.post("/query", headers=HEADERS, json=BODY).status_code == 504


@pytest.mark.parametrize("limit", [0, 5])
def test_validate_capacity(limit):
    with pytest.raises(ValidationError):
        Settings(max_concurrent_queries=limit)
