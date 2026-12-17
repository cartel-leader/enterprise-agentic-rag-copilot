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
