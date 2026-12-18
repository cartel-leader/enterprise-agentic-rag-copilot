"""Exercise the real API, graph, local index and audit log with offline model responses."""

import json
import sqlite3
from contextlib import closing

import pytest
from fakes.providers import ScriptedModel
from fastapi.testclient import TestClient

from app.rag import vectorstore, workflow
from app.rag.providers import Inference
from app.services import audit


@pytest.mark.parametrize("qwen", [True, False])
def test_upload_to_answer_and_audit(qwen, tmp_path, local_settings, embeddings, monkeypatch):
    from fakes.observability import Recorder

    from app.api import routes
    from app.core import observability

    recorder = Recorder()
    monkeypatch.setattr(observability, "get_client", lambda: recorder)

    local_settings.query_api_key = "query-key"
    local_settings.admin_api_key = "fixture-key"
    local_settings.top_k = 1
    if qwen:
        local_settings.ollama_model = "qwen3:4b"
        local_settings.verify_selection = False
    monkeypatch.setattr(audit, "settings", local_settings)
    audit.init_db()
    from app.main import app

    monkeypatch.setattr(routes, "settings", local_settings)
    monkeypatch.setattr(vectorstore, "get_settings", lambda: local_settings)
    monkeypatch.setattr(vectorstore, "load_embeddings", lambda _: embeddings)
    model = ScriptedModel(
        [
            '{"route":"kb"}',
            '{"grade":"good"}',
            '{"answer":"Open NovaSecure.","evidence_ids":["E1"]}',
        ]
    )
    if qwen:
        model = ScriptedModel(['{"picks":[1]}'])
    graph = workflow.build_graph(Inference(local_settings, model), settings=local_settings)
    monkeypatch.setattr(workflow, "agent_graph", graph)
    with (
        closing(vectorstore.open_store(local_settings, create=True)) as store,
        TestClient(app) as client,
    ):
        monkeypatch.setattr(vectorstore, "_store", lambda: store)
        assert client.get("/api/health").json()["status"] == "ok"
        assert client.get("/").status_code == 200
        for name, body in [
            ("vpn.md", "VPN: Open NovaSecure."),
            ("policy.txt", "Passwords expire."),
        ]:
            response = client.post(
                "/api/ingest", files={"file": (name, body)}, headers={"X-Admin-Key": "fixture-key"}
            )
            assert response.status_code == 200
        question = "How do I use the VPN?"
        response = client.post(
            "/query", headers={"X-API-Key": "query-key"}, json={"question": question}
        )
        assert response.status_code == 200
        answer = response.json()
        assert answer["source_used"] == "private_kb"
        assert answer["answer"] == ("VPN: Open NovaSecure." if qwen else "Open NovaSecure.")
        (citation,) = answer["citations"]
        assert citation["title"] == "upload:vpn.md"
        assert store.existing_ids([citation["chunk_id"]]) == {citation["chunk_id"]}
        prompt = model.complete.call_args.args[0]
        assert "VPN: Open NovaSecure." in prompt
        assert "Passwords expire." not in prompt
    with closing(sqlite3.connect(local_settings.audit_db_path)) as db:
        (row,) = db.execute(
            "SELECT question,source_used,trace_json,trace_id FROM query_audit"
        ).fetchall()
    assert row[:2] == (question, answer["source_used"])
    assert json.loads(row[2]) == answer["trace"]
    (root,) = recorder.children
    assert row[3] == answer["trace_id"] == root.fields["trace_context"]["trace_id"]
    assert len(row[3]) == 32
    assert recorder.flushed
