from unittest.mock import Mock
from uuid import uuid4

import pytest
from fakes.observability import Recorder
from fakes.providers import ScriptedModel
from fakes.retrieval import fake_retriever, hit
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.core import observability
from app.core.exceptions import InvalidModelOutput
from app.rag import workflow
from app.rag.providers import Inference, Reply


def install_graph(monkeypatch, settings, client, replies, hits=()):
    graph = workflow.build_graph(
        Inference(settings, ScriptedModel(replies)),
        settings=settings,
        retriever=fake_retriever(hits),
    )
    monkeypatch.setattr(workflow, "agent_graph", graph)
    monkeypatch.setattr(observability, "get_client", lambda: client)


def test_rewrite_and_model_retry_have_distinct_observations(monkeypatch, offline_settings):
    client = Recorder()
    install_graph(
        monkeypatch,
        offline_settings,
        client,
        [
            "invalid",
            Reply('{"route":"kb"}', 15, 3),
            "private rewrite",
            '{"grade":"good"}',
            '{"answer":"private answer","evidence_ids":["E1"]}',
        ],
        [[], [hit("private")]],
    )
    result = workflow.ask("private question")
    (root,) = client.children
    assert root.ended and root.fields["metadata"]["citation_count"] == 1
    assert root.fields["metadata"]["retry_count"] == 1
    assert [n.fields["name"] for n in root.children] == (
        "route_question retrieve_kb grade_kb rewrite_query retrieve_kb grade_kb generate_from_kb"
    ).split()
    assert all(n.ended and n.fields["metadata"]["latency_ms"] >= 0 for n in root.children)
    first, second = root.children[0].children
    assert first.fields["metadata"]["outcome"] == "invalid_output"
    assert "usage_details" not in first.fields
    assert second.fields["usage_details"] == {"input": 15, "output": 3}
    assert second.fields["metadata"]["attempt"] == 2
    assert root.children[1].fields["metadata"]["hits"] == []
    (item,) = root.children[4].fields["metadata"]["hits"]
    assert item["rank"] == 1 and item["score"] == 0.6
    assert result["answer"] == "private answer"


def test_terminal_failure_closes_all_spans(monkeypatch, offline_settings):
    client = Recorder()
    install_graph(monkeypatch, offline_settings, client, ["bad", "bad"])
    with pytest.raises(InvalidModelOutput):
        workflow.ask("private")
    (root,) = client.children
    (route,) = root.children
    assert len(route.children) == 2
    assert all(s.ended and s.fields["level"] == "ERROR" for s in [root, route, *route.children])


def test_failed_export_keeps_original_answer(monkeypatch, offline_settings):
    client = Mock()
    client.start_observation.return_value = client
    client.update.side_effect = RuntimeError("offline")
    install_graph(monkeypatch, offline_settings, client, ['{"route":"direct"}', "Hello"])
    assert workflow.ask("hi")["answer"] == "Hello"
    assert client.end.call_count == 5


def test_sdk_exports_only_safe_attributes_in_one_trace(monkeypatch, offline_settings):
    exporter = InMemorySpanExporter()
    client = Langfuse(
        public_key="pk-lf-" + uuid4().hex,
        secret_key="sk-lf-hidden",
        tracer_provider=TracerProvider(),
        span_exporter=exporter,
    )
    try:
        install_graph(
            monkeypatch,
            offline_settings,
            client,
            [
                '{"route":"kb"}',
                '{"grade":"good"}',
                '{"answer":"hidden answer","evidence_ids":["E1"]}',
            ],
            [[hit("hidden")]],
        )
        answer = workflow.ask("hidden question")
        client.flush()
        spans = exporter.get_finished_spans()
        assert len(spans) == 8
        assert {s.context.trace_id for s in spans} == {int(answer["trace_id"], 16)}
        root = next(s for s in spans if s.name == "rag.query")
        nodes = [s for s in spans if s.parent and s.parent.span_id == root.context.span_id]
        assert len(nodes) == 4
        for s in spans:
            assert "hidden" not in s.to_json().lower()
            if s != root and s not in nodes:
                assert s.parent.span_id in {n.context.span_id for n in nodes}
    finally:
        client.shutdown()


def test_disabled_tracing_still_assigns_unique_ids(monkeypatch, offline_settings):
    install_graph(monkeypatch, offline_settings, None, ['{"route":"direct"}', "Hello"] * 2)
    first, second = workflow.ask("hi"), workflow.ask("hi")
    assert first["trace_id"] != second["trace_id"]
    assert first["answer"] == second["answer"] == "Hello"


def test_metadata_error_cannot_break_abstention(monkeypatch, offline_settings):
    client = Recorder()
    offline_settings.rewrite_enabled = False
    install_graph(monkeypatch, offline_settings, client, ['{"route":"kb"}'], [[]])
    monkeypatch.setattr(observability, "node_metadata", Mock(side_effect=ValueError("private")))
    assert workflow.ask("VPN?")["source_used"] == "insufficient_evidence"
    assert client.children[0].children[-1].fields["name"] == "insufficient"
