import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from time import monotonic

import pytest
from fakes.retrieval import hit

from app.core.exceptions import ProviderError
from app.rag import workflow
from app.rag.providers import Inference, Reply
from app.rag.state import EvidenceGrade, RouteDecision


def test_concurrent_graph_requests_keep_their_own_evidence(offline_settings):
    rendezvous = Barrier(2, timeout=5)

    def retrieve(query):
        rendezvous.wait()
        return [hit(query)]

    class TopicModel:
        def complete(self, prompt, schema):
            if schema is RouteDecision:
                return Reply('{"route":"kb"}')
            if schema is EvidenceGrade:
                return Reply('{"grade":"good"}')
            topic = "vpn" if "Use VPN" in prompt else "mfa"
            return Reply(json.dumps({"answer": topic, "evidence_ids": ["E1"]}))

    graph = workflow.build_graph(
        Inference(offline_settings, TopicModel()), settings=offline_settings, retriever=retrieve
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(graph.invoke, [{"question": "vpn"}, {"question": "mfa"}]))
    for topic, result in zip(["vpn", "mfa"], results, strict=True):
        assert result["answer"] == topic
        assert [c["document_id"] for c in result["citations"]] == [topic]
        assert result["attempted"] == [topic]
        assert len(result["model_calls"]) == 3


def test_worker_limit_and_recovery():
    # A barrier ensures all workers are occupied before testing rejection.
    ready = Barrier(5, timeout=5)
    release = Event()

    def hold():
        ready.wait()
        return release.wait(5)

    with ThreadPoolExecutor(max_workers=4) as callers:
        jobs = [callers.submit(workflow.bounded, monotonic() + 10, hold) for _ in range(4)]
        try:
            ready.wait()
            with pytest.raises(ProviderError, match="busy"):
                workflow.bounded(monotonic() + 1, lambda: None)
        finally:
            release.set()
        assert all(job.result() for job in jobs)
        assert workflow.bounded(monotonic() + 2, lambda: 42) == 42
