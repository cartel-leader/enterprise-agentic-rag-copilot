"""Check executed nodes, including the branches that must skip search entirely."""

import pytest
from fakes.providers import ScriptedModel, fake_web
from fakes.retrieval import fake_retriever, hit

from app.rag.providers import Inference
from app.rag.workflow import build_graph

KB = '{"route":"kb"}'
GOOD = '{"grade":"good"}'
ANSWER = '{"answer":"Use VPN","evidence_ids":["E1"]}'
PUBLIC = "How do I update Google Chrome?"
BASE = "route_question retrieve_kb grade_kb"
REWRITE = BASE + " rewrite_query"
SEARCH = "search_web grade_web"


@pytest.mark.parametrize(
    "question,replies,searches,expected",
    [
        ("hi", ['{"route":"direct"}', "Hello"], [], "route_question direct_answer"),
        ("VPN?", [KB, GOOD, ANSWER], [[hit()]], BASE + " generate_from_kb"),
        (
            "VPN?",
            [KB, "install VPN", GOOD, ANSWER],
            [[], [hit()]],
            REWRITE + " retrieve_kb grade_kb generate_from_kb",
        ),
        ("Ticket IT-123?", [KB, "VPN"], [[]], REWRITE + " insufficient"),
        (
            "Internal VPN?",
            [KB, "vpn setup"],
            [[], []],
            REWRITE + " retrieve_kb grade_kb insufficient",
        ),
        (PUBLIC, [KB, PUBLIC, GOOD, ANSWER], [[]], REWRITE + " " + SEARCH + " generate_from_web"),
        (
            PUBLIC,
            [KB, "Chrome updates", '{"grade":"weak"}'],
            [[], []],
            REWRITE + " retrieve_kb grade_kb " + SEARCH + " insufficient",
        ),
    ],
)
def test_node_order(offline_settings, question, replies, searches, expected):
    offline_settings.web_enabled = True
    search = fake_web({"results": [{"content": "Vendor docs", "url": "https://example.org/docs"}]})
    graph = build_graph(
        Inference(offline_settings, ScriptedModel(replies)),
        settings=offline_settings,
        retriever=fake_retriever(searches),
        web_search=search,
    )
    nodes = [
        name
        for step in graph.stream({"question": question}, stream_mode="updates")
        for name in step
    ]
    assert nodes == expected.split()
    assert search.call_count == expected.count("search_web")


def test_private_query_cannot_become_public_after_rewrite(scenario):
    result, _, web = scenario(
        [KB, PUBLIC], [[], []], question="Private customer incident", web_enabled=True
    )
    web.assert_not_called()
    assert result["source_used"] == "insufficient_evidence"
