import time

import httpx
import pytest

from app.core.exceptions import InvalidModelOutput, ProviderTimeout, VectorStoreError
from app.rag.retrieval import Evidence
from app.rag.workflow import bounded

KB = '{"route":"kb"}'
GOOD = '{"grade":"good"}'
WEAK = '{"grade":"weak"}'
ANSWER = '{"answer":"Use VPN","evidence_ids":["E1"]}'
HITS = [Evidence("chunk", "doc", "Use VPN", "vpn.md", 1, 0.6)]
WEB = {
    "results": [
        {"title": "Chrome", "url": "https://support.google.com", "content": "Update Chrome."}
    ]
}
PUBLIC = "How do I update Google Chrome?"


def test_strong_evidence(scenario):
    result, kb, web = scenario([KB, GOOD, ANSWER], [HITS])
    assert result["source_used"] == "private_kb"
    assert result["citations"][0]["chunk_id"] == "chunk"
    kb.assert_called_once()
    web.assert_not_called()


def test_skip_grading(scenario):
    result, _, _ = scenario([KB, ANSWER], [HITS], grading_enabled=False)
    assert [c["node"] for c in result["model_calls"]] == ["route_question", "generate_from_kb"]


def test_private_retry_before_web(scenario):
    result, kb, web = scenario(
        [KB, WEAK, "VPN installation", GOOD, ANSWER], [HITS, HITS], web_enabled=True
    )
    assert result["retry_count"] == 1 and result["source_used"] == "private_kb"
    assert kb.call_args.args == ("VPN installation",)
    web.assert_not_called()


def test_no_repeat_or_leak_from_rewrite(scenario):
    result, kb, web = scenario(
        [KB, PUBLIC, "  HOW DO I UPDATE GOOGLE CHROME!"], [[], []], max_retries=3, web_enabled=True
    )
    assert kb.call_count == 2 and not result["citations"]
    web.assert_not_called()


def test_retry_budget(scenario):
    result, kb, web = scenario([KB, "one", "two", "three"], [[]] * 4, max_retries=3)
    assert kb.call_count == 4 and result["retry_count"] == 3
    assert result["source_used"] == "insufficient_evidence"
    web.assert_not_called()


def test_public_fallback_uses_only_fixed_phrase(scenario):
    result, _, web = scenario(
        [KB, "private value", GOOD, ANSWER], [[], []], question=PUBLIC, web=WEB, web_enabled=True
    )
    web.assert_called_once_with({"query": "update Google Chrome site:support.google.com"})
    assert result["source_used"] == "web_search"
    assert result["citations"][0]["url"] == "https://support.google.com"


def test_rejected_web_sources_cleared(scenario):
    result, _, _ = scenario(
        [KB, WEAK], [[]], question=PUBLIC, web=WEB, web_enabled=True, rewrite_enabled=False
    )
    assert result["source_used"] == "insufficient_evidence"
    assert result["citations"] == result["evidence"] == []


def test_reject_fake_citations(scenario):
    result, _, _ = scenario([KB, GOOD, ANSWER.replace("E1", "E9")], [HITS])
    assert result["source_used"] == "insufficient_evidence" and not result["citations"]


def test_failures_are_not_weak_evidence(scenario):
    with pytest.raises(ProviderTimeout):
        scenario([httpx.ReadTimeout("timeout")], llm_retries=0)
    with pytest.raises(VectorStoreError):
        scenario([KB], [VectorStoreError("offline")])
    with pytest.raises(InvalidModelOutput):
        scenario([KB, "bad", "bad"], [HITS])


def test_deadline():
    with pytest.raises(ProviderTimeout):
        bounded(time.monotonic() + 0.01, time.sleep, 0.05)
