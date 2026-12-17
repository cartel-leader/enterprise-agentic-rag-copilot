import pytest

from app.rag.policy import public_search, valid_rewrite

PUBLIC = "How do I update Google Chrome?"


@pytest.mark.parametrize(
    "question",
    [
        "Our VPN password?",
        "host it.internal",
        PUBLIC + " My ticket is 123",
        "What is the latest Microsoft Teams outage guidance for Alice?",
    ],
)
def test_public_search_requires_exact_approval(question):
    assert public_search(question, True) is None


def test_web_off_by_default():
    assert not public_search(PUBLIC, False)
    assert public_search(PUBLIC, True) == "update Google Chrome site:support.google.com"


def test_preserve_identifier():
    assert not valid_rewrite("VPN E-101", "VPN connection", [])
    assert valid_rewrite("VPN E-101", "VPN connection E-101", [])


def test_greeting_skips_all_tools(scenario):
    r, kb, web = scenario(['{"route":"direct"}', "Hi!"], question="Hi!")
    assert r["source_used"] == "direct" and not r["citations"]
    kb.assert_not_called()
    web.assert_not_called()


def test_direct_misroute_does_not_bypass_retrieval(scenario):
    r, kb, web = scenario(['{"route":"direct"}'], [[]], web_enabled=True, rewrite_enabled=False)
    kb.assert_called_once()
    web.assert_not_called()
    assert r["source_used"] == "insufficient_evidence"
