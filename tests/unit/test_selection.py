from dataclasses import replace
from unittest.mock import Mock

import pytest
from fakes.retrieval import hit

from app.core.config import Settings
from app.rag.providers import Ollama
from app.rag.selection import mismatch, render


def test_extract_and_reject_invalid_references():
    e = [
        replace(hit(), content="# Heading\nFirst step. Second step."),
        replace(hit(), content="Third."),
    ]
    assert render(e, [3, 1, 3]) == ("Third. First step.", ["E2", "E1"])
    for picks in ([], [1, 4], [0], [-1]):
        assert render(e, picks) == ("", [])


def test_non_thinking_qwen(monkeypatch):
    post = Mock()
    post.return_value.json.return_value = {"message": {"content": "ok"}}
    monkeypatch.setattr("httpx.post", post)
    Ollama(Settings()).complete("hello", None)
    body = post.call_args.kwargs["json"]
    assert body["think"] is False and body["options"]["num_ctx"] == 4096


@pytest.mark.parametrize(
    "q,a",
    [
        ("What does AX-17 mean?", "AX-71 is a fault."),
        ("How many weeks?", "The threshold is five attempts."),
        ("How many servers?", "Contact support."),
    ],
)
def test_wrong_quantity_or_identifier(q, a):
    assert mismatch(q, a)
    assert not mismatch("How many hours?", "Two hours.")


def test_qwen_rewrite_selection(scenario):
    result, search, web = scenario(
        ['{"picks":[]}', '{"query":"private network"}', '{"picks":[1]}'],
        [[hit()], [hit()]],
        ollama_model="qwen3:4b",
        verify_selection=False,
    )
    assert result["source_used"] == "private_kb" and result["citations"][0]["label"] == "E1"
    assert search.call_count == 2 and not web.called


def test_qwen_tool_boundary(scenario):
    result, _, web = scenario(
        ['{"grade":"good"}', '{"answer":"Update","evidence_ids":["E1"]}'],
        [[]],
        question="How do I update Google Chrome?",
        web={"results": [{"content": "Vendor", "url": "https://example.org"}]},
        ollama_model="qwen3:4b",
        web_enabled=True,
        max_retries=0,
    )
    assert result["source_used"] == "web_search"
    assert web.call_args.args[0] == {"query": "update Google Chrome site:support.google.com"}
    result, _, web = scenario(
        [],
        [[hit()]],
        question="private XX-73",
        ollama_model="qwen3:4b",
        web_enabled=True,
        max_retries=0,
    )
    assert not web.called and result["source_used"] == "insufficient_evidence"


def test_qwen_reject_wrong_property(scenario):
    result, _, _ = scenario(
        ['{"picks":[1]}', '{"problem":"wrong_property"}'],
        [[hit()]],
        ollama_model="qwen3:4b",
        verify_selection=True,
    )
    assert result["source_used"] == "insufficient_evidence" and not result["citations"]
    assert len(result["model_calls"]) == 2


def test_bind_action_to_identifier():
    from app.rag.selection import bind_identifier, codes

    text = "ZX-30A means stale data. Reload.\nZX-30 means hardware fault. Replace."
    assert codes(text) == {"zx-30a", "zx-30"}
    result = bind_identifier("help with ZX-30A", [replace(hit(), content=text)], [1, 4])
    assert result == ("ZX-30A means stale data. Reload.", ["E1"])


def test_sufficiency_does_not_confuse_attributes():
    from app.rag.selection import clarify, unsupported

    assert clarify("Who do I contact about this?")
    assert not clarify("Who do I contact about payroll?")
    assert unsupported("How many agents?", "Agents have 4 days.")
    assert not unsupported("How many agents?", "Two support agents.")
    assert unsupported("What is the resolution time?", "Updates every 2 hours.")
    assert not unsupported("What is the resolution time?", "Resolve within 2 hours.")
    assert unsupported("What is the fee?", "Access lasts one day.")
    assert not unsupported("What is the fee?", "It costs 25 USD.")


def test_qwen_web_rejects_weak_source(scenario):
    result, _, web = scenario(
        ['{"grade":"weak"}'],
        [[hit()]],
        question="How do I update Google Chrome?",
        web={"results": [{"content": "unrelated", "url": "https://example.org"}]},
        ollama_model="qwen3:4b",
        web_enabled=True,
    )
    assert web.called and result["source_used"] == "insufficient_evidence"


def test_same_code_suffix_and_independent_instruction():
    from app.rag.selection import bind_identifier

    items = [
        replace(hit(), content="FN-11 indicates a jam. Open tray.\nFN-11A means offline. Restart."),
        replace(hit(), content="Log a ticket."),
    ]
    text, labels = bind_identifier("FN-11", [*items], [1, 4, 5])
    assert text == "FN-11 indicates a jam. Open tray. Log a ticket."
    assert labels == ["E1", "E2"]


def test_current_release_defaults():
    cfg = Settings(_env_file=None)
    assert cfg.ollama_model == "qwen3:4b" and cfg.extractive
    assert (cfg.chunk_size, cfg.chunk_overlap, cfg.top_k) == (450, 120, 4)
    assert cfg.evidence_checks and not cfg.verify_selection
    assert not Settings(ollama_model="llama3.2:3b").extractive
