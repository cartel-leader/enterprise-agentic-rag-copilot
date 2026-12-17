"""Opt in to localhost only. No external tools or database are needed."""

import os

import pytest

from app.core.config import Settings
from app.rag import prompts
from app.rag.providers import Inference
from app.rag.state import EvidenceGrade, RouteDecision

pytestmark = pytest.mark.skipif(os.getenv("TEST_OLLAMA") != "1", reason="Requires local Ollama")


@pytest.mark.live
def test_local_structured_inference(offline_settings, ollama_loopback):
    llm = Inference(Settings(_env_file=None, llm_provider="ollama", ollama_model="llama3.2:3b"))
    question = "How do I connect to the company VPN?"
    route, routing = llm.invoke(
        "route_question", prompts.ROUTE.format(question=question), RouteDecision
    )
    grade, grading = llm.invoke(
        "grade_kb",
        prompts.GRADE_KB.format(
            question=question,
            context="To connect to the company VPN, open NovaSecure, sign in, complete MFA and select Connect.",
        ),
        EvidenceGrade,
    )
    print(routing + grading)
    assert route.route == "kb"
    assert grade.grade == "good"
    for call in (routing[-1], grading[-1]):
        assert call["provider"] == "ollama"
        assert call["input_tokens"] > 0 and call["output_tokens"] > 0
