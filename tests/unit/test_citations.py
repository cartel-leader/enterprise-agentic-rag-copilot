import pytest

from app.core.exceptions import ProviderError
from app.rag.citations import citations, context
from app.rag.retrieval import Evidence, web_evidence

ITEMS = [
    Evidence("a", "handbook", "VPN", "kb/policy.md", 1, 0.8),
    Evidence("b", "desk", "P1", "runbook.md", 2, 0.7),
]


def test_only_used_sources_in_order():
    assert context(ITEMS).startswith("[E1] VPN")
    refs = citations(["E2", "E2"], ITEMS)
    assert len(refs) == 1 and refs[0]["chunk_id"] == "b"
    assert citations(["E1"], ITEMS)[0]["title"] == "policy.md"


@pytest.mark.parametrize("labels", [[], ["E0"], ["E1", "E3"], ["bad"]])
def test_unknown_or_missing_citation(labels):
    assert citations(labels, ITEMS) == []


def test_web_sources_require_https_and_content():
    urls = [
        "javascript:alert(1)",
        "https://",
        "https://[",
        "https://example.org",
        "https://example.org",
    ]
    hits = web_evidence({"results": [{"url": u, "content": "doc"} for u in urls]})
    assert [h.url for h in hits] == ["https://example.org"]
    with pytest.raises(ProviderError):
        web_evidence({"error": "failed"})
