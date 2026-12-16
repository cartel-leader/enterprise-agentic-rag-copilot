from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.rag.state import EvidenceGrade, RouteDecision
from app.services.ingestion import chunk_documents, load_file

pytestmark = pytest.mark.usefixtures("block_network")


def test_default_settings(offline_settings):
    assert offline_settings.vector_backend == "qdrant"
    assert offline_settings.top_k == 4
    assert offline_settings.max_retries == 1
    assert not offline_settings.pinecone_api_key


def test_settings_environment_override(offline_settings, monkeypatch):
    monkeypatch.setenv("TOP_K", "7")
    assert Settings(_env_file=None).top_k == 7


@pytest.mark.parametrize("route", ["kb", "direct"])
def test_route_decision_valid(route):
    assert RouteDecision(route=route).route == route


def test_route_decision_invalid():
    with pytest.raises(ValidationError):
        RouteDecision(route="web")


@pytest.mark.parametrize("grade", ["good", "weak"])
def test_evidence_grade_valid(grade):
    assert EvidenceGrade(grade=grade).grade == grade


def test_evidence_grade_invalid():
    with pytest.raises(ValidationError):
        EvidenceGrade(grade="maybe")


def test_sample_kb_exists(offline_settings):
    folder = Path(offline_settings.sample_kb_dir)
    for name in ("company_handbook.md", "service_runbook.md"):
        assert (folder / name).read_text(encoding="utf-8").strip()


def test_markdown_loading(tmp_path):
    path = tmp_path / "vpn.md"
    text = "# VPN\nSelect the closest gateway."
    path.write_text(text, encoding="utf-8")
    (doc,) = load_file(path)
    assert doc.page_content == text
    assert doc.metadata["source"] == str(path)


@pytest.fixture
def long_document(tmp_path):
    path = tmp_path / "runbook.md"
    text = "\n\n".join(f"Step {i}: Verify the VPN connection." for i in range(100))
    path.write_text(text, encoding="utf-8")
    return load_file(path)[0]


def test_document_chunking(long_document):
    chunks = chunk_documents([long_document])
    assert len(chunks) > 1
    assert all(chunk.page_content.strip() for chunk in chunks)
    assert "Step 99:" in chunks[-1].page_content


def test_chunk_metadata_preserved(long_document):
    chunks = chunk_documents([long_document])
    assert chunks
    for chunk in chunks:
        assert chunk.metadata["source"] == long_document.metadata["source"]
        start = chunk.metadata["start_index"]
        assert start >= 0
        assert long_document.page_content.startswith(chunk.page_content, start)
