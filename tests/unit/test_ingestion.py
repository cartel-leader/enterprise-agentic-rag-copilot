import pytest
from docx import Document as DocxDocument
from pydantic import ValidationError
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject

from app.core.config import Settings
from app.core.exceptions import IngestionError
from app.services.ingestion import chunk_documents, load_file

pytestmark = pytest.mark.usefixtures("offline_settings", "block_network")


@pytest.mark.parametrize("size,overlap", [(0, 0), (30, 30), (30, 31), (30, -1)])
def test_invalid_chunking(size, overlap):
    with pytest.raises(ValidationError):
        Settings(chunk_size=size, chunk_overlap=overlap)


@pytest.mark.parametrize(
    "name,data",
    [
        ("empty.txt", b" \t\n"),
        ("binary.txt", b"\xff"),
        ("x.exe", b"x"),
        ("x.pdf", b"broken"),
        ("x.docx", b"broken"),
    ],
)
def test_bad_input(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    with pytest.raises(IngestionError):
        load_file(path)


def test_docx_table_in_reading_order(tmp_path):
    path = tmp_path / "policy.docx"
    doc = DocxDocument()
    doc.add_paragraph("Priorities")
    row = doc.add_table(rows=1, cols=2).rows[0]
    row.cells[0].text = "P1"
    row.cells[1].text = "Outage"
    doc.add_paragraph("Escalate")
    doc.save(path)
    assert load_file(path)[0].page_content == "Priorities\nP1\tOutage\nEscalate"


def test_pdf_empty_and_text_pages(tmp_path):
    path = tmp_path / "test.pdf"
    pdf = PdfWriter()
    pdf.add_blank_page(width=200, height=200)
    pdf.write(path)
    with pytest.raises(IngestionError, match="No extractable"):
        load_file(path)
    for _ in range(2):
        page = pdf.add_blank_page(width=200, height=200)
        stream = DecodedStreamObject()
        stream.set_data(b"BT (VPN) Tj ET")
        page[NameObject("/Contents")] = stream
    pdf.write(path)
    a, b = chunk_documents(load_file(path))
    assert a.page_content == b.page_content == "VPN"
    assert [a.metadata["page"], b.metadata["page"]] == [1, 2]
    assert a.id != b.id


@pytest.mark.parametrize("strategy", ["recursive", "section"])
def test_exact_offsets_and_coverage(tmp_path, strategy):
    path = tmp_path / "support.md"
    text = "Intro\n\n## VPN\n" + ("Error E-101: retry.\n" * 12) + "\n## MFA\nUse a key."
    path.write_text(text)
    settings = Settings(chunk_size=52, chunk_overlap=8, chunk_strategy=strategy)
    chunks = chunk_documents(load_file(path), settings=settings)
    covered = set()
    for i, chunk in enumerate(chunks):
        m = chunk.metadata
        start, end = m["start_index"], m["end_index"]
        assert text[start:end] == chunk.page_content
        assert len(chunk.page_content) <= 52
        assert chunk.id == m["chunk_id"]
        assert m["chunk_index"] == i
        covered.update(range(start, end))
        if strategy == "section" and "E-101" in chunk.page_content:
            assert m["section"] == "VPN"
            assert "## MFA" not in chunk.page_content
    assert all(i in covered or ch.isspace() for i, ch in enumerate(text))
    assert len({c.id for c in chunks}) == len(chunks)


def test_markdown_fences(tmp_path):
    path = tmp_path / "example.md"
    path.write_text("## Setup\n~~~sh\n# example\n~~~\n## Support\nOpen a ticket")
    docs = load_file(path)
    chunks = chunk_documents(docs, settings=Settings(chunk_strategy="section"))
    assert [c.metadata["section"] for c in chunks] == ["Setup", "Support"]
    assert len(chunk_documents(docs, settings=Settings())) == 1


def test_text_preserves_identifiers(tmp_path):
    path = tmp_path / "vpn.txt"
    path.write_text("ERR-400: MFA required")
    assert chunk_documents(load_file(path))[0].page_content == "ERR-400: MFA required"
