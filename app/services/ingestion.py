import re
from collections.abc import Iterable, Iterator
from io import BytesIO
from pathlib import Path

from docx import Document as DocxDocument
from docx.table import Table
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.core.config import BASE_DIR, Settings, get_settings
from app.core.exceptions import IngestionError
from app.services.document_ids import chunk_id, chunking_fingerprint, document_id, document_version

SUPPORTED = [".pdf", ".txt", ".md", ".docx"]


def _extract(content: bytes, suffix: str) -> Iterator[tuple[int, str]]:
    if suffix == ".pdf":
        for page, item in enumerate(PdfReader(BytesIO(content)).pages):
            yield page, item.extract_text()
    elif suffix == ".docx":
        lines = []
        for block in DocxDocument(BytesIO(content)).iter_inner_content():
            if isinstance(block, Table):
                lines.extend("\t".join(cell.text for cell in row.cells) for row in block.rows)
            else:
                lines.append(block.text)
        yield 0, "\n".join(lines)
    else:
        yield 0, content.decode("utf-8-sig")


def load_file(path: Path, *, source: str | None = None) -> list[Document]:
    """Use a stable logical source for uploads whose temporary paths can change."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise IngestionError(f"Unsupported file type: {suffix}")
    if source is None:
        absolute = path.resolve()
        source = (
            absolute.relative_to(BASE_DIR) if absolute.is_relative_to(BASE_DIR) else absolute
        ).as_posix()

    content = path.read_bytes()
    metadata = {
        "source": source,
        "document_id": document_id(source),
        "document_version": document_version(content),
        "file_type": suffix,
    }
    try:
        docs = [
            Document(page_content=text, metadata={**metadata, "page": page})
            for page, text in _extract(content, suffix)
            if text.strip()
        ]
    except Exception as exc:
        raise IngestionError(f"Cannot parse {path.name} as {suffix}") from exc
    if not docs:
        raise IngestionError(f"No extractable text in {path.name}")
    return docs


def _sections(text: str) -> Iterator[tuple[int, str, str]]:
    """Split at Markdown ATX headings, ignoring examples inside fenced code."""
    start, offset, title, fence = 0, 0, "", ""
    for line in text.splitlines(keepends=True):
        if fence:
            if re.fullmatch(r" {0,3}" + fence + fence[0] + r"*\s*", line):
                fence = ""
        elif marker := re.match(r" {0,3}(`{3,}|~{3,})", line):
            fence = marker[1]
        elif heading := re.match(r" {0,3}#{1,6}[ \t]+(.+)", line):
            if offset > start:
                yield start, title, text[start:offset]
            start, title = offset, heading[1].strip()
        offset += len(line)
    yield start, title, text[start:]


def chunk_documents(
    docs: Iterable[Document], *, settings: Settings | None = None
) -> list[Document]:
    settings = settings or get_settings()
    size, overlap = settings.chunk_size, settings.chunk_overlap
    strategy = settings.chunk_strategy
    fingerprint = chunking_fingerprint(strategy, size, overlap)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, add_start_index=True
    )
    chunks = []
    for doc in docs:
        meta = doc.metadata
        text = doc.page_content
        sections = (
            _sections(text)
            if meta.get("file_type") == ".md" and strategy == "section"
            else [(0, "", text)]
        )
        page = meta.get("page", 0)
        index = 0
        for offset, title, body in sections:
            for part in splitter.create_documents([body]):
                local = part.metadata["start_index"]
                if local < 0 or not body.startswith(part.page_content, local):
                    raise IngestionError(f"Cannot resolve chunk offset in {meta['source']}")
                start = offset + local
                uid = chunk_id(
                    meta["document_id"], meta["document_version"], fingerprint, page, index
                )
                metadata = {
                    **meta,
                    "chunk_id": uid,
                    "chunk_index": index,
                    "chunk_strategy": strategy,
                    "chunking_fingerprint": fingerprint,
                    "start_index": start,
                    "end_index": start + len(part.page_content),
                }
                if title:
                    metadata["section"] = title
                chunks.append(Document(id=uid, page_content=part.page_content, metadata=metadata))
                index += 1
    return chunks
