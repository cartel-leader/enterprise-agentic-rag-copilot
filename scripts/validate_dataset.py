"""Check label integrity without invoking a retriever, embedding model or LLM."""

import argparse
import json

from app.core.config import Settings
from app.services.ingestion import chunk_documents, load_file
from evals.dataset import KB, ROOT, Span, load_cases, validate_release


def check_coverage(span: Span, chunks: list[dict], text: str) -> bool:
    """Allow only whitespace in gaps between chunks. Return True for a single full match."""
    intervals = sorted(part for meta in chunks if (part := span.overlap(meta)))
    cursor = span.start
    for start, end in intervals:
        if text[cursor:start].strip():
            raise ValueError(f"Missing evidence in {span.source} at {cursor}")
        cursor = max(cursor, end)
    if text[cursor : span.end].strip():
        raise ValueError(f"Missing evidence in {span.source} at {cursor}")
    return (span.start, span.end) in intervals


def check_chunking(spans: dict[str, Span], strategy: str, size: int, overlap: int):
    # Pin these checks independently of a developer's deployment settings.
    settings = Settings.model_construct(
        chunk_strategy=strategy, chunk_size=size, chunk_overlap=overlap
    )
    docs = [load_file(path)[0] for path in sorted(KB.glob("*.md"))]
    texts = {doc.metadata["source"]: doc.page_content for doc in docs}
    chunks = [chunk.metadata for chunk in chunk_documents(docs, settings=settings)]
    complete = sum(check_coverage(span, chunks, texts[span.source]) for span in spans.values())
    print(
        f"{strategy} {size}/{overlap}: {len(chunks)} chunks, {complete} whole facts, "
        f"{len(spans) - complete} across boundaries"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inspect-dev", metavar="ID", help="Show a development case and its source text"
    )
    args = parser.parse_args()
    spans = validate_release()
    manifest = json.loads((ROOT / "manifest.json").read_text())
    counts = {k: v["count"] for k, v in manifest["splits"].items()}
    print(f"v{manifest['version']}: {counts}, {len(spans)} verified source spans")
    for strategy, size, overlap in [
        ("recursive", 900, 120),
        ("section", 900, 120),
        ("recursive", 180, 0),
    ]:
        check_chunking(spans, strategy, size, overlap)
    if args.inspect_dev:
        case = next((c for c in load_cases() if c.id == args.inspect_dev), None)
        if case is None:
            parser.error("Expected a development ID such as D035")
        print(case.question, case.reference or case.rationale, sep="\n")
        for label in case.evidence + case.hard_negatives:
            span = spans[label]
            quote = (KB.parent.parent / span.source).read_bytes().decode()[span.start : span.end]
            role = "required" if label in case.evidence else "distractor"
            print(f"{role} {label} [{span.start}, {span.end}): {quote}")


if __name__ == "__main__":
    main()
