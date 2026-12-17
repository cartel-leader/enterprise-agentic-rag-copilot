from pathlib import Path

from app.rag.retrieval import Evidence


def context(evidence: list[Evidence]) -> str:
    return "\n\n".join(f"[E{i}] {item.content}" for i, item in enumerate(evidence, 1))


def citations(ids: list[str], evidence: list[Evidence]) -> list[dict]:
    """Resolve short prompt labels to stored IDs. Reject the whole answer on an unknown label."""
    allowed = {f"E{i}": item for i, item in enumerate(evidence, 1)}
    if not ids or any(label not in allowed for label in ids):
        return []
    result = []
    for label in dict.fromkeys(ids):
        item = allowed[label]
        result.append(
            {
                "title": item.source if item.url else Path(item.source).name,
                "url": item.url,
                "type": "web" if item.url else "private_kb",
                "chunk_id": item.chunk_id,
                "document_id": item.document_id,
                "label": label,
            }
        )
    return result
