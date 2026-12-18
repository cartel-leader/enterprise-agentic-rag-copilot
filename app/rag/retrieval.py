"""Common evidence format for search, generation and later evaluation."""

from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

from app.core.exceptions import ProviderError, VectorStoreError
from app.rag.vectorstore import scored_search


@dataclass(frozen=True)
class Evidence:
    chunk_id: str
    document_id: str
    content: str
    source: str
    rank: int
    score: float | None
    method: Literal["dense", "web", "rrf"] = "dense"
    url: str = ""


def retrieve(query: str) -> list[Evidence]:
    try:
        hits = scored_search(query)
    except VectorStoreError:
        raise
    except Exception as exc:
        raise VectorStoreError("Knowledge base search failed") from exc
    evidence = []
    for rank, (doc, score) in enumerate(hits, 1):
        meta = doc.metadata
        chunk = meta.get("chunk_id") or doc.id
        if not chunk or not meta.get("document_id") or not meta.get("source"):
            raise VectorStoreError("Missing evidence metadata. Re-index the source documents.")
        evidence.append(
            Evidence(
                chunk,
                meta["document_id"],
                doc.page_content,
                meta["source"],
                rank,
                float(score) if score is not None else None,
                "rrf" if score is None else "dense",
            )
        )
    return evidence


def web_evidence(result: dict) -> list[Evidence]:
    if not isinstance(result, dict) or not isinstance(result.get("results"), list):
        raise ProviderError("Malformed search response")
    evidence = []
    seen = set()
    for item in result["results"]:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        content = item.get("content")
        if (
            not isinstance(url, str)
            or url in seen
            or not isinstance(content, str)
            or not content.strip()
        ):
            continue
        try:
            parts = urlsplit(url)
            if parts.scheme != "https" or not parts.hostname or parts.username:
                continue
        except ValueError:
            continue
        seen.add(url)
        evidence.append(
            Evidence(
                url,
                url,
                content,
                item.get("title") or parts.hostname,
                len(evidence) + 1,
                None,
                "web",
                url,
            )
        )
    return evidence
