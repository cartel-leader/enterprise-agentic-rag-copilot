"""Explicit observations only. Never give the SDK graph state or exceptions."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from hashlib import sha256
from time import perf_counter
from typing import Any

from app.core.config import Settings, get_settings
from app.core.exceptions import ProviderTimeout, VectorStoreTimeoutError

log = logging.getLogger(__name__)
_parent: ContextVar[Any] = ContextVar("rag_observation", default=None)


def create_client(settings: Settings):
    if not settings.langfuse_enabled:
        return None
    if settings.langfuse_base_url not in (
        "https://cloud.langfuse.com",
        "https://us.cloud.langfuse.com",
    ):
        log.warning("Unsupported Langfuse endpoint, tracing disabled")
        return None
    public = settings.langfuse_public_key.get_secret_value().strip()
    secret = settings.langfuse_secret_key.get_secret_value().strip()
    if not public or not secret:
        log.warning("Langfuse credentials missing, tracing disabled")
        return None
    try:
        from langfuse import Langfuse
        from opentelemetry.sdk.trace import TracerProvider

        # Do not collect spans from unrelated libraries in the process.
        return Langfuse(
            public_key=public,
            secret_key=secret,
            base_url=settings.langfuse_base_url,
            tracer_provider=TracerProvider(),
            timeout=3,
        )
    except Exception:
        log.warning("Langfuse initialization failed, tracing disabled")
        return None


@lru_cache(maxsize=1)
def get_client():
    return create_client(get_settings())


def flush():
    client = get_client()
    if client is not None:
        try:
            client.flush()
        except Exception:
            log.warning("Could not flush telemetry")


@contextmanager
def observation(
    name: str, kind: str = "span", *, client=None, trace_id=None
) -> Iterator[dict | None]:
    """Start a root or a child. Keep telemetry errors separate from application errors."""
    parent = client if trace_id else _parent.get()
    span = None
    if parent is not None:
        try:
            context = {"trace_context": {"trace_id": trace_id}} if trace_id else {}
            span = parent.start_observation(name=name, as_type=kind, **context)
        except Exception:
            log.warning("Could not start observation")
    token = _parent.set(span)
    if span is None:
        try:
            yield None
        finally:
            _parent.reset(token)
        return
    started = perf_counter()
    attributes: dict[str, Any] = {"metadata": {"outcome": "ok"}}
    try:
        yield attributes
    except Exception as exc:
        timeout = isinstance(exc, ProviderTimeout | VectorStoreTimeoutError)
        attributes["metadata"]["outcome"] = "timeout" if timeout else "error"
        attributes["level"] = "ERROR"
        raise
    finally:
        _parent.reset(token)
        attributes["metadata"]["latency_ms"] = round((perf_counter() - started) * 1000, 2)
        try:
            span.update(**attributes)
        except Exception:
            log.warning("Could not update observation")
        try:
            span.end()
        except Exception:
            log.warning("Could not end observation")


def record_node(fields, name, result):
    if fields is None:
        return
    try:
        fields["metadata"].update(node_metadata(name, result))
    except Exception:
        log.warning("Could not record node metadata")


def node_metadata(name, result):
    # Only graph-controlled labels and counts can cross the export boundary.
    data = {
        k: result[k]
        for k in ("route", "grade", "rewrite_accepted", "source_used", "retry_count")
        if k in result
    }
    if "citations" in result:
        data["citation_count"] = len(result["citations"])
    if name in ("retrieve_kb", "search_web"):
        data["hits"] = [
            {
                "id": sha256(hit.chunk_id.encode()).hexdigest(),
                "method": hit.method,
                "rank": hit.rank,
                "score": hit.score,
            }
            for hit in result["evidence"]
        ]
    return data


def record_generation(attributes, call, attempt):
    if attributes is None:
        return
    attributes["metadata"].update(
        provider=call["provider"], attempt=attempt, outcome=call["outcome"]
    )
    if call["outcome"] != "ok":
        attributes["level"] = "ERROR"
    attributes["model"] = call["model"]
    usage = {k: call[f"{k}_tokens"] for k in ("input", "output") if call[f"{k}_tokens"] is not None}
    if usage:
        attributes["usage_details"] = usage
