"""Bound probe work even when callers time out during a cold model load."""

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock
from time import monotonic

import httpx

from app.core.config import Settings
from app.rag.retrieval import retrieve
from app.services.audit import check_database

log = logging.getLogger(__name__)


def check_dependencies(settings: Settings) -> bool:
    if not settings.query_api_key:
        return False
    check_database()
    if settings.llm_provider == "ollama":
        response = httpx.post(
            f"{settings.ollama_base_url}/api/show",
            json={"model": settings.ollama_model},
            timeout=2,
            trust_env=False,
        )
        response.raise_for_status()
        if not response.json().get("details"):
            return False
    # Never spend remote quota on a public probe. Settings validates remote keys.
    return settings.vector_backend != "qdrant" or bool(retrieve("readiness check"))


class Readiness:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="readiness")
        self.lock = Lock()
        self.pending: Future | None = None
        self.expires = 0.0

    def _check(self, settings):
        try:
            return check_dependencies(settings)
        except Exception as exc:
            log.warning("Readiness check failed type=%s", type(exc).__name__)
            return False
        finally:
            self.expires = monotonic() + 5

    def ready(self, settings: Settings, timeout: float = 3) -> bool:
        with self.lock:
            if self.pending is None or (self.pending.done() and monotonic() >= self.expires):
                self.pending = self.pool.submit(self._check, settings)
            check = self.pending
        try:
            return check.result(timeout=timeout)
        except TimeoutError:
            return False

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
