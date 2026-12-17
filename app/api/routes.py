import logging
import sqlite3
from pathlib import Path
from secrets import compare_digest
from tempfile import TemporaryDirectory
from time import monotonic

from fastapi import APIRouter, File, HTTPException, Request, Security, UploadFile
from fastapi.security import APIKeyHeader
from starlette.concurrency import run_in_threadpool

from app.api.schemas import ApiError, ChatRequest, Health, QueryResponse, Ready, UploadResponse
from app.core.config import get_settings
from app.core.exceptions import (
    IngestionError,
    ProviderError,
    ProviderTimeout,
    VectorStoreError,
    VectorStoreTimeoutError,
)
from app.rag.workflow import ask
from app.services.audit import write_audit
from app.services.indexing import Indexer
from app.services.ingestion import SUPPORTED

log = logging.getLogger(__name__)
router = APIRouter(responses={code: {"model": ApiError} for code in (401, 422, 500, 503)})
settings = get_settings()


query_key = APIKeyHeader(name="X-API-Key", auto_error=False, scheme_name="QueryKey")
admin_key = APIKeyHeader(name="X-Admin-Key", auto_error=False, scheme_name="AdminKey")


def authorize(provided: str | None, expected: str):
    if not expected or not provided or not compare_digest(provided.encode(), expected.encode()):
        raise HTTPException(status_code=401, headers={"WWW-Authenticate": "ApiKey"})


@router.get("/api/health", include_in_schema=False)
@router.get("/health", response_model=Health)
def health() -> Health:
    return Health(status="ok", service=settings.app_name)


@router.get("/ready")
def ready(request: Request) -> Ready:
    if not request.app.state.readiness.ready(settings):
        raise HTTPException(status_code=503)
    return Ready(
        status="ready",
        retrieval="checked" if settings.vector_backend == "qdrant" else "configured",
        inference="checked" if settings.llm_provider == "ollama" else "configured",
    )


@router.post("/api/chat", include_in_schema=False)
@router.post("/query", responses={429: {"model": ApiError}, 504: {"model": ApiError}})
def chat(
    payload: ChatRequest, request: Request, key: str | None = Security(query_key)
) -> QueryResponse:
    authorize(key, settings.query_api_key)
    slots = request.app.state.query_slots
    if not slots.acquire(blocking=False):
        raise HTTPException(status_code=429, headers={"Retry-After": "1"})
    try:
        return run_query(payload, request.state.trace_id)
    finally:
        slots.release()


def run_query(payload: ChatRequest, trace_id: str) -> QueryResponse:
    started = monotonic()
    status = 500
    response = None
    try:
        result = ask(payload.question, trace_id=trace_id)
        response = QueryResponse(
            answer=result["answer"],
            source_used=result["source_used"],
            trace_id=trace_id,
            trace=result.get("trace", []),
            citations=result.get("citations", []),
            rewritten_query=result.get("current_query", payload.question),
        )
        status = 200
        return response
    except (ProviderTimeout, VectorStoreTimeoutError) as exc:
        status = 504
        raise HTTPException(status_code=status) from exc
    except (ProviderError, VectorStoreError) as exc:
        status = 503
        raise HTTPException(status_code=status) from exc
    finally:
        try:
            write_audit(
                payload.question if response else "",
                response.source_used if response else "error",
                response.trace if response else [],
                trace_id,
                http_status=status,
                latency_ms=round((monotonic() - started) * 1000, 2),
            )
        except sqlite3.Error as exc:
            log.error("Audit unavailable trace_id=%s", trace_id)
            if response is not None:
                raise HTTPException(status_code=503) from exc


@router.post(
    "/api/ingest",
    response_model=UploadResponse,
    responses={400: {"model": ApiError}, 413: {"model": ApiError}},
)
async def ingest(file: UploadFile = File(...), x_admin_key: str | None = Security(admin_key)):
    authorize(x_admin_key, settings.admin_api_key)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(status_code=400, detail=f"Supported: {', '.join(sorted(SUPPORTED))}")
    filename = Path(file.filename.replace("\\", "/")).name
    limit = settings.max_upload_mb * 1024 * 1024
    if file.size is not None and file.size > limit:
        raise HTTPException(status_code=413, detail="Upload too large")
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=upload_dir) as temp:
        dest = Path(temp) / ("document" + suffix)
        size = 0
        with dest.open("wb") as output:
            while data := await file.read(64 * 1024):
                size += len(data)
                if size > limit:
                    raise HTTPException(status_code=413, detail="Upload too large")
                output.write(data)

        def index_upload():
            return Indexer(settings).ingest(dest, root="uploads", source=f"upload:{filename}")

        try:
            result = await run_in_threadpool(index_upload)
        except IngestionError as exc:
            raise HTTPException(
                status_code=422, detail="Document is invalid or has no extractable text"
            ) from exc
        except VectorStoreError as exc:
            raise HTTPException(status_code=503, detail="Indexing unavailable") from exc
    return {
        "message": result.status,
        "file": filename,
        "chunks": result.chunks,
        "ids_created": result.written,
    }
