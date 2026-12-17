from pathlib import Path
from secrets import compare_digest
from tempfile import TemporaryDirectory

from fastapi import APIRouter, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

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

router = APIRouter(prefix="/api")
settings = get_settings()


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=3000)


@router.get("/health")
def health():
    return {"status": "ok", "service": settings.app_name}


@router.post("/chat")
def chat(payload: ChatRequest):
    try:
        result = ask(payload.question)
        write_audit(
            payload.question, result["source_used"], result.get("trace", []), result["trace_id"]
        )

        return {
            "answer": result["answer"],
            "source_used": result["source_used"],
            "trace_id": result["trace_id"],
            "trace": result.get("trace", []),
            "citations": result.get("citations", []),
            "rewritten_query": result.get("current_query", payload.question),
        }

    except (ProviderTimeout, VectorStoreTimeoutError) as exc:
        raise HTTPException(status_code=504, detail="Query timed out") from exc
    except (ProviderError, VectorStoreError) as exc:
        raise HTTPException(status_code=503, detail="Query dependency unavailable") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Query failed") from exc


@router.post("/ingest")
async def ingest(file: UploadFile = File(...), x_admin_key: str = Header(default="")):
    if not settings.admin_api_key or not compare_digest(
        x_admin_key.encode(), settings.admin_api_key.encode()
    ):
        raise HTTPException(status_code=401, detail="Invalid admin key")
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
