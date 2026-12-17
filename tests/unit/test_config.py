import asyncio

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.core.config import Settings

pytestmark = pytest.mark.usefixtures("block_network", "offline_settings")


@pytest.mark.parametrize(
    "field,value",
    [
        ("vector_backend", "invalid"),
        ("ollama_base_url", "https://untrusted.example"),
        ("ollama_base_url", "http://host.docker.internal:11434@other.example"),
        ("top_k", -1),
        ("top_k", 51),
        ("max_retries", 4),
        ("max_retries", -1),
        ("max_upload_mb", 0),
        ("max_upload_mb", 51),
        ("index_timeout_seconds", 0),
        ("index_timeout_seconds", 121),
        ("embedding_model", "text-embedding-3-small"),
        ("embedding_revision", "main"),
        ("qdrant_collection", "../invalid"),
    ],
)
def test_invalid_settings(field, value):
    with pytest.raises(ValidationError, match=field):
        Settings(_env_file=None, **{field: value})


@pytest.mark.parametrize("key", ["", "   ", "your_pinecone_api_key"])
def test_pinecone_requires_key(key):
    with pytest.raises(ValidationError, match="PINECONE_API_KEY"):
        Settings(_env_file=None, vector_backend="pinecone", pinecone_api_key=key)


@pytest.mark.parametrize("key", ["", " ", "change-me", "replace-with-strong-random-secret"])
def test_placeholder_cannot_authorize_ingestion(key, monkeypatch):
    from app.api import routes

    monkeypatch.setattr(routes, "settings", Settings(_env_file=None, admin_api_key=key))
    with pytest.raises(HTTPException) as error:
        asyncio.run(routes.ingest(file=None, x_admin_key=key))
    assert error.value.status_code == 401
