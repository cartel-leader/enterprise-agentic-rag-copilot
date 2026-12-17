import asyncio
from io import BytesIO
from unittest.mock import Mock

import pytest
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.testclient import TestClient

from app.api import routes
from app.core.exceptions import VectorStoreError
from app.rag.qdrant_store import QdrantStore

pytestmark = pytest.mark.usefixtures("block_network")
HEADERS = {"X-Admin-Key": "local-test"}


@pytest.fixture
def api(local_settings, tmp_path, embeddings, monkeypatch):
    local_settings.admin_api_key = HEADERS["X-Admin-Key"]
    local_settings.max_upload_mb = 1
    local_settings.manifest_path = tmp_path / "manifest.db"
    local_settings.upload_dir = str(tmp_path / "uploads")
    store = QdrantStore(local_settings, embeddings, create=True)
    monkeypatch.setattr(routes, "settings", local_settings)
    monkeypatch.setattr("app.services.indexing.get_vectorstore", lambda: store)
    app = FastAPI()
    app.include_router(routes.router)
    try:
        with TestClient(app) as client:
            yield client, store
    finally:
        store.close()


@pytest.mark.parametrize(
    "name,content,expected",
    [
        ("a.pdf", b"bad pdf", 422),
        ("empty.md", b"  ", 422),
        ("x.txt", b"x" * (1024**2 + 1), 413),
        ("script.exe", b"x", 400),
    ],
)
def test_rejected_uploads(api, tmp_path, name, content, expected):
    client, store = api
    response = client.post("/api/ingest", headers=HEADERS, files={"file": (name, content)})
    assert response.status_code == expected
    assert not list((tmp_path / "uploads").glob("*"))
    assert store.client.count(store.name).count == 0


def test_limit_without_known_size(api, tmp_path):
    file = UploadFile(BytesIO(b"x" * (1024**2 + 1)), filename="x.txt")
    with pytest.raises(HTTPException) as error:
        asyncio.run(routes.ingest(file, HEADERS["X-Admin-Key"]))
    assert error.value.status_code == 413
    assert not list((tmp_path / "uploads").iterdir())


def test_upload_identity_and_cleanup(api, tmp_path, monkeypatch):
    client, store = api
    folder = tmp_path / "uploads"
    folder.mkdir()
    existing = folder / "policy.md"
    existing.write_text("keep")

    def post(text, headers=HEADERS):
        return client.post("/api/ingest", headers=headers, files={"file": ("../policy.md", text)})

    assert post("VPN", {}).status_code == 401
    assert post("VPN", {"X-Admin-Key": "wrong"}).status_code == 401
    assert post("VPN").json()["ids_created"] == 1
    assert post("VPN").json()["ids_created"] == 0
    assert post("VPN updated").json()["ids_created"] == 1
    assert store.client.count(store.name).count == 1
    assert store.similarity_search("vpn", 1)[0].page_content == "VPN updated"
    monkeypatch.setattr(store, "add_documents", Mock(side_effect=VectorStoreError("offline")))
    assert post("another change").status_code == 503
    assert existing.read_text() == "keep"
    assert list(folder.iterdir()) == [existing]
