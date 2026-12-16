from unittest.mock import Mock

import pytest
from pinecone.exceptions import NotFoundException

from app.core.exceptions import (
    CollectionNotFoundError,
    EmbeddingCompatibilityError,
    VectorStoreTimeoutError,
)
from app.rag import embeddings as models
from app.rag import pinecone_store, vectorstore
from app.rag.embeddings import DIMENSION, identity

pytestmark = pytest.mark.usefixtures("block_network")


@pytest.fixture
def cloud(offline_settings, monkeypatch):
    settings = offline_settings.model_copy(
        update={"vector_backend": "pinecone", "pinecone_api_key": "fake"}
    )
    client = Mock()
    monkeypatch.setattr(pinecone_store, "Pinecone", Mock(return_value=client))
    monkeypatch.setattr(pinecone_store, "PineconeVectorStore", Mock())
    info = dict(
        dimension=DIMENSION,
        metric="cosine",
        tags=identity(settings),
        status={"ready": True},
        host="offline",
    )
    client.index_api.describe_index.return_value.to_dict.return_value = info
    yield settings, client, info
    client.delete_index.assert_not_called()
    client.index_api.delete_index.assert_not_called()
    client.create_index.assert_not_called()


def test_open_existing_cloud_index(cloud, monkeypatch, embeddings):
    settings, client, _ = cloud
    monkeypatch.setattr(vectorstore, "load_embeddings", lambda _: embeddings)
    vectorstore.open_store(settings)
    client.Index.assert_called_once_with(host="offline")
    client.index_api.create_index.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        {"dimension": 768},
        {"metric": "dotproduct"},
        {"tags": None},
        {"tags": {"model": "other"}},
        {"tags": {"revision": "0" * 40}},
    ],
)
@pytest.mark.parametrize("create", [False, True])
def test_refuse_incompatible_cloud_index(cloud, embeddings, change, create):
    settings, client, info = cloud
    if change.get("tags"):
        change = {"tags": identity(settings) | change["tags"]}
    info.update(change)
    with pytest.raises(EmbeddingCompatibilityError):
        pinecone_store.open_pinecone(settings, embeddings, create=create)
    client.index_api.create_index.assert_not_called()
    client.Index.assert_not_called()


def test_missing_index_on_query(cloud, embeddings):
    settings, client, _ = cloud
    client.index_api.describe_index.side_effect = NotFoundException()
    with pytest.raises(CollectionNotFoundError):
        pinecone_store.open_pinecone(settings, embeddings)
    client.index_api.create_index.assert_not_called()


def test_provision_once(cloud, embeddings, monkeypatch):
    settings, client, _ = cloud
    describe = client.index_api.describe_index
    describe.side_effect = [NotFoundException(), NotFoundException(), describe.return_value]
    monkeypatch.setattr(pinecone_store.time, "sleep", lambda _: None)
    pinecone_store.open_pinecone(settings, embeddings, create=True)
    client.index_api.create_index.assert_called_once()
    assert client.index_api.create_index.call_args.kwargs["create_index_request"].to_dict()[
        "tags"
    ] == identity(settings)


def test_readiness_deadline(cloud, embeddings, monkeypatch):
    settings, client, info = cloud
    info["status"]["ready"] = False
    monkeypatch.setattr(pinecone_store, "time", Mock(monotonic=Mock(side_effect=[0, 0, 30, 31])))
    with pytest.raises(VectorStoreTimeoutError):
        pinecone_store.open_pinecone(settings, embeddings)
    client.index_api.create_index.assert_not_called()


def test_request_timeout(cloud, embeddings):
    settings, client, _ = cloud
    client.index_api.describe_index.side_effect = TimeoutError()
    with pytest.raises(VectorStoreTimeoutError):
        pinecone_store.open_pinecone(settings, embeddings)


def test_probe_detects_wrong_output_size(local_settings, monkeypatch):
    model = Mock()
    model.embed_query.return_value = [0.0] * 768
    monkeypatch.setattr(models, "HuggingFaceEmbeddings", Mock(return_value=model))
    with pytest.raises(EmbeddingCompatibilityError):
        models.load_embeddings(local_settings)


def test_creation_timeout(cloud, embeddings):
    settings, client, _ = cloud
    client.index_api.describe_index.side_effect = NotFoundException()
    client.index_api.create_index.side_effect = TimeoutError()
    with pytest.raises(VectorStoreTimeoutError):
        pinecone_store.open_pinecone(settings, embeddings, create=True)
    assert (
        0
        < client.index_api.create_index.call_args.kwargs["_request_timeout"]
        <= settings.index_timeout_seconds
    )


def test_remote_cli_requires_opt_in(cloud, monkeypatch):
    from scripts import provision_index

    settings, client, _ = cloud
    monkeypatch.setattr(provision_index, "get_settings", lambda: settings)
    monkeypatch.setattr("sys.argv", ["provision_index"])
    with pytest.raises(SystemExit) as error:
        provision_index.main()
    assert error.value.code == 2
    client.index_api.describe_index.assert_not_called()
