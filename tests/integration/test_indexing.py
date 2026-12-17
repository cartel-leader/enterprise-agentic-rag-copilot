from dataclasses import replace
from unittest.mock import Mock

import pytest

from app.core.exceptions import IngestionError, VectorStoreError
from app.rag import vectorstore
from app.rag.pinecone_store import ManagedPinecone
from app.rag.qdrant_store import QdrantStore
from app.services.indexing import Indexer
from app.services.ingestion import chunk_documents, load_file
from scripts import ingest

pytestmark = pytest.mark.usefixtures("block_network")
ROOT = "directory:kb"


@pytest.fixture
def indexer(local_settings, tmp_path, embeddings, monkeypatch):
    local_settings.manifest_path = tmp_path / "manifest.db"
    store = QdrantStore(local_settings, embeddings, create=True)
    monkeypatch.setattr(vectorstore, "get_settings", lambda: local_settings)
    monkeypatch.setattr(vectorstore, "get_vectorstore", lambda: store)
    monkeypatch.setattr(ingest, "get_settings", lambda: local_settings)
    monkeypatch.setattr("app.services.indexing.get_vectorstore", lambda: store)
    try:
        yield Indexer(local_settings, store)
    finally:
        store.close()


@pytest.fixture
def path(tmp_path):
    p = tmp_path / "vpn.txt"
    p.write_text("VPN access. " * 150)
    return p


def write(indexer, path):
    return indexer.ingest(path, root=ROOT, source="vpn.txt")


def count(indexer):
    store = indexer.store
    return store.client.count(store.name).count


def test_repeat_repair_shorten_and_prune(indexer, path, monkeypatch):
    first = write(indexer, path)
    assert first.written == count(indexer) > 1
    old = indexer.manifest.get("vpn.txt")
    embed = Mock(wraps=indexer.store.embeddings.embed_documents)
    monkeypatch.setattr(indexer.store.embeddings, "embed_documents", embed)
    for _ in range(2):
        assert write(indexer, path).written == 0
        assert count(indexer) == first.written
    embed.assert_not_called()
    indexer.store.delete_ids([old.active[0]])
    assert write(indexer, path).written == 1
    assert indexer.manifest.get("vpn.txt") == old
    path.write_text("VPN only")
    write(indexer, path)
    assert not indexer.store.existing_ids(list(old.active))
    assert count(indexer) == 1
    indexer.ingest(path, root="uploads", source="upload:vpn.txt")
    with pytest.raises(IngestionError):
        indexer.prune("upload:vpn.txt", root=ROOT)
    indexer.prune("vpn.txt", root=ROOT)
    assert count(indexer) == 1
    assert indexer.manifest.get("upload:vpn.txt").active


def test_failed_write_keeps_previous(indexer, path, monkeypatch):
    write(indexer, path)
    old = indexer.manifest.get("vpn.txt")
    path.write_text("Replacement")
    add = indexer.store.add_documents

    def partial(chunks):
        add(chunks)
        raise VectorStoreError("lost acknowledgement")

    monkeypatch.setattr(indexer.store, "add_documents", partial)
    with pytest.raises(VectorStoreError):
        write(indexer, path)
    assert indexer.manifest.get("vpn.txt") == old
    assert count(indexer) == len(old.active)
    monkeypatch.setattr(indexer.store, "add_documents", lambda chunks: [])
    with pytest.raises(VectorStoreError, match="verified"):
        write(indexer, path)
    assert indexer.manifest.get("vpn.txt") == old


def test_recover_interrupted_write_and_retirement(indexer, path, monkeypatch):
    write(indexer, path)
    old = indexer.manifest.get("vpn.txt")
    path.write_text("new VPN")
    new = chunk_documents(load_file(path, source="vpn.txt"), settings=indexer.settings)
    indexer.manifest.save(replace(old, pending=(new[0].id,)))
    indexer.store.add_documents(new)
    assert all(doc.id in old.active for doc in vectorstore.get_retriever().invoke("VPN"))
    with monkeypatch.context() as patch:
        patch.setattr(indexer.store, "delete_ids", Mock(side_effect=[None]))
        with pytest.raises(VectorStoreError, match="Cleanup"):
            write(indexer, path)
    indexer._cleanup(indexer.manifest.get("vpn.txt"))
    with monkeypatch.context() as patch:
        patch.setattr(indexer.store, "delete_ids", Mock(side_effect=VectorStoreError("offline")))
        with pytest.raises(VectorStoreError):
            write(indexer, path)
    assert [d.id for d in vectorstore.get_retriever().invoke("VPN")] == [new[0].id]
    assert write(indexer, path).status == "unchanged"
    assert count(indexer) == 1


def test_cli_prune_requires_opt_in(indexer, path):
    other = path.with_name("second.txt")
    other.write_text("reset")
    args = ["--path", str(path.parent)]
    ingest.main(args)
    before = count(indexer)
    keep = indexer.manifest.get(str(path)).active
    removed = indexer.manifest.get(str(other)).active
    other.rename(other.with_suffix(".bak"))
    ingest.main(args)
    ingest.main(args + ["--prune", "--dry-run"])
    assert count(indexer) == before
    assert indexer.store.existing_ids(list(keep + removed)) == set(keep + removed)
    ingest.main(args + ["--prune"])
    assert count(indexer) == len(keep)
    assert indexer.store.existing_ids(list(keep + removed)) == set(keep)


def test_pinecone_managed_ids(path, local_settings, monkeypatch):
    api = Mock()
    provider = Mock()
    monkeypatch.setattr("app.rag.pinecone_store.PineconeVectorStore", provider)
    store = ManagedPinecone(api, Mock(), "test")
    chunks = chunk_documents(load_file(path), settings=local_settings)
    ids = [c.id for c in chunks]
    store.add_documents(chunks)
    provider.return_value.add_documents.assert_called_once_with(chunks, ids=ids)
    api.fetch.return_value.vectors = {ids[0]: {}}
    assert store.existing_ids(ids) == {ids[0]}
    api.fetch.assert_called_once_with(ids=ids, namespace="test")
    store.delete_ids(ids)
    api.delete.assert_called_once_with(ids=ids, namespace="test")


def test_rechunk_retires_prior_configuration(indexer, path):
    write(indexer, path)
    old = indexer.manifest.get("vpn.txt")
    indexer.settings.chunk_size = 500
    write(indexer, path)
    new = indexer.manifest.get("vpn.txt")
    assert new.version == old.version
    assert new.fingerprint != old.fingerprint
    assert not indexer.store.existing_ids(list(old.active))
    assert count(indexer) == len(new.active)


def test_dry_run_without_store(path, local_settings, monkeypatch):
    local_settings.manifest_path = path.parent / "manifest.db"
    monkeypatch.setattr(ingest, "get_settings", lambda: local_settings)
    ingest.main(["--path", str(path.parent), "--dry-run"])
    assert not local_settings.manifest_path.exists()
    assert not local_settings.qdrant_path.exists()
