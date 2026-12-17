from dataclasses import replace

import pytest

from app.services.manifest import Manifest, Record


def test_manifest_persistence_and_collection_scope(local_settings, tmp_path):
    local_settings.manifest_path = tmp_path / "manifest.db"
    record = Record("a", "directory:kb", "hash", "config", ("old",), ("pending",))
    Manifest(local_settings).save(record)
    reopened = Manifest(local_settings)
    assert reopened.get("a") == record
    assert reopened.hidden_ids() == {"pending"}
    assert reopened.sources("directory:kb") == {"a"}
    local_settings.qdrant_collection = "other"
    assert Manifest(local_settings).get("a") is None
    assert not Manifest(local_settings).hidden_ids()
    with pytest.raises(ValueError):
        reopened.save(replace(record, pending=("old",)))
    assert reopened.get("a") == record


def test_pinecone_namespace_isolation(local_settings, tmp_path):
    local_settings.manifest_path = tmp_path / "manifest.db"
    local_settings.vector_backend = "pinecone"
    Manifest(local_settings).save(Record("policy", "uploads"))
    local_settings.pinecone_namespace = "other"
    assert Manifest(local_settings).get("policy") is None
