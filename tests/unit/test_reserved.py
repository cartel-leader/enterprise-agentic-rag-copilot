from pathlib import Path

from app.core.config import Settings
from evals import metrics, reserved, run


def test_reserved_integrity_and_source_boundaries():
    cases, spans, quotes, texts = reserved.load()
    cfg = Settings(_env_file=None, chunk_size=450)
    original = run.chunks(cfg)
    extra = reserved.documents(cfg)
    docs = original + extra
    assert len(set(d.id for d in docs)) == len(docs)
    assert not set(texts) & {Path(d.metadata["source"]).name for d in original}
    assert len({c.id for c in cases}) == 60
    assert all(
        len({spans[k].source for k in c.evidence}) > 1 for c in cases if c.kind == "multi_document"
    )
    assert all(c.question not in d.page_content for c in cases for d in docs)
    assert set(metrics.indexed_facts(spans, docs, texts)) == quotes.keys()


def test_frozen_reserved_content():
    import json

    for name, expected in json.loads((reserved.FOLDER / "manifest.json").read_text()).items():
        assert run.digest(reserved.FOLDER / name) == expected
