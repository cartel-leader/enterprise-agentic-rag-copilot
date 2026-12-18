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


def test_release_replay_gates():
    from evals import replay_release
    from evals.regression import check

    result = replay_release.evaluate()
    check(result)
    assert result["correct_refusals"] >= 12


def test_failed_cases_never_disappear():
    import pytest

    from evals.release_report import aggregate, audit

    cases = reserved.load()[0]
    rows = [
        dict(
            id=c.id,
            scores={},
            prediction=dict(error="timeout", answer=None, citations=[], source=None),
        )
        for c in cases
    ]
    summary = dict(latency_ms={}, model_usage={"attempts": 0}, peak_process_bytes=1, model_bytes={})
    result = dict(
        records=rows, summary=summary, spec=dict(split="reserved", model={}, files={}, config={})
    )
    report = aggregate(result, cases)
    assert report["failures"] == 60 and report["positive"] == 36 and report["negative"] == 24
    assert report["recall"] == report["correct_refusals"] == 0
    labels = {c.id: "F" for c in cases}
    assert audit(report, labels, cases)["complete"] == 0
    labels["R001"] = "C"
    with pytest.raises(ValueError):
        audit(report, labels, cases)
    labels.pop("R001")
    with pytest.raises(ValueError):
        audit(report, labels, cases)
    rows.pop()
    with pytest.raises(ValueError):
        aggregate(result, cases)
