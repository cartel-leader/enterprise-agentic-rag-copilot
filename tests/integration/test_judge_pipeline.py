import json
import sqlite3
import sys
from contextlib import closing
from unittest.mock import MagicMock, Mock

import pytest

from evals import run
from evals.dataset import load_cases
from evals.reliability import (
    audit,
    data,
    extract,
    generate,
    sufficiency,
)


@pytest.fixture
def cohort(tmp_path, monkeypatch, offline_settings):
    for module in (audit, data, generate, extract, sufficiency):
        monkeypatch.setattr(module, "OUT", tmp_path)
    docs = run.chunks(offline_settings.model_copy(update={"chunk_size": 450}))
    row = dict(
        answer="14",
        source="private_kb",
        error=None,
        route="kb",
        citations=[docs[0].id],
        searches=[[{"id": docs[0].id}]],
        calls=[],
        latency_ms=1,
    )
    cases = load_cases()
    original = data.saved
    dbfile = tmp_path / "fixture.db"
    with closing(run.connect(dbfile, {})) as db:
        db.execute("CREATE TABLE quality (id TEXT PRIMARY KEY,correct INTEGER)")
        with db:
            for c in cases:
                db.execute("INSERT INTO predictions VALUES (?,?)", (c.id, json.dumps(row)))
                db.execute("INSERT INTO quality VALUES (?,?)", (c.id, int(bool(c.evidence))))
    monkeypatch.setattr(data, "pinned", lambda name: dbfile)
    rows, legacy = original("candidate")

    def load(system):
        return rows, legacy

    for module in (generate, extract, audit):
        monkeypatch.setattr(module, "saved", load)
    monkeypatch.setattr(run, "configure", lambda folder: offline_settings)
    monkeypatch.setattr(run, "model_info", lambda cfg: dict(digest="test"))
    return offline_settings, tmp_path


def test_local_experiments_resume_and_align(cohort, monkeypatch):
    cfg, folder = cohort
    fake = MagicMock()
    client = fake.return_value.__enter__.return_value
    monkeypatch.setattr(generate.httpx, "Client", fake)
    client.get.return_value.json.return_value = {"models": []}

    def respond(path, json):
        response = Mock()
        choices = {
            "GroundedAnswer": '{"evidence_ids":["E1"],"answer":"14"}',
            "Selection": '{"picks":[1]}',
            "Verdict": '{"sufficient":false}',
        }
        if path == "/api/chat":
            assert not json["stream"]
            response.raise_for_status.return_value.json.return_value = dict(
                message={"content": choices[json["format"]["title"]]},
                done_reason="stop",
                prompt_eval_count=10,
                eval_count=3,
            )
        return response

    client.post.side_effect = respond
    for name in ("llama", "qwen"):
        monkeypatch.setattr(sys, "argv", ["generate", name])
        generate.main()
    extract.main()
    sufficiency.main()
    before = client.post.call_count
    sufficiency.main()
    assert client.post.call_count == before + 1
    for name, expected in (
        ("llama", "private_kb"),
        ("qwen", "private_kb"),
        ("extract", "private_kb"),
        ("gate", "insufficient_evidence"),
    ):
        with closing(sqlite3.connect(folder / f"{name}.db")) as db:
            rows = [json.loads(d) for (d,) in db.execute("SELECT data FROM predictions")]
        assert len(rows) == 60 and all(p["source"] == expected for p in rows)
    # Synthetic fixture outputs must never be scored with the frozen review labels.
    with pytest.raises(ValueError, match="Re-review"):
        audit.experiments(cfg)
