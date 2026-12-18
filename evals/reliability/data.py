"""Read only the frozen fictional development artifacts. Never accept arbitrary export paths."""

import hashlib
import json
import sqlite3
from contextlib import closing

from evals import metrics, run
from evals.dataset import ROOT, load_cases, load_spans

OUT = ROOT / "results" / "reliability"
PINS = {
    "candidate10.db": "aa314cb12e737d1d116d2d8961258d9515c71039366176dcb1b54cc587b740e2",
    "ablate10.db": "388eb8c383fb0f3b747bb2de9bb621b13370a9df6f098fbc4cb3552bd331dd95",
    "baseline_v1.judged.json": "0c064de2c504e14a92dbb491de5f8882565c901ffcbc7194b972f814d5ae3398",
}
MANIFEST = "b8ad34a2ab59a7627f2ee7120dc620979871416135f452b0edb141bc54c3dc18"


def key(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def pinned(name):
    path = ROOT / "results" / name
    if path.is_symlink() or run.digest(path) != PINS[name]:
        raise ValueError("Unrecognized development artifact")
    return path


def screened(rows):
    from evals.reliability.units import unit_gap

    if run.digest(ROOT / "manifest.json") != MANIFEST:
        raise ValueError("Dataset drift")
    checked = dict(rows)
    for case in load_cases():
        row = rows[case.id]
        if row["source"] == "private_kb" and unit_gap(case.question, row["answer"]):
            checked[case.id] = dict(row, source="insufficient_evidence", answer=None, citations=[])
    return checked


def saved(system):
    if system == "units":
        path = OUT / "extract.db"
        if (
            path.is_symlink()
            or run.digest(path)
            != "9a2488c6ad0a4a03f00d35603cbf50c239e39d54553fd46742b61738007fde2f"
        ):
            raise ValueError("Unknown extraction run")
        with closing(sqlite3.connect(path.as_uri() + "?immutable=1", uri=True)) as db:
            rows = {k: json.loads(v) for k, v in db.execute("SELECT id,data FROM predictions")}
        return screened(rows), {}
    if system not in {"candidate", "simple", "baseline"}:
        raise ValueError("Only frozen development runs")
    name = "candidate10.db" if system == "candidate" else "ablate10.db"
    with closing(sqlite3.connect(pinned(name).as_uri() + "?immutable=1", uri=True)) as db:
        rows = {k: json.loads(v) for k, v in db.execute("SELECT id,data FROM predictions")}
        if system == "candidate":
            return rows, dict(db.execute("SELECT id,correct FROM quality"))
        return (
            {k: r[system]["prediction"] for k, r in rows.items()},
            {k: r[system]["scores"]["answer_correctness"] for k, r in rows.items()},
        )


def dataset(cfg, system):
    if run.digest(ROOT / "manifest.json") != MANIFEST:
        raise ValueError("Dataset drift")
    cases = load_cases()
    docs = run.chunks(
        cfg.model_copy(update={"chunk_size": 900 if system in {"simple", "baseline"} else 450})
    )
    return cases, {d.id: d.page_content for d in docs}, metrics.indexed_facts(load_spans(), docs)


def passages(row, docs):
    return [docs[h["id"]] for h in (row["searches"] or [[]])[-1]]
