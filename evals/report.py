"""Reconstruct the evaluated chunks, score predictions and optionally run a local judge."""

import argparse
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from app.core.config import BASE_DIR
from evals import judge, metrics
from evals.dataset import ROOT, load_cases, load_spans
from evals.run import chunks, configure, digest, fingerprint


def read_run(db, allow_holdout):
    raw, revision = db.execute("SELECT spec,revision FROM run WHERE id=1").fetchone()
    spec = json.loads(raw)
    cases = load_cases(spec["split"], allow_holdout=allow_holdout)
    selected = cases[: len(spec["cases"])]
    if not selected or [c.id for c in selected] != spec["cases"]:
        raise ValueError("Dataset and predictions do not match")
    if spec["split"] == "holdout" and len(selected) != len(cases):
        raise ValueError("Incomplete holdout partition")
    for name, expected in spec["files"].items():
        if digest(BASE_DIR / name) != expected:
            raise ValueError(f"Source changed since prediction: {name}")
    rows = {key: json.loads(data) for key, data in db.execute("SELECT id,data FROM predictions")}
    if set(rows) != set(spec["cases"]):
        raise ValueError("Incomplete run. Resume predictions before scoring.")
    return spec, revision, selected, rows


def validate_predictions(rows, docs, k):
    for key, row in rows.items():
        ranked = []
        for hits in row["searches"]:
            ranked = [h["id"] for h in hits]
            if len(ranked) > k or len(set(ranked)) != len(ranked) or not set(ranked).issubset(docs):
                raise ValueError(f"{key}: inconsistent ranked results")
        if not set(row["citations"]).issubset(ranked):
            raise ValueError(f"{key}: citation outside final retrieval")


def generate(db, cfg, *, use_judge=False, allow_holdout=False):
    spec, revision, cases, rows = read_run(db, allow_holdout)
    actual = cfg.model_dump(include=set(spec["config"]))
    if actual != spec["config"]:
        raise ValueError("Scoring configuration differs from prediction")
    documents = chunks(cfg)
    by_id = {doc.id: doc for doc in documents}
    validate_predictions(rows, by_id, spec["config"]["top_k"])
    facts = metrics.indexed_facts(load_spans(), documents)
    grades = {}
    if use_judge:
        if fingerprint(cfg, spec["split"], cases) != spec:
            raise ValueError("Judge environment differs from prediction")
        grades = judge.evaluate(db, cases, rows, by_id, cfg)
    records = []
    for case in cases:
        row = rows[case.id]
        grade = grades.get(case.id, {}) if use_judge else None
        scores = metrics.score(case, row, facts, grade)
        records.append(
            dict(id=case.id, kind=case.kind, prediction=row, judgment=grade, scores=scores)
        )
    report = dict(
        spec=spec,
        revision_at_start=revision,
        chunks=len(documents),
        scoring_files={
            p.name: digest(p)
            for p in [Path(__file__), Path(metrics.__file__), Path(judge.__file__)]
        },
        judged=use_judge,
        overall=metrics.summarize(records),
        by_kind={
            kind: metrics.summarize([r for r in records if r["kind"] == kind])
            for kind in sorted({c.kind for c in cases})
        },
        records=records,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--final-holdout", action="store_true")
    args = parser.parse_args()
    path = ROOT / "results" / f"{args.name}.db"
    if not args.name.isidentifier() or not path.is_file():
        parser.error("Specify an existing run name")
    with tempfile.TemporaryDirectory() as tmp, closing(sqlite3.connect(path)) as db:
        report = generate(
            db, configure(Path(tmp)), use_judge=args.judge, allow_holdout=args.final_holdout
        )
    dest = path.with_suffix(".judged.json" if args.judge else ".json")
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    temp.replace(dest)
    print(json.dumps(report["overall"], indent=2))
    print(dest)


if __name__ == "__main__":
    main()
