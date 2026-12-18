"""Export development aggregates only. Never copy raw answers into the public report."""

import json
import sqlite3
from collections import Counter
from contextlib import closing

from evals.ablate import RESULTS
from evals.dataset import ROOT, load_cases
from evals.run import digest


def load(name):
    return json.loads((RESULTS / name).read_text())


def read_db(name, table):
    with closing(sqlite3.connect((RESULTS / name).as_uri() + "?mode=ro", uri=True)) as db:
        spec = json.loads(db.execute("SELECT spec FROM run WHERE id=1").fetchone()[0])
        if spec["split"] != "dev" or spec["cases"] != [c.id for c in load_cases()]:
            raise ValueError("Expected all development cases")
        for filename, expected in spec["files"].items():
            if digest(ROOT.parent / filename) != expected:
                raise ValueError(f"Changed input: {filename}")
        if table == "quality":
            rows = dict(db.execute("SELECT id,correct FROM quality"))
        else:
            rows = {k: json.loads(v) for k, v in db.execute("SELECT id,data FROM predictions")}
        if set(rows) != set(spec["cases"]):
            raise ValueError("Incomplete run")
        return rows


def paired(before, after):
    counts = Counter()
    for key, value in before.items():
        if value is not None and after[key] is not None:
            counts[
                "better" if after[key] > value else "worse" if after[key] < value else "same"
            ] += 1
    return dict(counts)


def export():
    rankings = load("ranking10.json")
    controls = load("ablate10.json")
    systems = controls["results"]
    systems["candidate"] = load("candidate10.json")
    records = read_db("ablate10.db", "predictions")
    quality = read_db("candidate10.db", "quality")
    candidate = read_db("candidate10.db", "predictions")
    first = rankings["records"]["dense"]
    if set(first) != {c.id for c in load_cases() if c.evidence} or any(
        row["ids"] != [hit["id"] for hit in records[k]["simple"]["prediction"]["searches"][0]]
        for k, row in first.items()
    ):
        raise ValueError("Dense control differs from the simple Qdrant control")
    for name, report in systems.items():
        if report["n"] != len(records):
            raise ValueError("Expected all cases")
        grades = (
            quality
            if name == "candidate"
            else {k: r[name]["scores"]["answer_correctness"] for k, r in records.items()}
        )
        valid = [v for v in grades.values() if v is not None]
        if round(sum(valid) / len(valid), 6) != report["metrics"]["answer_correctness"]["mean"]:
            raise ValueError("Stale correctness summary")
    comparisons = {}
    for name in ("simple", "baseline"):
        comparisons[name] = paired(
            {k: r[name]["scores"]["answer_correctness"] for k, r in records.items()}, quality
        )
    return dict(
        dataset="Aurevix v1.0.0 dev",
        models=rankings["models"],
        ranking_cases=len(first),
        ranking=rankings["results"],
        peak_rss_native=rankings["peak_rss_native"],
        systems={
            name: dict(
                n=r["n"],
                calls=r["model_usage"]["attempts"],
                input_tokens=r["model_usage"]["input_tokens"]["known_sum"],
                output_tokens=r["model_usage"]["output_tokens"]["known_sum"],
                latency_ms={key: round(v, 2) for key, v in r["latency_ms"].items()}
                if "latency_ms" in r
                else None,
                failures=r["failures"],
                scores={
                    k: v
                    for k, v in r["metrics"].items()
                    if k
                    in (
                        "answer_correctness",
                        "final_recall",
                        "citation_fact_recall",
                        "route_accuracy",
                        "outcome_accuracy",
                        "false_abstention",
                        "correct_abstention",
                    )
                },
                paired=r.get("accuracy_pairs") if name != "baseline" else None,
            )
            for name, r in systems.items()
        },
        candidate_correctness_vs=comparisons,
        candidate_terminal_nodes=dict(Counter(r["nodes"][-1] for r in candidate.values())),
        verifier=systems["verified"]["checks"],
        web_fixture=controls["web"],
    )


if __name__ == "__main__":
    print(json.dumps(export(), indent=2, allow_nan=False))
