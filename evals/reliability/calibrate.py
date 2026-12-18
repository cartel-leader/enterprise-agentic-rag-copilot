"""Compare blinded review decisions without assuming either model is ground truth."""

import argparse
import csv
import json
import tempfile
from pathlib import Path
from statistics import fmean

from evals import run
from evals.reliability.audit import SAMPLE, agreement, labels, ratio
from evals.reliability.data import OUT, dataset, key, saved
from evals.reliability.evaluate import PILOT
from evals.reliability.grading import RUBRIC, samples


def human(path):
    result, support = {}, {}
    with path.open() as f:
        seen = set()
        for row in csv.DictReader(f):
            cid = row["id"]
            if cid in seen or cid not in {"D" + s for s in SAMPLE}:
                raise ValueError("Unexpected review ID")
            seen.add(cid)
            label = row["human_label"].strip().upper()
            if label:
                if label not in {"C", "P", "W", "R"}:
                    raise ValueError("Use C/P/W/R")
                result[cid] = label
            flag = row["human_supported_yes_no"].strip().lower()
            if flag:
                if flag not in {"yes", "no"}:
                    raise ValueError("Use yes/no or leave blank")
                support[cid] = int(flag == "yes")
    return result, support


def compare(cfg, system, paths):
    cases, _, _ = dataset(cfg, system)
    rows, legacy = saved(system)
    answerable = {c.id for c in cases if c.evidence}
    ai = labels(system)
    tests = {"legacy": {i: int(v) for i, v in legacy.items() if v is not None}}
    if not legacy:
        tests.clear()
    results = {}
    items = list(samples(cfg, system))
    reviewed, grounded = (
        human(OUT / "human.csv")
        if system == "candidate" and (OUT / "human.csv").exists()
        else ({}, {})
    )
    for path in paths:
        report = json.loads(path.read_text())
        pilot = report.get("pilot_only", False)
        expected = key(
            [i.signature for i in items if not pilot or (i.kind == "quality" and i.id in PILOT)]
        )
        if (
            report["request_set"] != expected
            or report["rubric"] != RUBRIC
            or report["system"] != system
        ):
            raise ValueError("Report mismatch")
        name = report["identity"][0]
        if name in tests:
            raise ValueError("Supply only one report per provider")
        grades = report["results"]
        quality = {k: r["label"] for k, r in grades["quality"].items()}
        support, precision, coverage, any_unsupported = [], [], [], {}
        for cid, grade in grades["support"].items():
            p = rows[cid]
            hits = p["searches"][-1]
            cited = set(p["citations"])
            groups = [{hits[i - 1]["id"] for i in indices} for indices in grade["links"]]
            support.append(fmean(bool(g) for g in groups))
            any_unsupported[cid] = int(all(groups))
            precision.append(len(cited & set.union(*groups)) / len(cited))
            coverage.append(fmean(bool(g) and g <= cited for g in groups))
        tests[name] = {cid: int(v == "C") for cid, v in quality.items() if cid in answerable}
        for cid in answerable:
            if rows[cid]["source"] == "insufficient_evidence":
                tests[name][cid] = 0
        n = report["expected"]
        results[name] = dict(
            eligible=n,
            missing_quality=n - len(quality),
            missing_support=None if pilot else n - len(support),
            relevance=ratio(sum(r["relevant"] for r in grades["quality"].values()), len(quality)),
            attempt_failures=report["session_attempts"],
            strict_correct=sum(tests[name].values()),
            strict_n=len(tests[name]),
            complete=sum(v == "C" for v in quality.values()),
            partial=sum(v == "P" for v in quality.values()),
            semantic_refusals=sum(v == "R" for v in quality.values()),
            unsupported_answer_rate=ratio(
                sum(not v for v in any_unsupported.values()), len(support)
            ),
            support_n=len(support),
            faithfulness=fmean(support) if support else None,
            citation_precision=fmean(precision) if precision else None,
            citation_completeness=fmean(coverage) if coverage else None,
            human_support=agreement(grounded, any_unsupported) if grounded else None,
            human_labels=ratio(
                sum(quality[i] == v for i, v in reviewed.items() if i in quality),
                len(reviewed.keys() & quality.keys()),
            ),
        )
    for source, reference in [("assisted", ai), ("human", reviewed)]:
        truth = {i: int(v == "C") for i, v in reference.items() if i in answerable}
        results[source] = (
            {name: agreement(truth, test) for name, test in tests.items()} if truth else None
        )
    if "groq" in tests and "legacy" in tests:
        results["legacy_vs_groq"] = agreement(tests["legacy"], tests["groq"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("system", choices=["candidate", "simple", "baseline", "units"])
    parser.add_argument("reports", type=Path, nargs="*")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(compare(run.configure(Path(tmp)), args.system, args.reports), indent=2))
