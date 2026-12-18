"""Export metrics and answer digests only. Never infer semantic correctness from overlap."""

import argparse
import json
from collections import Counter

from evals import reserved
from evals.dataset import ROOT, load_cases
from evals.reliability.data import key


def aggregate(result, cases):
    rows = result["records"]
    if [r["id"] for r in rows] != [c.id for c in cases] or len(rows) != 60:
        raise ValueError("Missing or reordered predictions")
    pos = [r for c, r in zip(cases, rows, strict=True) if c.evidence]
    neg = [
        r for c, r in zip(cases, rows, strict=True) if c.expected_source == "insufficient_evidence"
    ]
    summary = result["summary"]

    def mean(metric):
        return round(sum(r["scores"].get(metric, 0) for r in pos) / len(pos), 6)

    return dict(
        cohort=result["spec"]["split"],
        model=result["spec"]["model"],
        files_digest=key(result["spec"]["files"]),
        config=result["spec"]["config"],
        n=len(rows),
        positive=len(pos),
        negative=len(neg),
        failures=sum(bool(r["prediction"]["error"]) for r in rows),
        recall=mean("final_recall"),
        citation_recall=mean("citation_fact_recall"),
        correct_refusals=sum(r["scores"].get("correct_abstention", 0) for r in neg),
        false_refusals=sum(r["scores"].get("false_abstention", 0) for r in pos),
        latency_ms=summary["latency_ms"],
        calls=summary["model_usage"]["attempts"],
        process_peak_bytes=summary["peak_process_bytes"],
        model_bytes=summary["model_bytes"],
        answers={
            r["id"]: dict(
                digest=key([r["prediction"]["answer"], r["prediction"]["citations"]]),
                source=r["prediction"]["source"],
                quotes=r["scores"].get("all_quotes"),
            )
            for r in rows
        },
    )


def audit(report, labels, cases):
    rows = report["answers"]
    if set(rows) != set(labels) or set(rows) != {c.id for c in cases}:
        raise ValueError("Incomplete review")
    groups = {}
    disagree = []
    for c in cases:
        r = rows[c.id]
        grade = labels[c.id]
        if r["source"] is None:
            expected = "F"
        elif c.evidence:
            expected = "CPW" if r["source"] == "private_kb" else "R"
        else:
            expected = (
                "G"
                if c.route == "direct"
                else "R"
                if r["source"] == "insufficient_evidence"
                else "W"
            )
        if grade not in set(expected):
            raise ValueError(c.id)
        groups.setdefault(c.kind, Counter())[grade] += 1
        if c.evidence and bool(r["quotes"]) != (grade == "C"):
            disagree.append(c.id)
    return dict(
        complete=list(labels.values()).count("C"), by_kind=groups, quote_disagreements=disagree
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error("Supply the local run name")
    data = json.loads((ROOT / "results" / f"{args.name}.json").read_text())
    cases = reserved.load()[0] if data["spec"]["split"] == "reserved" else load_cases()
    print(json.dumps(aggregate(data, cases), indent=2))
