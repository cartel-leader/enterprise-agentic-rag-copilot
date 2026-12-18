"""Score assisted review and export a blind development worksheet."""

import csv
import json
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

from evals import metrics, run
from evals.reliability.data import OUT, dataset, key, passages, pinned, saved

HERE = Path(__file__).parent
SAMPLE = "001 003 005 008 011 012 018 023 034 035 040 045 046 047 050 052 055 059".split()


def agreement(reference, test):
    pairs = [
        (v, test[k]) for k, v in reference.items() if test.get(k) is not None and v is not None
    ]
    n = len(pairs)
    return dict(
        n=n,
        missing=len(reference) - n,
        agree=sum(a == b for a, b in pairs),
        fp=sum(a == 0 and b == 1 for a, b in pairs),
        fn=sum(a == 1 and b == 0 for a, b in pairs),
    )


def ratio(a, b):
    return round(a / b, 4) if b else None


def refusals(pairs):
    tp = sum(a and b for a, b in pairs)
    fp = sum(not a and b for a, b in pairs)
    fn = sum(a and not b for a, b in pairs)
    return dict(
        correct=tp,
        false_refusal=fp,
        false_accept=fn,
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
    )


def labels(system):
    if system == "units":
        values = labels("extract")
        rows, _ = saved("units")
        return {
            i: "R" if r["source"] == "insufficient_evidence" else values[i] for i, r in rows.items()
        }
    with open(HERE / "assisted.csv") as f:
        return {r["id"]: r[system] for r in csv.DictReader(f)}


def review(cfg, system, rows, old, grades):
    cases, docs, facts = dataset(cfg, system)
    formal, combined, sem, results, strict = [], [], [], [], {}
    kinds = {}
    for c in cases:
        p = rows[c.id]
        if p["error"]:
            continue
        label = grades[c.id]
        if label not in ("C", "P", "W", "R", "G"):
            raise ValueError(c.id)
        refusal = p["source"] == "insufficient_evidence"
        if c.route == "kb":
            formal.append((not c.evidence, refusal))
            combined.append((not c.evidence, refusal or label == "R"))
        if p["source"] == "private_kb" and label == "R":
            sem.append(c.id)
        if c.evidence:
            strict[c.id] = int(label == "C")
        kinds.setdefault(c.kind, Counter())[label] += 1
        results.append(metrics.score(c, p, facts))
    a = metrics.averages(results)
    report = dict(
        operational_errors=len(cases) - len(results),
        categories=kinds,
        strict=sum(strict.values()),
        n=len(strict),
        partial=sum(grades[k] == "P" for k in strict),
        formal=refusals(formal),
        combined=refusals(combined),
        semantic=sem,
        legacy_vs_assisted=agreement(strict, old) if old else None,
        missing_facts=sum(s.get("final_all_facts") == 0 for s in results),
        incomplete_citations=sum(s.get("citation_fact_recall", 1) < 1 for s in results),
        citation_recall=a["citation_fact_recall"],
        citation_precision=a["gold_citation_precision"],
        recall=a["final_recall"],
        calls=metrics.usage([c for row in rows.values() for c in row["calls"]]),
        generation_ms=metrics.percentiles(
            [
                round(sum(c["latency_ms"] for c in r["calls"]), 2)
                for r in rows.values()
                if r["calls"]
            ]
        ),
        routing=a["route_accuracy"],
    )
    return report, strict


def worksheet(cfg):
    cases, docs, _ = dataset(cfg, "candidate")
    rows, _ = saved("candidate")
    dest = OUT / "human.csv"
    if dest.exists():
        return
    with dest.open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "question",
                "answer",
                "passages",
                "human_supported_yes_no",
                "reference",
                "human_label",
                "notes",
            ]
        )
        for c in cases:
            if c.id[1:] in SAMPLE:
                p = rows[c.id]
                w.writerow(
                    [
                        c.id,
                        c.question,
                        p["answer"] or "[formal refusal]",
                        json.dumps(passages(p, docs)),
                        "",
                        c.reference or "[insufficient evidence]",
                        "",
                        "",
                    ]
                )


def experiments(cfg):
    results = {}
    strict = {}
    control, _ = saved("candidate")
    extracts = {}
    for name in ("candidate", "baseline", "simple", "llama", "qwen", "extract", "gate"):
        spec = None
        if name in {"baseline", "simple", "candidate"}:
            rows, old = saved(name)
        else:
            with closing(
                sqlite3.connect((OUT / f"{name}.db").as_uri() + "?mode=ro", uri=True)
            ) as db:
                rows = {i: json.loads(d) for i, d in db.execute("SELECT id,data FROM predictions")}
                spec = json.loads(db.execute("SELECT spec FROM run").fetchone()[0])
            if set(rows) != set(control) or any(
                r["searches"] != control[i]["searches"] for i, r in rows.items()
            ):
                raise ValueError("Incomplete or changed retrieval")
            old = None
        if name == "gate":
            grades = labels("extract")
            for cid, row in rows.items():
                if row["source"] == "insufficient_evidence":
                    grades[cid] = "R"
                elif row["answer"] != extracts[cid]["answer"]:
                    raise ValueError("Gate changed answer text")
        else:
            grades = labels(name)
        if name == "extract":
            extracts = rows
        results[name], strict[name] = review(cfg, name, rows, old, grades)
        if spec:
            results[name]["configuration"] = spec
        results[name]["review_input"] = key(
            {i: [p["answer"], p["citations"], p["source"], p["searches"]] for i, p in rows.items()}
        )
    screened, _ = saved("units")
    screened_grades = labels("units")
    results["units"], strict["units"] = review(cfg, "extract", screened, None, screened_grades)
    results["units"]["changed"] = [i for i in screened if screened[i] != extracts[i]]
    results["units"]["rule"] = run.digest(HERE / "units.py")
    pins = json.loads((HERE / "review_hashes.json").read_text())
    if any(results[name]["review_input"] != value for name, value in pins.items()):
        raise ValueError("Predictions changed. Re-review before scoring.")
    for name, ref in [
        ("units", "extract"),
        ("units", "candidate"),
        ("llama", "candidate"),
        ("qwen", "llama"),
        ("extract", "qwen"),
        ("extract", "candidate"),
        ("gate", "extract"),
    ]:
        results[name]["vs_" + ref] = dict(
            better=[i for i, v in strict[name].items() if v > strict[ref].get(i, v)],
            worse=[i for i, v in strict[name].items() if v < strict[ref].get(i, v)],
        )
    return results


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cfg = run.configure(Path(tmp))
        worksheet(cfg)
        print(
            json.dumps(
                dict(
                    runs=experiments(cfg),
                    legacy_support_errors=json.loads(pinned("baseline_v1.judged.json").read_text())[
                        "overall"
                    ]["judge_errors"],
                ),
                indent=2,
            )
        )
