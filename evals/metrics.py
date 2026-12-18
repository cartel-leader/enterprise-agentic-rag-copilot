"""Deterministic metrics. A retrieved fact needs all of its non-space characters."""

from collections import Counter
from math import ceil
from statistics import fmean

from evals.dataset import KB


def indexed_facts(spans, documents, extra_texts=None):
    """Map stable fact IDs to required offsets and the portions in each versioned chunk."""
    texts = {p.name: p.read_bytes().decode("utf-8") for p in KB.glob("*.md")}
    texts.update(extra_texts or {})
    facts = {}
    for label, span in spans.items():
        text = texts[span.source.split("/")[-1]]
        required = {i for i in range(span.start, span.end) if not text[i].isspace()}
        portions = {}
        for doc in documents:
            part = span.overlap(doc.metadata)
            if part:
                portions[doc.id] = required.intersection(range(*part))
        if not required or set().union(*portions.values()) != required:
            raise ValueError(f"Missing source evidence: {label}")
        facts[label] = (required, portions)
    return facts


def retrieval(labels, ranked, facts):
    """A rank earns one gain if it completes at least one previously unseen fact."""
    if not labels:
        return {}
    remaining = {label: set(facts[label][0]) for label in labels}
    gains = []
    for rank, chunk in enumerate(ranked, 1):
        completed = []
        for label, needed in remaining.items():
            needed.difference_update(facts[label][1].get(chunk, ()))
            if not needed:
                completed.append(label)
        if completed:
            gains.append(rank)
            for label in completed:
                del remaining[label]
    return {
        "recall": (len(labels) - len(remaining)) / len(labels),
        "hit": int(bool(gains)),
        "rr": 1 / gains[0] if gains else 0,
        "context_precision": fmean(i / rank for i, rank in enumerate(gains, 1)) if gains else 0,
        "all_facts": int(not remaining),
    }


def gold_citations(labels, cited, facts):
    """Check evidence selection separately from semantic support for generated claims."""
    if not labels:
        return {}
    useful = set()
    covered = 0
    for label in labels:
        required, portions = facts[label]
        if set().union(*(portions.get(cid, set()) for cid in cited)) == required:
            covered += 1
            useful.update(cid for cid in cited if portions.get(cid))
    return {
        "citation_fact_recall": covered / len(labels),
        "gold_citation_precision": len(useful) / len(cited) if cited else None,
    }


def score(case, row, facts, judgment=None):
    failed = row["error"] is not None
    scores = {"failure": int(failed)}
    if failed:
        return scores
    refused = row["source"] == "insufficient_evidence"
    scores.update(
        route_accuracy=int(row["route"] == case.route),
        outcome_accuracy=int(row["source"] == case.expected_source),
    )
    if case.route == "kb":
        scores["abstention_accuracy"] = int(refused == (not case.evidence))
        if case.evidence:
            scores["false_abstention"] = int(refused)
        else:
            scores["correct_abstention"] = int(refused)
    if case.evidence:
        for prefix, hits in (("initial", row["searches"][:1]), ("final", row["searches"][-1:])):
            ids = [h["id"] for h in hits[0]] if hits else []
            for name, value in retrieval(case.evidence, ids, facts).items():
                scores[f"{prefix}_{name}"] = value
        scores.update(gold_citations(case.evidence, row["citations"], facts))
        if judgment is not None and refused:
            scores["answer_correctness"] = 0
    if judgment:
        scores.update(judgment["scores"])
    return scores


def percentiles(samples):
    if not samples:
        return {"p50": None, "p95": None}
    ordered = sorted(samples)
    return {f"p{p}": ordered[ceil(p * len(ordered) / 100) - 1] for p in (50, 95)}


def usage(calls):
    totals = {"attempts": len(calls)}
    for key in ("input_tokens", "output_tokens"):
        known = [call[key] for call in calls if call[key] is not None]
        totals[key] = {
            "known_sum": sum(known) if known else None,
            "missing": len(calls) - len(known),
        }
    return totals


def averages(score_rows):
    names = sorted({key for scores in score_rows for key in scores})
    result = {}
    for key in names:
        values = [scores[key] for scores in score_rows if scores.get(key) is not None]
        result[key] = {"mean": round(fmean(values), 6) if values else None, "n": len(values)}
    return result


def retrieval_diagnostics(records):
    changes = Counter()
    outcomes = Counter()
    for item in records:
        scores = item["scores"]
        if "initial_recall" not in scores:
            continue
        row = item["prediction"]
        if len(row["searches"]) > 1:
            delta = scores["final_recall"] - scores["initial_recall"]
            changes["improved" if delta > 0 else "worse" if delta < 0 else "same"] += 1
        coverage = "complete" if scores["final_all_facts"] else "incomplete"
        outcomes[f"{coverage}/{row['source']}"] += 1
    return {"rewrite_recall": dict(changes), "final_evidence_and_outcome": dict(outcomes)}


def summarize(records):
    rows = [item["prediction"] for item in records]
    calls = [call for row in rows for call in row["calls"]]
    judging = [item["judgment"] for item in records if item.get("judgment")]
    return {
        "n": len(rows),
        "outcomes": dict(Counter(row["source"] or "failure" for row in rows)),
        "failures": dict(Counter(row["error"] for row in rows if row["error"])),
        "rewritten": sum(len(row["searches"]) > 1 for row in rows),
        **retrieval_diagnostics(records),
        "metrics": averages([item["scores"] for item in records]),
        "latency_ms": percentiles([row["latency_ms"] for row in rows]),
        "model_usage": usage(calls),
        "node_usage": {
            name: usage([call for call in calls if call["node"] == name])
            for name in sorted({call["node"] for call in calls})
        },
        "attempt_outcomes": dict(Counter(call["outcome"] for call in calls)),
        "judge_usage": usage([call for j in judging for call in j["calls"]]),
        "judge_errors": sum(bool(j["errors"]) for j in judging),
        "external_api_cost_usd": 0,
    }
