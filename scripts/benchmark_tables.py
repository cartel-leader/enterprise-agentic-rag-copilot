"""Render the development tables from the published aggregates without model access."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def count(metric, expected):
    """Recover a binary count from a six-decimal mean only for the stated cohort."""
    total = metric["mean"] * expected
    if metric["n"] != expected or abs(total - round(total)) > 0.0001:
        raise ValueError(f"Expected a binary metric over {expected} cases")
    return f"{round(total)}/{expected}"


def tables():
    experiments = json.loads((ROOT / "evals/experiments.json").read_text())
    review = json.loads((ROOT / "evals/reliability/results.json").read_text())["runs"]
    if experiments["dataset"] != "Aurevix v1.0.0 dev" or experiments["ranking_cases"] != 44:
        raise ValueError("Review dataset and denominators before updating the tables")

    rows = [
        "### First search with 900-character chunks",
        "",
        "| Ranking | Fact Recall@4 | MRR | All facts | Better / worse vs dense |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, name in [
        ("dense", "MiniLM"),
        ("bm25", "BM25"),
        ("rrf", "Hybrid RRF"),
        ("rerank", "Cross-encoder"),
    ]:
        r = experiments["ranking"][key]
        if r["k"] != 4 or r["changes"]:
            raise ValueError("Ranking configuration changed")
        full = count({"mean": r["all_facts"], "n": experiments["ranking_cases"]}, 44)
        rows.append(
            f"| {name} | {r['recall']:.2%} | {r['rr']:.3f} | {full} | {r['better']} / {r['worse']} |"
        )

    rows += [
        "",
        "### End-to-end runs with Llama 3.2 3B",
        "",
        "| System | Final fact Recall@4 | Citation fact recall | Correct refusals | False refusals | Model calls | p50 / p95 (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in [
        ("baseline", "Serving graph baseline"),
        ("simple", "Simple RAG"),
        ("candidate", "Hybrid candidate (450 chars)"),
    ]:
        run = experiments["systems"][key]
        scores = run["scores"]
        if (
            run["n"] != 60
            or run["failures"]
            or any(scores[k]["n"] != 44 for k in ("final_recall", "citation_fact_recall"))
        ):
            raise ValueError("Review coverage and failures before comparing systems")
        latency = run["latency_ms"]
        rows.append(
            f"| {name} | {scores['final_recall']['mean']:.2%} | {scores['citation_fact_recall']['mean']:.2%} "
            f"| {count(scores['correct_abstention'], 14)} | {count(scores['false_abstention'], 44)} "
            f"| {run['calls']} | {latency['p50'] / 1000:.2f} / {latency['p95'] / 1000:.2f} |"
        )

    rows += [
        "",
        "### Provisional AI review on fixed candidate rankings",
        "",
        "| Answer policy | Complete | Partial | Correct refusals | False refusals | Citation fact recall |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, name in [
        ("candidate", "Llama candidate"),
        ("extract", "Qwen3 4B sentence selection"),
        ("units", "Selection + unit check"),
    ]:
        result = review[key]
        policy = result["formal"]
        if (
            result["n"],
            result["citation_recall"]["n"],
            policy["correct"] + policy["false_accept"],
            result["operational_errors"],
        ) != (44, 44, 14, 0):
            raise ValueError("Review changed answer cohort")
        rows.append(
            f"| {name} | {result['strict']}/44 | {result['partial']}/44 | {policy['correct']}/14 "
            f"| {policy['false_refusal']}/44 | {result['citation_recall']['mean']:.2%} |"
        )
    return "\n".join(rows)


def release_tables():
    report = json.loads((ROOT / "evals/release.json").read_text())
    rows = [
        "| Split | Complete answers (AI review) | All required quotes | Correct refusals | False refusals | Fact Recall@4 | Citation fact recall | p50 / p95 (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, title in [("dev", "Development"), ("reserved", "New guides")]:
        run = report[split]
        n = run["positive"]
        m = run["negative"]
        latency = run["latency_ms"]
        quotes = sum(row["quotes"] or 0 for row in run["answers"].values())
        rows.append(
            f"| {title} | {run['review']['complete']}/{n} | {quotes}/{n} | {run['correct_refusals']}/{m} | {run['false_refusals']}/{n} | {run['recall']:.2%} | {run['citation_recall']:.2%} | {latency['p50'] / 1000:.2f} / {latency['p95'] / 1000:.2f} |"
        )
    return "\n".join(rows)


if __name__ == "__main__":
    print(release_tables())
    print(tables())
