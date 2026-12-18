"""Replay pinned model decisions while exercising current ranking and answer processing."""

import json
from statistics import fmean

from app.core.config import Settings
from evals import guard, metrics, ranking
from evals.candidate import codes
from evals.dataset import ROOT
from evals.reliability import data, extract
from evals.reliability.units import unit_gap


def replay():
    return json.loads((ROOT / "dev_replay.json").read_text())


def check(scores):
    floors = {
        "recall": 0.977272,
        "citation_fact_recall": 0.969696,
        "correct_refusals": 10,
        "routing": 60,
    }
    failures = [name for name, minimum in floors.items() if scores[name] < minimum]
    if scores["false_refusals"]:
        failures.append("false_refusals")
    if failures:
        raise ValueError("Development regression in " + ", ".join(failures))


def evaluate(fixture):
    cases, docs, facts = data.dataset(Settings.model_construct(), "units")
    keys = list(docs)
    if (
        fixture["manifest"] != data.MANIFEST
        or fixture["prompt"] != data.key(extract.PROMPT)
        or fixture["chunks"] != data.key(keys)
        or set(fixture["cases"]) != {c.id for c in cases}
    ):
        raise ValueError("Stale or incomplete development fixture")
    lexical = ranking.BM25(docs)
    scores = []
    for case in cases:
        row = fixture["cases"][case.id]
        text = case.question
        direct = guard.greet(text, {})
        ids = []
        answer = None
        cited = []
        if direct:
            answer = direct["answer"]
        else:
            dense = row["dense"]
            if (
                len(dense) != 10
                or len(set(dense)) != 10
                or any(type(x) is not int or not 0 <= x < len(keys) for x in dense)
            ):
                raise ValueError(f"{case.id}: invalid dense ranking")
            ids = ranking.fuse([keys[i] for i in dense], lexical.search(text))[:4]
            if not codes(text) - codes(" ".join(docs[i] for i in ids)):
                choices = extract.options({"searches": [[{"id": i} for i in ids]]}, docs)
                picks = extract.Selection(picks=row["picks"]).picks
                if not set(picks) <= choices.keys():
                    raise ValueError(f"{case.id}: unknown sentence")
                _, answer, cited = extract.selected(choices, picks)
        if data.key([answer, cited]) != row["expected"]:
            raise ValueError(f"{case.id}: replay output changed")
        refused = not direct and (not answer or unit_gap(text, answer))
        prediction = dict(
            error=None,
            route="direct" if direct else "kb",
            source="direct" if direct else "insufficient_evidence" if refused else "private_kb",
            citations=[] if refused else cited,
            searches=[[{"id": i} for i in ids]],
        )
        scores.append(metrics.score(case, prediction, facts))

    def values(name):
        return [r[name] for r in scores if name in r]

    if (len(values("final_recall")), len(values("correct_abstention")), len(scores)) != (
        44,
        14,
        60,
    ):
        raise ValueError("Unexpected dev denominators")
    return dict(
        recall=fmean(values("final_recall")),
        citation_fact_recall=fmean(values("citation_fact_recall")),
        correct_refusals=sum(values("correct_abstention")),
        false_refusals=sum(values("false_abstention")),
        routing=sum(values("route_accuracy")),
    )


if __name__ == "__main__":
    result = evaluate(replay())
    print(json.dumps(result, indent=2))
    check(result)
