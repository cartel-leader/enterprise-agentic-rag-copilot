"""Exercise the Qwen serving graph on recorded dev decisions with no model or network."""

import json
from statistics import fmean

from app.core.config import Settings
from app.rag import selection
from app.rag.hybrid import BM25, fuse
from app.rag.providers import Inference, Reply
from app.rag.retrieval import Evidence
from evals import metrics, run
from evals.regression import replay
from evals.reliability import data


def evaluate(checks=True):
    from app.rag.workflow import build_graph

    cfg = Settings.model_construct(
        ollama_model="qwen3:4b",
        chunk_size=450,
        web_enabled=False,
        rewrite_enabled=False,
        verify_selection=False,
        evidence_checks=checks,
    )
    cases, docs, facts = data.dataset(cfg, "units")
    snapshot = replay()
    keys = list(docs)
    if (
        snapshot["prompt"] != data.key(selection.PROMPT)
        or snapshot["chunks"] != data.key(keys)
        or set(snapshot["cases"]) != {c.id for c in cases}
    ):
        raise ValueError("Stale selection replay")
    bm = BM25(docs)

    class Saved:
        def complete(self, prompt, schema):
            if schema is not selection.Selection or prompt != selection.select_prompt(
                self.question, self.hits
            ):
                raise ValueError("Unexpected inference request")
            return Reply(json.dumps({"picks": self.row["picks"]}))

        def retrieve(self, q):
            if q != self.question:
                raise ValueError("Replay covers the original retrieval only")
            ids = fuse([keys[i] for i in self.row["dense"]], bm.search(q))[:4]
            self.hits = [
                Evidence(i, i, docs[i], "sample", rank, None, "rrf")
                for rank, i in enumerate(ids, 1)
            ]
            return self.hits

    saved = Saved()
    graph = build_graph(Inference(cfg, saved), settings=cfg, retriever=saved.retrieve)
    scores = []
    for c in cases:
        saved.question = c.question
        saved.row = snapshot["cases"][c.id]
        pred = run.predict(graph, c.question)
        if pred["error"]:
            raise ValueError(c.id)
        scores.append(metrics.score(c, pred, facts))

    def values(name):
        return [r[name] for r in scores if name in r]

    if (len(values("final_recall")), len(values("correct_abstention")), len(scores)) != (
        44,
        14,
        60,
    ):
        raise ValueError("Unexpected development cohort")
    return dict(
        recall=fmean(values("final_recall")),
        citation_fact_recall=fmean(values("citation_fact_recall")),
        correct_refusals=sum(values("correct_abstention")),
        false_refusals=sum(values("false_abstention")),
        routing=sum(values("route_accuracy")),
    )


if __name__ == "__main__":
    Settings.model_config["env_file"] = None
    from evals.regression import check

    result = evaluate()
    print(result)
    check(result)
