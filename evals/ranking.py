"""Paired retrieval experiments over fresh, in-memory cosine indexes."""

import gc
import json
import math
import re
import resource
import tempfile
from collections import Counter
from pathlib import Path
from statistics import fmean
from time import perf_counter

from evals import metrics, run
from evals.dataset import ROOT, load_cases

BGE = ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")
CROSS = ("cross-encoder/ms-marco-MiniLM-L-6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a")
PREFIX = "Represent this sentence for searching relevant passages: "


def tokens(text):
    return re.findall(r"\w+(?:-\w+)*", text.casefold())


class BM25:
    def __init__(self, docs):
        self.terms = {k: Counter(tokens(text)) for k, text in docs.items()}
        self.avg = fmean(c.total() for c in self.terms.values())
        df = Counter(term for c in self.terms.values() for term in c)
        self.idf = {t: math.log1p((len(docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def search(self, question, limit=10):
        query = set(tokens(question)) & self.idf.keys()
        scores = {}
        for key, counts in self.terms.items():
            norm = 1.5 * (0.25 + 0.75 * counts.total() / self.avg)
            score = sum(self.idf[t] * counts[t] * 2.5 / (counts[t] + norm) for t in sorted(query))
            if score:
                scores[key] = score
        return sorted(scores, key=scores.get, reverse=True)[:limit]


def fuse(*rankings, offset=60):
    scores = Counter()
    for ranking in rankings:
        for rank, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] += 1 / (offset + rank)
    return sorted(scores, key=scores.get, reverse=True)


def followup(question, passage):
    """Use the closest sentence from the leading hit to bridge a compound query."""
    parts = re.split(r"\b(?:and|or)\b|,|\?\s+", question, flags=re.I)
    if len(parts) < 2 or len(tokens(parts[-1])) < 3:
        return None
    terms = set(tokens(question))
    sentences = re.split(r"(?<=[.!?])\s+|\n+", passage)
    bridge = max(sentences, key=lambda s: len(set(tokens(s)) & terms))
    if not (set(tokens(bridge)) & terms):
        return None
    return f"{parts[-1].strip()} {bridge[:150]}"


def hop(question, first, docs, search):
    if not first:
        return first, False
    query = followup(question, docs[first[0]])
    if not query or tokens(query) == tokens(question):
        return first, False
    second = search(query)  # Exactly one follow-up. No recursion or repeated search.
    return fuse(first, second), True


def rerank(question, ids, docs, model):
    scores = model.predict(
        [(question, docs[key]) for key in ids], batch_size=5, show_progress_bar=False
    )
    return [key for key, _ in sorted(zip(ids, scores, strict=True), key=lambda item: -item[1])]


def experiment(cfg):
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from evals.dataset import load_spans

    torch.set_num_threads(2)
    cases = [c for c in load_cases() if c.evidence]
    results, details = {}, {}
    base = (cfg.embedding_model, cfg.embedding_revision)
    for model_id, revision in [base, BGE]:
        encoder = SentenceTransformer(
            model_id, revision=revision, device="cpu", local_files_only=True
        )
        prefix = PREFIX if model_id == BGE[0] else ""
        layouts = (
            [
                ("dense", {}),
                ("small", dict(chunk_size=450)),
                ("zero_overlap", dict(chunk_overlap=0)),
                ("section", dict(chunk_strategy="section")),
            ]
            if not prefix
            else [("bge", {})]
        )
        for layout, changes in layouts:
            documents = run.chunks(cfg.model_copy(update=changes))
            docs = {d.id: d.page_content for d in documents}
            facts = metrics.indexed_facts(load_spans(), documents)
            vectors = encoder.encode(
                list(docs.values()),
                normalize_embeddings=True,
                batch_size=8,
                show_progress_bar=False,
            )
            keys = list(docs)
            sparse = BM25(docs)

            def search(q, encoder=encoder, prefix=prefix, vectors=vectors, keys=keys):
                vector = encoder.encode(
                    prefix + q, normalize_embeddings=True, show_progress_bar=False
                )
                return [keys[i] for i in (-(vectors @ vector)).argsort(kind="stable")[:10]]

            search("warmup")
            variants = [(layout, 4)]
            if layout == "dense":
                variants += [
                    ("k2", 2),
                    ("k6", 6),
                    ("bm25", 4),
                    ("rrf", 4),
                    ("hop", 4),
                    ("rerank", 4),
                ]
            for name, k in variants:
                if name == "rerank":
                    cross = CrossEncoder(
                        CROSS[0], revision=CROSS[1], device="cpu", local_files_only=True
                    )
                    rerank("warmup", keys[:10], docs, cross)
                rows = {}
                for case in cases:
                    q = case.question
                    extra = False
                    start = perf_counter()
                    ids = sparse.search(q) if name == "bm25" else search(q)
                    if name == "rrf":
                        ids = fuse(ids, sparse.search(q))
                    if name == "hop":
                        ids, extra = hop(q, ids, docs, search)
                    if name == "rerank":
                        ids = rerank(q, ids, docs, cross)
                    ids = ids[:k]
                    elapsed = (perf_counter() - start) * 1000
                    rows[case.id] = dict(
                        ids=ids,
                        ms=round(elapsed, 3),
                        extra=extra,
                        chars=sum(len(docs[i]) for i in ids),
                        scores=metrics.retrieval(case.evidence, ids, facts),
                    )
                if name == "rerank":
                    del cross
                    gc.collect()
                details[name] = rows
                deltas = [
                    r["scores"]["recall"] - details["dense"][key]["scores"]["recall"]
                    for key, r in rows.items()
                ]
                results[name] = dict(
                    k=k,
                    chunks=len(docs),
                    changes=changes,
                    **{
                        key: round(fmean(r["scores"][key] for r in rows.values()), 6)
                        for key in ("recall", "hit", "rr", "context_precision", "all_facts")
                    },
                    better=sum(x > 0 for x in deltas),
                    worse=sum(x < 0 for x in deltas),
                    second_searches=sum(r["extra"] for r in rows.values()),
                    mean_chars=round(fmean(r["chars"] for r in rows.values())),
                    ms=metrics.percentiles([r["ms"] for r in rows.values()]),
                )
                print(name, results[name], flush=True)
        del encoder
        gc.collect()
    return dict(
        n=len(cases),
        models=[base, BGE, CROSS],
        results=results,
        records=details,
        peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        cfg = run.configure(Path(tmp))
        out = ROOT / "results" / "ranking10.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(experiment(cfg), indent=2) + "\n")
