"""A live dev-only system comparison. Route locally, retrieve hybrid, check identifiers."""

import json
import re
import tempfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from evals import ablate, guard, judge, metrics, ranking, run, simple
from evals.dataset import ROOT, load_cases, load_spans


def codes(text):
    return set(re.findall(r"\b[a-z]+-\d+\b", text.casefold()))


class Candidate:
    def __init__(self, store, docs, llm):
        self.store = store
        self.docs = docs
        self.lexical = ranking.BM25({key: d.page_content for key, d in docs.items()})
        self.simple = simple.Simple(llm, self.retrieve)

    def retrieve(self, question):
        dense = [doc.id for doc in self.store.similarity_search(question, k=10)]
        ids = ranking.fuse(dense, self.lexical.search(question))[:4]
        return [
            SimpleNamespace(
                chunk_id=key,
                document_id=self.docs[key].metadata["document_id"],
                content=self.docs[key].page_content,
                source=self.docs[key].metadata["source"],
                rank=i,
                score=None,
                method="rrf",
                url="",
            )
            for i, key in enumerate(ids, 1)
        ]

    def stream(self, inputs, *, stream_mode):
        question = inputs["question"]
        direct = guard.greet(question, {})
        if direct:
            yield {
                "direct": dict(
                    answer=direct["answer"], source_used="direct", route="direct", citations=[]
                )
            }
            return
        for step in self.simple.stream(inputs, stream_mode=stream_mode):
            yield step
            if "retrieve_kb" in step:
                hits = step["retrieve_kb"]["evidence"]
                if codes(question) - codes(" ".join(h.content for h in hits)):
                    yield {
                        "missing_code": dict(
                            answer=None, source_used="insufficient_evidence", citations=[]
                        )
                    }
                    return
            if "generate_from_kb" in step:
                result = step["generate_from_kb"]
                text = " ".join(self.docs[r["chunk_id"]].page_content for r in result["citations"])
                if codes(result["answer"] or "") - codes(text):
                    yield {
                        "unsupported_code": dict(
                            answer=None, source_used="insufficient_evidence", citations=[]
                        )
                    }


def main():
    cases = load_cases()
    with tempfile.TemporaryDirectory() as tmp:
        cfg = run.configure(Path(tmp)).model_copy(
            update={"chunk_size": 450, "grading_enabled": False, "rewrite_enabled": False}
        )
        from app.rag.providers import Inference
        from app.rag.vectorstore import open_store

        spec = run.fingerprint(cfg, "dev", cases)
        for path in [
            Path(__file__),
            *[Path(module.__file__) for module in (ranking, guard, simple, ablate, judge, metrics)],
        ]:
            spec["files"][str(path.relative_to(ROOT.parent))] = run.digest(path)
        llm = Inference(cfg)
        docs = run.chunks(cfg)
        facts = metrics.indexed_facts(load_spans(), docs)
        results = ROOT / "results"
        results.mkdir(exist_ok=True)
        with closing(run.connect(results / "candidate10.db", spec)) as db:
            with closing(open_store(cfg, create=True)) as store:
                store.add_documents(docs)
                agent = Candidate(store, {d.id: d for d in docs}, llm)
                agent.retrieve("readiness check")
                run.collect(db, agent, cases)
            predictions = {
                k: json.loads(v) for k, v in db.execute("SELECT id,data FROM predictions")
            }
            db.execute("CREATE TABLE IF NOT EXISTS quality (id TEXT PRIMARY KEY,correct INTEGER)")
            saved = dict(db.execute("SELECT id,correct FROM quality"))
            records = []
            for case in cases:
                row = predictions[case.id]
                scores = metrics.score(case, row, facts)
                if case.id not in saved:
                    saved[case.id] = ablate.quality(case, row, {}, llm)
                    with db:
                        db.execute("INSERT INTO quality VALUES (?,?)", (case.id, saved[case.id]))
                scores["answer_correctness"] = saved[case.id]
                records.append(dict(id=case.id, prediction=row, scores=scores))
            (results / "candidate10.json").write_text(
                json.dumps(metrics.summarize(records), indent=2) + "\n"
            )


if __name__ == "__main__":
    main()
