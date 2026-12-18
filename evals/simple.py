"""Plain one-search, one-generation control using the production prompts and citations."""

import tempfile
from contextlib import closing
from pathlib import Path

from app.rag import prompts
from app.rag.citations import citations, context
from app.rag.state import GroundedAnswer
from evals import run
from evals.dataset import ROOT, load_cases


class Simple:
    def __init__(self, llm, retrieve):
        self.llm = llm
        self.retrieve = retrieve

    def stream(self, inputs, *, stream_mode):
        question = inputs["question"]
        items = self.retrieve(question)
        yield {"retrieve_kb": {"route": "kb", "attempted": [question], "evidence": items}}
        answer, calls = self.llm.invoke(
            "generate_from_kb",
            prompts.ANSWER.format(question=question, context=context(items)),
            GroundedAnswer,
        )
        refs = citations(answer.evidence_ids, items)
        accepted = bool(refs and answer.answer.strip())
        yield {
            "generate_from_kb": dict(
                model_calls=calls,
                answer=answer.answer.strip() if accepted else None,
                citations=refs if accepted else [],
                source_used="private_kb" if accepted else "insufficient_evidence",
            )
        }


def main():
    cases = load_cases()
    path = ROOT / "results" / "simple10.db"
    path.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cfg = run.configure(Path(tmp))
        from app.rag.providers import Inference
        from app.rag.retrieval import retrieve
        from app.rag.vectorstore import close_vectorstore, get_vectorstore, open_store

        spec = run.fingerprint(cfg, "dev", cases)
        spec["files"]["evals/simple.py"] = run.digest(Path(__file__))
        with closing(run.connect(path, spec)) as db:
            with closing(open_store(cfg, create=True)) as store:
                store.add_documents(run.chunks(cfg))
            try:
                get_vectorstore().similarity_search("readiness check", k=1)
                run.collect(db, Simple(Inference(cfg), retrieve), cases)
            finally:
                close_vectorstore()


if __name__ == "__main__":
    main()
