"""Out-of-topic challenge. Only guide files enter the temporary search index."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from evals.dataset import ROOT, Span
from evals.run import digest

FOLDER = ROOT / "reserved"


@dataclass(frozen=True)
class Question:
    id: str
    kind: str
    question: str
    evidence: tuple[str, ...]
    expected_source: str
    route: str = "kb"


def load():
    texts = {p.name: p.read_bytes().decode() for p in sorted(FOLDER.glob("*.md"))}
    facts = {}
    quotes = {}
    for filename, text in texts.items():
        for i, line in enumerate(text.splitlines(), 1):
            if not line or line.startswith("#"):
                continue
            if text.count(line) != 1:
                raise ValueError("Ambiguous span")
            label = f"{Path(filename).stem}.{i}"
            start = text.index(line)
            path = FOLDER / filename
            facts[label] = Span(
                path.relative_to(ROOT.parent).as_posix(), digest(path), start, start + len(line)
            )
            quotes[label] = line
    seen = set()

    def norm(q):
        return re.sub(r"[^a-z0-9]", "", q.lower())

    for split in ["dev", "holdout"]:
        seen.update(
            norm(json.loads(line)["question"])
            for line in (ROOT / (split + ".jsonl")).read_text().splitlines()
        )
    cases = []
    for n, line in enumerate((FOLDER / "questions.tsv").read_text().splitlines(), 1):
        kind, question, labels = line.split("\t")
        ids = tuple(labels.split()) if labels != "-" else ()
        if (
            not set(ids) <= facts.keys()
            or norm(question) in seen
            or len(set(ids)) != len(ids)
            or bool(ids) == (kind in {"unsupported", "ambiguous"})
        ):
            raise ValueError(f"Invalid reserved row {n}")
        seen.add(norm(question))
        cases.append(
            Question(
                f"R{n:03}", kind, question, ids, "private_kb" if ids else "insufficient_evidence"
            )
        )
    if len(cases) != 60 or sum(bool(c.evidence) for c in cases) != 36:
        raise ValueError("Expected 36 answerable and 24 negative cases")
    return cases, facts, quotes, texts


def documents(cfg):
    from app.services.ingestion import chunk_documents, load_file

    return chunk_documents([load_file(p)[0] for p in sorted(FOLDER.glob("*.md"))], settings=cfg)
