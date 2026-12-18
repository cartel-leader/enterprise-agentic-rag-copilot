"""Versioned evaluation labels. Never import these into the answering application."""

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.rag.policy import is_greeting, public_search
from app.services.document_ids import document_version

ROOT = Path(__file__).resolve().parent
KB = ROOT.parent / "data/sample_kb"
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Split = Literal["dev", "holdout"]


class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    source: Text
    section: Text
    quote: Text


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    id: str = Field(pattern=r"^[DH][0-9]{3}$")
    kind: Literal[
        "lookup",
        "procedure",
        "identifier",
        "multi_document",
        "unsupported",
        "ambiguous",
        "greeting",
        "public",
    ]
    question: Text = Field(min_length=2, max_length=3000)
    route: Literal["kb", "direct"]
    expected_source: Literal["private_kb", "insufficient_evidence", "direct"]
    web_eligible: bool
    reference: Text | None
    rationale: Text | None
    evidence: tuple[Text, ...]
    hard_negatives: tuple[Text, ...]

    @model_validator(mode="after")
    def validate_contract(self):
        grounded = self.kind in {"lookup", "procedure", "identifier", "multi_document"}
        direct = self.kind == "greeting"
        expected = "private_kb" if grounded else "direct" if direct else "insufficient_evidence"
        if self.expected_source != expected or self.route != ("direct" if direct else "kb"):
            raise ValueError("Outcome conflicts with case type")
        if direct != is_greeting(self.question):
            raise ValueError("Greeting label disagrees with the routing policy")
        if self.web_eligible != (self.kind == "public") or self.web_eligible != bool(
            public_search(self.question, enabled=True)
        ):
            raise ValueError("Web eligibility disagrees with the allowlist")
        if (
            bool(self.evidence) != grounded
            or bool(self.reference) != grounded
            or bool(self.rationale) == grounded
        ):
            raise ValueError("Grounded cases require evidence and a reference, others a rationale")
        labels = self.evidence + self.hard_negatives
        if self.kind == "identifier" and not self.hard_negatives:
            raise ValueError("Identifier cases need a contrasting fact")
        if len(set(labels)) != len(labels) or (not grounded and self.hard_negatives):
            raise ValueError("Duplicate or conflicting evidence labels")
        return self


@dataclass(frozen=True)
class Span:
    source: str
    version: str
    start: int
    end: int

    def overlap(self, metadata: dict) -> tuple[int, int] | None:
        """Return a half-open intersection in source characters, even for partial chunks."""
        if metadata["source"] != self.source or metadata["document_version"] != self.version:
            return None
        start = max(self.start, metadata["start_index"])
        end = min(self.end, metadata["end_index"])
        return (start, end) if start < end else None


def locate(fact: Fact, content: bytes) -> Span:
    text = content.decode("utf-8")
    if text.count(fact.quote) != 1:
        raise ValueError(f"Missing or ambiguous quote in {fact.source}")
    start = text.index(fact.quote)
    headings = re.findall(r"^## (.+)$", text[:start], re.MULTILINE)
    if not headings or headings[-1] != fact.section:
        raise ValueError(f"Wrong evidence section in {fact.source}")
    return Span(
        f"data/sample_kb/{fact.source}", document_version(content), start, start + len(fact.quote)
    )


def _read(path: Path, digest: str) -> bytes:
    content = path.read_bytes()
    if sha256(content).hexdigest() != digest:
        raise ValueError(f"Dataset checksum mismatch for {path.name}")
    return content


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _manifest():
    manifest = json.loads((ROOT / "manifest.json").read_bytes(), object_pairs_hook=_unique)
    if manifest["version"] != "1.0.0":
        raise ValueError("Unsupported dataset version")
    splits = manifest["splits"]
    dev, holdout = set(splits["dev"]["sources"]), set(splits["holdout"]["sources"])
    corpus = {
        p.name
        for p in KB.iterdir()
        if p.is_file() and not p.is_symlink() and not p.name.startswith(".")
    }
    if dev & holdout or dev | holdout != corpus or set(manifest["sources"]) != corpus:
        raise ValueError("Source partitions must be disjoint and cover the frozen corpus")
    return manifest


def load_spans() -> dict[str, Span]:
    manifest = _manifest()
    documents = {name: _read(KB / name, digest) for name, digest in manifest["sources"].items()}
    raw = _read(ROOT / "evidence.json", manifest["evidence_sha256"])
    spans = {}
    for label, record in json.loads(raw, object_pairs_hook=_unique).items():
        fact = Fact.model_validate(record)
        if fact.source not in documents or not label.startswith(Path(fact.source).stem + "."):
            raise ValueError(f"Invalid evidence source for {label}")
        spans[label] = locate(fact, documents[fact.source])
    if len(set(spans.values())) != len(spans):
        raise ValueError("Multiple labels alias the same source span")
    return spans


def _cases(split: Split, spans: dict[str, Span]) -> tuple[Case, ...]:
    spec = _manifest()["splits"][split]
    lines = _read(ROOT / f"{split}.jsonl", spec["sha256"]).splitlines()
    if len(lines) != spec["count"]:
        raise ValueError(f"Unexpected case count for {split}")
    cases = []
    for line in lines:
        # Reject duplicate fields before Pydantic parses JSON arrays into frozen tuples.
        json.loads(line, object_pairs_hook=_unique)
        case = Case.model_validate_json(line)
        if not case.id.startswith(split[0].upper()):
            raise ValueError("Case ID belongs to another split")
        for label in case.evidence + case.hard_negatives:
            if label not in spans or Path(spans[label].source).name not in spec["sources"]:
                raise ValueError(f"{case.id}: unknown or out-of-split evidence")
        sources = {spans[label].source for label in case.evidence}
        if (len(sources) > 1) != (case.kind == "multi_document"):
            raise ValueError(f"{case.id}: incorrect multi-document label")
        cases.append(case)
    return tuple(cases)


def load_cases(split: Split = "dev", *, allow_holdout: bool = False) -> tuple[Case, ...]:
    if split not in ("dev", "holdout"):
        raise ValueError("Unknown split")
    if split == "holdout" and allow_holdout is not True:
        raise PermissionError("Freeze your configuration before opting into the holdout")
    return _cases(split, load_spans())


def validate_release() -> dict[str, Span]:
    """Inspect both files for integrity without returning held-out questions."""
    spans = load_spans()
    cases = _cases("dev", spans) + _cases("holdout", spans)
    unique = {re.sub(r"[\W_]+", "", c.question.casefold()) for c in cases}
    if len({c.id for c in cases}) != len(cases) or len(unique) != len(cases):
        raise ValueError("Duplicate case ID or normalized question")
    used = {label for c in cases for label in c.evidence + c.hard_negatives}
    if used != set(spans):
        raise ValueError("Unused evidence labels")
    return spans
