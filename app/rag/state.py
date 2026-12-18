from typing import Literal

from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from app.rag.retrieval import Evidence


class RouteDecision(BaseModel):
    route: Literal["kb", "direct"] = Field(
        description="kb for IT/support questions; direct for greetings/simple chat"
    )


class EvidenceGrade(BaseModel):
    grade: Literal["good", "weak"] = Field(
        description="Whether the evidence is sufficient to answer"
    )


class ModelCall(TypedDict):
    node: str
    provider: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float
    outcome: str


class GroundedAnswer(BaseModel):
    evidence_ids: list[str] = Field(description="Passage labels supporting the answer, e.g. E2")
    answer: str = Field(min_length=1)


class AgentState(TypedDict, total=False):
    question: str
    route: Literal["direct", "kb"]
    current_query: str
    rewrite_accepted: bool
    attempted: list[str]
    evidence: list[Evidence]
    selection: list[int]
    grade: Literal["good", "weak", "skipped"]
    answer: str
    source_used: Literal["private_kb", "web_search", "direct", "insufficient_evidence"]
    retry_count: int
    trace_id: str
    trace: list[str]
    citations: list[dict]
    model_calls: list[ModelCall]
    deadline: float
